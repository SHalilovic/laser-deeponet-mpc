"""
fd_stepper_3D.py
=================
Stateful single-step wrapper around the explicit 3D FDM heat solver.

Why this exists
---------------
The original closed-loop MPC script re-runs `FD_solver_3D` from t = 0 at
every MPC step k (with t_laserOn = (k+1)*dt). Over N_sim steps this costs
1 + 2 + ... + N_sim = N_sim*(N_sim+1)/2 FDM steps  (~51k steps for N_sim=320)
instead of just N_sim steps, i.e. an O(N^2) -> O(N) speed-up (~160x fewer
FDM steps for N_sim = 320). It also avoids allocating the full 4D history
array T_total (~0.8 GB at k=320) on every call.

Because the explicit heat-conduction update is Markovian in the temperature
field T (Nx x Ny x Nz, ~2.6 MB), keeping T in memory and advancing one dt
per MPC step reproduces the cumulative simulation EXACTLY (same operations,
same order) -- verified by the built-in test in `__main__`.

Checkpointing
-------------
`save_checkpoint()` / `load_checkpoint()` serialize the full plant state
(T field + step counter). Use them to:
  * branch scenarios: run to step k once, save, then test several surrogate
    models / MPC settings from the identical mid-trajectory thermal state;
  * resume long experiments after a crash;
  * periodic autosave via `checkpoint_every` in `step()` callers.

Usage
-----
    stepper = FDStepper(config, get_laser_path_functions)
    for k in range(N_sim):
        # ... MPC solve using stepper.T (current field at t_k) ...
        T_field, tmax = stepper.step(p_opt)   # advance t_k -> t_{k+1}
"""

import numpy as np
from material_properties import k_304steel_vec, rho_304steel_vec, C_304steel_vec


class FDStepper:
    """Explicit 3D FD heat solver advanced one time step at a time.

    Numerically identical (per step) to FD_solver_3D: same grid, same
    boundary conditions, same clamping of material-property lookups,
    same explicit update. The step index n corresponds to the update
    that takes the field from t_n = n*dt to t_{n+1} = (n+1)*dt, and the
    laser position/power are evaluated at t = dt + n*dt, exactly like
    tlist[n] in FD_solver_3D (tlist = arange(dt, t_final + dt, dt)).
    """

    # Grid constants -- identical to FD_solver_3D
    Lx, Ly, Lz = 0.015, 0.010, 0.002
    Nx, Ny, Nz = 151, 101, 21

    def __init__(self, config, get_laser_path_functions, T_init=None):
        self.config = config
        self.dt = config.dt

        # ---- spatial grid (identical to FD_solver_3D) ----
        self.x = np.linspace(-self.Lx / 2, self.Lx / 2, self.Nx)
        self.y = np.linspace(-self.Ly / 2, self.Ly / 2, self.Ny)
        self.z = np.linspace(0, self.Lz, self.Nz)
        self.dx = self.x[1] - self.x[0]
        self.dy = self.y[1] - self.y[0]
        self.dz = self.z[1] - self.z[0]
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing='ij')

        # ---- laser path functions ----
        self.a_fun, self.b_fun = get_laser_path_functions(config)

        # ---- state ----
        if T_init is None:
            self.T = config.T0 * np.ones((self.Nx, self.Ny, self.Nz))
        else:
            self.T = np.array(T_init, dtype=float, copy=True)
        self.n = 0                      # number of completed steps
        self.max_temps = []             # Tmax AFTER each completed step

        # ---- stability warning (same estimate as FD_solver_3D) ----
        Tref = config.T0
        alpha_ref = k_304steel_vec(Tref) / (rho_304steel_vec(Tref) * C_304steel_vec(Tref))
        h_min = min(self.dx, self.dy, self.dz)
        dt_stable_est = h_min ** 2 / (6 * alpha_ref)
        if self.dt > dt_stable_est:
            import warnings
            warnings.warn(
                f'Chosen dt = {self.dt:g} may be too large for stability '
                f'(est. dt <= {dt_stable_est:g}).'
            )

    # ------------------------------------------------------------------
    @property
    def t(self):
        """Current physical time t_n = n * dt (time of the stored field)."""
        return self.n * self.dt

    @property
    def top_surface(self):
        """Current top-surface temperature field T(x, y, z=Lz)."""
        return self.T[:, :, -1]

    # ------------------------------------------------------------------
    def step(self, P):
        """Advance the field by one dt with constant laser power P [W].

        The laser position and power act at t = dt + n*dt (end of the
        interval), matching FD_solver_3D's tlist[n] convention.

        Returns
        -------
        T : ndarray (Nx, Ny, Nz)  -- field at t_{n+1} (internal reference,
            do not modify in place; copy if you need to store it)
        tmax : float              -- max temperature at t_{n+1}
        """
        cfg = self.config
        T = self.T
        Nx, Ny, Nz = self.Nx, self.Ny, self.Nz
        dx, dy, dz, dt = self.dx, self.dy, self.dz, self.dt

        # time at which laser acts for this step (== tlist[n] in FD_solver_3D)
        t = dt + self.n * dt

        # ----- material properties at current T (identical clamping) -----
        Tvec = T.reshape(-1)

        T_rho = Tvec.copy()
        T_rho[~np.isfinite(T_rho)] = cfg.T0
        T_rho[T_rho < 4.0] = 4.0
        T_rho[T_rho > 1700.0] = 1700.0

        T_cp = Tvec.copy()
        T_cp[~np.isfinite(T_cp)] = cfg.T0
        T_cp[T_cp < 4.0] = 4.0
        T_cp[T_cp > 1311.0] = 1311.0

        T_k = Tvec.copy()
        T_k[~np.isfinite(T_k)] = cfg.T0
        T_k[T_k < 1.0] = 1.0
        T_k[T_k > 887.0] = 887.0

        rho = rho_304steel_vec(T_rho).reshape((Nx, Ny, Nz))
        cp = C_304steel_vec(T_cp).reshape((Nx, Ny, Nz))
        k_mat = k_304steel_vec(T_k).reshape((Nx, Ny, Nz))
        alpha = k_mat / (rho * cp)

        # ----- 3D Laplacian, zero-flux sides, Dirichlet bottom -----------
        T_xm = np.concatenate((T[1:2, :, :], T[0:Nx - 1, :, :]), axis=0)
        T_xp = np.concatenate((T[1:Nx, :, :], T[Nx - 2:Nx - 1, :, :]), axis=0)
        T_ym = np.concatenate((T[:, 1:2, :], T[:, 0:Ny - 1, :]), axis=1)
        T_yp = np.concatenate((T[:, 1:Ny, :], T[:, Ny - 2:Ny - 1, :]), axis=1)

        L = np.zeros_like(T)
        if Nz > 2:
            L[:, :, 1:Nz - 1] = (
                (T_xp[:, :, 1:Nz - 1] - 2 * T[:, :, 1:Nz - 1] + T_xm[:, :, 1:Nz - 1]) / dx ** 2 +
                (T_yp[:, :, 1:Nz - 1] - 2 * T[:, :, 1:Nz - 1] + T_ym[:, :, 1:Nz - 1]) / dy ** 2 +
                (T[:, :, 2:Nz] - 2 * T[:, :, 1:Nz - 1] + T[:, :, 0:Nz - 2]) / dz ** 2
            )

        # ----- top boundary (z = Lz) with Neumann laser flux --------------
        xc = self.a_fun(t)
        yc = self.b_fun(t)

        q = P / (2 * np.pi * cfg.sigma ** 2) * np.exp(
            -((self.X - xc) ** 2 + (self.Y - yc) ** 2) / (2 * cfg.sigma ** 2)
        )

        k_top = k_mat[:, :, -1]
        T_top = T[:, :, -1]
        L_xy_top = (
            (T_xp[:, :, -1] - 2 * T_top + T_xm[:, :, -1]) / dx ** 2 +
            (T_yp[:, :, -1] - 2 * T_top + T_ym[:, :, -1]) / dy ** 2
        )
        T_below = T[:, :, -2]
        Tghost = T_below + 2 * dz * q / k_top
        d2Tdz2_top = (Tghost - 2 * T_top + T_below) / dz ** 2
        L[:, :, -1] = L_xy_top + d2Tdz2_top

        # ----- explicit update --------------------------------------------
        T_new = T.copy()
        T_new[:, :, 1:Nz] = T[:, :, 1:Nz] + dt * (alpha[:, :, 1:Nz] * L[:, :, 1:Nz])
        T_new[:, :, 0] = cfg.T0

        self.T = T_new
        self.n += 1
        tmax = float(np.max(T_new))
        self.max_temps.append(tmax)
        return self.T, tmax

    # ------------------------------------------------------------------
    # Checkpointing: full plant state = (T field, step counter)
    # ------------------------------------------------------------------
    def save_checkpoint(self, filename):
        """Save the full plant state to an .npz file (~2.6 MB)."""
        np.savez_compressed(filename, T=self.T, n=self.n,
                            max_temps=np.array(self.max_temps))

    def load_checkpoint(self, filename):
        """Restore the plant state from an .npz checkpoint."""
        data = np.load(filename)
        self.T = data['T'].astype(float)
        self.n = int(data['n'])
        self.max_temps = list(data['max_temps'])
        return self

    def fork(self):
        """Return an independent deep copy of the current plant state.

        Useful for in-memory scenario branching (cheaper than disk
        checkpoints): run to step k once, then fork() for each surrogate
        model / MPC setting you want to compare from the same state.
        """
        clone = object.__new__(FDStepper)
        clone.__dict__.update(self.__dict__)
        clone.T = self.T.copy()
        clone.max_temps = list(self.max_temps)
        return clone


# ======================================================================
# Equivalence test: stepper vs. original cumulative FD_solver_3D
# Run:  python fd_stepper_3D.py
# ======================================================================
if __name__ == '__main__':
    import time
    import os
    import sys

    from FD_solver_3D import FD_solver_3D
    from get_default_config import get_default_config
    from get_laser_path_functions import get_laser_path_functions

    config = get_default_config()
    config.dt = 1.25e-4
    config.sigma = 100e-6
    config.material.lambda_val = 1.15
    config.laser_path.type = 'VerticalScanPath'
    config.laser_path.params.length_x = 0.006
    config.laser_path.params.length_y = 0.003
    config.laser_path.params.num_interval = 2
    config.laser_path.params.x_center = 0.0
    config.laser_path.params.y_center = 0.0
    config.laser_path.params.dt_path = config.dt

    N_test = 40  # keep the reference O(N^2) part affordable
    rng = np.random.default_rng(0)
    powers = rng.uniform(5.0, 20.0, size=N_test)

    def p_fun(t):
        idx = min(int((t - 1e-9) / config.dt), len(powers) - 1)
        return powers[max(0, idx)]

    # ---- reference: original solver run once for N_test steps ----------
    config.t_laserOn = N_test * config.dt
    old_stdout = sys.stdout
    sys.stdout = open(os.devnull, 'w')
    t0 = time.time()
    T_total_ref, tmax_ref, _, _, _ = FD_solver_3D(config, p_fun, get_laser_path_functions)
    t_ref = time.time() - t0
    sys.stdout = old_stdout

    # ---- stepper: advance one step at a time ----------------------------
    stepper = FDStepper(config, get_laser_path_functions)
    t0 = time.time()
    for k in range(N_test):
        stepper.step(powers[k])
    t_step = time.time() - t0

    diff_field = np.max(np.abs(stepper.T - T_total_ref[:, :, :, -1]))
    diff_tmax = np.max(np.abs(np.array(stepper.max_temps) - tmax_ref))
    print(f'Max |T_stepper - T_reference| (final field): {diff_field:.3e} K')
    print(f'Max |Tmax_stepper - Tmax_reference| (trajectory): {diff_tmax:.3e} K')
    print(f'Reference single run ({N_test} steps): {t_ref:.2f} s | '
          f'Stepper ({N_test} steps): {t_step:.2f} s')

    # ---- emulate the old cumulative MPC pattern for cost comparison -----
    t0 = time.time()
    for k in range(N_test):
        config.t_laserOn = (k + 1) * config.dt
        sys.stdout = open(os.devnull, 'w')
        FD_solver_3D(config, p_fun, get_laser_path_functions)
        sys.stdout = old_stdout
    t_cum = time.time() - t0
    print(f'Old cumulative pattern ({N_test} MPC steps): {t_cum:.2f} s '
          f'-> speed-up factor of the stepper: {t_cum / t_step:.1f}x '
          f'(grows linearly with N_sim; ~N_sim/2 asymptotically)')

    # ---- checkpoint round-trip test --------------------------------------
    stepper.save_checkpoint('_ckpt_test.npz')
    stepper2 = FDStepper(config, get_laser_path_functions).load_checkpoint('_ckpt_test.npz')
    assert np.array_equal(stepper.T, stepper2.T) and stepper.n == stepper2.n
    os.remove('_ckpt_test.npz')
    print('Checkpoint save/load round-trip: OK')
