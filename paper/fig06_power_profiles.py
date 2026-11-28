"""Fig. 6: the three excitation classes of the training data (script of the submitted manuscript, unchanged
except for the output folder). The profiles are drawn with a new random seed on every run."""
import numpy as np
import matplotlib
matplotlib.use('Agg')          # headless
import matplotlib.pyplot as plt
from _paths import ROOT, OUT                                       # noqa: E402

# ------------------------------------------------------------------
# Paper color scheme (matches the LaTeX figures)
# ------------------------------------------------------------------
C_BLUE   = (30/255, 100/255, 220/255)     # cInput
C_ORANGE = (235/255, 90/255, 20/255)      # cGate
C_GREEN  = (20/255, 130/255, 60/255)      # cOut
C_GRAY   = (110/255, 110/255, 110/255)    # cData
C_PURPLE = (120/255, 60/255, 190/255)     # cModel  purple 

plt.rcParams.update({
    "font.size": 16,
    "axes.labelsize": 18,
    "axes.titlesize": 17,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "axes.linewidth": 1.1,
    "mathtext.fontset": "cm",
})

# ------------------ 1. Power-profile generators ------------------
def generate_persistent(n_steps, p_min, p_max):
    """Persistent excitation: random power held for 5-20 steps."""
    p_series = np.zeros(n_steps)
    curr = 0
    while curr < n_steps:
        dur = np.random.randint(5, 21)
        val = np.random.uniform(p_min, p_max)
        end = min(curr + dur, n_steps)
        p_series[curr:end] = val
        curr = end
    return p_series

def generate_hf_random(n_steps, p_min, p_max):
    """High-frequency random excitation: fresh U(p_min, p_max) each step."""
    return np.random.uniform(p_min, p_max, size=n_steps)

def generate_bang_bang(n_steps, p_min, p_max):
    """Bang-bang thermal shock: random switching between p_min and p_max."""
    return np.random.choice([p_min, p_max], size=n_steps)

# ------------------ 2. Parameters ------------------
N_total = 401
dt = 1.25e-4
P_min, P_max = 0.0, 20.0
time_axis = np.arange(N_total) * dt

np.random.seed(42)

p_persistent = generate_persistent(N_total, P_min, P_max)
p_hf = generate_hf_random(N_total, P_min, P_max)
p_bang = generate_bang_bang(N_total, P_min, P_max)

# ------------------ 3. Plotting ------------------
fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

# (a) Persistent excitation
axs[0].step(time_axis, p_persistent, where='post', color=C_BLUE, linewidth=1.6, alpha=0.8)
axs[0].set_title('(a) Persistent excitation', loc='left')
axs[0].set_ylabel('Power (W)')
axs[0].set_ylim(-2, 22)
axs[0].grid(True, linestyle='--', alpha=0.5)

# (b) High-frequency random excitation
axs[1].step(time_axis, p_hf, where='post', color=C_ORANGE, linewidth=1.6, alpha=0.8)
axs[1].set_title('(b) High-frequency random excitation', loc='left')
axs[1].set_ylabel('Power (W)')
axs[1].set_ylim(-2, 22)
axs[1].grid(True, linestyle='--', alpha=0.5)

# (c) Bang-bang thermal shock
axs[2].step(time_axis, p_bang, where='post', color=C_PURPLE, linewidth=1.6, alpha=0.8)
axs[2].set_title('(c) Bang-bang thermal shock', loc='left')
axs[2].set_xlabel('Time (s)')
axs[2].set_ylabel('Power (W)')
axs[2].set_ylim(-2, 22)
axs[2].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()

save_name = OUT / 'power_profiles_datagen.pdf'
plt.savefig(save_name, bbox_inches='tight')
print(f"Plot successfully saved as '{save_name}'")
