import numpy as np

# Importing the material properties functions we previously translated
from material_properties import k_304steel_vec, C_304steel_vec, rho_304steel_vec

class ConfigBox:
    """A simple class to allow dot-notation access, mimicking MATLAB structs."""
    pass

def get_default_config():
    """
    Returns default configuration structure for heat conduction simulation.
    
    Returns:
        config - Object containing default simulation parameters
    """
    # Basic parameters
    config = ConfigBox()
    config.T0 = 293.15      # K
    config.sigma = 1.25e-5  # m
    config.P = 90           # W
    config.v = 0.3          # m/s
    config.t_laserOn = 0.0167 # s
    config.dt = 5.0000e-04  # s
    
    # Laser path configuration (default: linear along x-axis)
    config.laser_path = ConfigBox()
    config.laser_path.type = 'Linear'
    config.laser_path.params = ConfigBox()
    config.laser_path.params.angle = 0
    config.laser_path.params.start_point = [0.0, 0.0]
    
    # Material properties
    config.material = ConfigBox()
    # We pass T0 as an array to the vectorized functions and extract the scalar result
    config.material.k0 = float(k_304steel_vec([config.T0])[0])       # W/(m·K) - thermal conductivity
    config.material.C0 = float(C_304steel_vec([config.T0])[0])       # J/(kg·K) - specific heat capacity
    config.material.rho0 = float(rho_304steel_vec([config.T0])[0])     # kg/m³ - density
    config.material.lambda_val = 1.2819                              # optimal coefficient for quasi-linear approx
    
    # Geometry
    config.geometry = ConfigBox()
    config.geometry.Lx = 12e-3  # m
    config.geometry.Ly = 10e-3  # m
    config.geometry.Lz = 2e-3   # m
    
    # Probe location
    config.probe_location = ConfigBox()
    config.probe_location.x = 3e-3  # m
    config.probe_location.y = 0.0   # m
    
    # Solver parameters
    config.solver = ConfigBox()
    config.solver.eps = 1e-12
    config.solver.time_refine = 1e2
    config.solver.N_trun = 10
    config.solver.plotOn = 0  # 1 for plotting results
    
    return config