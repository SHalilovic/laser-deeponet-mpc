import numpy as np

# These imports anticipate the remaining MATLAB scripts you will provide
from horizontal_scan_position import horizontal_scan_position
from vertical_scan_position import vertical_scan_position
from diagonal_scan_position import diagonal_scan_position
from spiral_scan_position import spiral_scan_position
from generate_zigzag_path_with_linespace import generate_zigzag_path_with_linespace
from generate_archimedean_spiral_path import generate_archimedean_spiral_path

class ConfigBox:
    """Helper class to assign attributes on the fly if needed."""
    pass

def get_laser_path_functions(config):
    """
    Returns x(t) and y(t) functions for laser path
    
    Input:
        config - Configuration structure containing laser path parameters
    
    Outputs:
        a - Function for x(t)
        b - Function for y(t)
    """
    print('Getting laser path functions...')
    
    if not hasattr(config, 'laser_path'):
        # If no laser path specified, use default linear path
        config.laser_path = ConfigBox()
        config.laser_path.type = 'Linear'
        config.laser_path.params = ConfigBox()
        config.laser_path.params.angle = 0
        config.laser_path.params.start_point = [0.0, 0.0]

    path_type = config.laser_path.type
    v = config.v

    if path_type == 'Linear':
        # Linear path with specified angle and start point
        if not hasattr(config.laser_path.params, 'angle'):
            angle = 0.0  # Default to x-axis
        else:
            angle = config.laser_path.params.angle

        if not hasattr(config.laser_path.params, 'start_point'):
            start_point = [0.0, 0.0]  # Default to origin
        else:
            start_point = config.laser_path.params.start_point

        # Create parametric equations for line
        def a(tau): return start_point[0] + v * np.asarray(tau) * np.cos(angle)
        def b(tau): return start_point[1] + v * np.asarray(tau) * np.sin(angle)

    elif path_type == 'Train':
        # --- precompute periods & durations ---
        T_base  = 2 * 0.002 / v     # normal up+down
        T_low   = 2 * T_base        # half freq -> double period
        T_high  = T_base / 2        # double freq -> half period

        n_base  = 5                 # # of base-freq cycles
        n_low   = 5                 # # of low-freq cycles
        n_flat  = 20                # # of flat-at-1 cycle-lengths

        D1 = n_base * T_base
        D2 = n_low * T_low
        D3 = n_flat * T_base

        # --- inline, piecewise triangular / flat / triangular ---
        def a(tau):
            t = np.asarray(tau)
            return (
                (t < D1)                     * (0.002 + 0.002 * np.abs((t % T_base) / (T_base / 2) - 1)) +
                ((t >= D1) & (t < D1 + D2))  * (0.002 + 0.002 * np.abs(((t - D1) % T_low) / (T_low / 2) - 1)) +
                ((t >= D1 + D2) & (t < D1 + D2 + D3)) * 1.0 +
                (t >= D1 + D2 + D3)          * (0.002 + 0.002 * np.abs(((t - (D1 + D2 + D3)) % T_high) / (T_high / 2) - 1))
            )

        # flat zero for y-coordinate
        def b(tau):
            return np.zeros_like(np.asarray(tau))

    elif path_type == 'Test':
        T_base  = 2 * 0.004 / v     
        T_low   = 2 * T_base        
        T_high  = T_base / 2        

        n_base  = 1                 
        n_low   = 1                 
        n_flat  = 10                

        D1 = n_base * T_base
        D2 = n_low * T_low
        D3 = n_flat * T_base

        def a(tau):
            t = np.asarray(tau)
            return (
                (t < D1)                     * (0.002 + 0.002 * np.abs((t % T_base) / (T_base / 2) - 1)) +
                ((t >= D1) & (t < D1 + D2))  * (0.002 + 0.002 * np.abs(((t - D1) % T_low) / (T_low / 2) - 1)) +
                ((t >= D1 + D2) & (t < D1 + D2 + D3)) * 1.0 +
                (t >= D1 + D2 + D3)          * (0.002 + 0.002 * np.abs(((t - (D1 + D2 + D3)) % T_high) / (T_high / 2) - 1))
            )

        def b(tau):
            return np.zeros_like(np.asarray(tau))

    elif path_type == 'HorizontalScanPath':
        length_x = config.laser_path.params['length_x'] if isinstance(config.laser_path.params, dict) else config.laser_path.params.length_x
        length_y = config.laser_path.params['length_y'] if isinstance(config.laser_path.params, dict) else config.laser_path.params.length_y
        num_interval = config.laser_path.params['num_interval'] if isinstance(config.laser_path.params, dict) else config.laser_path.params.num_interval
        x_center = config.laser_path.params['x_center'] if isinstance(config.laser_path.params, dict) else config.laser_path.params.x_center
        y_center = config.laser_path.params['y_center'] if isinstance(config.laser_path.params, dict) else config.laser_path.params.y_center

        # Vectorizing the calls to simulate MATLAB's arrayfun
        vec_x = np.vectorize(lambda t: horizontal_scan_position(t, v, length_x, length_y, num_interval, x_center, y_center)[0])
        vec_y = np.vectorize(lambda t: horizontal_scan_position(t, v, length_x, length_y, num_interval, x_center, y_center)[1])
        
        a = lambda tau: vec_x(tau)
        b = lambda tau: vec_y(tau)

    elif path_type == 'VerticalScanPath':
        length_x = config.laser_path.params['length_x'] if isinstance(config.laser_path.params, dict) else config.laser_path.params.length_x
        length_y = config.laser_path.params['length_y'] if isinstance(config.laser_path.params, dict) else config.laser_path.params.length_y
        num_interval = config.laser_path.params['num_interval'] if isinstance(config.laser_path.params, dict) else config.laser_path.params.num_interval
        x_center = config.laser_path.params['x_center'] if isinstance(config.laser_path.params, dict) else config.laser_path.params.x_center
        y_center = config.laser_path.params['y_center'] if isinstance(config.laser_path.params, dict) else config.laser_path.params.y_center

        vec_x = np.vectorize(lambda t: vertical_scan_position(t, v, length_x, length_y, num_interval, x_center, y_center)[0])
        vec_y = np.vectorize(lambda t: vertical_scan_position(t, v, length_x, length_y, num_interval, x_center, y_center)[1])
        
        a = lambda tau: vec_x(tau)
        b = lambda tau: vec_y(tau)

    elif path_type == 'DiagonalScanPath':
        length_x = config.laser_path.params['length_x'] if isinstance(config.laser_path.params, dict) else config.laser_path.params.length_x
        length_y = config.laser_path.params['length_y'] if isinstance(config.laser_path.params, dict) else config.laser_path.params.length_y
        num_interval = config.laser_path.params['num_interval'] if isinstance(config.laser_path.params, dict) else config.laser_path.params.num_interval
        x_center = config.laser_path.params['x_center'] if isinstance(config.laser_path.params, dict) else config.laser_path.params.x_center
        y_center = config.laser_path.params['y_center'] if isinstance(config.laser_path.params, dict) else config.laser_path.params.y_center

        linespace = length_y / num_interval
        paths_x, paths_y = generate_zigzag_path_with_linespace(length_x, length_y, linespace)

        segment_lengths = np.zeros(len(paths_x) - 1)
        for i in range(1, len(paths_x)):
            segment_lengths[i-1] = np.sqrt((paths_x[i] - paths_x[i-1])**2 + (paths_y[i] - paths_y[i-1])**2)
            
        total_distance = np.sum(segment_lengths)
        cumulative_lengths = np.concatenate(([0], np.cumsum(segment_lengths)))

        vec_x = np.vectorize(lambda t: diagonal_scan_position(t, v, paths_x, paths_y, segment_lengths, cumulative_lengths, total_distance, x_center, y_center)[0])
        vec_y = np.vectorize(lambda t: diagonal_scan_position(t, v, paths_x, paths_y, segment_lengths, cumulative_lengths, total_distance, x_center, y_center)[1])
        
        a = lambda tau: vec_x(tau)
        b = lambda tau: vec_y(tau)

    elif path_type == 'SpiralScanPath':
        length_x = config.laser_path.params['length_x'] if isinstance(config.laser_path.params, dict) else config.laser_path.params.length_x
        num_interval = config.laser_path.params['num_interval'] if isinstance(config.laser_path.params, dict) else config.laser_path.params.num_interval
        x_center = config.laser_path.params['x_center'] if isinstance(config.laser_path.params, dict) else config.laser_path.params.x_center
        y_center = config.laser_path.params['y_center'] if isinstance(config.laser_path.params, dict) else config.laser_path.params.y_center
        dt_path = config.laser_path.params['dt_path'] if isinstance(config.laser_path.params, dict) else config.laser_path.params.dt_path

        paths_x, paths_y, segment_lengths, cumulative_lengths, total_distance = generate_archimedean_spiral_path(num_interval, length_x, dt_path)
        
        vec_x = np.vectorize(lambda t: spiral_scan_position(t, v, paths_x, paths_y, segment_lengths, cumulative_lengths, total_distance, x_center, y_center)[0])
        vec_y = np.vectorize(lambda t: spiral_scan_position(t, v, paths_x, paths_y, segment_lengths, cumulative_lengths, total_distance, x_center, y_center)[1])
        
        a = lambda tau: vec_x(tau)
        b = lambda tau: vec_y(tau)

    else:
        raise ValueError(f"Unknown laser path type: {path_type}")

    return a, b