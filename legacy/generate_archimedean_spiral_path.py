import numpy as np

def generate_archimedean_spiral_path(N, L, dt_path):
    """
    Generate Archimedean spiral path points
    
    Inputs:
        N - Number of intervals between spiral arms
        L - Length of the scanning area [m]
        dt_path - Time step for path discretization [s]
        
    Outputs:
        paths_x - X coordinates of the path points
        paths_y - Y coordinates of the path points
        segment_lengths - Lengths of each path segment
        cumulative_lengths - Cumulative lengths up to each point
        total_distance - Total path length
    """
    print('Generating Archimedean spiral path...')
    half_length = L / 2.0
    d = half_length / N
    b = d / (2 * np.pi)
    theta_max = half_length / b
    num_points = int(np.round(theta_max / dt_path))
    
    theta = np.linspace(0, theta_max, num_points)
    r = b * theta
    
    paths_x = r * np.cos(theta)
    paths_y = r * np.sin(theta)
    
    # Calculate segment lengths and cumulative distances
    segment_lengths = np.sqrt(np.diff(paths_x)**2 + np.diff(paths_y)**2)
    cumulative_lengths = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    total_distance = cumulative_lengths[-1]
    
    return paths_x, paths_y, segment_lengths, cumulative_lengths, total_distance