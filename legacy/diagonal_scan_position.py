import numpy as np

def diagonal_scan_position(t, v, paths_x, paths_y, segment_lengths, cumulative_lengths, total_distance, x_center, y_center):
    """
    Calculate position for diagonal scanning pattern
    
    Inputs:
        t - Current time [s]
        v - Scanning velocity [m/s]
        paths_x - X coordinates of path points
        paths_y - Y coordinates of path points
        segment_lengths - Lengths of each path segment
        cumulative_lengths - Cumulative lengths up to each point
        total_distance - Total path length
        x_center - X coordinate of center [m]
        y_center - Y coordinate of center [m]
        
    Outputs:
        x_pos - X coordinate of current position [m]
        y_pos - Y coordinate of current position [m]
    """
    traveled_distance = (v * t) % total_distance
    
    # Find current segment
    # Equivalent to MATLAB's find(cumulative_lengths <= traveled_distance, 1, 'last')
    valid_indices = np.where(cumulative_lengths <= traveled_distance)[0]
    
    if len(valid_indices) == 0:
        segment_idx = 0
    else:
        segment_idx = valid_indices[-1]
        
    # Safeguard against out-of-bounds if traveling exactly at the total_distance boundary
    if segment_idx >= len(paths_x) - 1:
        segment_idx = len(paths_x) - 2
        
    # Calculate interpolation within segment
    local_dist = traveled_distance - cumulative_lengths[segment_idx]
    segment_length = segment_lengths[segment_idx]
    
    # Avoid division by zero in case of overlapping points
    if segment_length == 0:
        interpolation_factor = 0.0
    else:
        interpolation_factor = local_dist / segment_length
        
    # Interpolate position
    x_pos = paths_x[segment_idx] + interpolation_factor * (paths_x[segment_idx + 1] - paths_x[segment_idx])
    y_pos = paths_y[segment_idx] + interpolation_factor * (paths_y[segment_idx + 1] - paths_y[segment_idx])
    
    # Adjust for center position
    x_pos = x_pos + x_center
    y_pos = y_pos + y_center
    
    return x_pos, y_pos