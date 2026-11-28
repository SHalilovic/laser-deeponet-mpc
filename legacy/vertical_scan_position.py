def vertical_scan_position(t, v, length_x, length_y, num_interval, x_center, y_center):
    """
    Calculate position for vertical scanning pattern
    
    Inputs:
        t - Current time [s]
        v - Scanning velocity [m/s]
        length_x - Width of scanning area [m]
        length_y - Height of scanning area [m]
        num_interval - Number of intervals between lines
        x_center - X coordinate of center [m]
        y_center - Y coordinate of center [m]
        
    Outputs:
        x_pos - X coordinate of current position [m]
        y_pos - Y coordinate of current position [m]
    """
    path_spacing = length_x / num_interval
    num_paths = num_interval + 1
    segment_length = length_y + path_spacing
    total_length = segment_length * num_paths
    
    travel_distance = (v * t) % total_length
    path_idx = int(travel_distance // segment_length)
    local_dist = travel_distance % segment_length
    
    x_start = x_center - length_x / 2.0 + path_idx * path_spacing
    
    if local_dist <= length_y:
        x_pos = x_start
        if path_idx % 2 == 0:
            y_pos = y_center - length_y / 2.0 + local_dist
        else:
            y_pos = y_center + length_y / 2.0 - local_dist
    else:
        move_dist = local_dist - length_y
        x_pos = x_start + move_dist
        # (-1)**path_idx alternates direction between upward and downward sweeps
        y_pos = y_center + ((-1)**path_idx) * (length_y / 2.0)
        
    return x_pos, y_pos