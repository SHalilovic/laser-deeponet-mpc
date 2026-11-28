import numpy as np

def generate_zigzag_path_with_linespace(length_x, length_y, linespace):
    """
    Generate zigzag path points for diagonal scanning
    
    Inputs:
        length_x - Width of the scanning area [m]
        length_y - Height of the scanning area [m]
        linespace - Spacing between parallel lines [m]
        
    Outputs:
        paths_x - X coordinates of the path points
        paths_y - Y coordinates of the path points
    """
    num_interval = int(np.round(length_y / linespace))
    
    x_start = -length_x / 2.0
    y_start = -length_y / 2.0
    
    paths_x = []
    paths_y = []
    
    for k in range(2 * num_interval + 1):
        diagonal_x = []
        diagonal_y = []
        
        for i in range(num_interval + 1):
            j = k - i
            # The loop bounds naturally ensure 0 <= i <= num_interval
            if 0 <= j <= num_interval:
                x = x_start + i * linespace
                y = y_start + j * linespace
                diagonal_x.append(x)
                diagonal_y.append(y)
                
        if k % 2 == 0:
            paths_x.extend(diagonal_x)
            paths_y.extend(diagonal_y)
        else:
            # [::-1] perfectly replicates MATLAB's fliplr() for 1D lists
            paths_x.extend(diagonal_x[::-1])
            paths_y.extend(diagonal_y[::-1])
            
    return np.array(paths_x), np.array(paths_y)