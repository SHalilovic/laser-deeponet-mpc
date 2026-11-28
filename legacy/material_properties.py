import numpy as np

def k_304steel_vec(T):
    """Vectorized version of thermal conductivity for 304 stainless steel."""
    T = np.asarray(T, dtype=float)
    k = np.zeros_like(T)

    idx1 = (T >= 1.0) & (T < 45.0)
    idx2 = (T >= 45.0) & (T < 283.0)
    idx3 = (T >= 283.0) & (T < 887.0)
    idx4 = (T >= 887.0)

    if np.any(idx1):
        T1 = T[idx1]
        k[idx1] = -0.03740871 + 0.06460546 * T1 + 0.003720604 * T1**2 - 8.390067e-5 * T1**3 + 6.006594e-7 * T1**4

    if np.any(idx2):
        T2 = T[idx2]
        k[idx2] = -1.031521 + 0.1813807 * T2 - 0.001088656 * T2**2 + 3.411681e-6 * T2**3 - 3.988389e-9 * T2**4

    if np.any(idx3):
        T3 = T[idx3]
        k[idx3] = -1.258169 + 0.1023945 * T3 - 2.189547e-4 * T3**2 + 2.312931e-7 * T3**3 - 8.903937e-11 * T3**4

    if np.any(idx4):
        T887 = 887.0
        k_const = -1.258169 + 0.1023945 * T887 - 2.189547e-4 * T887**2 + 2.312931e-7 * T887**3 - 8.903937e-11 * T887**4
        k[idx4] = k_const

    valid = idx1 | idx2 | idx3 | idx4
    if np.any(~valid):
        raise ValueError('Input must be from 1.0 K to 887.0 K.')
    
    return k

def rho_304steel_vec(T):
    """Vectorized version of density for 304 stainless steel."""
    T = np.asarray(T, dtype=float)
    rho = np.zeros_like(T)

    idx1 = (T >= 4.0) & (T < 93.0)
    idx2 = (T >= 93.0) & (T < 1700.0)
    idx3 = (T >= 1700.0)

    if np.any(idx1):
        T1 = T[idx1]
        rho[idx1] = 7930.967 + 0.03300298 * T1 - 9.663581e-4 * T1**2 - 2.917178e-6 * T1**3

    if np.any(idx2):
        T2 = T[idx2]
        rho[idx2] = 7945.333 - 0.1981948 * T2 - 3.713764e-4 * T2**2 + 2.213069e-7 * T2**3 - 5.128456e-11 * T2**4

    if np.any(idx3):
        T1700 = 1700.0
        rho_const = 7945.333 - 0.1981948 * T1700 - 3.713764e-4 * T1700**2 + 2.213069e-7 * T1700**3 - 5.128456e-11 * T1700**4
        rho[idx3] = rho_const

    valid = idx1 | idx2 | idx3
    if np.any(~valid):
        raise ValueError('Input must be bigger than 4.0 K.')
    
    return rho

def C_304steel_vec(T):
    """Vectorized version of specific heat capacity for 304 stainless steel."""
    T = np.asarray(T, dtype=float)
    C = np.zeros_like(T)

    idx1 = (T >= 4.0) & (T < 14.0)
    idx2 = (T >= 14.0) & (T < 47.0)
    idx3 = (T >= 47.0) & (T < 128.0)
    idx4 = (T >= 128.0) & (T < 310.0)
    idx5 = (T >= 310.0) & (T < 1311.0)
    idx6 = (T >= 1311.0)

    if np.any(idx1):
        T1 = T[idx1]
        C[idx1] = 4.80349978 - 1.97398861 * T1 + 0.433444409 * T1**2 - 0.0314324757 * T1**3 + 8.32403453e-4 * T1**4

    if np.any(idx2):
        T2 = T[idx2]
        C[idx2] = -0.224295746 + 0.760568357 * T2 - 0.0400750758 * T2**2 + 0.00218176061 * T2**3 - 1.83602372e-5 * T2**4

    if np.any(idx3):
        T3 = T[idx3]
        C[idx3] = 8.9262753 - 2.90098686 * T3 + 0.147079315 * T3**2 - 0.00125489708 * T3**3 + 3.41401137e-6 * T3**4

    if np.any(idx4):
        T4 = T[idx4]
        C[idx4] = 270.215021 - 1.21051111 * T4 + 0.0215156635 * T4**2 - 7.51184063e-5 * T4**3 + 8.13679634e-8 * T4**4

    if np.any(idx5):
        T5 = T[idx5]
        C[idx5] = 109.207295 + 2.5717751 * T5 - 0.00652809855 * T5**2 + 7.78752439e-6 * T5**3 - 4.16791252e-9 * T5**4 + 8.09061335e-13 * T5**5

    if np.any(idx6):
        T1311 = 1311.0
        C_const = 109.207295 + 2.5717751 * T1311 - 0.00652809855 * T1311**2 + 7.78752439e-6 * T1311**3 - 4.16791252e-9 * T1311**4 + 8.09061335e-13 * T1311**5
        C[idx6] = C_const

    valid = idx1 | idx2 | idx3 | idx4 | idx5 | idx6
    if np.any(~valid):
        raise ValueError('Input must be bigger than 4.0 K.')
        
    return C