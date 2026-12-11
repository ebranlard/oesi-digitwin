"""
This library includes the functions associated with computing the radiation Force in Cummins Equaion.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

def Ainf(filepath, WtrDens):
    '''
    This function returns the infinite-frequency added mass matrix Ainf, given a WAMIT .1 file.
    The values in .1 are nondimensional, assuming WAMITULEN=1, they must be multiplied by the water density.
    WtrDens:    Water density
    '''
    # Open the WAMIT .1 file
    # Columns: Period, DOF_i, DOF_j, Added_Mass, Damping
    wamit_data = pd.read_csv(filepath, delim_whitespace=True, names=["per", "i", "j", "A", "B"])

    # Isolate the rows where PER == 0.0: These values are the entries for Ainf
    ainf_rows = wamit_data[wamit_data["per"] == 0.0]

    if ainf_rows.empty:
        raise ValueError("Could not find PER = 0.0 rows in the WAMIT file!")

   # Reconstruct the 6x6 A_inf matrix depending on i and j
    A_inf = np.zeros((6, 6))
    for _, row in ainf_rows.iterrows():
        i, j = int(row["i"]) - 1, int(row["j"]) - 1
        A_inf[i, j] = row["A"]

    # Dimensionalize A_inf
    A_inf = A_inf * WtrDens
    return A_inf

def RdtnKrnl(filepath):
    '''
    This function extracts the radiation kernel K of the impulse response function from an OpenFAST HD.sum file
    '''
    # Find the header line and read its column names
    with open(filepath, 'r') as f:
        lines = f.readlines()

    for i, line in enumerate(lines):
        if line.split()[:2] == ['n', 't']:
            header_line = i
            columns = line.split()
            break

    # Read numerical data, skipping the header and units lines
    df = pd.read_csv(
        filepath,
        sep=r'\s+',
        skiprows=header_line + 2,
        names=columns
    )

    # Keep only rows with a numeric time-step index
    df = df[pd.to_numeric(df['n'], errors='coerce').notna()]

    return df

def K_from_df(K_df, k):
    '''
    This function reconstructs the radiation kernel K at a given index n
    K_df:   Data frame whith entries: n[-], t[s], K(1,1)[kg/s^2], K(1,2)[kg/s^2], ..., K(2,1)[kg/s^2], ..., K(6,6)[kgm/s^2]
    k:   Index
    '''
    # Initialize an empty matrix
    K = np.zeros((6, 6))

    # Fill the matrix
    for i in range(1, 7):      # Loops 1 to 6 (Output DOFs)
        for j in range(1, 7):  # Loops 1 to 6 (Input DOFs)
            
            # Format 1: OpenFAST v5.0+ style -> "K(1,1)"
            v5_name = f"K({i},{j})"
            
            # Format 2: Pre-v5.0 style -> "K11"
            legacy_name = f"K{i}{j}"
            
            # Select whichever column name actually exists in the DataFrame
            if v5_name in K_df.columns:
                column_name = v5_name
            elif legacy_name in K_df.columns:
                column_name = legacy_name
            else:
                raise KeyError(f"Could not find a column named '{v5_name}' or '{legacy_name}' in the DataFrame.")
            
            # Extract the value at the target index
            K[i-1, j-1] = K_df.loc[k, column_name]
    return K

def Conv_Rdtn(K_df, qdot_history, RdtnTMax):
    '''
    This function computes the instantaneous 6-DOF memory force Fmem at the CURRENT time by performing the convolution.
    
    INPUTS:
    K_df:           Data frame whith entries: n[-], t[s], K(1,1)[kg/s^2], K(1,2)[kg/s^2], ..., K(2,1)[kg/s^2], ..., K(6,6)[kgm/s^2]
    qdot_history:   Velocity time history. Numpy array of shape (6, Total_Sim_Steps)
    tmax:           Analysis time for wave radiation kernel calculations (sec)
    '''
    
    ### --- Initialize
    # Determine dt and make sure dt in K and qdot are identical
    t = K_df['t'].to_numpy(dtype=float) # TODO make sure dt in K and qdot match
    dt = t[1] - t[0]

    # MaxInd is the minimum of: length of K, length of qdot, steps within tmax
    MaxInd = min(K_df['n'].shape[0], qdot_history.shape[1], int(RdtnTMax/dt))
    print('MaxInd for convolution:', MaxInd)

    # Setting up qdot for specified time window
    qdot = qdot_history[:, -MaxInd:]

    # Loading K as a 3D array for the specified time window with shape: (Timestep, 6, 6)
    # Example: K(2,:,:) is the full 6x6 K at timestep 2
    K = K_df.iloc[0:MaxInd, 2:38].to_numpy(dtype=float).reshape(-1, 6, 6)

    # Initialize empty Fmem vector that will be filled for every time step k
    Fmem_k = np.zeros([6, MaxInd])

    ### --- Perform numerical convolution to determine the load contribution from wave radiation damping: 
    # First time step
    Fmem_k[:, 0] = -0.5 * K[MaxInd - 1] @ qdot[:, 0]

    # Last time step
    Fmem_k[:, MaxInd-1] = -0.5 * K[0] @ qdot[:, MaxInd-1]

    # Intermediate time steps
    # for k in range(1, MaxInd - 1):
    #     Fmem_k[:, k] = K[MaxInd - 1 - k] @ qdot[:, k]
    Fmem_k[:, 1:MaxInd-1] = -1 * np.einsum('kij,jk->ik', K[MaxInd-2:0:-1], qdot[:, 1:MaxInd-1])      # Much faster than the for loop for intermediate step

    # Compute the total memory force:
    Fmem = dt * np.sum(Fmem_k, axis=1, keepdims=True)

    return Fmem

def radiation_memory_fft_time_kernel(qdot, K_df, RdtnTMax=None):
    """
    FFT-based causal linear convolution of platform velocity with
    the time-domain radiation kernel from OpenFAST HD.sum.

    INPUTS:
    qdot : ndarray, shape (N, 6)
        Platform velocities. Rotational velocities must be in rad/s.

    K_df : DataFrame
        Radiation kernel read from main.HD.sum.
        Assumes columns 0 and 1 are n and t, followed by 36 kernel entries.

    RdtnTMax : float or None
        Maximum radiation-kernel duration [s].
        If None, use the complete kernel.

    OUTPUTS:
    Fmem : ndarray, shape (N, 6)
        Radiation memory force/moment.
    """

    qdot = np.asarray(qdot, dtype=float)

    # Time-domain kernel
    t = K_df["t"].to_numpy(dtype=float)
    dt_K = t[1] - t[0]

    M = len(t)
    if RdtnTMax is not None:
        M = min(M, int(round(RdtnTMax / dt_K)) + 1)

    K = (
        K_df.iloc[:M, 2:38]
        .to_numpy(dtype=float)
        .reshape(M, 6, 6)
    )

    N = qdot.shape[0]

    # Check time-step consistency
    if not np.isclose(dt, dt_K):
        raise ValueError(
            f"Velocity dt ({dt}) and kernel dt ({dt_K}) differ."
        )

    # Trapezoidal integration weights, matching Conv_Rdtn
    K = K.copy()
    K[0] *= 0.5
    K[-1] *= 0.5

    # FFT length for linear convolution
    nfft = 1 << (N + M - 2).bit_length()

    # FFT along time axis
    Q_fft = np.fft.rfft(qdot, n=nfft, axis=0)
    K_fft = np.fft.rfft(K, n=nfft, axis=0)

    # Matrix multiplication at every frequency
    F_fft = -dt_K * np.einsum(
        "fij,fj->fi", K_fft, Q_fft
    )

    # Inverse FFT and retain original simulation duration
    Fmem = np.fft.irfft(F_fft, n=nfft, axis=0)[:N]

    return Fmem

########## -------- ########### Getting K_rad directly from WAMIT

def RdtnKrnl_WAMIT(filepath, WtrDens=1025, WAMITULEN=1):
    """
    Reads a WAMIT .1 file and returns dimensional added mass A(omega), radiation damping B(omega) and radiation complex kernel K_rad(omega)

    INPUTS:
        filepath:       WAMIT .1 file
        WtrDens:        Water density [kg/m^3]
        WAMITULEN:      Characteristic length [m]

    OUTPUTS:
        A_wamit:        Added mass matrices, shape (N_freq, 6, 6)
        B_wamit:        Radiation damping matrices, shape (N_freq, 6, 6)
        omega_wamit:    Angular frequencies [rad/s]
        K_rad_omega:    Complex radiation kernel, shape (N_freq, 6, 6)
    """

    # --------------------------------------------------
    # 1. Read WAMIT .1 file
    # --------------------------------------------------

    df = pd.read_csv(
        filepath,
        sep=r'\s+',
        names=['per', 'i', 'j', 'A', 'B'],
        comment='#',
        on_bad_lines='skip'
    )

    # Convert all columns to numerical values
    df = df.apply(pd.to_numeric, errors='coerce')
    df = df.dropna()

    df['i'] = df['i'].astype(int)
    df['j'] = df['j'].astype(int)

    # --------------------------------------------------
    # 2. Separate finite-frequency and infinite-frequency data
    # --------------------------------------------------

    # Finite-frequency data
    df_freq = df[df['per'] > 0].copy()

    if df_freq.empty:
        raise ValueError("No positive periods found in WAMIT .1 file!")

    # --------------------------------------------------
    # 3. Convert periods to angular frequencies
    # --------------------------------------------------

    df_freq['omega'] = 2 * np.pi / df_freq['per']

    df_freq = df_freq.sort_values('omega')

    # --------------------------------------------------
    # 4. Pivot added mass and damping coefficients
    # --------------------------------------------------

    A_pivot = df_freq.pivot_table(
        index='omega',
        columns=['i', 'j'],
        values='A',
        aggfunc='first'
    ).sort_index()

    B_pivot = df_freq.pivot_table(
        index='omega',
        columns=['i', 'j'],
        values='B',
        aggfunc='first'
    ).sort_index()

    omega_wamit = A_pivot.index.to_numpy(dtype=float)

    # --------------------------------------------------
    # 5. Initialize dimensional matrices
    # --------------------------------------------------

    N_freq = len(omega_wamit)

    A_wamit = np.zeros((N_freq, 6, 6))
    B_wamit = np.zeros((N_freq, 6, 6))

    rho = WtrDens
    L = WAMITULEN

    # --------------------------------------------------
    # 6. Dimensionalize A(omega) and B(omega)
    # --------------------------------------------------
    """
    WAMIT nondimensionalization:
    A_ij = rho * L^k * A_bar_ij
    B_ij = rho * L^k * omega * B_bar_ij

    k = 3: translational-translational
    k = 4: translational-rotational or vice versa
    k = 5: rotational-rotational
    """

    for i in range(1, 7):
        for j in range(1, 7):

            # Determine WAMIT length exponent
            if i <= 3 and j <= 3:
                k = 3
            elif i > 3 and j > 3:
                k = 5
            else:
                k = 4

            # Check whether this DOF combination exists in the WAMIT file
            if (i, j) not in A_pivot.columns:
                continue

            # Extract nondimensional coefficients
            A_bar = A_pivot[(i, j)].to_numpy(dtype=float)
            B_bar = B_pivot[(i, j)].to_numpy(dtype=float)

            # Dimensionalize added mass
            A_wamit[:, i-1, j-1] = (
                rho * L**k * A_bar
            )

            # Dimensionalize radiation damping
            B_wamit[:, i-1, j-1] = (
                rho * L**k * omega_wamit * B_bar
            )

    # Compute the complex radiation kernel
    A_inf = Ainf(filepath, WtrDens=WtrDens)

    K_rad_omega = (
        B_wamit
        + 1j * omega_wamit[:, None, None]
        * (A_wamit - A_inf[None, :, :])
    )
    return A_wamit, B_wamit, omega_wamit, K_rad_omega

def compute_K_rad_t(omega_wamit, B_wamit, dt=0.05, T_total=60.0):
    """
    Computes the radiation impulse response function K_rad(t).

    INPUTS:
        omega_wamit:    WAMIT angular frequencies [rad/s]
        B_wamit:        Dimensional radiation damping matrices
                        Shape: (N_freq, 6, 6)
        dt:             Time step [s]
        T_total:        Total analysis time [s]

    RETURNS:
        K_rad_t:        Radiation kernel, shape (N_time, 6, 6)
        t:              Time vector [s]
    """

    # Time vector
    N = int(round(T_total / dt))
    t = np.arange(N) * dt

    # Trapezoidal integration weights for nonuniform frequencies
    domega = np.diff(omega_wamit)

    weights = np.zeros(len(omega_wamit))
    weights[0] = domega[0] / 2
    weights[-1] = domega[-1] / 2
    weights[1:-1] = (domega[:-1] + domega[1:]) / 2

    # Cosine transform
    cos_matrix = np.cos(np.outer(omega_wamit, t))

    # Perform integration:
    # K_rad(t) = (2/pi) * integral B(omega)*cos(omega*t) domega

    K_rad_t = (2 / np.pi) * np.einsum(
        'w,wij,wt->tij',
        weights,
        B_wamit,
        cos_matrix
    )

    return K_rad_t, t

def radiation_memory_fft(q_dot, dt, omega_wamit, K_rad_omega):
    """
    This function calculates the memory force using an FFT and K_rad_omega from WAMIT
    TODO Currently the function seems to work but there is a bug in the K's from WAMIT: This can be seen in heave in particular!
    
    INPUTS:
        qdot : ndarray, shape (N, 6)
            Platform velocities. Rotational velocities must be in rad/s.
    
        dt : int
            dt in qdot
    
        omega_wamit:    WAMIT angular frequencies [rad/s]

        K_rad_omega:    Complex radiation kernel, shape (N_freq, 6, 6)
    
        OUTPUTS:
        Fmem : ndarray, shape (N, 6)
            Radiation memory force/moment.
    """
    # FFT frequencies (rad/s)
    N = len(q_dot)
    omega_fft = 2 * np.pi * np.fft.rfftfreq(N, dt)

    # FFT of velocities
    Q_dot = np.fft.rfft(q_dot, axis=0)

    # Interpolate K_rad onto FFT frequency grid
    K_fft = np.zeros((len(omega_fft), 6, 6), dtype=complex)

    for i in range(6):
        for j in range(6):
            K_fft[:, i, j] = (
                np.interp(omega_fft, omega_wamit, K_rad_omega[:, i, j].real)
                + 1j * np.interp(
                    omega_fft, omega_wamit, K_rad_omega[:, i, j].imag
                )
            )

    # Frequencies outside WAMIT range set to zero
    K_fft[omega_fft < omega_wamit[0]] = 0
    K_fft[omega_fft > omega_wamit[-1]] = 0

    # Memory force in frequency domain
    F_mem_fft = -np.einsum('fij,fj->fi', K_fft, Q_dot)

    # Inverse FFT
    F_mem = np.fft.irfft(F_mem_fft, n=N, axis=0)

    ## DEBUG
    
    return F_mem, omega_fft, F_mem_fft

########## -------- ###########

# --- Testing the code

### Getting K_rad from OF
filepath_HDsum = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_Full_OpenFASTv5.0\main.HD.sum'
# filepath_HDsum = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly\main.HD.sum'
df = RdtnKrnl(filepath_HDsum)
K = K_from_df(df, 1)
t_OF = df['t'].to_numpy(dtype=float)
K = df['K(3,3)'].to_numpy(dtype=float)

# ### Plot K_rad(t) from OF

# plt.figure(figsize=(10, 5))
# plt.plot(t_OF, K)
# plt.xlabel('Time [s]')
# plt.ylabel(r'$K_{11}$ [kg/s$^2$]')
# plt.title('Radiation impulse response function from OpenFAST')
# plt.grid()
# plt.tight_layout()
# plt.show()

### Getting K_rad directly from WAMIT
filepath_WAMIT1 = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_Full_OpenFASTv5.0\HydroData\IEA-15-240-RWT-UMaineSemi.1'
# filepath_WAMIT1 = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\Parametric_study\5MW_OC3HywindSpar\HydroData\Spar.1'

# Read WAMIT radiation damping
A_wamit, B_wamit, omega_wamit, K_rad_omega = RdtnKrnl_WAMIT(
    filepath_WAMIT1,
    WtrDens=1025,
    WAMITULEN=1
)

# Compute radiation kernel
K_rad_t, t = compute_K_rad_t(
    omega_wamit,
    B_wamit,
    dt=0.05,
    T_total=60
)

K = df['K(3,3)'].to_numpy(dtype=float)
N = len(K)
dt = 0.01

omega_kernel_OF = 2*np.pi*np.fft.rfftfreq(N, dt)

K_heave_fft = dt * np.fft.rfft(K)

plt.plot(omega_kernel_OF, K_heave_fft.real, label='FFT K_rad(t)')
plt.plot(omega_wamit, K_rad_omega[:, 2, 2].real, '--',
         label='WAMIT K_rad(omega)')

plt.xlim(0, 5)
plt.legend()
plt.grid()

# Plot K_rad(1,1) from WAMIT and K_rad from OF
plt.figure(figsize=(10, 5))
plt.plot(t, K_rad_t[:, 2, 2], label='K WAMIT')
plt.plot(t_OF, K, label='K OF')
plt.xlabel('Time [s]')
plt.ylabel(r'$K_{rad,11}$')
plt.title('Radiation impulse response function (heave) from WAMIT and OF')
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

### Get F_rad through an FFT


# Set the DOFs
dof = {
    "Surge": True,
    "Sway": False,
    "Heave": True,
    "Roll": False,
    "Pitch": True,
    "Yaw": False,
}
active_dof = list(dof.values())
n_dofs = sum(dof.values())

# --- Load measurements from OpenFAST
from openfast_toolbox.io import FASTOutputFile # type: ignore
filepath_OF = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly_v5.0'
dfOut = FASTOutputFile(os.path.join(filepath_OF, 'main.out')).toDataFrame()
time = dfOut['Time_[s]'].to_numpy()
dt = time[1] - time[0]
velocity_channels = ['PtfmTVxi_[m/s]', 'PtfmTVyi_[m/s]', 'PtfmTVzi_[m/s]', 'PtfmRVxi_[deg/s]', 'PtfmRVyi_[deg/s]', 'PtfmRVzi_[deg/s]']
velocity_history = dfOut[velocity_channels].values
velocity_history[3:6, :] = np.radians(velocity_history[3:6, :]) # Convert Roll, Pitch and Yaw velocities from deg/s to rad/s
# velocity_history_red = velocity_history[active_dof]

F_mem_fft, _, _ = radiation_memory_fft(velocity_history, dt, omega_wamit, K_rad_omega)
plt.figure()
plt.plot(time, F_mem_fft[:,0], label='FFT')

### Testing the convolution
# qdot = np.array([
#     [10, 11, 12],
#     [20, 21, 22],
#     [30, 31, 32],
#     [40, 41, 42],
#     [50, 51, 52],
#     [60, 61, 62]
# ])

# Fmem = Conv_Rdtn(df, qdot, tmax=60)
# print('Fmem at current time tn:\n', Fmem)

# plt.figure()
# plt.plot(df['t'].to_numpy(dtype=float), df['K(3,3)'].to_numpy(dtype=float))
# # plt.plot(df['t'].to_numpy(dtype=float), df['K33'].to_numpy(dtype=float))
# all_K = df.iloc[:, 2:38].to_numpy(dtype=float).reshape(-1, 6, 6)

### Testing A_inf
# filepath = r"C:\Jonah\Uni\PhD\OESI\OpenFAST_cases\IEA-15_Full\HydroData\IEA-15-240-RWT-UMaineSemi.1"
# A_inf = Ainf(filepath, WtrDens=1025)
# print(A_inf)



