"""
This library includes the functions associated with computing the excitation Force in Cummins Equaion.
"""
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
from openfast_toolbox.io import FASTOutputFile # type: ignore

def complex_WaveElev(eta_t, t):
    """
    This function computes the complex wave spectrum from a time series of wave elevation.

    INPUTS:
          eta_t: Wave elevation time series [m]
          t: Time [s]
    """
    # Time step
    dt = t[1] - t[0]

    # Compute the complex wave spectrum
    eta_omega = np.fft.fft(eta_t) * dt
    omega_fft = np.fft.fftfreq(len(eta_t), d=dt) * 2 * np.pi  # rad/s

    return eta_omega, omega_fft

def ExctnKrnl(filepath, WtrDens=1025, g=9.80665, beta=0, WAMITULEN=1):
    '''
    Loads a WAMIT .3 file and returns sorted frequencies (rad/s) and 
    the dimensional complex excitation FRF K_exc(omega) for all 6 DOFs.

    INPUTS:
          filepath: Filepath to WAMIT .3 file
          WtrDens: Water density (kg/m^3)
          g: Gravitational acceleration (m/s^2)
          beta: Wave heading angle (deg)
          WAMITULEN: Characteristic body length scale used to redimensionalize WAMIT output (meters)
    
    OUTPUTS:
          K_exc: Complex excitation FRF K(omega), shape: (Nfreq, 6)
          omega_Krnl: Angular frequencies associated with K_exc
    '''

    # Open the WAMIT .3 file
    # Columns: Period (s), BETA (Wave Heading) (deg), I (DOF 1-6), Mod(Xi) (Exciting force magnitude), PhaXi (Phase of force in deg), ReXi (Real part of force), ImXi (Imag part of force)
    wamit_data = pd.read_csv(filepath, delim_whitespace=True, names=["per", "beta", "i", "ModXi", "PhaXi", "ReXi", "ImXi"])

    # Convert Period (per > 0) to angular frequency omega [rad/s]
    wamit_data["omega"] = np.where(
        wamit_data["per"] > 0,
        2 * np.pi / wamit_data["per"],
        np.abs(wamit_data["per"])
    )

    # Filter for the chosen wave heading (beta)
    df = wamit_data[np.isclose(wamit_data["beta"], beta)].copy()

    # Build nondimensional complex FRF (=K_exc(omega))
    df["FRF"] = df["ReXi"] + 1j * df["ImXi"]

    # Pivot so rows = sorted frequencies (rad/s) and columns = DOFs 1..6
    # pivoted = df.pivot(index="per", columns="i", values="FRF").sort_index()
    pivoted = df.pivot(index="omega", columns="i", values="FRF").sort_index()

    omega_Krnl = pivoted.index.to_numpy()
    K_exc = pivoted.to_numpy()

    # Redimensionalize: rho * g * L^2 for forces (DOFs 1-3), rho * g * L^3 for moments (DOFs 4-6) (SEE WAMIT Manual Sec 3.3)
    K_exc[:, :3] *= WtrDens * g * (WAMITULEN ** 2)
    K_exc[:, 3:] *= WtrDens * g * (WAMITULEN ** 3)
    return K_exc, omega_Krnl

def ExctnKrnl_interp(omega_target, omega_wamit, K_wamit, zero_dc=False):
    """
    Interpolates a one-sided WAMIT complex FRF onto a two-sided FFT frequency array
    (rad/s) with Hermitian symmetry: K(-omega) = conj(K(+omega)).

    INPUTS:
        omega_target: 1D array of target angular frequencies [rad/s] (can include < 0)
        omega_wamit:  1D sorted array of WAMIT frequencies >= 0 [rad/s]
        K_wamit:      2D complex array of shape (len(omega_wamit), n_dof)
        zero_dc:      If True, forces K(omega < omega_min) = 0; otherwise holds lowest value
    
    OUTPUTS:
        K_interp:     K_exc(omega) interpolated onto the target frequency grid (omega_target)
    """
    n_freq = len(omega_target)
    n_dof = K_wamit.shape[1]
    K_interp = np.zeros((n_freq, n_dof), dtype=complex)

    pos_mask = omega_target >= 0
    neg_mask = omega_target < 0

    for dof in range(n_dof):
        left_re = 0.0 if zero_dc else K_wamit[0, dof].real
        left_im = 0.0 if zero_dc else K_wamit[0, dof].imag

        # Positive frequencies (including 0 rad/s)
        re_pos = np.interp(omega_target[pos_mask], omega_wamit, K_wamit[:, dof].real, left=left_re, right=0.0)
        im_pos = np.interp(omega_target[pos_mask], omega_wamit, K_wamit[:, dof].imag, left=left_im, right=0.0)
        K_interp[pos_mask, dof] = re_pos + 1j * im_pos

        # Negative frequencies: K(-w) = conj(K(+w))
        re_neg = np.interp(-omega_target[neg_mask], omega_wamit, K_wamit[:, dof].real, left=left_re, right=0.0)
        im_neg = np.interp(-omega_target[neg_mask], omega_wamit, K_wamit[:, dof].imag, left=left_im, right=0.0)
        K_interp[neg_mask, dof] = re_neg - 1j * im_neg

    return K_interp

def IFFT_Exctn(K_exc, omega_wamit, eta_omega, omega_fft, dt):
    """
    Interpolates K_exc onto the two-sided FFT frequency grid, multiplies by
    eta(omega), and computes the time-domain wave excitation force via IFFT.

    INPUTS:
          K_exc: Complex FRF array from WAMIT, shape (N_wamit, 6)
          omega_wamit: Sorted WAMIT frequencies [rad/s], shape (N_wamit,)
          eta_omega: Two-sided complex wave spectrum, shape (N_time,)
          omega_fft: Two-sided FFT frequencies [rad/s], shape (N_time,)
          dt: Time step [s]

    OUTPUTS:
          F_exc_t: Time-domain wave excitation forces/moments, shape (N_time, 6)
    """

    # Interpolated K_exc
    K_interp = ExctnKrnl_interp(omega_fft, omega_wamit, K_exc)

    # 3. Multiply in the frequency domain: F(w) = K(w) * eta(w) for all 6 DOFs
    F_exc_omega = K_interp * eta_omega[:, np.newaxis]

    # 4. Inverse FFT back to time domain (divide by dt to undo the dt scaling in complex_WaveElev)
    F_exc_t = np.fft.ifft(F_exc_omega / dt, axis=0).real

    return F_exc_t, F_exc_omega, K_interp

def IFFT_WaveElev(F_exc_omega, K_exc_interp, omega_fft):
    """
    Reconstructs the wave elevation time series eta(t) from frequency-domain
    excitation forces F_exc(omega) and the excitation kernel K_exc(omega).

    INPUTS:
              F_exc_omega: Two-sided complex excitation force spectrum, shape (N_time, 6) or (N_time,)
              K_exc_interp: Two-sided complex excitation FRF, shape (N_time, 6) or (N_time,)
              omega_fft: Two-sided FFT frequencies [rad/s], shape (N_time,)
    
    OUTPUTS:
              eta_t: Reconstructed wave elevation time series [m], shape (N_time,)
              eta_omega_est: Estimated two-sided complex wave spectrum, shape (N_time,)
              time: Reconstructed time vector [s], shape (N_time,)
    """
    N_time = len(omega_fft)
    
    # 1. Recover dt and time vector from omega_fft
    d_omega = np.abs(omega_fft[1] - omega_fft[0])
    dt = 2 * np.pi / (N_time * d_omega)
    time = np.arange(N_time) * dt

    # Ensure 2D shape (N_time, n_dofs) so it works for 1 DOF or all 6 DOFs
    F = np.atleast_2d(F_exc_omega.T).T
    K = np.atleast_2d(K_exc_interp.T).T

    # 2. Direct frequency-domain division: eta(w) = sum(conj(K) * F) / sum(|K|^2)
    # This step takes care of multiple DOF in F and K while eta is one scalar value at each t
    # It averages over all DOF: TODO this seems to be causing major issues because the signal is crap for yaw, sway and roll
    numerator = np.sum(np.conj(K) * F, axis=1)
    denominator = np.sum(np.abs(K)**2, axis=1)

    # Set eta(w) = 0 wherever K_exc is strictly zero (outside WAMIT range)
    eta_omega_est = np.where(denominator > 0, numerator / denominator, 0.0 + 0.0j)

    # 3. Inverse FFT back to time domain
    eta_t = np.fft.ifft(eta_omega_est / dt).real

    return eta_t, eta_omega_est, time

def IFFT_WaveElev_SingleDof(F_exc_omega, K_exc_interp, omega_fft, dof=2):
    """
        Reconstructs the wave elevation time series eta(t) from frequency-domain
        excitation forces F_exc(omega) and the excitation kernel K_exc(omega) using a specified single dof only.
    
        INPUTS:
                  F_exc_omega: Two-sided complex excitation force spectrum, shape (N_time, 6) or (N_time,)
                  K_exc_interp: Two-sided complex excitation FRF, shape (N_time, 6) or (N_time,)
                  omega_fft: Two-sided FFT frequencies [rad/s], shape (N_time,)
                  dof: (0=surge, 1=sway, 2=heave, 3=roll, 4=pitch, 5=yaw)
        
        OUTPUTS:
                  eta_t: Reconstructed wave elevation time series [m], shape (N_time,)
                  eta_omega_est: Estimated two-sided complex wave spectrum, shape (N_time,)
                  time: Reconstructed time vector [s], shape (N_time,)
        """

    N_time = len(omega_fft)

    # Recover dt and time vector
    d_omega = np.abs(omega_fft[1] - omega_fft[0])
    dt = 2 * np.pi / (N_time * d_omega)
    time = np.arange(N_time) * dt

    # Select surge (DOF 0)
    F = F_exc_omega[:, dof]
    K = K_exc_interp[:, dof]

    # Direct frequency-domain division
    eta_omega_est = np.divide(
        F,
        K,
        out=np.zeros_like(F, dtype=complex),
        where=np.abs(K) > 1e-12
    )

    # Inverse FFT
    eta_t = np.fft.ifft(eta_omega_est / dt).real

    return eta_t, eta_omega_est, time

def compute_K_exc_t(omega_wamit, K_wamit, dt=0.05, T_total=60.0):
    """
    Computes the excitation Kernel in the time domain.
    
    INPUTS:
                  K_wamit: Complex FRF array from WAMIT, shape (N_wamit, 6)
                  omega_wamit: Sorted WAMIT frequencies [rad/s], shape (N_wamit,)
                  dt: Time step size
                  T_total: Total analysis time
        
    RETURNS:
                  K_exc_t: Excitation impulse response function (it's in the time domain)
                  t: time vector
    """
    N = int(round(T_total / dt))
    omega_fft = 2 * np.pi * np.fft.fftfreq(N, d=dt)
    
    # 1. Interpolate onto two-sided FFT grid
    K_spec = ExctnKrnl_interp(omega_fft, omega_wamit, K_wamit)
    
    # 2. Inverse FFT and shift t=0 to the center of the array
    # Scale by (1 / dt) so discrete IFFT matches continuous inverse Fourier transform
    K_exc_t = np.fft.fftshift(np.fft.ifft(K_spec, axis=0).real, axes=0) / dt
    t = (np.arange(N) - N // 2) * dt
    
    return K_exc_t, t

def mirror_wave_Elev(eta_t):
    """
    Mirrors a 1D wave elevation time series (starting at t=0)

    INPUTS:
                eta_t: Wave elevation time series [m]
    """
    # Reverse everything after t=0 (indices 1 to end)
    eta_t_mirror = np.concatenate((eta_t[:0:-1], eta_t))[:-1]
    return eta_t_mirror

### --- Testing the code

filepath_WAMIT = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly_v5.0\HydroData\marin_semi.3'
K_exc, omega_Kernel = ExctnKrnl(filepath_WAMIT)

K_exc_t, t = compute_K_exc_t(omega_Kernel, K_exc, dt=0.05, T_total=100.0)
plt.figure()
plt.plot(t, K_exc_t[:, 0])
plt.title('K_exc(t)')

# --- Load measurements from OpenFAST
filepath_OF = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly_v5.0'
dfOut = FASTOutputFile(os.path.join(filepath_OF, 'main.out')).toDataFrame()

# Load your time series from the OpenFAST .out file
eta_t = dfOut['Wave1Elev_[m]'].to_numpy()  # Wave elevation time series
time = dfOut['Time_[s]'].to_numpy()

eta_omega, omega_fft = complex_WaveElev(eta_t, time)

# Compute dt and run the frequency-domain multiplication + IFFT
dt = time[1] - time[0]

# Compute F_exc_t from convolution of complex kernel and complex wave elevation and then do IFFT
F_exc_t, F_exc_omega, K_exc_interp = IFFT_Exctn(K_exc, omega_Kernel, eta_omega, omega_fft, dt)

F_heave_OF = dfOut['B1WvsF1zi_[N]'].to_numpy()
diff_heave = F_exc_t[:, 2] - F_heave_OF
plt.figure()
plt.plot(time, diff_heave)
plt.title('F_heave difference')
plt.ylim([-0.3e6, 0.3e6])
# plt.ylim([-1e3, 1e3])

### Reversing the process and getting eta(t) from known Fexc and Kexc

# Fexc from OpenFAST
Fexc_channels = ['B1WvsF1xi_[N]', 'B1WvsF1yi_[N]', 'B1WvsF1zi_[N]', 'B1WvsM1xi_[N-m]', 'B1WvsM1yi_[N-m]', 'B1WvsM1zi_[N-m]']
Fexc_history = dfOut[Fexc_channels].values
F_exc_omega = np.fft.fft(Fexc_history, axis=0) * dt
# F_exc_omega = np.fft.fft(F_exc_t, axis=0) * dt

# eta_t_reconstructed, eta_omega_est, t_reconstructed = IFFT_WaveElev_SingleDof(F_exc_omega, K_exc_interp, omega_fft, dof=2)
eta_t_reconstructed, eta_omega_est, t_reconstructed = IFFT_WaveElev(F_exc_omega, K_exc_interp, omega_fft)

plt.figure(figsize=(12, 5))
plt.plot(time, eta_t_reconstructed, label='eta_t_reconstructed')
plt.plot(time, eta_t, label='eta from OF')
plt.legend()
plt.xlabel('Time [s]')
plt.ylabel('Wave elevation [m]')
# plt.xlim([150, 250])
plt.ylim([-1, 1])
# ### --- Plots

# # Define channel names, labels, and DOF indices for all 6 DOFs
# dof_configs = [
#     ("B1WvsF1xi_[N]",   0, "Surge Force [N]"),
#     ("B1WvsM1xi_[N-m]", 3, "Roll Moment [N·m]"),
#     ("B1WvsF1yi_[N]",   1, "Sway Force [N]"),
#     ("B1WvsM1yi_[N-m]", 4, "Pitch Moment [N·m]"),
#     ("B1WvsF1zi_[N]",   2, "Heave Force [N]"),
#     ("B1WvsM1zi_[N-m]", 5, "Yaw Moment [N·m]"),
# ]

# fig, axes = plt.subplots(3, 2, figsize=(16, 9), sharex=True)
# axes = axes.flatten()

# for ax, (ch_name, dof_idx, ylabel) in zip(axes, dof_configs):
#     if ch_name in dfOut.columns:
#         ax.plot(time, dfOut[ch_name], label=f"OpenFAST ({ch_name.split('_')[0]})", linewidth=1.5)
#     else:
#         print(f"Warning: {ch_name} not found in dfOut. Available wave channels: {[c for c in dfOut.columns if 'Wvs' in c]}")
        
#     ax.plot(time, F_exc_t[:, dof_idx], "--", label="Python F_exc", linewidth=1.2)
#     ax.set_ylabel(ylabel)
#     ax.legend(loc="upper right")
#     ax.grid(True)

# axes[4].set_xlabel("Time [s]")
# axes[5].set_xlabel("Time [s]")

# plt.tight_layout()
# plt.show()