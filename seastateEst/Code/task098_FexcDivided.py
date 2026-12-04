# Enable Autoreload
import notebook_setup # type: ignore
notebook_setup.enable_autoreload()

# General packages
import numpy as np
import matplotlib.pyplot as plt
import os

# OpenFAST toolbox
from openfast_toolbox.io import FASTOutputFile # type: ignore
from openfast_toolbox.io import FASTInputFile # type: ignore

# Welib
from welib.kalman import kalman

# Seastate Estimator
from seastateEst import FRad
from seastateEst import FExc
from seastateEst import linData
from seastateEst import read_ssFiles
from seastateEst import wave_filter
from seastateEst import kalman_helper

def decompose_F_exc(K_exc_t: np.ndarray, eta_t: np.ndarray, dt: float, idx_start: int, idx_end: int, T_w):
    """
    Computes F_past, F_present, and F_future over a target time index range [idx_start, idx_end).
    
    INPUTS:
    K_exc_t : np.ndarray, shape (N, 6)
        Time-domain excitation kernel centered at N // 2 (tau = 0).
    eta_t : np.ndarray, shape (N,)
        Wave elevation time series aligned with K_exc_t time grid.
    dt : float
        Time step [s].
    idx_start, idx_end : int
        Start and end indices in eta_t
    T_w : truncation window

    OUTPUTS:
    F_total: Total excitation force
    F_i: Past, present and future contributions of Fexc
    """
    N, n_dof = K_exc_t.shape
    idx_0 = N // 2  # Index where tau = 0
    
    # Define half-width of the kernel window (e.g., truncate to +/- 60s to stay inside array bounds)
    M = int(round(T_w / dt)) 
    
    n_steps = idx_end - idx_start
    F_past = np.zeros((n_steps, n_dof))
    F_pres = np.zeros((n_steps, n_dof))
    F_fut  = np.zeros((n_steps, n_dof))
    
    for i, n in enumerate(range(idx_start, idx_end)):
        # 1. F_present: k = n (tau = 0 -> K index = idx_0)
        F_pres[i, :] = dt * K_exc_t[idx_0, :] * eta_t[n]
        
        # 2. F_past: k from (n - half_win) to (n - 1) -> tau > 0 (K indices: idx_0 + 1 to idx_0 + half_win)
        k_past = np.arange(n - M, n)
        tau_idx_past = idx_0 + (n - k_past)
        weights_past = np.full(len(k_past), dt)
        weights_past[0] *= 0.5  # Trapezoidal end-cap at -half_win
        F_past[i, :] = np.sum(weights_past[:, None] * K_exc_t[tau_idx_past, :] * eta_t[k_past, None], axis=0)
        
        # 3. F_future: k from (n + 1) to (n + half_win) -> tau < 0 (K indices: idx_0 - half_win to idx_0 - 1)
        k_fut = np.arange(n + 1, n + M + 1)
        tau_idx_fut = idx_0 + (n - k_fut)
        weights_fut = np.full(len(k_fut), dt)
        weights_fut[-1] *= 0.5  # Trapezoidal end-cap at +half_win
        F_fut[i, :] = np.sum(weights_fut[:, None] * K_exc_t[tau_idx_fut, :] * eta_t[k_fut, None], axis=0)

    F_total = F_past + F_pres + F_fut
    return F_past, F_pres, F_fut, F_total

### --- Testing the code

# --- Load WAMIT .3 file
filepath_WAMIT = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly_v5.0\HydroData\marin_semi.3'
K_exc_WAMIT, omega_Kernel = FExc.ExctnKrnl(filepath_WAMIT)

# --- Load measurements from OpenFAST
filepath_OF = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly_v5.0'
dfOut = FASTOutputFile(os.path.join(filepath_OF, 'main.out')).toDataFrame()

# Load your time series from the OpenFAST .out file
F_heave_OF = dfOut['B1WvsF1zi_[N]'].to_numpy()
eta_t = dfOut['Wave1Elev_[m]'].to_numpy()  # Wave elevation time series
time = dfOut['Time_[s]'].to_numpy()
dt = time[1] - time[0]

# Mirror wave elevation time series
eta_t_mirr = FExc.mirror_wave_Elev(eta_t)

# Compute K_exc in the time domain
K_exc_t, t = FExc.compute_K_exc_t(omega_Kernel, K_exc_WAMIT, dt=dt, T_total=2*np.max(time))

# In eta_t_mirr, original t=0 sits at index (len(eta_t) - 1)
offset = len(eta_t) - 1  # e.g., 4000 if eta_t has 4001 points

# --- 2. Define your 100s evaluation window (e.g., t = 0s to t = 100s) ---
T_w = 100.0  # Must match the half_win inside decompose_F_exc

t_eval_start = 0.0
t_eval_end   = np.max(time) - T_w - dt  # Leaves room for future kernel window

idx_start = offset + int(round(t_eval_start / dt))
idx_end   = offset + int(round(t_eval_end / dt)) + 1

# Subtract the mirror offset to get indices relative to your original OpenFAST time array
orig_start = idx_start - offset
orig_end   = idx_end - offset

time_eval = time[orig_start:orig_end]
F_heave_OF_eval = F_heave_OF[orig_start:orig_end]

# --- 3. Call the decomposition function ---
F_past, F_pres, F_fut, F_total = decompose_F_exc(
    K_exc_t=K_exc_t,
    eta_t=eta_t_mirr,
    dt=dt,
    idx_start=idx_start,
    idx_end=idx_end,
    T_w=T_w
)

### --- Plots

plt.figure(figsize=(10, 5))
plt.plot(time_eval, F_heave_OF_eval, label='OpenFAST (F_heave OF)', linewidth=2)
plt.plot(time_eval, F_total[:, 2], '--', label='Computed (F_total)', linewidth=2)
plt.plot(time_eval, F_past[:,2], label='F_past')
plt.plot(time_eval, F_fut[:,2], label='F_future')
plt.plot(time_eval, F_pres[:,2], label='F_present')
plt.xlabel('Time [s]')
plt.ylabel('Heave Excitation Force [N]')
plt.title('Heave Excitation Force: OpenFAST vs. Computed Convolution')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# plt.figure()
# plt.plot(t, K_exc_t[:, 2])
# plt.title('K_exc(t)')

# plt.figure()
# plt.plot(time, eta_t)
# plt.title('Eta from OF')

# plt.figure()
# plt.plot(t, eta_t_mirr)
# plt.title('Eta from OF and mirrored')