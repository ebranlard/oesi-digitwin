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
from openfast_toolbox.io import FASTLinearizationFile # type: ignore

# Welib
from welib.kalman import kalman

# Seastate Estimator
from seastateEst import FRad
from seastateEst import FExc
from seastateEst import linData
from seastateEst import read_ssFiles
from seastateEst import wave_filter
from seastateEst import kalman_helper

# =============================================================================
# --- Parameters defining the system and simulation ---
# =============================================================================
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

# Added mass at infinite frequency
filepath_Ainf = r"C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_Full\HydroData\IEA-15-240-RWT-UMaineSemi.1"
A_inf = FRad.Ainf(filepath_Ainf, WtrDens=1025)
A_inf = A_inf[np.ix_(active_dof, active_dof)]

# --- Operating point
filepath_lin = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly_v5.0\main_lin.1.lin'
lin = FASTLinearizationFile(filepath_lin)
x_op = lin['x'][:n_dofs]

# --- Structure mass
M, M_inv = linData.rigidBodyMass(filepath_lin)

# --- Stiffness (K) and damping (C)
filepath_KC = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly_v5.0'
filepath_KC_lin = str(os.path.join(filepath_KC, 'main_lin.1.lin'))

inv_M_K = linData.invMK(filepath_KC_lin, dof)   # M^(-1)*K
inv_M_C = linData.invMC(filepath_KC_lin, dof)   # M^(-1)*C
K = M @ inv_M_K
C = M @ inv_M_C
# K = np.diag([
#     7.0e4,   # Surge
#     # 7.0e4,   # Sway
#     4.5e6,   # Heave
#     # 2.4e9,   # Roll
#     2.4e9,   # Pitch
#     # 1.2e8    # Yaw
# ])
# C = np.diag([
#     1.5e5,   # Surge
#     # 1.5e5,   # Sway
#     8.0e5,   # Heave
#     # 1.0e8,   # Roll
#     1.0e8,   # Pitch
#     # 3.0e7    # Yaw
# ])

# Sanity check if same DoFs are enabled as in this python file as in the OpenFAST ED file
filepath_KC_ED = os.path.join(filepath_KC, 'ED.dat')
ED_file = FASTInputFile(filepath_KC_ED)
assert dof["Surge"] == ED_file["PtfmSgDOF"], "Surge DOF mismatch!"
assert dof["Sway"]  == ED_file["PtfmSwDOF"], "Sway DOF mismatch!"
assert dof["Heave"] == ED_file["PtfmHvDOF"], "Heave DOF mismatch!"
assert dof["Roll"]  == ED_file["PtfmRDOF"],  "Roll DOF mismatch!"
assert dof["Pitch"] == ED_file["PtfmPDOF"],  "Pitch DOF mismatch!"
assert dof["Yaw"]   == ED_file["PtfmYDOF"],  "Yaw DOF mismatch!"

# --- Load measurements from OpenFAST
filepath_OF = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly_v5.0'
dfOut = FASTOutputFile(os.path.join(filepath_OF, 'main.out')).toDataFrame()
dfHDsum = FRad.RdtnKrnl(os.path.join(filepath_OF, 'main.HD.sum'))

# Velocity and acceleration channels in dfOut
displacement_channels = of_displs_full = ['PtfmSurge_[m]', 'PtfmSway_[m]', 'PtfmHeave_[m]', 'PtfmRoll_[deg]', 'PtfmPitch_[deg]', 'PtfmYaw_[deg]']
velocity_channels = ['PtfmTVxi_[m/s]', 'PtfmTVyi_[m/s]', 'PtfmTVzi_[m/s]', 'PtfmRVxi_[deg/s]', 'PtfmRVyi_[deg/s]', 'PtfmRVzi_[deg/s]']
accel_channels = ['PtfmTAxi_[m/s^2]', 'PtfmTAyi_[m/s^2]', 'PtfmTAzi_[m/s^2]', 'PtfmRAxi_[deg/s^2]', 'PtfmRAyi_[deg/s^2]', 'PtfmRAzi_[deg/s^2]']

# Extract values from dfOut
displacement_history = dfOut[displacement_channels].values.T
displacement_history[3:6, :] = np.radians(displacement_history[3:6, :]) # Convert Roll, Pitch and Yaw displacements from deg to rad
velocity_history = dfOut[velocity_channels].values.T
velocity_history[3:6, :] = np.radians(velocity_history[3:6, :]) # Convert Roll, Pitch and Yaw velocities from deg/s to rad/s
accel_history = dfOut[accel_channels].values.T
accel_history[3:6, :] = np.radians(accel_history[3:6, :])
time = dfOut['Time_[s]'].to_numpy()
eta_OF = dfOut['Wave1Elev_[m]'].to_numpy()

# Extract only active DoF and subtract operating point for displacement
displacement_history_red = displacement_history[active_dof] - x_op[:, None]
velocity_history_red = velocity_history[active_dof]
accel_history_red = accel_history[active_dof]

# Fexc from OpenFAST
Fexc_channels = ['B1WvsF1xi_[N]', 'B1WvsF1yi_[N]', 'B1WvsF1zi_[N]', 'B1WvsM1xi_[N-m]', 'B1WvsM1yi_[N-m]', 'B1WvsM1zi_[N-m]']
Fexc_history = dfOut[Fexc_channels].values.T
Fexc_history = Fexc_history[active_dof]

# Compute F_mem
Fmem_history = np.zeros((6, len(time)))
for i in range(1, len(time)):
    
    # 1. Slice the velocity history up to the current time step (1 to n+1 steps)
    # This matrix shape starts at (6, 1) and grows to (6, n+1)
    current_velocity_slice = velocity_history[:, :i+1]
    
    # 2. Compute Fmem using only the historical data available up to step n
    Fmem_at_tn = FRad.Conv_Rdtn(dfHDsum, current_velocity_slice, RdtnTMax=60)
    
    # 3. Store the result (assuming Conv_Rdtn returns a 6-element vector or array)
    Fmem_history[:, i] = Fmem_at_tn.squeeze()
Fmem_history = Fmem_history[active_dof]

#%%
# Compute F_exc
F_exc_t = (
    M @ accel_history_red
    + C @ velocity_history_red
    + K @ displacement_history_red
    - Fmem_history
)

dt = time[1] - time[0]
omega_fft = np.fft.fftfreq(len(time), d=dt) * 2 * np.pi         # This I verified
F_exc_omega = np.fft.fft(F_exc_t.T, axis=0) * dt
# F_exc_omega = np.fft.fft(Fexc_history.T, axis=0) * dt


filepath_WAMIT = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly_v5.0\HydroData\marin_semi.3'
K_exc, omega_Kernel = FExc.ExctnKrnl(filepath_WAMIT)
K_exc_interp = FExc.ExctnKrnl_interp(omega_fft, omega_Kernel, K_exc, zero_dc=False)
K_exc_interp = K_exc_interp[:, active_dof]

eta_t, eta_omega_est, _ = FExc.IFFT_WaveElev(F_exc_omega, K_exc_interp, omega_fft)

plt.figure(figsize=(10,5))
plt.plot(time, eta_t, label='recreated eta')
plt.plot(time, eta_OF, label='eta OF')
plt.title('Recreated WaveElev')
plt.xlabel('Time [s]')
plt.ylabel('WaveElev [m]')
plt.xlim([300, 350])
plt.legend()
# %%

diff_Exc = F_exc_t - Fexc_history

# Compute F_bias
F_bias_t = (
    M @ accel_history_red
    + C @ velocity_history_red
    + K @ displacement_history_red
    - Fmem_history
    # - Fexc_history
    - F_exc_t
)

plt.figure()
plt.plot(time, F_bias_t[1,:])
plt.title('F_bias_t from OpenFAST')

plt.figure(figsize=(12,5))
plt.plot(time, Fexc_history[1,:], label='OF')
plt.plot(time, F_exc_t[1, :], label='Calculated')
plt.plot(time, diff_Exc[1, :], label='diff')
plt.title('F_exc comparison OF and calculated')
plt.xlabel('Time [s]')
plt.ylabel('F_heave [N]')
plt.legend()
plt.xlim([800,1000])
# %%

# Read WAMIT radiation damping
filepath_WAMIT1 = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_Full_OpenFASTv5.0\HydroData\IEA-15-240-RWT-UMaineSemi.1'
A_wamit, B_wamit, omega_wamit, K_rad_omega = FRad.RdtnKrnl_WAMIT(
    filepath_WAMIT1,
    WtrDens=1025,
    WAMITULEN=1
)

F_mem_fft, _, _ = FRad.radiation_memory_fft(velocity_history.T, dt, omega_wamit, K_rad_omega)

plt.figure()
plt.plot(time, F_mem_fft[:,4], label='FFT')
plt.plot(time, Fmem_history[2,:], label='Convl Integral')
plt.legend()
# %%
