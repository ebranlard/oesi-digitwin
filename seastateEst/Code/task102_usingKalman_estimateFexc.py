#%%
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
from seastateEst import linData
from seastateEst import read_ssFiles
from seastateEst import wave_filter
from seastateEst import kalman_helper
#%%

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

# --- Structure mass
M, M_inv = linData.rigidBodyMass(r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly_v5.0\main_lin.1.lin')

# --- Stiffness (K) and damping (C)
filepath_KC = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly_v5.0'
filepath_KC_lin = str(os.path.join(filepath_KC, 'main_lin.1.lin'))

inv_M_K = linData.invMK(filepath_KC_lin, dof)   # M^(-1)*K
inv_M_C = linData.invMC(filepath_KC_lin, dof)   # M^(-1)*C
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

# Operating point
filepath_lin = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly_v5.0\main_lin.1.lin'
lin = FASTLinearizationFile(filepath_lin)
q_op_lin = lin['x'][:n_dofs]        # The lin file only has the active dof so this little trick is needed because .out has all 6DOF
q_op = np.array([q_op_lin[0], 0.0, q_op_lin[1], 0.0, q_op_lin[2], 0.0]) #TODO this works ONLY if surge, heave, pitch are activated and nothing else

# Velocity and acceleration channels in dfOut
displacement_channels = of_displs_full = ['PtfmSurge_[m]', 'PtfmSway_[m]', 'PtfmHeave_[m]', 'PtfmRoll_[deg]', 'PtfmPitch_[deg]', 'PtfmYaw_[deg]']
velocity_channels = ['PtfmTVxi_[m/s]', 'PtfmTVyi_[m/s]', 'PtfmTVzi_[m/s]', 'PtfmRVxi_[deg/s]', 'PtfmRVyi_[deg/s]', 'PtfmRVzi_[deg/s]']
accel_channels = ['PtfmTAxi_[m/s^2]', 'PtfmTAyi_[m/s^2]', 'PtfmTAzi_[m/s^2]', 'PtfmRAxi_[deg/s^2]', 'PtfmRAyi_[deg/s^2]', 'PtfmRAzi_[deg/s^2]']

# Extract values from dfOut
displacement_history = dfOut[displacement_channels].values.T
displacement_history[3:6, :] = np.radians(displacement_history[3:6, :]) # Convert Roll, Pitch and Yaw displacements from deg to rad
displacement_history = displacement_history - q_op.T[:, None]
velocity_history = dfOut[velocity_channels].values.T
velocity_history[3:6, :] = np.radians(velocity_history[3:6, :]) # Convert Roll, Pitch and Yaw velocities from deg/s to rad/s
accel_history = dfOut[accel_channels].values.T
accel_history[3:6, :] = np.radians(accel_history[3:6, :])
time = dfOut['Time_[s]'].to_numpy()

# F_exc from OF
Fexc_surge_OF = dfOut['B1WvsF1xi_[N]'].to_numpy()
Fexc_heave_OF = dfOut['B1WvsF1zi_[N]'].to_numpy()
Fexc_pitch_OF = dfOut['B1WvsM1yi_[N-m]'].to_numpy()

# =============================================================================
# --- Build System matrices ---
# =============================================================================

A = np.block([
    [np.zeros((n_dofs, n_dofs)), np.eye(n_dofs),             np.zeros((n_dofs, n_dofs))],
    [-inv_M_K,                   -inv_M_C,                   M_inv                     ],
    [np.zeros((n_dofs, n_dofs)), np.zeros((n_dofs, n_dofs)), np.zeros((n_dofs, n_dofs))]
])

B = np.block([
    [np.zeros((n_dofs, n_dofs))],
    [M_inv],
    [np.zeros((n_dofs, n_dofs))]
])

# --- Error levels of the measurements (5 sensors)
sigma_gps_surge = 0.03   # GPS Surge displacement noise [m]
sigma_gps_heave = 0.03   # GPS Heave displacement noise [m] 
sigma_pitch     = 1e-4   # Inclination noise [rad]
sigma_vel_pitch = 5e-5   # Gyroscope Pitch angular velocity rate noise [rad/s] (~0.011 deg/s)
sigma_acc_surge = 1e-2   # Surge accelerometer noise [m/s^2]
sigma_acc_heave = 1e-2   # Heave accelerometer noise [m/s^2]

R_sigmas = np.array([
    sigma_gps_surge,   # 0: Surge displacement
    sigma_gps_heave,   # 1: Heave displacement
    sigma_pitch,       # 2: Pitch inclination
    sigma_vel_pitch,  # 3: Pitch angular velocity (Gyro)
    sigma_acc_surge,   # 4: Surge acceleration
    sigma_acc_heave    # 5: Heave acceleration
])
R = np.diag(R_sigmas**2)

# --- Error levels of the model
# Noise mapping matrix
B_w = np.block([
    [np.zeros((n_dofs, n_dofs))],
    [np.zeros((n_dofs, n_dofs))],
    [np.eye(n_dofs)]
])

# Standard deviation of force rate-of-change per sqrt(s)
sigma_df_surge = 5e5   # [N / sqrt(s)]     
sigma_df_heave = 1.5e5   # [N / sqrt(s)]     
sigma_df_pitch = 8e6   # [N*m / sqrt(s)]   (moments are much larger than forces!)

W = np.diag([
    sigma_df_surge**2,
    sigma_df_heave**2,
    sigma_df_pitch**2
]) # W is the power spectral density (variance rate) of what I called random noise u_f in my euqations

# Project into full state space process noise
Q_continuous = B_w @ W @ B_w.T

# =============================================================================
# --- Discretization & Measurement Mapping ---
# =============================================================================

n_states = A.shape[0]

# 1. Compute time step from OpenFAST time array
dt = time[1] - time[0]

# 2. Discretize the state matrices
# Xxd, Xud = kalman.KFDiscretize(A, B, dt, method='exponential')
Xxd, Xud = kalman_helper.discretize_exact(A, B, dt)

# 3. Scale process noise to discrete-time
Q = Q_continuous * dt

# 4. Construct Measurement Matrices (Yx and Yu) for 6 measurements INCLUDES Pitch Velocity
n_meas = 6
Yx = np.zeros((n_meas, n_states))
Yu = np.zeros((n_meas, n_dofs))

# Position / Inclination rows (states 0, 1, 2)
Yx[0, 0] = 1.0  # 0: Surge displacement
Yx[1, 1] = 1.0  # 1: Heave displacement
Yx[2, 2] = 1.0  # 2: Pitch inclination

# Angular Velocity row (state 5 = q_dot_pitch)
Yx[3, 5] = 1.0  # 3: Pitch rate (Gyro)

# Acceleration rows (copy q_ddot rows 3 and 4 from A and B)
Yx[4, :] = A[3, :]  # 4: Surge acceleration
Yu[4, :] = B[3, :]

Yx[5, :] = A[4, :]  # 5: Heave acceleration
Yu[5, :] = B[4, :]


# =============================================================================
# --- Initialization & Execution Loop ---
# =============================================================================

# Initialize states and state error covariance matrix
z0 = np.zeros(n_states)          # Initial guess for all states (zeros)
# z0[1] = -0.44                   # Initial heave displacement
P0 = np.eye(n_states) * 1e-2     # Initial state uncertainty baseline

# Pre-allocate array to store estimated states over time
estimated_states_history = np.zeros((len(time), n_states))
estimated_states_history[0, :] = z0

innovation_nis_per_dof = np.full(len(time), np.nan)

F_mem_fft = (FRad.radiation_memory_fft_time_kernel(velocity_history.T, dfHDsum, RdtnTMax=None)).T[active_dof]

# Execution loop over the OpenFAST time-series
rng = np.random.default_rng(seed=42)
add_sensor_noise = True  # Set False to compare against clean OpenFAST channels

for i in range(1, len(time)):
    
    # 1. Radiation Memory Force
    F_mem = F_mem_fft[:, i]
    u1 = F_mem.flatten()

    # 2. Extract 6 measurements (matching exact row order of Yx, Yu, and R)
    y1 = np.array([
        displacement_history[0, i],  # 0: Surge displacement (GPS) [m]
        displacement_history[2, i],  # 1: Heave displacement (GPS) [m]
        displacement_history[4, i],  # 2: Pitch inclination [rad]
        velocity_history[4, i],      # 3: Pitch rate (Gyro) [rad/s]
        accel_history[0, i],         # 4: Surge acceleration [m/s^2]
        accel_history[2, i]          # 5: Heave acceleration [m/s^2]
    ])

    # Add realistic Gaussian sensor noise matching R
    if add_sensor_noise:
        y1 = y1 + rng.normal(0.0, R_sigmas)
    
    # 3. Process time-step through the Kalman Filter engine
    z0, P0, Kk = kalman.EstimateKFTimeStep(u1, y1, z0, Xxd, Xud, Yx, Yu, P0, Q, R)
    
    # 4. Store the updated states
    estimated_states_history[i, :] = z0

print("Kalman Filter execution complete.")

# Estimated forces
F_est_surge = estimated_states_history[:, 6]
F_est_heave = estimated_states_history[:, 7]
F_est_pitch = estimated_states_history[:, 8]

# %%
# =============================================================================
# --- Plotting 3-DOF Platform Displacements (Surge, Heave, Pitch) ---
# =============================================================================

# Define labels, units, and explicit names matching your active 3 DOFs
dof_names = ["Surge", "Heave", "Pitch"]
units = ["m", "m", "rad"]
n_active_dofs = len(dof_names)

# Extract estimated positions (First 3 columns of your state history matrix)
estimated_q = estimated_states_history[:, 0:n_active_dofs]

# Align heave offset
estimated_q[:, 1] = estimated_q[:, 1] + q_op[2]

# Extract corresponding raw true channels from OpenFAST for validation
of_displ_channels = ['PtfmSurge_[m]', 'PtfmHeave_[m]', 'PtfmPitch_[deg]']

if all(ch in dfOut.columns for ch in of_displ_channels):
    # If you filtered dfOut earlier, make sure it matches the full time axis.
    # Otherwise, extract the values directly:
    of_true_q = dfOut[of_displ_channels].values
    of_true_q[:, 2] = np.radians(of_true_q[:, 2]) # Convert Pitch from deg to rad
    plot_comparison = True
else:
    plot_comparison = False

# Construct a clean 3x1 vertical stack layout
fig, axes = plt.subplots(n_active_dofs, 1, figsize=(10, 8), sharex=True)

for idx in range(n_active_dofs):
    ax = axes[idx]
    
    # Plot Kalman Filter State Estimates
    ax.plot(time, estimated_q[:, idx], label="KF Estimate", color="crimson", linewidth=1.5)
    
    # Overlay OpenFAST baseline truths if available
    if plot_comparison:
        ax.plot(time, of_true_q[:, idx], label="OpenFAST Truth", color="black", linestyle="--", alpha=0.7)
        
    ax.set_title(f"Platform {dof_names[idx]}")
    ax.set_ylabel(f"Displacement [{units[idx]}]")
    ax.grid(True, linestyle=":", alpha=0.6)
    # ax.set_xlim([50, 300])
    
    if idx == 0: 
        ax.legend(loc="upper right")

# Set shared X-axis label only on the bottom-most subplot (Pitch)
axes[-1].set_xlabel("Time [s]")

plt.tight_layout()
plt.show()

# =============================================================================
# --- Plotting 3-DOF Platform Exc Forces (Surge, Heave, Pitch) ---
# =============================================================================
fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

plot_configs = [
    (F_est_surge, Fexc_surge_OF, 'Platform Surge Excitation Force', 'Force [N]'),
    (F_est_heave, Fexc_heave_OF, 'Platform Heave Excitation Force', 'Force [N]'),
    (F_est_pitch, Fexc_pitch_OF, 'Platform Pitch Excitation Moment', 'Moment [N·m]')
]

for idx, (ax, (kf_data, of_data, title, ylabel)) in enumerate(zip(axes, plot_configs)):
    ax.plot(time, kf_data, color='#C41E3A', linewidth=1.5, label='KF Estimate')
    ax.plot(time, of_data, color='#4A4A4A', linestyle='--', linewidth=1.3, label='OpenFAST Truth')
    
    ax.set_title(title, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, linestyle=':', alpha=0.6)
    
    if idx == 0:
        ax.legend(loc='upper right', frameon=True, fontsize=9)

axes[-1].set_xlabel('Time [s]', fontsize=10)
plt.tight_layout()
plt.show()

# # =============================================================================
# # --- Plotting Wave Elevation (Sea-State Tracking) ---
# # =============================================================================
# estimated_wave_elevation = estimated_states_history[:, 2 * n_dofs + n_exc]

# # Match the styling, sizing, and colors of your structural figures
# plt.figure(figsize=(10, 3))
# plt.plot(time, estimated_wave_elevation, label="KF Estimate", color="crimson", linewidth=1.5)
# plt.plot(time, dfOut['Wave1Elev_[m]'].to_numpy(), label="OpenFAST Truth", color="black", linestyle="--", alpha=0.7)

# # Match structural plot labeling and grid style
# plt.title("Wave Elevation")
# plt.ylabel("Displacement [m]")
# plt.xlabel("Time [s]")
# plt.grid(True, linestyle=":", alpha=0.6)
# plt.legend(loc="upper right")

# plt.tight_layout()
# plt.show()