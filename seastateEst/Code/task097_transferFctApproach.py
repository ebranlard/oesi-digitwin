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

# --- Operating point
filepath_lin = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly_v5.0\main_lin.1.lin'
lin = FASTLinearizationFile(filepath_lin)
q_op = lin['x'][:n_dofs].T

# --- Load measurements from OpenFAST
filepath_OF = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly_v5.0'
dfOut = FASTOutputFile(os.path.join(filepath_OF, 'main.out')).toDataFrame()

displacement_channels = ['PtfmSurge_[m]', 'PtfmSway_[m]', 'PtfmHeave_[m]', 'PtfmRoll_[deg]', 'PtfmPitch_[deg]', 'PtfmYaw_[deg]']
displacement_history = dfOut[displacement_channels].values
displacement_history[3:6, :] = np.radians(displacement_history[3:6, :]) # Convert Roll, Pitch and Yaw displacements from deg to rad
q = displacement_history[:,active_dof] - q_op[None, :]

time = dfOut['Time_[s]'].to_numpy()
dt = time[1] - time[0]
eta_OF = dfOut['Wave1Elev_[m]'].to_numpy()

### --- Getting K_rad directly from WAMIT
filepath_WAMIT1 = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_Full_OpenFASTv5.0\HydroData\IEA-15-240-RWT-UMaineSemi.1'

A_wamit, B_wamit, omega_wamitRad, K_rad_omega = FRad.RdtnKrnl_WAMIT(
    filepath_WAMIT1,
    WtrDens=1025,
    WAMITULEN=1
)

# Extract active Dof from K
idx = np.where(active_dof)[0]
K_rad_omega = K_rad_omega[:, idx[:, None], idx]

### --- K_exc from WAMIT
filepath_WAMIT3 = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly_v5.0\HydroData\marin_semi.3'
K_exc, omega_wamitExc = FExc.ExctnKrnl(filepath_WAMIT3)
# Interpolate K_exc onto target frequencies and trim DoF
K_exc_interp = FExc.ExctnKrnl_interp(omega_wamitRad, omega_wamitExc, K_exc, zero_dc=False)
K_exc_interp = K_exc_interp[:, idx]

### --- Load properties from OpenFAST
# --- Structure mass
M, M_inv = linData.rigidBodyMass(r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly_v5.0\main_lin.1.lin')

# --- Stiffness (K) and damping (C)
filepath_KC = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly_v5.0'
filepath_KC_lin = str(os.path.join(filepath_KC, 'main_lin.1.lin'))

inv_M_K = linData.invMK(filepath_KC_lin, dof)   # M^(-1)*K
inv_M_C = linData.invMC(filepath_KC_lin, dof)   # M^(-1)*C
K = M @ inv_M_K
C = M @ inv_M_C

### --- Assemble the structural transfer function
G_omega = (
    -omega_wamitRad[:, None, None]**2 * M
    + 1j * omega_wamitRad[:, None, None] * (C + K_rad_omega)
    + K
)
G_omega_inv = np.linalg.inv(G_omega)

### --- Total transfer function
H_omega = np.einsum('nij,nj->ni', G_omega_inv, K_exc_interp)

### --- Measurements in frequency domain #TODO everything below here is unvalidated crap
# Remove the mean from each DOF
q_detrended = q - np.mean(q, axis=0)

# FFT
N = len(time)
Q_omega = np.fft.rfft(q_detrended, axis=0)

# Corresponding angular frequency [rad/s]
freq = np.fft.rfftfreq(N, d=dt)
omega_fft = 2 * np.pi * freq

H_fft = np.zeros((len(omega_fft), 3), dtype=complex)

for j in range(3):
    H_fft[:, j] = (
        np.interp(omega_fft, omega_wamitRad, H_omega[:, j].real)
        + 1j * np.interp(omega_fft, omega_wamitRad, H_omega[:, j].imag)
    )

    eta_fft = np.zeros(len(omega_fft), dtype=complex)

valid = (
    (omega_fft >= omega_wamitRad[0])
    & (omega_fft <= omega_wamitRad[-1])
    & (omega_fft >= omega_wamitExc[0])
    & (omega_fft <= omega_wamitExc[-1])
)

numerator = np.sum(
    np.conj(H_fft[valid]) * Q_omega[valid],
    axis=1
)

denominator = np.sum(
    np.abs(H_fft[valid])**2,
    axis=1
)

eta_fft[valid] = numerator / denominator
eta_t = np.fft.irfft(eta_fft, n=N)

plt.figure(figsize=(12,5))
plt.plot(time, eta_t, label='eta computed')
plt.plot(time, eta_OF, label='eta_OF')
plt.legend()
plt.xlim([1500,1700])
plt.ylim([-3,3])

plt.figure(figsize=(10, 5))
plt.plot(omega_wamitExc,np.imag(K_exc)[:,2], label='WAMIT Exc')
plt.plot(omega_wamitRad,np.imag(K_exc_interp)[:,1], label='Exc interp')
plt.legend()
plt.title('Comparison Exc FRF from WAMIT with interpolated version on omegaRad')