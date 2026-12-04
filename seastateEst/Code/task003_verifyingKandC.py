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

# --- Structure mass
# M, M_inv = linData.rigidBodyMass(r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_Full_LINEAR\main.1.lin')
M, M_inv = linData.rigidBodyMass(r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly_v5.0\main_lin.1.lin')

# --- Stiffness (K) and damping (C)
filepath_KC = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly_v5.0'
filepath_KC_lin = str(os.path.join(filepath_KC, 'main_lin.1.lin'))
# filepath_KC_lin = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_Full_LINEAR\main.1.lin'

inv_M_K = linData.invMK(filepath_KC_lin, dof)   # M^(-1)*K
inv_M_C = linData.invMC(filepath_KC_lin, dof)   # M^(-1)*C
K = M @ inv_M_K
C = M @ inv_M_C

#%%
# Calculate natural frequencies
# 1. Eigenvalues equal squared angular natural frequencies (rad/s)^2
eigvals = np.linalg.eigvals(inv_M_K)

# 2. Take square root for angular frequencies (rad/s)
omega_n = np.sqrt(np.real(eigvals))

# 3. Divide by 2*pi for natural frequencies (Hz) and invert for periods (s)
f_n = omega_n / (2 * np.pi)
T_n = 1.0 / f_n

print("Natural frequencies (Hz):", f_n)
print("Natural periods (s):     ", T_n)
# %%
