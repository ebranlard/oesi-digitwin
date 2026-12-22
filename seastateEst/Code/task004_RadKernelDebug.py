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

# --- Load measurements from OpenFAST
filepath_OF = r'C:\Jonah\Uni\PhD\OESI\seastateEst\OpenFAST_cases\IEA-15_PlatformOnly_v5.0'
dfOut = FASTOutputFile(os.path.join(filepath_OF, 'main.out')).toDataFrame()
dfHDsum = FRad.RdtnKrnl(os.path.join(filepath_OF, 'main.HD.sum'))

# --- Retrieve K_rad form OF
# Loading K as a 3D array for the specified time window with shape: (Timestep, 6, 6)
# Example: K(2,:,:) is the full 6x6 K at timestep 2
K_rad_OF_t = dfHDsum.iloc[:, 2:38].to_numpy(dtype=float).reshape(-1, 6, 6)
time = dfOut['Time_[s]'].to_numpy()
dt = time[1] - time[0]

# One-sided FFT along the time axis (axis=0), scaled by dt for the continuous integral
K_rad_OF_omega = np.fft.rfft(K_rad_OF_t, axis=0) * dt

# Corresponding angular frequencies [rad/s]
omega = 2 * np.pi * np.fft.rfftfreq(K_rad_OF_t.shape[0], d=dt)
