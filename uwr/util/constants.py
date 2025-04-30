from astropy.coordinates import  EarthLocation
from astropy import units as u
import numpy as np

import os 
import sys 
from typing import Union

from numpy.typing import NDArray as NumpyNDArray 

import importlib.util

# Check if torch is installed without importing it
torch_spec = importlib.util.find_spec("torch")
TORCH_AVAILABLE = torch_spec is not None

# Check if cupy is installed without importing it
cupy_spec = importlib.util.find_spec("cupy")
CUPY_AVAILABLE = cupy_spec is not None

# Define a flexible ndarray type alias based on available libraries
# Use string forward references to avoid importing torch or cupy here
if TORCH_AVAILABLE and CUPY_AVAILABLE:
    NDArray = Union[NumpyNDArray, "torch.Tensor", "cp.ndarray"]
elif TORCH_AVAILABLE:
    NDArray = Union[NumpyNDArray, "torch.Tensor"]
elif CUPY_AVAILABLE:
    NDArray = Union[NumpyNDArray, "cp.ndarray"]
else:
    NDArray = NumpyNDArray # Only numpy is guaranteed


lat_lhaaso=float(np.deg2rad(29.357656306))
lon_lhaaso=float(np.deg2rad(100.138794639))

lhaaso_site = EarthLocation(
    lat=lat_lhaaso*u.rad,
    lon=lon_lhaaso*u.rad,
    height=4400*u.m)




_dir_now=os.path.abspath(os.path.dirname(__file__))
_path_uwr=os.path.abspath(os.path.join(_dir_now,"..",".."))
sys.path.append(_path_uwr)


url_root=_path_uwr+"/uwr"
