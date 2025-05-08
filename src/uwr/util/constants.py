"""
Constants and type definitions used throughout the UWR package.

This module defines:
1. Type aliases for array-like objects that work with different backends (numpy, torch, cupy)
2. Geographic constants for the LHAASO observatory
3. Path constants for the UWR package
"""

from astropy.coordinates import EarthLocation
from astropy import units as u
import numpy as np

from typing import TYPE_CHECKING
import os
from typing import Union

from numpy.typing import NDArray as NumpyNDArray

import importlib.util

# Check availability outside TYPE_CHECKING
torch_spec = importlib.util.find_spec("torch")
TORCH_AVAILABLE = torch_spec is not None
cupy_spec = importlib.util.find_spec("cupy")
CUPY_AVAILABLE = cupy_spec is not None

if TYPE_CHECKING:
    # Define a flexible ndarray type alias based on available libraries
    # Use string forward references to avoid importing torch or cupy here
    if TORCH_AVAILABLE and CUPY_AVAILABLE:
        NDArray = Union[NumpyNDArray, "torch.Tensor", "cp.ndarray"] # noqa: F821
    elif TORCH_AVAILABLE:
        NDArray = Union[NumpyNDArray, "torch.Tensor"] # noqa: F821
    elif CUPY_AVAILABLE:
        NDArray = Union[NumpyNDArray, "cp.ndarray"] # noqa: F821
    else:
        NDArray = NumpyNDArray # Only numpy is guaranteed
else:
    # Provide a fallback for runtime if needed, or just pass
    NDArray = NumpyNDArray # Or simply: pass


# Geographic coordinates of LHAASO observatory (in radians)
lat_lhaaso = float(np.deg2rad(29.357656306))
lon_lhaaso = float(np.deg2rad(100.138794639))

# EarthLocation object for LHAASO site (used by astropy)
lhaaso_site = EarthLocation(
    lat=lat_lhaaso * u.rad, lon=lon_lhaaso * u.rad, height=4400 * u.m
)

# Path constants for the UWR package
_dir_now = os.path.abspath(os.path.dirname(__file__))
_path_uwr = os.path.abspath(os.path.join(_dir_now, "..", ".."))

# Root URL for the UWR package
url_root = _path_uwr + "/uwr"
