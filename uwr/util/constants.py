from astropy.coordinates import  EarthLocation
from astropy import units as u
import numpy as np

try:
    import cupy as cp 
    import cupyx.scipy as xscipy
    gpu_available=True
except ImportError:
    gpu_available=False
    


lat_lhaaso=float(np.deg2rad(29.357656306))
lon_lhaaso=float(np.deg2rad(100.138794639))

lhaaso_site = EarthLocation(
    lat=lat_lhaaso*u.rad,
    lon=lon_lhaaso*u.rad,
    height=4400*u.m)


import os 
import sys 

_dir_now=os.path.abspath(os.path.dirname(__file__))
_path_uwr=os.path.abspath(os.path.join(_dir_now,"..",".."))
sys.path.append(_path_uwr)


url_root=_path_uwr+"/uwr"
