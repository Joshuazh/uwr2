"""
Module for handling binned datasets in the 'Hu' format.

This module provides the `data_hu` class, which is designed to load,
manage, and access binned astronomical data stored in a specific
directory structure expected by this format (typically containing
'config.json' and 'data.root'). It supports lazy loading,
spatial and energy selections, and different numerical backends (numpy, torch).

The module also includes utility functions for spatial selection operations:
- `nonzero_space`: Determines spatial bins that satisfy selection/exclusion criteria
- `_nonzero_space_torch`: Torch-specific implementation of nonzero_space

The 'Hu' format is specialized for astronomical data analysis, particularly
for handling data from detectors like WCDA (Water Cherenkov Detector Array)
and KM2A (Square Kilometer Array) with appropriate coordinate systems and
binning structures.
"""
import copy
import os
import uproot
import autoray
from autoray import numpy as anp
import numpy as np
import logging
import json
import lazy_loader
from typing import (
    Type,
    TypeVar,
    Dict,
    Any,
    Optional,
    Tuple,
    Union,
    Callable, # Added Callable for func_sel type hint
    List,     # Added List for selector type hints
)

# Use try-except for optional torch import
try:
    import torch
    _torch_available = True
except ImportError:
    _torch_available = False
    torch = None # Define torch as None if not available

from .. import util
from . import _core

NDArray = util.constants.NDArray

T = TypeVar("T", bound="data_hu")


logger = logging.getLogger(__name__)


def nonzero_space(
    ras: NDArray, decs: NDArray, circles_sel: List[Tuple[float, float, float]], circles_del: List[Tuple[float, float, float]]
) -> Tuple[NDArray, NDArray]:
    """
    Determines the indices of spatial bins that satisfy selection/exclusion criteria.

    Calculates which bins, defined by their Right Ascension (ras) and Declination (decs)
    centers, fall within at least one selection circle (`circles_sel`) and outside
    all exclusion circles (`circles_del`).

    Handles different numerical backends (e.g., numpy, torch) via autoray.
    For torch tensors, delegates to the specialized `_nonzero_space_torch` function.

    Args:
        ras: Array of Right Ascension bin centers (radians). Can be 1D or 2D for broadcasting.
        decs: Array of Declination bin centers (radians). Can be 1D or 2D for broadcasting.
        circles_sel: List of selection circles, each defined as (ra0, dec0, radius) in radians.
                     A bin is selected if it's within *any* of these circles.
        circles_del: List of exclusion circles, each defined as (ra0, dec0, radius) in radians.
                     A bin is excluded if it's within *any* of these circles.

    Returns:
        A tuple containing two arrays:
        - index_ra: Indices corresponding to the RA dimension of the selected bins.
        - index_dec: Indices corresponding to the Dec dimension of the selected bins.
    """

    backend = autoray.infer_backend(ras)
    if backend == "torch":
        # Use torch-specific implementation if backend is torch
        return _nonzero_space_torch(ras, decs, circles_sel, circles_del)

    # Determine the broadcasted shape of the RA/Dec grid
    shape = np.broadcast_shapes(np.shape(ras), np.shape(decs))

    # Initial selection based on inclusion circles
    if len(circles_sel) == 0:
        # If no selection circles, initially select all bins
        sel = np.ones(shape, dtype=bool)
    else:
        # Start with no bins selected
        sel = np.zeros(shape, dtype=bool)
        # Select bins within *any* selection circle
        for circle in circles_sel:
            sel = sel | (
                util.umath.distance(ras, decs, circle[0], circle[1]) <= circle[2]
            )

    # Get coordinates and flat indices of initially selected bins
    if len(shape) == 2: # Handle 2D grid case
        ira, idec = np.nonzero(sel)
        ras_sel = ras[ira, 0] # RA values of selected bins
        decs_sel = decs[0, idec] # Dec values of selected bins
        isel = np.ravel_multi_index((ira, idec), shape) # Flat indices
    else:  # Handle 1D grid case (or already flat)
        (isel,) = np.nonzero(sel)
        ras_sel = ras[sel]
        decs_sel = decs[sel]

    # Apply exclusion circles to the initially selected bins
    sel_sel = np.ones_like(ras_sel, dtype=bool) # Start assuming all initially selected are kept
    for circle in circles_del:
        # Mark bins for exclusion if they fall within *any* deletion circle
        # Note: The logic was `sel_sel = sel_sel | (...) > circle[2]`, which seems incorrect.
        # It should likely be `sel_sel = sel_sel & (...) > circle[2]` to *keep* only those outside.
        # Correcting this based on typical exclusion logic:
        sel_sel = sel_sel & (
            util.umath.distance(ras_sel, decs_sel, circle[0], circle[1]) > circle[2]
        )

    # Get the flat indices of the final selected bins
    indexes = isel[sel_sel]
    # Convert flat indices back to multi-dimensional indices (RA, Dec)
    shape = np.broadcast_shapes(ras.shape, decs.shape) # Recalculate original broadcast shape
    index_ra, index_dec = np.unravel_index(indexes, shape)
    return index_ra, index_dec


def _nonzero_space_torch(
    ras: NDArray, decs: NDArray, circles_sel: List[Tuple[float, float, float]], circles_del: List[Tuple[float, float, float]]
) -> Tuple[NDArray, NDArray]:
    """
    Torch-specific implementation of nonzero_space.

    See `nonzero_space` for detailed documentation. This version uses torch functions
    to perform the same spatial selection operations but optimized for PyTorch tensors.
    It handles device placement and tensor-specific operations while maintaining
    the same logical flow as the numpy version.

    Args:
        ras: Torch tensor of Right Ascension bin centers (radians).
        decs: Torch tensor of Declination bin centers (radians).
        circles_sel: List of selection circles (ra0, dec0, radius).
        circles_del: List of exclusion circles (ra0, dec0, radius).

    Returns:
        A tuple containing two torch tensors: (index_ra, index_dec).
    """
    # Note: Assuming util.umath.distance works correctly with torch tensors via autoray

    shape = torch.broadcast_shapes(ras.shape, decs.shape)

    if len(circles_sel) == 0:
        sel = torch.ones(shape, dtype=torch.bool, device=ras.device)
    else:
        sel = torch.zeros(shape, dtype=torch.bool, device=ras.device)
        for circle in circles_sel:
            # Ensure circle parameters are tensors on the correct device
            c_ra = torch.tensor(circle[0], device=ras.device, dtype=ras.dtype)
            c_dec = torch.tensor(circle[1], device=ras.device, dtype=ras.dtype)
            c_rad = torch.tensor(circle[2], device=ras.device, dtype=ras.dtype)
            sel = sel | (util.umath.distance(ras, decs, c_ra, c_dec) <= c_rad)

    if len(shape) == 2:
        # Use torch.nonzero for finding indices
        ira, idec = torch.nonzero(sel, as_tuple=True)
        # Indexing might differ slightly in torch vs numpy for broadcasted arrays
        # Assuming ras is (N, 1) and decs is (1, M) or similar broadcastable shapes
        ras_sel = ras[ira, 0] if ras.ndim == 2 and ras.shape[1] == 1 else ras[ira]
        decs_sel = decs[0, idec] if decs.ndim == 2 and decs.shape[0] == 1 else decs[idec]
        # Calculate flat indices (less common in torch, but needed for consistency?)
        # Using numpy's ravel_multi_index as torch doesn't have a direct equivalent easily
        isel_np = np.ravel_multi_index((ira.cpu().numpy(), idec.cpu().numpy()), shape)
        isel = torch.from_numpy(isel_np).to(ras.device)
    else:  # 1D case
        (isel,) = torch.nonzero(sel, as_tuple=True)
        ras_sel = ras[sel]
        decs_sel = decs[sel]

    sel_sel = torch.ones_like(ras_sel, dtype=torch.bool)
    for circle in circles_del:
        c_ra = torch.tensor(circle[0], device=ras.device, dtype=ras.dtype)
        c_dec = torch.tensor(circle[1], device=ras.device, dtype=ras.dtype)
        c_rad = torch.tensor(circle[2], device=ras.device, dtype=ras.dtype)
        # Correcting exclusion logic as noted in numpy version
        sel_sel = sel_sel & (util.umath.distance(ras_sel, decs_sel, c_ra, c_dec) > c_rad)

    indexes = isel[sel_sel]
    # Use numpy's unravel_index as torch doesn't have a direct equivalent
    # Need to transfer indices to CPU for numpy operations
    index_ra_np, index_dec_np = np.unravel_index(indexes.cpu().numpy(), shape)
    # Transfer back to the original device
    index_ra = torch.from_numpy(index_ra_np).to(ras.device)
    index_dec = torch.from_numpy(index_dec_np).to(ras.device)
    return index_ra, index_dec


class data_hu(_core.base_data_binned):
    r"""
    Represents binned data loaded from a specific directory structure ('Hu' format).

    This class handles the loading and processing of astronomical data stored
    in a format associated with 'Hu', typically involving a `config.json` file
    and a `data.root` file containing histograms (like 'hon_<i>', 'hbkg_<i>').
    It supports lazy loading, meaning data is only read from the disk when
    accessed through properties, and allows for spatial (RA/Dec circles) and
    energy bin selections. It leverages `uproot` for reading ROOT files and
    `autoray` for backend-agnostic array operations (numpy, torch).

    Inherits from `_core.base_data_binned` for common binned data functionalities.

    Attributes:
        _path (str): Absolute path to the dataset directory.
        _name (str): Name of the dataset, derived from the directory name.
        _config (Dict[str, Any]): Configuration loaded from 'config.json'.
        _detector (Optional[str]): Type of detector ("wcda" or "km2a"), inferred from 'data.root'.
        _detector_h1d_ra_lhaaso (Optional[NDArray]): Detector-specific config (WCDA transit time correction).
        _detector_edge_ra_lhaaso (Optional[NDArray]): Detector-specific config (WCDA RA edges).
        _detector_transit (Optional[float]): Detector-specific config (KM2A transit time).
        _config_nergest (Optional[int]): Number of energy bins found in 'data.root'.
        _config_nbin_ra (Optional[int]): Number of Right Ascension bins found in 'data.root'.
        _config_nbin_dec (Optional[int]): Number of Declination bins found in 'data.root'.
        _ibins (Optional[List[NDArray]]): List containing arrays of currently selected bin indices
                                         for [energy, RA, Dec]. Initialized/updated in _load_data.
        _hnd_on (Optional[NDArray]): Loaded 'on' counts histogram (lazy-loaded).
        _hnd_bk (Optional[NDArray]): Loaded background counts histogram (lazy-loaded).
        _hnd_valid (Union[NDArray, Any]): Validity mask indicating selected/valid bins (lazy-loaded).
                                               Ellipsis means all bins are initially valid before selection.
        _hnd_bk_err2 (Optional[NDArray]): Squared error of the background counts (lazy-loaded).
        _selectors (Dict[str, Any]): Dictionary storing selection criteria:
            "circle_sel": List of inclusion circles [(ra0, dec0, dr)].
            "circle_del": List of exclusion circles [(ra0, dec0, dr)].
            "iergest_sel": List of selected energy bin indices.
            "func_sel": Optional function for custom bin selection `func(iergest, ras, decs) -> bool_array`.
        _is_selected (bool): Flag indicating if data matching current selectors has been loaded.
        _is_include_changed (bool): Flag indicating if selectors have changed since the last load, requiring reload.
        _backend (Optional[str]): The numerical backend ('numpy', 'torch', etc.). Set via `to_backend`.
        _device (Optional[Any]): The device for the backend (e.g., 'cuda' for torch). Set via `to_backend`.
    """

    def __init__(self, path: str) -> None:
        """
        Initializes the data_hu object.

        Reads the configuration file immediately but defers loading
        actual histogram data until it's accessed.

        Args:
            path: The path to the dataset directory containing 'config.json'
                  and 'data.root'.
        """
        super().__init__()
        self._path: str = os.path.abspath(path)  # Store absolute path for robustness
        self._name: str = os.path.basename(self._path) # Extract dataset name from path

        # --- Configuration Attributes (populated by _load_config) ---
        self._config: Dict[str, Any] = {}
        self._detector: Optional[str] = None
        self._detector_h1d_ra_lhaaso: Any = None # WCDA specific
        self._detector_edge_ra_lhaaso: Any = None # WCDA specific
        self._detector_transit: Any = None       # KM2A specific
        self._config_nergest: Optional[int] = None
        self._config_nbin_ra: Optional[int] = None
        self._config_nbin_dec: Optional[int] = None

        # --- Data Attributes (populated by _load_data on demand) ---
        # self._ibins: List[NDArray] inherited from base, initialized in _load_data
        self._hnd_on: Optional[NDArray] = None
        self._hnd_bk: Optional[NDArray] = None
        # Use Ellipsis as a sentinel value indicating "all valid initially" before selection
        self._hnd_valid: Union[NDArray, Any] = ...
        self._hnd_bk_err2: Optional[NDArray] = None

        # --- Selection Attributes ---
        self._selectors: Dict[str, Any] = {
            "circle_sel": [],  # List[Tuple[float, float, float]] -> [ra0, dec0, dr] (radians)
            "circle_del": [],  # List[Tuple[float, float, float]] -> [ra0, dec0, dr] (radians)
            "iergest_sel": None,  # Optional[List[int]] -> Indices of energy bins
            "func_sel": None,  # Optional[Callable[[NDArray, NDArray, NDArray], NDArray]] -> func(iergest, ras, decs) -> bool_array
        }

        # --- State Flags ---
        self._is_selected: bool = False  # Has data matching current selectors been loaded?
        self._is_include_changed: bool = True  # Have selectors changed since last load? Start True.

        # Load essential configuration on initialization
        self._load_config()

    def _load_config(self) -> None:
        """
        Loads configuration from 'config.json' and basic metadata from 'data.root'.

        Reads 'config.json' and determines detector type, binning, and other
        parameters by inspecting the contents of 'data.root'.
        """
        config_file = os.path.join(self._path, "config.json")
        data_file = os.path.join(self._path, "data.root")

        # Load config.json
        try:
            with open(config_file) as fin:
                self._config = json.load(fin)
        except FileNotFoundError:
            logger.error(f"Config file not found: {config_file}")
            raise # Re-raise the exception
        except json.JSONDecodeError:
            logger.error(f"Error decoding JSON from: {config_file}")
            raise # Re-raise the exception

        # Set default alpha_bk if not present
        if "alpha_bk" not in self._config:
            self._config["alpha_bk"] = 0.0 # Use float for consistency
            logger.debug("alpha_bk not found in config.json, setting default to 0.0")

        # Load metadata from data.root
        try:
            with uproot.open(data_file) as fin:
                # Determine number of energy bins (nergest)
                i = 0
                while f"hon_{i}" in fin:
                    i += 1
                self._config_nergest = i
                if i == 0:
                    logger.warning(f"No 'hon_i' histograms found in {data_file}. Cannot determine energy bins.")
                    # Decide how to handle this - raise error or proceed with caution?
                    # For now, let nergest be 0 and potentially fail later.

                # Determine RA/Dec binning from the first energy bin histogram
                if self._config_nergest > 0:
                    hon0 = fin["hon_0"]
                    # uproot axis methods return numpy arrays
                    self._config_nbin_ra = len(hon0.axis(0).centers())
                    self._config_nbin_dec = len(hon0.axis(1).centers())
                else:
                    self._config_nbin_ra = 0
                    self._config_nbin_dec = 0
                    logger.warning("Cannot determine RA/Dec binning due to missing histograms.")

                # Determine detector type and specific parameters
                if "hSide" in fin:  # WCDA detector specific histogram
                    self._detector = "wcda"
                    # Transit time correction factor (dt/dtheta * dtheta), units: seconds
                    self._detector_h1d_ra_lhaaso = fin["hSide"].values() / 10.0 # Convert units? Check original meaning.
                    # RA bin edges specific to WCDA (radians)
                    self._detector_edge_ra_lhaaso = np.deg2rad(fin["hSide"].axis(0).edges())
                    logger.debug("Detected WCDA detector configuration.")
                elif "header" in fin: # KM2A detector specific header info
                    self._detector = "km2a"
                    self._detector_transit=float(fin["header"].values()[0])*86400/(86400-236)

                    # # Calculate transit time in seconds (adjusting for sidereal day)
                    # # header value seems to be observation duration in days? Check format.
                    # obs_duration_days = float(fin["header"].values()[0])
                    # sidereal_day_sec = 86400 - 236 # Approx seconds in a sidereal day
                    # solar_day_sec = 86400
                    # self._detector_transit = obs_duration_days * solar_day_sec * (solar_day_sec / sidereal_day_sec) # Check this formula's origin/correctness
                    logger.debug("Detected KM2A detector configuration.")
                else:
                    self._detector = None # Unknown detector type
                    logger.warning(f"Could not determine detector type from {data_file}.")

        except FileNotFoundError:
            logger.error(f"Data file not found: {data_file}")
            raise
        except Exception as e: # Catch other uproot/file reading errors
            logger.error(f"Error reading metadata from {data_file}: {e}")
            raise

    def _load_data(self) -> None:
        """
        Loads or reloads histogram data from 'data.root' based on current selectors.

        This method performs the actual data loading and selection. It reads
        the required energy bins ('hon_i', 'hbkg_i') from the ROOT file,
        applies spatial (RA/Dec) and functional selections, and stores the
        resulting 'on', 'background', 'validity mask', and 'background error'
        arrays in the object's attributes (_hnd_on, _hnd_bk, etc.).
        It converts the data to the specified backend (numpy/torch) if set.

        This method is called internally by properties accessing the data arrays
        (e.g., `hnd_on`, `hnd_bk`) if the data isn't loaded (`_is_selected` is False)
        or if selectors have changed (`_is_include_changed` is True).
        """
        # If data for the current selection is already loaded, do nothing.
        if self._is_selected:
            return

        logger.debug("Loading data...")

        # Ensure essential config is loaded
        if self._config_nbin_ra is None or self._config_nbin_dec is None or self._config_nergest is None:
            raise RuntimeError("Configuration (binning) not loaded properly. Cannot load data.")

        # --- Determine Full Bin Edges and Centers (using numpy initially) ---
        # These represent the *full* grid before any selection
        full_edge_ra = np.linspace(0, 2 * np.pi, self._config_nbin_ra + 1)
        full_edge_dec = np.linspace(-np.pi / 2, np.pi / 2, self._config_nbin_dec + 1)
        full_ras = (full_edge_ra[:-1] + full_edge_ra[1:]) / 2
        full_decs = (full_edge_dec[:-1] + full_edge_dec[1:]) / 2

        # --- Determine Bin Indices to Load ---
        # Decide if we need to reload indices from scratch or use existing ones
        need_load_from_disk = (self._ibins is None) or (self._is_include_changed)

        if need_load_from_disk:
            # Select energy bins based on selector or use all if None
            if self._selectors["iergest_sel"] is not None:
                # Validate selected energy indices
                selected_iergest = np.array(self._selectors["iergest_sel"], dtype=int)
                if np.any(selected_iergest < 0) or np.any(selected_iergest >= self._config_nergest):
                    raise ValueError(f"Invalid energy bin index in iergest_sel. Must be between 0 and {self._config_nergest-1}.")
                ibins_ergest = selected_iergest
            else:
                ibins_ergest = np.arange(self._config_nergest) # Select all energy bins

            # Initially, select all RA and Dec bins defined by the config
            ibins_ra = np.arange(self._config_nbin_ra)
            ibins_dec = np.arange(self._config_nbin_dec)
            # Store the initially selected indices (full grid or energy-selected)
            self._ibins = [ibins_ergest, ibins_ra, ibins_dec]
            logger.debug(f"Initial bin indices selected: Energy={len(ibins_ergest)}, RA={len(ibins_ra)}, Dec={len(ibins_dec)}")
        else:
            # If not reloading from disk, use the previously loaded indices
            # This path might be less common if selection usually triggers _is_include_changed = True
            ibins_ergest, ibins_ra, ibins_dec = self._ibins
            logger.debug("Using previously loaded bin indices.")

        # --- Apply Spatial Selection (Circles) ---
        # Get RA/Dec centers corresponding to the *currently selected* indices
        current_ras = full_ras[ibins_ra]
        current_decs = full_decs[ibins_dec]

        # Create a 2D boolean mask for the current RA/Dec subspace
        spatial_sel_mask = np.ones((len(current_ras), len(current_decs)), dtype=bool)

        # Apply inclusion circles (must be within *any* selection circle)
        if self._selectors["circle_sel"]:
            sel_include = np.zeros_like(spatial_sel_mask)
            for circle in self._selectors["circle_sel"]:
                sel_include = sel_include | (
                    util.umath.distance(current_ras[:, None], current_decs[None, :], circle[0], circle[1])
                    <= circle[2]
                )
            spatial_sel_mask = spatial_sel_mask & sel_include

        # Apply exclusion circles (must be outside *all* deletion circles)
        for circle in self._selectors["circle_del"]:
            spatial_sel_mask = spatial_sel_mask & (
                util.umath.distance(current_ras[:, None], current_decs[None, :], circle[0], circle[1])
                > circle[2]
            )

        # Find the minimal rectangular slice containing the selected spatial region
        slice_ra, slice_dec = util.umath.nonzero_slice(spatial_sel_mask)
        logger.debug(f"Spatial selection resulted in RA slice: {slice_ra}, Dec slice: {slice_dec}")

        # Update the RA/Dec indices to reflect the spatial slicing
        # ibins now holds the final indices *relative to the full grid* for loading
        final_ibins_ra = ibins_ra[slice_ra]
        final_ibins_dec = ibins_dec[slice_dec]
        ibins = [ibins_ergest, final_ibins_ra, final_ibins_dec]

        # --- Load Data from ROOT File ---
        # Calculate the shape of the data to be loaded based on final indices
        shape_to_load = (
            len(ibins[0]), # Number of energy bins
            len(ibins[1]), # Number of RA bins in the slice
            len(ibins[2]), # Number of Dec bins in the slice
        )
        logger.debug(f"Shape of data to load/create: {shape_to_load}")

        # Initialize arrays (using numpy first, convert later if needed)
        hnd_on_np = np.empty(shape_to_load, dtype=float)
        hnd_bk_np = np.empty_like(hnd_on_np)
        # Start with all bins in the loaded slice as potentially valid
        hnd_valid_np=np.repeat(spatial_sel_mask[slice_ra, slice_dec][None,:,:],len(ibins[0]),axis=0)  # This is a boolean mask
        #hnd_valid_np = np.ones_like(hnd_on_np, dtype=bool)

        # Load histograms from the ROOT file
        data_file = os.path.join(self._path, "data.root")
        try:
            with uproot.open(data_file) as fin:
                for i, iergest_idx in enumerate(ibins[0]): # Iterate through selected energy bin *indices*
                    # Construct histogram names
                    hon_name = f"hon_{iergest_idx}"
                    hbkg_name = f"hbkg_{iergest_idx}"

                    # Check if histograms exist before accessing
                    if hon_name not in fin:
                        raise KeyError(f"Histogram '{hon_name}' not found in {data_file}")
                    if hbkg_name not in fin:
                        raise KeyError(f"Histogram '{hbkg_name}' not found in {data_file}")

                    # Read the required slice from the histograms
                    # uproot TH2::values() returns full 2D array, slice it with numpy slicing
                    hnd_on_np[i] = fin[hon_name].values()[slice_ra, slice_dec]
                    hnd_bk_np[i] = fin[hbkg_name].values()[slice_ra, slice_dec]

        except FileNotFoundError:
            logger.error(f"Data file not found during data loading: {data_file}")
            raise
        except KeyError as e:
            logger.error(f"Missing histogram in {data_file}: {e}")
            raise
        except Exception as e:
            logger.error(f"Error reading data from {data_file}: {e}")
            raise

        # --- Apply Functional Selector and Final Masking ---
       

        # Apply functional selector if provided
        if self._selectors["func_sel"] is not None:
            
            # Get centers corresponding to the *loaded* slice
            loaded_ras = full_ras[final_ibins_ra]
            loaded_decs = full_decs[final_ibins_dec]
            
            # The function needs energy index, RA, Dec. Broadcast arrays for evaluation.
            func_sel_mask = self._selectors["func_sel"](
                ibins[0][:, None, None],    # Energy indices (Nerg, 1, 1)
                loaded_ras[None, :, None],  # RA centers (1, Nra, 1)
                loaded_decs[None, None, :]  # Dec centers (1, 1, Ndec)
            )
            # Ensure the returned mask has the correct shape
            shape= (len(ibins[0]), len(loaded_ras), len(loaded_decs))  # Shape to match loaded data
            
            if func_sel_mask.shape != shape:
                raise ValueError(f"Selector function returned mask with incorrect shape {func_sel_mask.shape}, expected {shape}")
            hnd_valid_np = hnd_valid_np & func_sel_mask # Combine with existing validity
            

        # Re-apply spatial mask (necessary if func_sel was used, ensures consistency)
        # This mask is relative to the *loaded* slice now
        # spatial_mask_loaded = spatial_sel_mask[slice_ra, slice_dec]
        # hnd_valid_np = hnd_valid_np & spatial_mask_loaded[None, :, :] # Broadcast to (Nerg, Nra, Ndec)

        # --- Convert to Target Backend and Store ---
        if self._backend == "torch":
            if not _torch_available:
                raise RuntimeError(
                    "Torch backend selected or required, but torch is not available."
                )
            try:
                # Move arrays to the specified torch device
                self._hnd_valid = torch.as_tensor(hnd_valid_np, device=self._device)
                self._hnd_on = torch.as_tensor(hnd_on_np, device=self._device)
                self._hnd_bk = torch.as_tensor(hnd_bk_np, device=self._device)
                # Calculate background error (assuming Poisson error for background counts scaled by alpha)
                # bk_err^2 = alpha^2 * N_bk_equivalent = alpha^2 * (N_bk_obs / alpha) = alpha * N_bk_obs
                # Ensure alpha_bk is float
                alpha_bk = float(self._config.get("alpha_bk", 0.0))
                self._hnd_bk_err2 = alpha_bk * self._hnd_bk
                # Convert bin indices as well
                self._ibins = [torch.as_tensor(item, device=self._device, dtype=torch.long) for item in ibins]
            except Exception as e:
                logger.error(f"Error converting data to torch backend: {e}")
                raise
        else: # Default to numpy or specified autoray backend
            # Use autoray's asarray to handle numpy or other potential backends
            self._hnd_valid = anp.asarray(hnd_valid_np, like=self._backend)
            self._hnd_on = anp.asarray(hnd_on_np, like=self._backend)
            self._hnd_bk = anp.asarray(hnd_bk_np, like=self._backend)
            alpha_bk = float(self._config.get("alpha_bk", 0.0))
            self._hnd_bk_err2 = alpha_bk * self._hnd_bk
            # Convert bin indices
            self._ibins = [anp.asarray(item, like=self._backend) for item in ibins]

        # --- Final Compression and State Update ---
        # Apply compression based on the final validity mask
        self._compress() # This modifies _hnd_*, _ibins in place

        # Mark data as loaded and selectors as processed
        self._is_selected = True
        self._is_include_changed = False
        logger.debug("Data loading and selection complete.")

    @classmethod
    def from_dataset(cls: Type[T], path: str) -> T:
        """
        Class method to create a data_hu instance from a dataset path.

        Provides a standard way to instantiate the class, potentially
        allowing for future extensions or alternative loading mechanisms.

        Args:
            path: The path to the dataset directory.

        Returns:
            A new instance of data_hu initialized with the given path.
        """
        # Currently just calls the constructor, acts as a factory method.
        return cls(path)

    # --- Properties for Configuration Access ---
    @property
    def config_nergest(self) -> Optional[int]:
        """Gets the total number of energy bins found in the dataset configuration."""
        # Config is loaded at init, so no need to call _load_data
        return self._config_nergest

    @property
    def config_nbin_ra(self) -> Optional[int]:
        """Gets the total number of Right Ascension bins found in the dataset configuration."""
        # Config is loaded at init
        return self._config_nbin_ra

    @property
    def config_nbin_dec(self) -> Optional[int]:
        """Gets the total number of Declination bins found in the dataset configuration."""
        # Config is loaded at init
        return self._config_nbin_dec

    # --- Properties for Data Access (trigger _load_data if needed) ---
    @property
    def hnd_on(self) -> NDArray:
        """
        Gets the 'on' counts histogram array for the selected bins.

        Triggers data loading (`_load_data`) if the data corresponding to the
        current selectors has not been loaded yet or if selectors have changed.

        Returns:
            The array of 'on' counts (Nerg, Nra_sel, Ndec_sel).

        Raises:
            RuntimeError: If data loading fails or the array is not populated.
        """
        self._load_data() # Ensure data is loaded/selected
        if self._hnd_on is None:
            # This should ideally not happen if _load_data runs correctly
            raise RuntimeError("Data loading failed or 'on' counts array (_hnd_on) is None.")
        return self._hnd_on

    @property
    def hnd_bk(self) -> NDArray:
        """
        Gets the background counts histogram array for the selected bins.

        Triggers data loading (`_load_data`) if necessary.

        Returns:
            The array of background counts (Nerg, Nra_sel, Ndec_sel).

        Raises:
            RuntimeError: If data loading fails or the array is not populated.
        """
        self._load_data()
        if self._hnd_bk is None:
            raise RuntimeError("Data loading failed or background counts array (_hnd_bk) is None.")
        return self._hnd_bk

    @property
    def hnd_valid(self) -> Union[NDArray, Any]:
        """
        Gets the validity mask array indicating which bins passed all selections.

        Triggers data loading (`_load_data`) if necessary. The mask reflects
        spatial, energy, and functional selections. Ellipsis (...) might be
        returned initially before any selection/loading if used as a sentinel.

        Returns:
            The boolean validity mask array (Nerg, Nra_sel, Ndec_sel) or Ellipsis.

        Raises:
            RuntimeError: If data loading fails and the mask is None (unexpected).
        """
        self._load_data()
        # Check for None explicitly, Ellipsis is a valid state before full loading/selection
        if self._hnd_valid is None:
            raise RuntimeError("Data loading failed or validity mask (_hnd_valid) is None.")
        return self._hnd_valid

    @property
    def hnd_bk_err2(self) -> NDArray:
        """
        Gets the squared error of the background counts for the selected bins.

        Triggers data loading (`_load_data`) if necessary. Calculated as alpha * hnd_bk.

        Returns:
            The array of squared background errors (Nerg, Nra_sel, Ndec_sel).

        Raises:
            RuntimeError: If data loading fails or the array is not populated.
        """
        self._load_data()
        if self._hnd_bk_err2 is None:
            raise RuntimeError("Data loading failed or background error array (_hnd_bk_err2) is None.")
        return self._hnd_bk_err2

    # --- Properties for Bin Edges/Centers (derived from loaded data/config) ---
    @property
    def edge_ra(self) -> NDArray:
        """
        Calculates and returns the Right Ascension bin edges for the currently loaded data slice.

        Assumes the full RA range is [0, 2*pi]. Returns edges corresponding to the
        RA bins present after selection and loading.

        Returns:
            Array of RA bin edges (Nra_sel + 1). Returns an empty array if no RA bins are selected.

        Raises:
            RuntimeError: If data/configuration is not loaded sufficiently.
        """
        self._load_data()  # Ensure _ibins and config are loaded/updated
        if self._ibins is None or len(self._ibins) < 3 or self._config_nbin_ra is None:
            raise RuntimeError("Data or configuration not loaded properly to calculate RA edges.")

        index_ra = self._ibins[1]  # RA bin indices currently loaded (after compression)
        if len(index_ra) == 0:
            # Return empty array with correct backend/device if no bins selected
            return anp.array([], like=self._backend, device=self._device)

        # Generate full edges using the target backend
        full_edges = anp.linspace(
            0.0,
            2 * np.pi,
            self._config_nbin_ra + 1,
            like=self._backend,
            device=self._device,
        )

        # Determine the start and end indices in the full_edges array
        # Need to handle potential non-contiguous indices if _compress did something complex,
        # but assuming _compress keeps them contiguous or _ibins[1] reflects the final state.
        # Get the min and max *original* index from the loaded indices.
        # Use autoray functions for min/max if available, fallback to numpy conversion if needed.
        try:
            # Try direct autoray min/max
            start_idx = anp.min(index_ra)
            end_idx = anp.max(index_ra) + 1 # Add 1 because index is for bin, edge needs one more
        except (AttributeError, TypeError):
            # Fallback if backend doesn't support min/max directly or needs conversion
            index_ra_np = autoray.to_numpy(index_ra)
            start_idx = np.min(index_ra_np)
            end_idx = np.max(index_ra_np) + 1

        # Extract the relevant edges. Need +1 on end_idx for slicing edges.
        return copy.deepcopy(full_edges[start_idx : end_idx + 1])

    @property
    def edge_dec(self) -> NDArray:
        """
        Calculates and returns the Declination bin edges for the currently loaded data slice.

        Assumes the full Dec range is [-pi/2, pi/2]. Returns edges corresponding to the
        Dec bins present after selection and loading.

        Returns:
            Array of Dec bin edges (Ndec_sel + 1). Returns an empty array if no Dec bins are selected.

        Raises:
            RuntimeError: If data/configuration is not loaded sufficiently.
        """
        self._load_data()  # Ensure _ibins and config are loaded/updated
        if self._ibins is None or len(self._ibins) < 3 or self._config_nbin_dec is None:
            raise RuntimeError("Data or configuration not loaded properly to calculate Dec edges.")

        index_dec = self._ibins[2]  # Dec bin indices currently loaded
        if len(index_dec) == 0:
            return anp.array([], like=self._backend, device=self._device)

        # Generate full edges using the target backend
        full_edges = anp.linspace(
            -np.pi / 2,
            np.pi / 2,
            self._config_nbin_dec + 1,
            like=self._backend,
            device=self._device,
        )

        # Determine the start and end indices in the full_edges array
        try:
            start_idx = anp.min(index_dec)
            end_idx = anp.max(index_dec) + 1
        except (AttributeError, TypeError):
            index_dec_np = autoray.to_numpy(index_dec)
            start_idx = np.min(index_dec_np)
            end_idx = np.max(index_dec_np) + 1

        # Extract the relevant edges. Need +1 on end_idx for slicing edges.
        return copy.deepcopy(full_edges[start_idx : end_idx + 1])

    @property
    def center_ra(self) -> NDArray:
        """Calculates and returns the Right Ascension bin centers for the loaded slice."""
        edges = self.edge_ra
        if len(edges) < 2: return anp.array([], like=self._backend, device=self._device)
        return (edges[:-1] + edges[1:]) / 2

    @property
    def center_dec(self) -> NDArray:
        """Calculates and returns the Declination bin centers for the loaded slice."""
        edges = self.edge_dec
        if len(edges) < 2: return anp.array([], like=self._backend, device=self._device) # Corrected like() usage
        return (edges[:-1] + edges[1:]) / 2

    @property
    def iergests(self) -> NDArray:
        """Gets the energy bin indices currently loaded (after selection)."""
        self._load_data()  # Ensure _ibins is loaded/updated
        if self._ibins is None or not self._ibins: # Check if list is empty or None
            # This case should ideally be handled within _load_data, but check here too
            raise RuntimeError("Energy bin indices (_ibins) are not initialized or empty.")
        # Return a copy to prevent external modification
        return copy.deepcopy(self._ibins[0])

    def _compress(self) -> "data_hu":
        return super()._compress()
    
        # """
        # Compresses the data arrays by removing bins where the validity mask is False.

        # Modifies `_hnd_on`, `_hnd_bk`, `_hnd_bk_err2`, `_hnd_valid`, and `_ibins`
        # in place to only include data from valid bins. This is typically called
        # at the end of `_load_data`.

        # Returns:
        #     The instance itself (self) after modification.
        # """
        # if self._hnd_valid is ... or self._hnd_valid is None:
        #     # No validity mask applied yet or loading failed
        #     logger.debug("Skipping compression: No validity mask available.")
        #     return self

        # # Find indices where the mask is True across all energy bins (or per bin?)
        # # Current implementation seems to compress based on the mask directly.
        # # Let's assume we want to keep bins valid in *any* energy bin for spatial dims,
        # # and keep energy bins if they have *any* valid spatial bin.

        # # Check if any bins are valid at all
        # if not anp.any(self._hnd_valid):
        #     logger.warning("No valid bins found after selection. Data arrays will be empty.")
        #     empty_shape_erg = (len(self._ibins[0]), 0, 0)
        #     empty_shape_spatial = (0,)
        #     self._hnd_on = anp.zeros(empty_shape_erg, like=self._backend, device=self._device)
        #     self._hnd_bk = anp.zeros_like(self._hnd_on)
        #     self._hnd_bk_err2 = anp.zeros_like(self._hnd_on)
        #     self._hnd_valid = anp.zeros_like(self._hnd_on, dtype=bool)
        #     self._ibins = [self._ibins[0], # Keep original energy indices? Or empty? Let's keep original for now.
        #                    anp.array(empty_shape_spatial, dtype=int, like=self._backend, device=self._device),
        #                    anp.array(empty_shape_spatial, dtype=int, like=self._backend, device=self._device)]
        #     return self

        # # --- Compress Spatial Dimensions ---
        # # Find RA/Dec indices that are valid in *at least one* energy bin
        # valid_ra_indices = anp.where(anp.any(self._hnd_valid, axis=(0, 2)))[0] # Valid if true for any erg, dec
        # valid_dec_indices = anp.where(anp.any(self._hnd_valid, axis=(0, 1)))[0] # Valid if true for any erg, ra

        # if len(valid_ra_indices) == 0 or len(valid_dec_indices) == 0:
        #      logger.warning("No valid spatial bins found after projecting validity. Data arrays will be empty.")
        #      # Handle empty case similar to above
        #      empty_shape_erg = (len(self._ibins[0]), 0, 0)
        #      empty_shape_spatial = (0,)
        #      self._hnd_on = anp.zeros(empty_shape_erg, like=self._backend, device=self._device) # Corrected like() usage
        #      self._hnd_bk = anp.zeros_like(self._hnd_on)
        #      self._hnd_bk_err2 = anp.zeros_like(self._hnd_on)
        #      self._hnd_valid = anp.zeros_like(self._hnd_on, dtype=bool)
        #      self._ibins = [self._ibins[0],
        #                     anp.array(empty_shape_spatial, dtype=int, like=self._backend, device=self._device), # Corrected like() usage
        #                     anp.array(empty_shape_spatial, dtype=int, like=self._backend, device=self._device)] # Corrected like() usage
        #      return self

        # # Apply spatial compression to data arrays
        # # Indexing might require conversion for some backends (e.g., torch needs LongTensor)
        # valid_ra_indices_t = anp.asarray(valid_ra_indices, dtype=int, like=self._backend, device=self._device)
        # valid_dec_indices_t = anp.asarray(valid_dec_indices, dtype=int, like=self._backend, device=self._device)

        # # Use advanced indexing (might be slow for large arrays)
        # # Slice along RA first, then Dec
        # self._hnd_on = self._hnd_on[:, valid_ra_indices_t, :]
        # self._hnd_on = self._hnd_on[:, :, valid_dec_indices_t]
        # self._hnd_bk = self._hnd_bk[:, valid_ra_indices_t, :]
        # self._hnd_bk = self._hnd_bk[:, :, valid_dec_indices_t]
        # self._hnd_bk_err2 = self._hnd_bk_err2[:, valid_ra_indices_t, :]
        # self._hnd_bk_err2 = self._hnd_bk_err2[:, :, valid_dec_indices_t]
        # self._hnd_valid = self._hnd_valid[:, valid_ra_indices_t, :]
        # self._hnd_valid = self._hnd_valid[:, :, valid_dec_indices_t]

        # # Update the stored RA/Dec *original* indices
        # self._ibins[1] = self._ibins[1][valid_ra_indices_t]
        # self._ibins[2] = self._ibins[2][valid_dec_indices_t]

        # # --- Compress Energy Dimension ---
        # # Find energy bins that have *at least one* valid spatial bin remaining
        # valid_erg_indices = anp.where(anp.any(self._hnd_valid, axis=(1, 2)))[0] # Valid if true for any ra, dec

        # if len(valid_erg_indices) == 0:
        #     logger.warning("No valid energy bins found after projecting validity. Data arrays will be empty.")
        #     # Handle empty case
        #     empty_shape_spatial = (len(self._ibins[1]), len(self._ibins[2]))
        #     empty_shape_erg = (0,) + empty_shape_spatial
        #     self._hnd_on = anp.zeros(empty_shape_erg, like=self._backend, device=self._device)
        #     self._hnd_bk = anp.zeros_like(self._hnd_on)
        #     self._hnd_bk_err2 = anp.zeros_like(self._hnd_on)
        #     self._hnd_valid = anp.zeros_like(self._hnd_on, dtype=bool)
        #     self._ibins = [anp.array([], dtype=int, like=self._backend, device=self._device),
        #                    self._ibins[1], self._ibins[2]]
        #     return self

        # # Apply energy compression
        # valid_erg_indices_t = anp.asarray(valid_erg_indices, dtype=int, like=self._backend, device=self._device)
        # self._hnd_on = self._hnd_on[valid_erg_indices_t, :, :]
        # self._hnd_bk = self._hnd_bk[valid_erg_indices_t, :, :]
        # self._hnd_bk_err2 = self._hnd_bk_err2[valid_erg_indices_t, :, :]
        # self._hnd_valid = self._hnd_valid[valid_erg_indices_t, :, :]

        # # Update stored energy indices
        # self._ibins[0] = self._ibins[0][valid_erg_indices_t]

        # logger.debug(f"Compression complete. Final shape: {self._hnd_on.shape}")
        # logger.debug(f"Final indices: Energy={len(self._ibins[0])}, RA={len(self._ibins[1])}, Dec={len(self._ibins[2])}")

        # return self

    # --- Selection Methods ---
    # Note: These methods modify selectors and trigger reload on next data access

    def add_circle_sel(self, ra0: float, dec0: float, dr: float) -> "data_hu":
        """
        Adds a circular region for data selection (inclusion).

        Bins whose centers fall within this circle will be included (along with
        other selection criteria). Coordinates and radius must be in radians.

        Args:
            ra0: Right Ascension of the circle center (radians).
            dec0: Declination of the circle center (radians).
            dr: Radius of the circle (radians).

        Returns:
            The instance itself (self).
        """
        self._selectors["circle_sel"].append((ra0, dec0, dr))
        self._is_selected = False # Mark data as needing reload
        self._is_include_changed = True
        logger.debug(f"Added selection circle: RA={ra0:.2f}, Dec={dec0:.2f}, R={dr:.2f}")
        return self

    def add_circle_del(self, ra0: float, dec0: float, dr: float) -> "data_hu":
        """
        Adds a circular region for data exclusion.

        Bins whose centers fall within this circle will be excluded.
        Coordinates and radius must be in radians.

        Args:
            ra0: Right Ascension of the circle center (radians).
            dec0: Declination of the circle center (radians).
            dr: Radius of the circle (radians).

        Returns:
            The instance itself (self).
        """
        self._selectors["circle_del"].append((ra0, dec0, dr))
        self._is_selected = False
        self._is_include_changed = True
        logger.debug(f"Added exclusion circle: RA={ra0:.2f}, Dec={dec0:.2f}, R={dr:.2f}")
        return self

    def set_iergest(self, iergest: Optional[List[int]]) -> "data_hu":
        """
        Sets the list of energy bin indices to select.

        If None, all energy bins will be selected (subject to other selections).

        Args:
            iergest: A list of integer indices for the desired energy bins,
                     or None to select all.

        Returns:
            The instance itself (self).
        """
        if iergest is not None and not isinstance(iergest, list):
            # Ensure it's a list if not None
            iergest = list(iergest)

        assert len(set(iergest)) == len(iergest), "Duplicate energy bin indices found in iergest."
        # Check if the selection actually changed
        if self._selectors["iergest_sel"] != iergest:
            self._selectors["iergest_sel"] = iergest
            self._is_selected = False
            self._is_include_changed = True
            logger.debug(f"Set energy bin selection: {iergest}")
        return self

    def set_func_sel(
        self, func: Optional[Callable[[NDArray, NDArray, NDArray], NDArray]]
    ) -> "data_hu":
        """
        Sets a custom function for bin selection.

        The function should accept three arguments:
        - iergest: 1D array of energy bin indices.
        - ras: 1D array of RA bin centers (radians).
        - decs: 1D array of Dec bin centers (radians).
        It must return a 3D boolean array with shape (Nerg, Nra, Ndec)
        indicating which bins to select (True) or reject (False).
        The input arrays correspond to the bins *before* functional selection
        but *after* energy/spatial selection.

        Args:
            func: The selection function, or None to disable functional selection.

        Returns:
            The instance itself (self).
        """
        if self._selectors["func_sel"] is not func: # Check if function object changed
            self._selectors["func_sel"] = func
            self._is_selected = False
            self._is_include_changed = True
            logger.debug(f"Set custom selection function: {func}")
        return self

    # --- Other Methods ---

    def to_backend(self, backend: str, device: Optional[Any] = None) -> "data_hu":
        """
        Converts the loaded data arrays to the specified numerical backend.

        Uses `autoray` to convert `_hnd_on`, `_hnd_bk`, `_hnd_bk_err2`, `_hnd_valid`,
        and `_ibins` to the target backend (e.g., 'torch', 'numpy').

        Args:
            backend: The name of the target backend (e.g., "torch", "numpy").
            device: The device for the backend (e.g., "cuda", "cpu" for torch).

        Returns:
            The instance itself (self) with data converted.
        """
        if self._backend == backend and self._device == device:
            logger.debug(f"Backend is already {backend} on device {device}.")
            return self # No change needed

        logger.debug(f"Converting data to backend: {backend}, device: {device}")
        self._backend = backend
        self._device = device

        # Ensure data is loaded before conversion
        self._load_data()

        # Convert arrays if they exist
        if self._hnd_on is not None:
            self._hnd_on = anp.asarray(self._hnd_on, like=backend, device=device)
        if self._hnd_bk is not None:
            self._hnd_bk = anp.asarray(self._hnd_bk, like=backend, device=device)
        if self._hnd_bk_err2 is not None:
            self._hnd_bk_err2 = anp.asarray(self._hnd_bk_err2, like=backend, device=device)
        if self._hnd_valid is not None and self._hnd_valid is not ...:
            self._hnd_valid = anp.asarray(self._hnd_valid, like=backend, device=device, dtype=bool) # Ensure boolean type
        if self._ibins is not None:
            # Ensure indices are integer type (e.g., int64) for compatibility
            self._ibins = [anp.asarray(item, like=backend, device=device, dtype=int) for item in self._ibins]

        return self

    def __repr__(self) -> str:
        """
        Provides a string representation of the data_hu object.
        
        Returns:
            str: A string representation showing the object's name, loading status,
                 data shape (if loaded), and computational backend.
        """
        status = "loaded" if self._is_selected else "configured (data not loaded)"
        shape_str = f"shape={self.hnd_on.shape}" if self._is_selected and self._hnd_on is not None else "shape=N/A"
        backend_str = f"backend={self._backend or 'default(numpy)'}"
        return f"<data_hu(name='{self._name}', status='{status}', {shape_str}, {backend_str})>"

    # TODO: Implement __getitem__ if needed for slicing/indexing the data object itself
    # def __getitem__(self, item):
    #     """ Allows indexing/slicing of the data object. """
    #     # This would require careful implementation to handle slicing across
    #     # energy, RA, Dec and potentially return a new data_hu object
    #     # or selected data arrays.
    #     raise NotImplementedError("__getitem__ is not yet implemented for data_hu")

    def __getitem__(self, indexes):
        self._compress()
        return super().__getitem__(indexes) 

    def get_center(self):
        return self.center_ra.mean().item(),self.center_dec.mean().item()
