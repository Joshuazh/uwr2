# -*- coding: utf-8 -*-
"""
Module for handling binned GRB (Gamma-Ray Burst) datasets (Energy vs. Time).

This module provides classes for selecting, loading, and processing GRB data,
including background estimation.

The module contains three main components:
1. `selector`: A class for selecting specific energy and time bins in GRB data
2. `bk_grb`: A helper class with static methods for background estimation
3. `data_grb`: The main class for loading and processing GRB data

Note:
    The data loading functionality within the `data_grb` class, specifically
    the `_load_data` method, is currently incomplete and marked as
    'not_finish'. It requires further implementation to fully load and process
    event data from ROOT files.

GRB (Gamma-Ray Burst) analysis typically involves time-resolved spectroscopy,
where data is binned in both energy and time dimensions to study the evolution
of the burst's spectral properties.
"""
import numpy as np
import os
import json
import scipy.ndimage
import uproot
import autoray.numpy as anp
from typing import Optional, List, Tuple, Union, Dict, Any, Callable, Type

from . import _core
from ..util import umath

import logging

logger = logging.getLogger(__name__)


class selector(
    _core.base_selector_binned
):
    """
    Selector class specifically for GRB data (energy and time bins).

    Inherits from `_core.base_selector_binned` and allows selection based on
    energy bin indices (`ibins_ergest`) and time bin indices (`ibins_sec`),
    as well as a custom selection function.

    This selector is designed to work with two-dimensional data where the first
    dimension represents energy bins and the second dimension represents time bins.
    It can be used to select specific regions of interest in the energy-time space
    for GRB analysis, such as focusing on particular energy ranges during specific
    time intervals of the burst.

    Attributes:
        _fun_sel (Optional[Callable]): A custom function for bin selection.
    """

    def __init__(
        self,
        ibins_ergest: Optional[np.ndarray] = None,
        ibins_sec: Optional[np.ndarray] = None,
    ) -> None:
        """
        Initializes the GRB selector.

        Args:
            ibins_ergest: Optional array of energy bin indices to select.
                          Passed to the base class.
            ibins_sec: Optional array of time bin indices (seconds) to select.
                       Passed to the base class.
        """
        # Initialize base class with energy and time bin indices
        super().__init__(ibins_ergest, ibins_sec)
        self._fun_sel: Optional[Callable] = None  # Initialize custom function selector

    def set_fun_sel(self, fun_sel: Callable[[np.ndarray, np.ndarray], bool]) -> None:
        """
        Sets a custom selection function.

        The provided function is used to determine which bins (based on their
        energy and time indices) should be selected.

        Args:
            fun_sel: A callable function that accepts two arguments:
                     - An array of energy bin indices.
                     - An array of time bin indices.
                     It should return a boolean array of the same shape, where
                     `True` indicates the bin should be selected.
                     Example signature: def fun(ibins_ergest, ibins_sec): -> bool_array
        """
        self._fun_sel = fun_sel


class bk_grb(object):
    """
    Helper class containing static methods for calculating background estimates
    for GRB analysis, specifically creating 2D histograms (Energy vs. Time).
    
    This class provides functionality for estimating background counts in GRB data
    by selecting events from an 'off-region' (spatially or temporally separated from
    the burst) and scaling them appropriately to represent the expected background
    in the 'on-region' (where the GRB is observed).
    
    The background estimation accounts for:
    - Spatial selection using circular regions
    - Time window selection
    - Solid angle scaling between on/off regions
    - Statistical error propagation
    - Optional time smoothing for narrow time bins
    
    These methods are essential for accurate signal extraction in GRB analysis,
    where the background must be carefully estimated and subtracted.
    """

    @staticmethod
    def get_h2d_from_data(
        data_evt_bk: Dict[str, np.ndarray],
        edge_ergest: np.ndarray,
        edge_sec: np.ndarray,
        ra0: float,
        dec0: float,
        dr: float,
        secmin_off: Optional[float] = None,
        secmax_off: Optional[float] = None,
        dr_off: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculates a 2D background histogram (energy vs. time) from background event data.

        This method selects background events from an 'off-region' defined by
        `dr_off`, `secmin_off`, and `secmax_off`. It then histograms these events
        using the provided energy and time bins.

        If the time bins (`edge_sec`) are narrower than a threshold, time smoothing
        is applied using convolution to reduce statistical fluctuations.

        The resulting background histogram is scaled based on the ratio of the
        solid angle of the 'on' region (`dr`) to the 'off' region (`dr_off`).

        Args:
            data_evt_bk: Dictionary containing background event data arrays.
                         Required keys: "ra", "dec", "ergest", "sec", "weight".
                         Units should be consistent (e.g., ra/dec/dr in radians).
            edge_ergest: Bin edges for the energy axis (e.g., log10(E/TeV)).
            edge_sec: Bin edges for the time axis (seconds).
            ra0: Right Ascension center of the 'on' region (radians).
            dec0: Declination center of the 'on' region (radians).
            dr: Radius of the 'on' region (radians). Used for solid angle scaling.
            secmin_off: Minimum time for the 'off' region selection (seconds).
                        Defaults to the minimum value in `edge_sec`.
            secmax_off: Maximum time for the 'off' region selection (seconds).
                        Defaults to the maximum value in `edge_sec`.
            dr_off: Radius of the 'off' region used for background estimation (radians).
                    Defaults to `dr`. It's recommended `dr_off > dr`.

        Returns:
            A tuple containing:
            - h2d_bk (np.ndarray): The estimated 2D background histogram (counts).
                                   Shape: (len(edge_ergest)-1, len(edge_sec)-1).
            - h2d_bk_err (np.ndarray): The estimated statistical error on the
                                       background histogram (sqrt(sum(weights^2))).
                                       Shape is the same as `h2d_bk`.

        Raises:
            ValueError: If `data_evt_bk` is missing required keys.
            RuntimeError: If calculation encounters issues like zero solid angle.
        """
        # --- Input Validation and Defaults ---
        required_keys = {"ra", "dec", "ergest", "sec", "weight"}
        if not required_keys.issubset(data_evt_bk.keys()):
            raise ValueError(
                f"data_evt_bk dictionary missing required keys: {required_keys - set(data_evt_bk.keys())}"
            )

        data_evt_bk = data_evt_bk.copy()  # Work on a copy to avoid modifying original

        # Set defaults for off-region time and radius if not provided
        secmin_off = secmin_off if secmin_off is not None else edge_sec[0]
        secmax_off = secmax_off if secmax_off is not None else edge_sec[-1]
        dr_off = dr_off if dr_off is not None else dr
        # Optional: Add warning or adjustment if dr_off is not larger than dr
        # if dr_off <= dr:
        #     logger.warning(f"dr_off ({dr_off}) <= dr ({dr}). Background estimation might be biased.")

        # --- Event Selection (Off-Region) ---
        # Calculate angular distance of background events from the 'on' region center
        drs = umath.distance(data_evt_bk["ra"], data_evt_bk["dec"], ra0, dec0)
        # Select events within the off-region radius and time window
        sel = (
            (drs < dr_off)
            & (data_evt_bk["sec"] >= secmin_off)
            & (data_evt_bk["sec"] < secmax_off)
        )

        ergests = data_evt_bk["ergest"][sel]
        secs = data_evt_bk["sec"][sel]
        ws = data_evt_bk["weight"][sel]
        del data_evt_bk, drs, sel  # Free memory

        # Handle case with no background events found
        if len(ergests) == 0:
            logger.warning(
                "No background events found within the specified off-region "
                f"(dr_off={dr_off:.3f} rad, sec=[{secmin_off:.1f}, {secmax_off:.1f}])."
            )
            shape = (len(edge_ergest) - 1, len(edge_sec) - 1)
            return np.zeros(shape), np.zeros(shape) # Return zero background and error

        # --- Solid Angle Scaling Factor ---
        # Clip angles to valid range [0, pi] for np.cos
        dr_clipped = np.clip(dr, 0, np.pi)
        dr_off_clipped = np.clip(dr_off, 0, np.pi)
        # Calculate solid angles: Omega = 2 * pi * (1 - cos(theta))
        angle_solid = 2 * np.pi * (1 - np.cos(dr_clipped))
        angle_solid_off = 2 * np.pi * (1 - np.cos(dr_off_clipped))

        # Check for invalid off-region solid angle
        if angle_solid_off <= 1e-9: # Use a small tolerance instead of == 0
            logger.error(
                f"Off-region solid angle is effectively zero (dr_off={dr_off:.3f} rad). "
                "Cannot scale background. Check dr_off value."
            )
            shape = (len(edge_ergest) - 1, len(edge_sec) - 1)
            # Return zeros or raise an error depending on desired behavior
            return np.zeros(shape), np.zeros(shape)
            # raise RuntimeError("Off-region solid angle is zero, cannot scale background.")

        scaling_factor = angle_solid / angle_solid_off
        logger.debug(f"Background scaling factor (Omega_on / Omega_off): {scaling_factor:.4f}")

        # --- Time Smoothing Check ---
        min_time_bin_width = np.min(np.diff(edge_sec))
        # Threshold for applying smoothing (can be adjusted)
        smoothing_threshold = 200 # seconds
        needs_smoothing = min_time_bin_width < smoothing_threshold
        logger.debug(f"Min time bin width: {min_time_bin_width:.2f}s. Needs smoothing: {needs_smoothing}")

        # --- Histogramming and Optional Smoothing ---
        if not needs_smoothing:
            # Case 1: No smoothing needed (wide time bins)
            logger.debug("Calculating background histogram directly (no time smoothing).")
            # Calculate weighted counts histogram
            h2d_bk, _, _ = np.histogram2d(
                ergests, secs, bins=[edge_ergest, edge_sec], weights=ws, density=False
            )
            # Calculate histogram of weights squared for error estimation
            h2d_bk_w2, _, _ = np.histogram2d(
                ergests,
                secs,
                bins=[edge_ergest, edge_sec],
                weights=ws**2,
                density=False,
            )
            # Error is sqrt of sum of weights squared
            h2d_bk_err = np.sqrt(h2d_bk_w2)
        else:
            # Case 2: Time smoothing required (narrow time bins)
            logger.debug("Applying time smoothing to background estimation.")
            sec_last_off = secmax_off - secmin_off # Duration of the off-time window
            # Determine number of fine bins for intermediate histogramming
            target_fine_bin_width = 20 # seconds (can be adjusted)
            n_fine_bins = max(
                int(np.ceil(sec_last_off / target_fine_bin_width)), 1
            ) # Ensure at least 1 bin
            edge_sec_fine = np.linspace(
                secmin_off, secmax_off, n_fine_bins + 1, endpoint=True
            )
            width_sec_fine = (secmax_off - secmin_off) / n_fine_bins
            logger.debug(f"Using {n_fine_bins} fine time bins (width ~{width_sec_fine:.2f}s) for smoothing.")

            if width_sec_fine <= 1e-9:
                logger.error(
                    "Fine time bin width is zero or negative. Cannot calculate density for smoothing."
                )
                shape = (len(edge_ergest) - 1, len(edge_sec) - 1)
                return np.zeros(shape), np.zeros(shape)

            # Create 2D histogram with fine time bins
            h2d_fine, _, _ = np.histogram2d(
                ergests,
                secs,
                bins=[edge_ergest, edge_sec_fine],
                weights=ws,
                density=False,
            )
            # Create histogram of weights squared with fine time bins
            h2d_fine_w2, _, _ = np.histogram2d(
                ergests,
                secs,
                bins=[edge_ergest, edge_sec_fine],
                weights=ws**2,
                density=False,
            )

            # Calculate event density (counts per second) in fine bins
            h2d_density_fine = h2d_fine / width_sec_fine

            # Define smoothing window (e.g., running average)
            # Size should ideally be odd. Make configurable?
            n_window_smooth = 21 # Number of fine bins in the smoothing window
            if n_window_smooth > n_fine_bins:
                logger.warning(
                    f"Smoothing window ({n_window_smooth}) larger than number of fine bins ({n_fine_bins}). "
                    f"Adjusting window size to {n_fine_bins} (or {n_fine_bins-1} if even)."
                )
                # Adjust window size to be at most n_fine_bins and preferably odd
                n_window_smooth = (
                    n_fine_bins if n_fine_bins % 2 != 0 else max(n_fine_bins - 1, 1)
                )

            # Apply 1D convolution along the time axis (axis=1) to smooth the density
            # Mode 'nearest' handles edges by repeating edge values
            window_smooth = np.ones(n_window_smooth) / n_window_smooth # Normalized window for mean
            h2d_density_smooth = scipy.ndimage.convolve1d(
                h2d_density_fine, window_smooth, axis=1, mode="nearest"
            )

            # --- Error Estimation for Smoothed Background ---
            # Estimating the error on the smoothed background is non-trivial.
            # A common approximation is to smooth the sum of weights squared (W^2)
            # and then take the square root, scaled appropriately.
            # This assumes errors are somewhat averaged by the smoothing.
            # Error = sqrt( Smoothed(Sum(W_i^2)) ) / N_window
            # We smooth Sum(W^2) using a non-normalized window (sum, not average)
            # then divide by N_window later when calculating density error.

            window_sum_smooth = np.ones(n_window_smooth) # Window for summing W^2
            h2d_w2_smooth = scipy.ndimage.convolve1d(
                h2d_fine_w2, window_sum_smooth, axis=1, mode="nearest"
            )

            # Error on the smoothed *density* in the fine bins
            # StdDev(mean density) = sqrt(Sum(W^2)_smoothed / N_window^2) / width_fine
            #                      = sqrt(h2d_w2_smooth) / (n_window_smooth * width_sec_fine)
            h2d_density_smooth_err = np.sqrt(h2d_w2_smooth) / (
                n_window_smooth * width_sec_fine
            )

            # --- Rebin Smoothed Density and Error to Original Time Bins ---
            # We sample the smoothed density/error at the center of the original bins.
            h2d_bk = np.empty(shape=(len(edge_ergest) - 1, len(edge_sec) - 1))
            h2d_bk_err = np.empty_like(h2d_bk)

            original_bin_widths = np.diff(edge_sec)
            original_bin_centers = edge_sec[:-1] + original_bin_widths / 2

            # Find which fine bin each original center falls into
            # Use searchsorted on the fine bin edges
            fine_bin_indices = (
                np.searchsorted(edge_sec_fine, original_bin_centers, side="right") - 1
            )
            # Clip indices to ensure they are within the valid range [0, n_fine_bins-1]
            fine_bin_indices = np.clip(fine_bin_indices, 0, n_fine_bins - 1)

            # Iterate over energy bins
            for i in range(len(edge_ergest) - 1):
                # Get the smoothed density and its error from the fine bins corresponding
                # to the centers of the original time bins.
                sampled_density = h2d_density_smooth[i, fine_bin_indices]
                sampled_density_err = h2d_density_smooth_err[i, fine_bin_indices]

                # Multiply density by original bin width to get estimated counts in original bins
                h2d_bk[i] = sampled_density * original_bin_widths
                # Multiply density error by original bin width to get error on counts
                h2d_bk_err[i] = sampled_density_err * original_bin_widths

        # --- Final Scaling ---
        # Apply the solid angle scaling factor to both background and error
        h2d_bk *= scaling_factor
        h2d_bk_err *= scaling_factor

        return h2d_bk, h2d_bk_err


class data_grb(_core.base_data_binned):
    """
    Represents binned GRB (Gamma-Ray Burst) data (Energy vs. Time).

    This class is designed to load GRB event data (from ROOT files) and
    configuration (from JSON files) associated with a specific GRB dataset
    directory. It handles binning the data into energy and time bins and
    calculating background estimates.

    It inherits from `_core.base_data_binned` and provides properties to access
    the binned 'on' counts, background counts, errors, and bin definitions.

    GRB analysis typically involves:
    1. Loading event data from detector observations
    2. Defining energy and time bins appropriate for the analysis
    3. Applying spatial selections to isolate the GRB signal
    4. Estimating background using off-source regions or time windows
    5. Creating 2D histograms (Energy vs. Time) for both signal and background
    6. Analyzing the spectral evolution of the burst over time

    Note:
        The core data loading logic in the `_load_data` method is currently
        **incomplete**. It outlines the required steps but does not fully
        implement reading from ROOT files, applying selections, and performing
        the binning. The class name suffix `_not_finish` reflects this status.

    Attributes:
        _path (str): Absolute path to the dataset directory.
        _name (str): Name of the dataset, derived from the path.
        _config (Dict[str, Any]): Dictionary holding loaded configuration.
        _selectors (Dict[str, Any]): Dictionary storing selection criteria
            (bin edges, spatial cuts, custom functions).
        _is_selected (bool): Flag indicating if data matching current selectors
                             has been loaded.
        _is_include_changed (bool): Flag indicating if selectors have changed
                                    since the last data load.
        _detector (str): Name of the detector (currently hardcoded, should
                         ideally be loaded from config).
        _hnd_on (Optional[anp.ndarray]): Binned 'on' counts (Energy vs Time).
        _hnd_bk (Optional[anp.ndarray]): Binned background estimate.
        _hnd_valid (Union[anp.ndarray, Ellipsis.__class__, None]): Mask indicating
            valid bins.
        _hnd_bk_err2 (Optional[anp.ndarray]): Squared error on the background estimate.
        _ibins (Optional[List[anp.ndarray]]): List containing arrays of actual
            bin indices used [energy_bins, time_bins].
    """

    def __init__(self, path: str) -> None:
        """
        Initializes the data_grb object by setting the path and loading config.

        Args:
            path: Path to the dataset directory. This directory is expected
                  to contain 'config.json' and 'data.root' (potentially
                  'grbinfo.json' as well).
        """
        super().__init__()
        self._path: str = os.path.abspath(path)
        # Generate a name based on the directory name
        self._name: str = (
            f"data_grb_{os.path.basename(self._path)}"
        )
        logger.info(f"Initializing GRB dataset object for path: {self._path}")

        # Configuration loaded by _load_config
        self._config: Dict[str, Any] = {}

        # Selectors define how data is filtered and binned during _load_data
        self._selectors: Dict[str, Any] = {
            "circle_sel": [],  # List[Tuple[float, float, float]] -> [ra0, dec0, dr] (Keep events inside)
            "circle_del": [],  # List[Tuple[float, float, float]] -> [ra0, dec0, dr] (Remove events inside)
            "edge_ergest": None,  # Optional[np.ndarray] or int (number of bins)
            "edge_sec": None,  # Optional[np.ndarray] or int (number of bins)
            "func_sel": None,  # Optional[Callable] for custom event selection
        }
        self._is_selected: bool = False  # Data matching selectors is loaded?
        self._is_include_changed: bool = True  # Selectors changed since last load?

        # TODO: Load detector name from config if available
        self._detector: str = "wcda" # Default or placeholder

        # Data arrays (populated by _load_data)
        self._hnd_on: Optional[anp.ndarray] = None
        self._hnd_bk: Optional[anp.ndarray] = None
        # Validity mask: Ellipsis means all bins are valid by default
        self._hnd_valid: Union[anp.ndarray, Ellipsis.__class__, None] = Ellipsis
        self._hnd_bk_err2: Optional[anp.ndarray] = None # Store squared error
        self._ibins: Optional[List[anp.ndarray]] = None  # Actual bin indices used

        # Load configuration files upon initialization
        self._load_config()

    @classmethod
    def from_dataset(cls: Type["data_grb"], path: str) -> "data_grb":
        """
        Class method to create a data_grb instance from a dataset path.

        This is simply a wrapper around the constructor for potentially
        cleaner instantiation syntax.

        Args:
            path: The path to the dataset directory.

        Returns:
            A new instance of data_grb.
        """
        return cls(path)

    def _load_config(self) -> None:
        """
        Loads configuration from 'config.json' and 'data.root' header.

        Reads basic configuration from `config.json` and attempts to read
        metadata (like MJD range, source coordinates, energy range) from the
        'header' TTree within `data.root`. Also looks for an optional
        `grbinfo.json`.
        """
        logger.info(f"Loading configuration for GRB dataset from: {self._path}")
        config = {}

        # 1. Load from config.json (primary configuration)
        infile_json = os.path.join(self._path, "config.json")
        try:
            with open(infile_json) as fin:
                config = json.load(fin)
            logger.debug(f"Loaded base config from {infile_json}: {config.keys()}")
        except FileNotFoundError:
            logger.warning(f"Configuration file 'config.json' not found at {infile_json}")
        except json.JSONDecodeError:
            logger.error(f"Error decoding JSON from {infile_json}. File might be corrupted.")
        except Exception as e:
            logger.error(f"Unexpected error reading {infile_json}: {e}")

        # 2. Load header info from data.root (metadata)
        infile_root = os.path.join(self._path, "data.root")
        try:
            with uproot.open(infile_root) as fin:
                if "header" in fin:
                    header = fin["header"]
                    logger.debug(f"Found 'header' tree in {infile_root}. Reading metadata...")
                    # Safely read arrays, providing None if keys are missing
                    # Assumes header values are single-element arrays
                    config["mjdbegin"] = header["mjdbegin"].array(library="np")[0] if "mjdbegin" in header else None
                    config["mjdend"] = header["mjdend"].array(library="np")[0] if "mjdend" in header else None
                    config["mjd0"] = header["mjd0"].array(library="np")[0] if "mjd0" in header else None
                    config["ra0"] = header["ra0"].array(library="np")[0] if "ra0" in header else None
                    config["dec0"] = header["dec0"].array(library="np")[0] if "dec0" in header else None
                    config["dr"] = header["dr"].array(library="np")[0] if "dr" in header else None
                    config["ergestmin"] = header["ergestmin"].array(library="np")[0] if "ergestmin" in header else None
                    config["ergestmax"] = header["ergestmax"].array(library="np")[0] if "ergestmax" in header else None
                    logger.debug(f"Loaded header keys: {[k for k in config if k in header.keys()]}")
                else:
                    logger.warning(f"'header' tree not found in {infile_root}. Cannot load metadata from ROOT file.")
        except FileNotFoundError:
            logger.warning(f"Data file 'data.root' not found at {infile_root}. Cannot load header metadata.")
        except Exception as e:
            # Catch potential uproot errors (e.g., invalid file format)
            logger.error(f"Error reading header from {infile_root}: {e}")

        # 3. Load optional grbinfo.json
        infile_grbinfo = os.path.join(self._path, "grbinfo.json")
        try:
            with open(infile_grbinfo) as fin:
                config["grbinfo"] = json.load(fin)
            logger.debug(f"Loaded additional GRB info from {infile_grbinfo}")
        except FileNotFoundError:
            # This file is optional, so just log info level
            logger.info(f"Optional 'grbinfo.json' not found at {infile_grbinfo}")
        except Exception as e:
            logger.error(f"Error reading {infile_grbinfo}: {e}")

        self._config = config
        # Update detector name if found in config
        if "detector" in config:
            self._detector = config["detector"]
            logger.debug(f"Detector set to '{self._detector}' from config.")

    def _load_data(self) -> None:
        """
        Loads GRB event data from 'data.root', applies selections, and bins it.

        *** This method is currently INCOMPLETE and requires implementation. ***

        The intended steps are:
        1.  Check if data is already loaded and selectors haven't changed.
        2.  Define Bin Edges: Determine `edge_ergest` and `edge_sec` based on
            `self._selectors` or default values (potentially from `self._config`).
            Handle cases where selectors provide the number of bins instead of edges.
        3.  Read Event Data: Open `data.root` using `uproot`. Read event data
            from relevant TTrees (e.g., 'wcdaevent_on', 'wcdaevent_bk').
            Define necessary aliases (e.g., 'sec' for time). Apply broad cuts first.
        4.  Apply Selections: Filter events based on spatial cuts (`circle_sel`,
            `circle_del`), energy/time range, and custom functions (`func_sel`)
            stored in `self._selectors`.
        5.  Bin 'On' Data: Create a 2D histogram (`np.histogram2d`) of selected
            'on' region events using the defined energy and time bins. Store the
            result in `self._hnd_on`.
        6.  Calculate Background ('Off' Data): Use the `bk_grb.get_h2d_from_data`
            static method. Provide the selected background events and appropriate
            parameters (bin edges, on/off region definitions - potentially from
            `self._config`). Store results in `self._hnd_bk` and `self._hnd_bk_err2`.
        7.  Determine Validity Mask: Create `self._hnd_valid` based on selections
            or other criteria (e.g., exposure time per bin, if available).
        8.  Store Bin Information: Record the actual bin edges or indices used
            in `self._ibins`.
        9.  Convert to Target Backend: Use `autoray.numpy.asarray` to potentially
            move arrays to GPU if configured.
        10. Update State Flags: Set `self._is_selected = True` and
            `self._is_include_changed = False`.
        11. Compress Data: Call `self._compress()` if necessary.

        When fully implemented, this method will provide a complete pipeline for
        processing GRB data from raw event files to analysis-ready binned data,
        with appropriate background estimation and error calculation.

        Currently, this method only logs a warning and prevents properties from
        returning None without raising an error by providing placeholder data.
        """
        # Check if data is already loaded and selectors are unchanged
        if self._is_selected and not self._is_include_changed:
            logger.debug(f"Data for {self._name} already loaded and selectors unchanged. Skipping reload.")
            return

        logger.info(f"Loading data for GRB dataset {self._name} (Implementation Pending)...")

        # --- Implementation Required ---
        # Steps 1-11 outlined in the docstring need to be implemented here.
        # Example structure:
        # try:
        #     # Step 2: Define bins (get from selectors or config)
        #     edge_e = self._selectors.get("edge_ergest", np.linspace(self._config['ergestmin'], self._config['ergestmax'], 11)) # Example default
        #     edge_t = self._selectors.get("edge_sec", np.linspace(0, self._config['mjdend'] - self._config['mjdbegin'], 21) * 86400) # Example default
        #
        #     # Step 3: Read ROOT file
        #     infile_root = os.path.join(self._path, "data.root")
        #     with uproot.open(infile_root) as fin:
        #         # Read on_events = fin["wcdaevent_on"].arrays(...)
        #         # Read bk_events = fin["wcdaevent_bk"].arrays(...)
        #
        #     # Step 4: Apply selections (spatial, time, energy, func_sel)
        #     # selected_on = apply_cuts(on_events, self._selectors)
        #     # selected_bk = apply_cuts(bk_events, self._selectors)
        #
        #     # Step 5: Bin 'On' data
        #     # self._hnd_on, _, _ = np.histogram2d(selected_on['ergest'], selected_on['sec'], bins=[edge_e, edge_t])
        #
        #     # Step 6: Calculate Background
        #     # bk_params = self._config.get("background_params", {}) # Get params like dr_off etc.
        #     # self._hnd_bk, bk_err = bk_grb.get_h2d_from_data(selected_bk, edge_e, edge_t, self._config['ra0'], self._config['dec0'], self._config['dr'], **bk_params)
        #     # self._hnd_bk_err2 = bk_err**2
        #
        #     # Step 7: Determine Validity Mask (e.g., all valid for now)
        #     # self._hnd_valid = Ellipsis
        #
        #     # Step 8: Store bin info
        #     # self._ibins = [np.arange(len(edge_e)-1), np.arange(len(edge_t)-1)] # Example
        #
        #     # Step 9: Convert to backend (if necessary)
        #     # self._hnd_on = anp.asarray(self._hnd_on)
        #     # ... etc ...
        #
        #     # Step 10: Update flags
        #     # self._is_selected = True
        #     # self._is_include_changed = False
        #
        #     # Step 11: Compress
        #     # self._compress()
        #
        # except FileNotFoundError:
        #      logger.error(f"Cannot load data: data.root not found at {infile_root}")
        #      # Reset state
        #      self._is_selected = False
        #      self._is_include_changed = True
        # except Exception as e:
        #      logger.error(f"Failed to load or process data for {self._name}: {e}")
        #      # Reset state
        #      self._is_selected = False
        #      self._is_include_changed = True
        #      # Optionally re-raise the error
        #      # raise

        # --- Placeholder for Incomplete Implementation ---
        logger.warning(
            f"_load_data for data_grb ({self._name}) is not fully implemented. "
            "Returning placeholder/empty data structures."
        )
        # Simulate loading failure or incomplete state
        self._is_selected = False # Mark as not successfully loaded
        self._is_include_changed = True # Keep true as selectors might need re-evaluation
        # Set dummy data to avoid None errors in properties, but indicate failure
        # Get bin shapes if edges are defined
        shape = (0, 0)
        if self._selectors.get("edge_ergest") is not None and self._selectors.get("edge_sec") is not None:
             try:
                 ne = len(self._selectors["edge_ergest"]) - 1
                 nt = len(self._selectors["edge_sec"]) - 1
                 shape = (ne, nt)
             except TypeError: # Handle if edges are not arrays yet
                 pass
        self._hnd_on = anp.zeros(shape)
        self._hnd_bk = anp.zeros(shape)
        self._hnd_bk_err2 = anp.zeros(shape)
        self._hnd_valid = anp.zeros(shape, dtype=bool) # Mark all as invalid
        # raise NotImplementedError("_load_data is not implemented for data_grb") # Original intention
        # --- End Implementation Required ---


    # --- Properties for Data Access ---
    # These properties trigger _load_data() if necessary before returning data.

    @property
    def hnd_on(self) -> anp.ndarray:
        """
        Gets the binned 'on' counts histogram (Energy vs Time).

        Loads data via `_load_data()` if it hasn't been loaded or if selectors
        have changed since the last load.

        Returns:
            The 2D histogram of 'on' counts.

        Raises:
            RuntimeError: If data loading fails or `_load_data` is not
                          implemented and returns placeholder data.
        """
        self._load_data()
        if not self._is_selected or self._hnd_on is None:
            # Check if loading actually succeeded (or if it's just placeholder)
            logger.error("Attempted to access 'hnd_on', but data loading failed or is not implemented.")
            raise RuntimeError(f"Data loading failed or is not implemented for {self._name}. Cannot provide 'on' counts.")
        return self._hnd_on

    @property
    def hnd_bk(self) -> anp.ndarray:
        """
        Gets the binned background estimate histogram (Energy vs Time).

        Loads data via `_load_data()` if necessary.

        Returns:
            The 2D histogram of estimated background counts.

        Raises:
            RuntimeError: If data loading fails.
        """
        self._load_data()
        if not self._is_selected or self._hnd_bk is None:
            logger.error("Attempted to access 'hnd_bk', but data loading failed or is not implemented.")
            raise RuntimeError(f"Data loading failed or is not implemented for {self._name}. Cannot provide background counts.")
        return self._hnd_bk

    @property
    def hnd_bk_err2(self) -> anp.ndarray:
        """
        Gets the squared error on the background estimate (Energy vs Time).

        Loads data via `_load_data()` if necessary.

        Returns:
            The 2D histogram of the squared statistical error on the background.

        Raises:
            RuntimeError: If data loading fails.
        """
        self._load_data()
        if not self._is_selected or self._hnd_bk_err2 is None:
            logger.error("Attempted to access 'hnd_bk_err2', but data loading failed or is not implemented.")
            raise RuntimeError(f"Data loading failed or is not implemented for {self._name}. Cannot provide background error.")
        return self._hnd_bk_err2

    @property
    def hnd_valid(self) -> Union[anp.ndarray, Ellipsis.__class__]:
        """
        Gets the validity mask for the bins (Energy vs Time).

        Loads data via `_load_data()` if necessary. Ellipsis indicates all bins
        are considered valid by default until `_load_data` provides a specific mask.

        Returns:
            A boolean array where True indicates a valid bin, or Ellipsis.

        Raises:
            RuntimeError: If data loading fails (and doesn't return Ellipsis).
        """
        self._load_data()
        if not self._is_selected or self._hnd_valid is None:
             # Allow returning Ellipsis even if loading "failed" (placeholder state)
             if self._hnd_valid is Ellipsis:
                 return Ellipsis
             logger.error("Attempted to access 'hnd_valid', but data loading failed or is not implemented.")
             raise RuntimeError(f"Data loading failed or is not implemented for {self._name}. Cannot provide validity mask.")
        return self._hnd_valid

    # --- Properties for Bin Edges/Centers ---
    # These should ideally return the actual edges used after _load_data runs.
    # Currently, they return the selector values directly.

    @property
    def edge_ergest(self) -> Optional[np.ndarray]:
        """
        Gets the energy bin edges used for loading/binning.

        Returns the edges defined in the selectors. Note: If `_load_data`
        performs automatic binning, this might not reflect the final bins used
        until `_load_data` is fully implemented to update `_ibins` correctly.
        """
        # TODO: Modify to return edges derived from self._ibins after _load_data runs
        return self._selectors.get("edge_ergest")

    @property
    def edge_sec(self) -> Optional[np.ndarray]:
        """
        Gets the time bin edges used for loading/binning.

        Returns the edges defined in the selectors. Note: See `edge_ergest`.
        """
        # TODO: Modify to return edges derived from self._ibins after _load_data runs
        return self._selectors.get("edge_sec")

    @property
    def center_ergest(self) -> Optional[np.ndarray]:
        """Gets the centers of the energy bins."""
        edges = self.edge_ergest
        if edges is None:
            return None
        return (edges[:-1] + edges[1:]) / 2

    @property
    def center_sec(self) -> Optional[np.ndarray]:
        """Gets the centers of the time bins."""
        edges = self.edge_sec
        if edges is None:
            return None
        return (edges[:-1] + edges[1:]) / 2

    # --- Methods to Modify Selectors ---
    # These methods allow changing the selection criteria before loading data.

    def set_bin_edges(
        self,
        edge_ergest: Optional[Union[np.ndarray, int]] = None,
        edge_sec: Optional[Union[np.ndarray, int]] = None,
    ) -> None:
        """
        Sets the energy and/or time bin edges for subsequent data loading.

        Args:
            edge_ergest: An array of energy bin edges, or an integer specifying
                         the number of bins (requires `_load_data` to handle).
            edge_sec: An array of time bin edges, or an integer specifying
                      the number of bins.
        """
        if edge_ergest is not None:
            # Store edges as numpy array if provided as list/tuple
            self._selectors["edge_ergest"] = np.asarray(edge_ergest)
            logger.debug(f"Selector 'edge_ergest' set.")
        if edge_sec is not None:
            self._selectors["edge_sec"] = np.asarray(edge_sec)
            logger.debug(f"Selector 'edge_sec' set.")

        # Mark that selectors changed and previously loaded data (if any) is invalid
        self._is_include_changed = True
        self._is_selected = False

    # TODO: Add methods for setting spatial selectors ('circle_sel', 'circle_del')
    # def add_circle_selection(...)
    # def add_circle_exclusion(...)

    # TODO: Add method for setting custom function selector
    # def set_custom_selection(...)

    # --- Standard Python Methods ---

    def __repr__(self) -> str:
        """
        Provides a string representation of the data_grb object.
        
        Returns:
            str: A string representation showing the object's name, path, and loading status.
        """
        status = "loaded" if self._is_selected else "configured (data not loaded)"
        return f"<data_grb(name='{self._name}', path='{self._path}', status='{status}')>"

    # TODO: Implement __getitem__ for accessing specific bins?


# --- Example Usage Section ---
if __name__ == "__main__":
    # This block demonstrates how to use the classes defined above.
    # It includes creating dummy data and testing the background calculation
    # and the initialization of the data_grb class.

    # Configure basic logging to see messages from the classes
    logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')

    # --- Example for bk_grb ---
    print("\n--- Testing bk_grb ---")
    # Create dummy background event data dictionary
    n_bk_events = 10000
    dummy_bk_data = {
        "ra": np.random.uniform(0, 0.2, n_bk_events),  # radians, spread around (0,0)
        "dec": np.random.uniform(-0.1, 0.1, n_bk_events),  # radians
        "ergest": 10**np.random.uniform(-1, 2, n_bk_events),  # log-uniform energy (example)
        "sec": np.random.uniform(0, 1000, n_bk_events),  # seconds
        "weight": np.ones(n_bk_events),  # Using simple weights for this example
    }
    # Define energy (log scale) and time bin edges, and on/off regions
    edges_e = np.linspace(-1, 2, 6) # Log10(Energy/?) bins
    edges_t = np.linspace(0, 1000, 11)  # 100s bins (likely no smoothing)
    ra_center, dec_center = 0.05, 0.0  # On-region center (radians)
    radius_on = np.deg2rad(1.0)       # On-region radius
    radius_off = np.deg2rad(3.0)      # Off-region radius (must be > radius_on)

    print("Calculating background (wide time bins, no smoothing expected)...")
    bk_hist, bk_err = bk_grb.get_h2d_from_data(
        dummy_bk_data,
        edges_e,
        edges_t,
        ra_center,
        dec_center,
        radius_on,
        dr_off=radius_off, # Specify off-region radius
    )
    print(f"Background histogram shape: {bk_hist.shape}")
    # print("Background Hist (Counts):\n", bk_hist)
    # print("Background Error (sqrt(SumW2)):\n", bk_err)

    # Example with narrow time bins that should trigger smoothing
    edges_t_narrow = np.linspace(0, 1000, 101)  # 10s bins
    print("\nCalculating background (narrow time bins, smoothing expected)...")
    bk_hist_smooth, bk_err_smooth = bk_grb.get_h2d_from_data(
        dummy_bk_data,
        edges_e,
        edges_t_narrow,
        ra_center,
        dec_center,
        radius_on,
        dr_off=radius_off,
    )
    print(f"Smoothed background histogram shape: {bk_hist_smooth.shape}")
    # print("Smoothed Background Hist (Counts):\n", bk_hist_smooth)
    # print("Smoothed Background Error:\n", bk_err_smooth)

    # --- Example for data_grb (Initialization and Config Loading Only) ---
    print("\n--- Testing data_grb (Initialization & Config Loading) ---")
    # Create a temporary directory and dummy files to simulate a dataset structure
    dummy_grb_path = "./temp_grb_dataset_for_test"
    os.makedirs(dummy_grb_path, exist_ok=True)
    print(f"Created temporary directory: {dummy_grb_path}")

    # Create a dummy config.json
    dummy_config_data = {"detector": "dummy_wcda_test", "grb_name": "TestGRB"}
    config_file_path = os.path.join(dummy_grb_path, "config.json")
    with open(config_file_path, "w") as f:
        json.dump(dummy_config_data, f)
    print(f"Created dummy config.json")

    # Create a dummy data.root with a 'header' tree (requires uproot)
    dummy_root_file = os.path.join(dummy_grb_path, "data.root")
    try:
        with uproot.recreate(dummy_root_file) as f:
            # Add some typical header information
            f["header"] = {
                "mjdbegin": np.array([59000.1]), "mjdend": np.array([59000.9]),
                "mjd0": np.array([59000.5]), "ra0": np.array([0.1]),
                "dec0": np.array([0.05]), "dr": np.array([np.deg2rad(5.0)]),
                "ergestmin": np.array([-1.0]), "ergestmax": np.array([3.0]),
            }
            # Optionally add empty event trees if needed later
            # f["wcdaevent_on"] = {"ergest": [], "sec": [], "ra": [], "dec": []}
            # f["wcdaevent_bk"] = {"ergest": [], "sec": [], "ra": [], "dec": [], "weight": []}
        print(f"Created dummy data.root with header")

        # Initialize data_grb instance - this should load the config
        grb_dataset = data_grb(dummy_grb_path)
        print(f"Initialized data_grb object: {grb_dataset}")
        print(f"Loaded config keys: {list(grb_dataset._config.keys())}")
        print(f"Detector from config: {grb_dataset._detector}")

        # Set some bin edges using the method
        grb_dataset.set_bin_edges(edge_ergest=np.linspace(-1, 3, 5), edge_sec=np.linspace(0, 100, 6))
        print(f"Set bin edges via method.")
        print(f"Selector edge_ergest: {grb_dataset.edge_ergest}")
        print(f"Selector edge_sec: {grb_dataset.edge_sec}")


        # Attempt to access data properties - this will trigger the (unimplemented) _load_data
        print("\nAttempting to access data properties (expect warning/error due to incomplete _load_data)...")
        try:
            on_counts = grb_dataset.hnd_on
            print(f"Accessed hnd_on (shape: {on_counts.shape}) - Note: This is likely placeholder data.")
        except RuntimeError as e:
            print(f"Caught expected RuntimeError when accessing hnd_on: {e}")
        try:
            bk_counts = grb_dataset.hnd_bk
            print(f"Accessed hnd_bk (shape: {bk_counts.shape}) - Note: Likely placeholder data.")
        except RuntimeError as e:
            print(f"Caught expected RuntimeError when accessing hnd_bk: {e}")

    except Exception as e:
        print(f"An error occurred during the data_grb test setup or execution: {e}")
    finally:
        # Clean up the temporary directory and files
        import shutil
        if os.path.exists(dummy_grb_path):
            print(f"\nCleaning up temporary dataset: {dummy_grb_path}")
            shutil.rmtree(dummy_grb_path)

    print("\n--- End of Example Usage ---")

    # --- Original __main__ block (commented out, needs refactoring/real data) ---
    # import uwr
    # import os
    # from uwr.datasets import dataset_grb # Original import name
    # import matplotlib.pyplot as plt
    # from uwr.util import umath
    #
    # name_dataset="GRB221009A_hand"
    # # Path construction might need adjustment based on package structure
    # # path=os.path.join(uwr.__path__[0],"test","responses",name_dataset)
    # path = f"./{name_dataset}" # Assuming it's a local directory relative to script
    # if not os.path.exists(path):
    #     print(f"Warning: Dataset path '{path}' not found for original example.")
    # else:
    #     # Assuming dataset_grb is the old class name, use data_grb now
    #     # The old constructor took different args (name, edges, etc.)
    #     # dataset=dataset_grb(name_dataset,edge_ergest=5,edge_sec=10) # Old style
    #     dataset = data_grb(path) # New style (loads config from path)
    #     # Need to set bin edges via method now
    #     dataset.set_bin_edges(edge_ergest=np.linspace(0,5,6), edge_sec=np.linspace(0,100,11))
    #     # dataset.load() # Old method, now happens via property access (_load_data)
    #     try:
    #         print(f"\nAccessing data for dataset: {dataset.name}")
    #         on_data = dataset.hnd_on
    #         print("Successfully accessed (or attempted to load) data.")
    #     except (NotImplementedError, RuntimeError) as e:
    #         print(f"Could not load data for {dataset.name}: {e}")
