from abc import ABC, abstractmethod
import numpy as np
import os
import json
import scipy.ndimage
import uproot
from typing import Optional, List, Tuple, Union, Dict, Any, Callable

from . import _core
from ..util import umath

import logging
logger = logging.getLogger(__name__)


class selector(_core.base_selector_binned): # Assuming base_selector_binned exists in _core
    """
    Selector class specifically for GRB data (energy and time bins).
    Inherits from a base binned selector.
    """
    def __init__(self, ibins_ergest: Optional[np.ndarray] = None, ibins_sec: Optional[np.ndarray] = None) -> None:
        """
        Initializes the GRB selector.

        Args:
            ibins_ergest: Optional array of energy bin indices to select.
            ibins_sec: Optional array of time bin indices (seconds) to select.
        """
        # Assuming base class handles these arguments
        super().__init__(ibins_ergest, ibins_sec)
        self._fun_sel: Optional[Callable] = None # Initialize function selector

    def set_fun_sel(self, fun_sel: Callable[[np.ndarray, np.ndarray], bool]) -> None:
        """
        Sets a custom selection function.

        The function should accept arrays of energy bin indices and time bin indices
        and return a boolean array indicating which bins to select.

        Args:
            fun_sel: A callable function for custom selection logic.
                     Example signature: def fun(ibins_ergest, ibins_sec): -> bool_array
        """
        self._fun_sel = fun_sel


class bk_grb(object):
    """
    Helper class for calculating background estimates for GRB analysis.
    Contains static methods for background calculation.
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
        dr_off: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculates a 2D background histogram (energy vs. time) from background event data.

        Applies smoothing in the time dimension if bin widths are small.
        Scales the background based on the ratio of 'on' region solid angle to
        'off' region solid angle.

        Args:
            data_evt_bk: Dictionary containing background event data arrays
                         (keys: "ra", "dec", "ergest", "sec", "weight").
            edge_ergest: Bin edges for the energy axis.
            edge_sec: Bin edges for the time (seconds) axis.
            ra0: Right Ascension center of the 'on' region (radians).
            dec0: Declination center of the 'on' region (radians).
            dr: Radius of the 'on' region (radians).
            secmin_off: Minimum time for the 'off' region selection (seconds). Defaults to edge_sec[0].
            secmax_off: Maximum time for the 'off' region selection (seconds). Defaults to edge_sec[-1].
            dr_off: Radius of the 'off' region used for background estimation (radians).
                    Defaults to dr.

        Returns:
            A tuple containing:
            - h2d_bk (np.ndarray): The estimated 2D background histogram.
            - h2d_bk_err (np.ndarray): The estimated error on the background histogram.
        """
        # Input validation
        required_keys = {"ra", "dec", "ergest", "sec", "weight"}
        if not required_keys.issubset(data_evt_bk.keys()):
            raise ValueError(f"data_evt_bk dictionary missing required keys: {required_keys - set(data_evt_bk.keys())}")

        data_evt_bk = data_evt_bk.copy() # Work on a copy

        # Set defaults for off-region parameters
        secmin_off = secmin_off if secmin_off is not None else edge_sec[0]
        secmax_off = secmax_off if secmax_off is not None else edge_sec[-1]
        dr_off = dr_off if dr_off is not None else dr
        # Consider adding a minimum separation between dr and dr_off if needed
        # if dr_off <= dr:
        #     logger.warning(f"dr_off ({dr_off}) <= dr ({dr}). Background estimation might be biased.")
        #     # Optionally, set a default dr_off = dr + some_margin

        # Calculate distances and select events within the off-region radius
        drs = umath.distance(data_evt_bk["ra"], data_evt_bk["dec"], ra0, dec0)
        sel = (drs < dr_off) & (data_evt_bk["sec"] >= secmin_off) & (data_evt_bk["sec"] < secmax_off) # Apply time cuts too

        ergests = data_evt_bk["ergest"][sel]
        secs = data_evt_bk["sec"][sel]
        ws = data_evt_bk["weight"][sel]
        del data_evt_bk # Free memory

        if len(ergests) == 0:
             logger.warning("No background events found within the specified off-region.")
             shape = (len(edge_ergest) - 1, len(edge_sec) - 1)
             return np.zeros(shape), np.zeros(shape)


        # Calculate solid angles for scaling
        # Ensure angles are within valid range for np.cos
        dr_clipped = np.clip(dr, 0, np.pi)
        dr_off_clipped = np.clip(dr_off, 0, np.pi)
        angle_solid = 2 * np.pi * (1 - np.cos(dr_clipped))
        angle_solid_off = 2 * np.pi * (1 - np.cos(dr_off_clipped))

        if angle_solid_off <= 0:
            logger.error(f"Off-region solid angle is zero or negative (dr_off={dr_off}). Cannot scale background.")
            # Handle error: return zeros or raise exception
            shape = (len(edge_ergest) - 1, len(edge_sec) - 1)
            return np.zeros(shape), np.zeros(shape)

        scaling_factor = angle_solid / angle_solid_off

        # Check if time smoothing is needed (based on minimum time bin width)
        min_time_bin_width = np.min(np.diff(edge_sec))
        # Threshold for smoothing (e.g., 200 seconds) - make this configurable?
        smoothing_threshold = 200
        needs_smoothing = min_time_bin_width < smoothing_threshold

        if not needs_smoothing:
            # Direct histogramming if bins are wide enough
            h2d_bk, _, _ = np.histogram2d(ergests, secs, bins=[edge_ergest, edge_sec], weights=ws, density=False)
            h2d_bk_w2, _, _ = np.histogram2d(ergests, secs, bins=[edge_ergest, edge_sec], weights=ws**2, density=False)
            h2d_bk_err = np.sqrt(h2d_bk_w2)
        else:
            # Time smoothing logic
            logger.debug("Applying time smoothing to background estimation.")
            sec_last_off = secmax_off - secmin_off
            # Determine number of fine bins for intermediate histogram
            # Aim for bin width around ~20s? Make configurable?
            target_fine_bin_width = 20
            n_fine_bins = max(int(sec_last_off / target_fine_bin_width), 1) # Ensure at least 1 bin
            edge_sec_fine = np.linspace(secmin_off, secmax_off, n_fine_bins + 1, endpoint=True)
            width_sec_fine = (secmax_off - secmin_off) / n_fine_bins

            # Histogram with fine time bins
            h2d_fine, _, _ = np.histogram2d(ergests, secs, bins=[edge_ergest, edge_sec_fine], weights=ws, density=False)
            h2d_fine_w2, _, _ = np.histogram2d(ergests, secs, bins=[edge_ergest, edge_sec_fine], weights=ws**2, density=False)

            if width_sec_fine <= 0:
                 logger.error("Fine time bin width is zero or negative. Cannot calculate density.")
                 shape = (len(edge_ergest) - 1, len(edge_sec) - 1)
                 return np.zeros(shape), np.zeros(shape)

            h2d_density_fine = h2d_fine / width_sec_fine

            # Smoothing parameters - make configurable?
            n_window_smooth = 21 # Size of the smoothing window
            if n_window_smooth > n_fine_bins:
                 logger.warning(f"Smoothing window ({n_window_smooth}) larger than number of fine bins ({n_fine_bins}). Adjusting window size.")
                 n_window_smooth = n_fine_bins if n_fine_bins % 2 != 0 else max(n_fine_bins - 1, 1) # Make odd and >= 1


            # Apply convolution for smoothing density
            window_smooth = np.ones(n_window_smooth) / n_window_smooth
            h2d_density_smooth = scipy.ndimage.convolve1d(h2d_density_fine, window_smooth, axis=1, mode="nearest")

            # Apply convolution for smoothing sum of weights squared (for error estimation)
            # The error calculation here seems complex and might need review.
            # Smoothing W^2 and then taking sqrt might not be the same as smoothing W and squaring.
            # A simpler approach might be to estimate error based on smoothed counts.
            # Let's calculate smoothed counts first:
            h2d_counts_smooth = h2d_density_smooth * width_sec_fine

            # Estimate error based on smoothed counts (Poisson approx for unweighted, scaled for weighted)
            # This assumes weights are relatively uniform within the smoothing window.
            # A more robust error propagation might be needed if weights vary significantly.
            # Calculate effective number of events contributing to smoothed count
            # This requires smoothing the counts themselves, not just density
            h2d_counts_fine, _, _ = np.histogram2d(ergests, secs, bins=[edge_ergest, edge_sec_fine], weights=None, density=False) # Unweighted counts
            window_counts_smooth = np.ones(n_window_smooth)
            # Smooth the unweighted counts
            h2d_unweighted_counts_smooth = scipy.ndimage.convolve1d(h2d_counts_fine, window_counts_smooth, axis=1, mode="nearest")
            # Smooth the sum of weights squared
            h2d_w2_smooth = scipy.ndimage.convolve1d(h2d_fine_w2, window_counts_smooth, axis=1, mode="nearest")

            # Calculate effective weight in smoothed bins
            # Avoid division by zero if smoothed unweighted count is zero
            effective_weight_sq = np.divide(h2d_w2_smooth, h2d_unweighted_counts_smooth,
                                            out=np.zeros_like(h2d_w2_smooth), where=h2d_unweighted_counts_smooth!=0)

            # Error on the smoothed density (sqrt(Sum(W^2)) / (N_smooth * width_fine))
            # This error represents the std dev of the *mean* density in the smoothed bin
            h2d_density_smooth_err = np.sqrt(h2d_w2_smooth) / (n_window_smooth * width_sec_fine)


            # Rebin the smoothed density and error back to the original time bins
            h2d_bk = np.empty(shape=(len(edge_ergest) - 1, len(edge_sec) - 1))
            h2d_bk_err = np.empty_like(h2d_bk)

            original_bin_widths = np.diff(edge_sec)
            original_bin_centers = edge_sec[:-1] + original_bin_widths / 2

            # Find which fine bin each original center falls into
            # Use edge_sec_fine which includes the rightmost edge
            fine_bin_indices = np.searchsorted(edge_sec_fine, original_bin_centers, side='right') - 1
            # Clip indices to be within the valid range of fine bins
            fine_bin_indices = np.clip(fine_bin_indices, 0, n_fine_bins - 1)


            for i in range(len(edge_ergest) - 1):
                # Get smoothed density and error from the corresponding fine bins
                sampled_density = h2d_density_smooth[i, fine_bin_indices]
                sampled_density_err = h2d_density_smooth_err[i, fine_bin_indices]

                # Multiply by original bin width to get counts/error in original bins
                h2d_bk[i] = sampled_density * original_bin_widths
                h2d_bk_err[i] = sampled_density_err * original_bin_widths


        # Apply solid angle scaling
        h2d_bk *= scaling_factor
        h2d_bk_err *= scaling_factor

        return h2d_bk, h2d_bk_err


class data_grb(_core.base_data_binned):
    """
    Represents binned GRB (Gamma-Ray Burst) data (Energy vs. Time).

    Handles loading configuration and potentially event data from a directory structure.
    Inherits from base_data_binned.

    Note: This class appears incomplete based on the original code structure.
          The loading logic needs to be fully implemented.
    """

    def __init__(self, path: str) -> None:
        """
        Initializes the data_grb object.

        Args:
            path: Path to the dataset directory containing 'config.json', 'data.root', etc.
        """
        super().__init__()
        self._path: str = os.path.abspath(path)
        self._name: str = f"data_grb_{os.path.basename(self._path)}" # More specific name

        # Configuration loaded by _load_config
        self._config: Dict[str, Any] = {} # Stores loaded config
        self._config_nergest: Optional[int] = None # Example config value

        # Selectors to be applied during data loading
        self._selectors: Dict[str, Any] = {
            "circle_sel": [], # List[Tuple[float, float, float]] -> [ra0, dec0, dr]
            "circle_del": [], # List[Tuple[float, float, float]] -> [ra0, dec0, dr]
            "edge_ergest": None, # Optional[np.ndarray]
            "edge_sec": None, # Optional[np.ndarray]
            "func_sel": None # Optional[Callable]
        }
        self._is_selected: bool = False # Data matching selectors is loaded?
        self._is_include_changed: bool = True # Selectors changed since last load?

        self._detector: str = "wcda" # Currently hardcoded, load from config?

        # Data arrays (to be loaded by _load_data)
        self._hnd_on: Optional[anp.ndarray] = None
        self._hnd_bk: Optional[anp.ndarray] = None
        self._hnd_valid: Union[anp.ndarray, Ellipsis.__class__, None] = None
        self._hnd_bk_err2: Optional[anp.ndarray] = None
        self._ibins: Optional[List[anp.ndarray]] = None # [energy_bins, time_bins]

        self._load_config()

    @classmethod
    def from_dataset(cls: Type['data_grb'], path: str) -> 'data_grb':
        """
        Class method to create a data_grb instance from a dataset path.

        Args:
            path: The path to the dataset directory.

        Returns:
            A new instance of data_grb.
        """
        return cls(path)

    def _load_config(self) -> None:
        """Loads configuration from 'config.json' and 'data.root' header."""
        logger.info(f"Loading configuration for GRB dataset from: {self._path}")
        config = {}
        # Load from config.json
        infile_json = os.path.join(self._path, "config.json")
        try:
            with open(infile_json) as fin:
                config = json.load(fin)
            logger.debug(f"Loaded base config from {infile_json}")
        except FileNotFoundError:
            logger.warning(f"config.json not found at {infile_json}")
        except json.JSONDecodeError:
            logger.error(f"Error decoding JSON from {infile_json}")
        except Exception as e:
            logger.error(f"Error reading {infile_json}: {e}")

        # Load header info from data.root
        infile_root = os.path.join(self._path, "data.root")
        try:
            with uproot.open(infile_root) as fin:
                if "header" in fin:
                    header = fin["header"]
                    # Safely read arrays, providing default values if keys are missing
                    config["mjdbegin"] = header["mjdbegin"].array(library="np")[0] if "mjdbegin" in header else None
                    config["mjdend"] = header["mjdend"].array(library="np")[0] if "mjdend" in header else None
                    config["mjd0"] = header["mjd0"].array(library="np")[0] if "mjd0" in header else None
                    config["ra0"] = header["ra0"].array(library="np")[0] if "ra0" in header else None
                    config["dec0"] = header["dec0"].array(library="np")[0] if "dec0" in header else None
                    config["dr"] = header["dr"].array(library="np")[0] if "dr" in header else None
                    config["ergestmin"] = header["ergestmin"].array(library="np")[0] if "ergestmin" in header else None
                    config["ergestmax"] = header["ergestmax"].array(library="np")[0] if "ergestmax" in header else None
                    logger.debug(f"Loaded header info from {infile_root}")
                else:
                    logger.warning(f"'header' tree not found in {infile_root}")
        except FileNotFoundError:
            logger.warning(f"data.root not found at {infile_root}")
        except Exception as e:
            logger.error(f"Error reading header from {infile_root}: {e}")

        self._config = config
        # Example: Set specific attributes if needed
        # self._config_nergest = config.get("num_energy_bins") # Get from config if available

        # Potentially load grbinfo.json here as well if it's standard
        infile_grbinfo = os.path.join(self._path, "grbinfo.json")
        try:
            with open(infile_grbinfo) as fin:
                self._config["grbinfo"] = json.load(fin)
            logger.debug(f"Loaded GRB info from {infile_grbinfo}")
        except FileNotFoundError:
             logger.info(f"Optional grbinfo.json not found at {infile_grbinfo}")
        except Exception as e:
             logger.error(f"Error reading {infile_grbinfo}: {e}")


    def _load_data(self) -> None:
        """
        Loads GRB event data from 'data.root', applies selections, and bins it.

        This method needs to be fully implemented based on the structure of 'data.root'
        and the desired binning/selection logic. The original code provides a
        partial implementation structure.
        """
        if self._is_selected and not self._is_include_changed:
            return # Already loaded and up-to-date

        logger.info(f"Loading data for GRB dataset {self._name}...")

        # --- Implementation Required ---
        # 1. Define Bin Edges:
        #    - Get edge_ergest and edge_sec from self._selectors or defaults.
        #    - Handle cases where edges are integers (number of bins) vs. arrays.
        #    - May need to read some data first to determine automatic binning.
        # 2. Read Event Data:
        #    - Open self._path + "/data.root" using uproot.
        #    - Read 'wcdaevent_on' and 'wcdaevent_bk' trees.
        #    - Define aliases (e.g., 'sec').
        #    - Apply initial cuts based on overall time/energy ranges if possible.
        # 3. Apply Selections:
        #    - Apply spatial cuts (self._selectors['circle_sel'], 'circle_del').
        #    - Apply energy/time bin selections (self._selectors['edge_ergest'], 'edge_sec').
        #    - Apply custom function selection (self._selectors['func_sel']).
        # 4. Bin 'On' Data:
        #    - Use np.histogram2d on selected 'on' events (ergest, sec).
        #    - Store in self._hnd_on.
        # 5. Calculate Background ('Off' Data):
        #    - Use the bk_grb.get_h2d_from_data static method with selected 'bk' events.
        #    - Determine appropriate ra0, dec0, dr, dr_off, secmin_off, secmax_off.
        #      These might come from self._config or be passed dynamically.
        #    - Store results in self._hnd_bk and self._hnd_bk_err2.
        # 6. Determine Validity Mask:
        #    - Create self._hnd_valid based on selections or other criteria.
        # 7. Store Bin Indices:
        #    - Store the actual used bin indices in self._ibins.
        # 8. Convert to Target Backend/Device:
        #    - Use anp.asarray(...) to convert loaded numpy arrays.
        # 9. Update State Flags:
        #    - self._is_selected = True
        #    - self._is_include_changed = False
        # 10. Compress Data:
        #     - self._compress()

        logger.warning(f"_load_data for data_grb ({self._name}) is not fully implemented.")
        # Simulate loading failure for now
        self._is_selected = False
        self._is_include_changed = True
        # raise NotImplementedError("_load_data is not implemented for data_grb")
        # --- End Implementation Required ---


    # --- Properties for Data Access (trigger _load_data) ---
    # Add properties like hnd_on, hnd_bk, etc., similar to data_hu
    # Ensure they call self._load_data()

    @property
    def hnd_on(self) -> anp.ndarray:
        """Gets the 'on' counts histogram (Energy vs Time), loading data if necessary."""
        self._load_data()
        if self._hnd_on is None:
            raise RuntimeError("Data loading failed or did not produce 'on' counts.")
        return self._hnd_on

    # ... add properties for hnd_bk, hnd_bk_err2, hnd_valid ...

    # --- Properties for Bin Edges/Centers ---
    # Add properties like edge_ergest, edge_sec, center_ergest, center_sec
    # These should derive edges/centers from self._ibins and potentially self._config
    # or the edges defined in self._selectors['edge_ergest']/['edge_sec']

    @property
    def edge_ergest(self) -> Optional[np.ndarray]:
        """Gets the energy bin edges used for loading/binning."""
        # This might return the selector edge, or derive from _ibins if dynamic
        return self._selectors.get("edge_ergest")

    @property
    def edge_sec(self) -> Optional[np.ndarray]:
        """Gets the time bin edges used for loading/binning."""
        return self._selectors.get("edge_sec")

    # ... add center properties ...


    # --- Methods to Modify Selectors ---
    # Add methods like select_time_range, select_energy_range, set_target
    # These should update self._selectors and set self._is_include_changed = True

    def set_bin_edges(self, edge_ergest: Optional[np.ndarray] = None, edge_sec: Optional[np.ndarray] = None) -> None:
        """Sets the energy and/or time bin edges for data loading."""
        if edge_ergest is not None:
            self._selectors["edge_ergest"] = np.asarray(edge_ergest)
        if edge_sec is not None:
            self._selectors["edge_sec"] = np.asarray(edge_sec)
        self._is_include_changed = True
        self._is_selected = False

    # Add __getitem__, __repr__ etc. if needed


# Example usage section (conditionally executed)
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    # Assume uwr package structure allows this import
    # import uwr

    # Configure logging for example
    logging.basicConfig(level=logging.INFO)

    # --- Example for bk_grb ---
    print("\n--- Testing bk_grb ---")
    # Create dummy background event data
    n_bk_events = 10000
    dummy_bk_data = {
        "ra": np.random.uniform(0, 0.2, n_bk_events), # radians, around (0,0)
        "dec": np.random.uniform(-0.1, 0.1, n_bk_events), # radians
        "ergest": np.random.uniform(0, 5, n_bk_events), # energy units
        "sec": np.random.uniform(0, 1000, n_bk_events), # seconds
        "weight": np.ones(n_bk_events) # Simple weights for now
    }
    # Define binning and regions
    edges_e = np.linspace(0, 5, 6)
    edges_t = np.linspace(0, 1000, 11) # Wide bins initially
    ra_center, dec_center = 0.05, 0.0 # radians
    radius_on = np.deg2rad(1.0)
    radius_off = np.deg2rad(3.0)

    print("Calculating background (wide time bins)...")
    bk_hist, bk_err = bk_grb.get_h2d_from_data(
        dummy_bk_data, edges_e, edges_t, ra_center, dec_center, radius_on, dr_off=radius_off
    )
    print("Shape:", bk_hist.shape)
    # print("Background Hist:\n", bk_hist)
    # print("Background Err:\n", bk_err)

    # Example with narrow time bins needing smoothing
    edges_t_narrow = np.linspace(0, 1000, 101) # 10s bins
    print("\nCalculating background (narrow time bins, smoothing expected)...")
    bk_hist_smooth, bk_err_smooth = bk_grb.get_h2d_from_data(
        dummy_bk_data, edges_e, edges_t_narrow, ra_center, dec_center, radius_on, dr_off=radius_off
    )
    print("Shape:", bk_hist_smooth.shape)
    # print("Smoothed Background Hist:\n", bk_hist_smooth)
    # print("Smoothed Background Err:\n", bk_err_smooth)

    # --- Example for data_grb (Initialization and Config Loading) ---
    print("\n--- Testing data_grb (Initialization) ---")
    # Create dummy dataset directory and files for testing
    dummy_grb_path = "./temp_grb_dataset"
    os.makedirs(dummy_grb_path, exist_ok=True)
    # Dummy config.json
    dummy_config_data = {"detector": "dummy_wcda", "some_param": 123}
    with open(os.path.join(dummy_grb_path, "config.json"), "w") as f:
        json.dump(dummy_config_data, f)
    # Dummy data.root (just need the file to exist for config loading part)
    # In a real test, you'd create a root file with uproot or use a real one
    # For now, just create an empty file is not enough for uproot.open
    # We'll skip the root part of config loading if file doesn't exist or is invalid

    # Create a dummy root file with a header (requires uproot to write)
    try:
        dummy_root_file = os.path.join(dummy_grb_path, "data.root")
        with uproot.recreate(dummy_root_file) as f:
             f["header"] = {
                 "mjdbegin": np.array([59000.0]), "mjdend": np.array([59001.0]),
                 "mjd0": np.array([59000.5]), "ra0": np.array([0.1]),
                 "dec0": np.array([0.05]), "dr": np.array([np.deg2rad(5.0)]),
                 "ergestmin": np.array([0.0]), "ergestmax": np.array([10.0])
             }
             # Add dummy event trees if needed for full testing later
             # f["wcdaevent_on"] = {"ergest": [], "sec": [], "ra": [], "dec": []}
             # f["wcdaevent_bk"] = {"ergest": [], "sec": [], "ra": [], "dec": [], "weight": []}
        print(f"Created dummy data.root at {dummy_root_file}")

        grb_dataset = data_grb(dummy_grb_path)
        print(f"Initialized data_grb: {grb_dataset}")
        print(f"Loaded config: {grb_dataset._config}")

        # Try accessing data (will trigger unimplemented _load_data)
        try:
            print("\nAttempting to access data (expect NotImplementedError or warning)...")
            on_counts = grb_dataset.hnd_on
        except (NotImplementedError, RuntimeError) as e:
            print(f"Caught expected error: {e}")

    finally:
        # Clean up dummy files/directory
        import shutil
        if os.path.exists(dummy_grb_path):
             print(f"Cleaning up dummy dataset: {dummy_grb_path}")
             shutil.rmtree(dummy_grb_path)

    # --- Original __main__ block (commented out, needs refactoring) ---
    # import uwr
    # import os
    # from uwr.datasets import dataset_grb # Original import name
    # import matplotlib.pyplot as plt
    # from uwr.util import umath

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


