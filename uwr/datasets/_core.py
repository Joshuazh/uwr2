from abc import ABC, abstractmethod
import pickle
import os
import json
import copy
from typing import Type, TypeVar, Any, Optional, List, Union, Tuple, Callable, Literal
import numpy as np

# Use try-except for optional torch import
try:
    import torch
    _torch_available = True
except ImportError:
    _torch_available = False
    torch = None # Define torch as None if not available



from autoray import numpy as anp # Assuming anp handles numpy/cupy/torch dispatch
from .. import util 

NDArray=util.constants.NDArray


import logging
logger = logging.getLogger(__name__)

# Type variable for the class itself, used in classmethods like load
T_base_data = TypeVar('T_base_data', bound='base_data')
T_base_data_binned = TypeVar('T_base_data_binned', bound='base_data_binned')


class base_data(ABC): # Inherit from ABC (Abstract Base Class)
    """
    Abstract base class for handling dataset loading and saving.
    Provides common save/load functionality using pickle.
    Subclasses should define the actual data structure and loading logic.
    """
    _name: str = "base_data" # Default name

    @property
    def name(self) -> str:
        """Gets the name of the data object."""
        return self._name

    @name.setter
    def name(self, name: str) -> None:
        """Sets the name of the data object."""
        self._name = name

    def save(self, outfile: str) -> None:
        """
        Serializes the data object using pickle and saves it to a file.

        Args:
            outfile: The path to the file where the object should be saved.

        Raises:
            IOError: If there is an error writing the file.
            pickle.PicklingError: If the object cannot be pickled.
        """
        logger.info(f"Attempting to save data object '{self.name}' to {outfile} using pickle")
        # Ensure directory exists
        outdir = os.path.dirname(outfile)
        if outdir: # Only create if outfile includes a directory part
            os.makedirs(outdir, exist_ok=True)

        try:
            with open(outfile, 'wb') as f:
                pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL) # Use highest protocol
            logger.info(f"Data object '{self.name}' saved successfully to {outfile}")
        except (IOError, pickle.PicklingError) as e:
            logger.error(f"Failed to save data object '{self.name}' to {outfile}: {e}")
            raise # Re-raise the original exception

    @classmethod
    def load(cls: Type[T_base_data], infile: str) -> T_base_data:
        """
        Loads a data object instance from a pickle file.

        Args:
            infile: The path to the pickle file.

        Returns:
            An instance of the class from which load was called, loaded from the file.

        Raises:
            FileNotFoundError: If the input file does not exist.
            IOError: If there is an error reading the file.
            pickle.UnpicklingError: If the file content cannot be unpickled.
            TypeError: If the unpickled object is not an instance of this class.
        """
        logger.info(f"Attempting to load {cls.__name__} object from {infile} using pickle")
        if not os.path.exists(infile):
             logger.error(f"File not found: {infile}")
             raise FileNotFoundError(f"File not found: {infile}")

        try:
            with open(infile, 'rb') as f:
                obj = pickle.load(f)

            if not isinstance(obj, cls):
                logger.error(f"Loaded object type mismatch: expected {cls.__name__}, got {type(obj).__name__}")
                raise TypeError(f"Loaded object is type {type(obj).__name__}, expected {cls.__name__}")

            logger.info(f"Data object '{obj.name}' (type: {type(obj).__name__}) loaded successfully from {infile}")
            return obj
        except (IOError, pickle.UnpicklingError, EOFError) as e: # Added EOFError
            logger.debug(f"Failed to load data object from {infile}: {e}")
            raise # Re-raise the original exception
        except TypeError as e: # Catch the type error we might raise
             logger.debug(f"Failed to load data object from {infile}: {e}")
             raise

    def __repr__(self) -> str:
        """Provides a developer-friendly string representation."""
        return f"<{self.__class__.__name__} name='{self.name}'>"


class base_data_binned(base_data):
    """
    Base class for binned data, extending base_data.

    Manages n-dimensional histogram-like data (on, background, validity, errors)
    and supports different backends (numpy, torch, potentially cupy via autoray)
    and devices (cpu, cuda).

    Attributes:
        _hnd_on (Optional[NDArray]): 'On' counts histogram.
        _hnd_bk (Optional[NDArray]): Background counts histogram.
        _hnd_valid (Union[NDArray, Literal[Ellipsis], None]): Boolean mask indicating valid bins.
                                                            Ellipsis (...) means all bins are valid.
        _hnd_bk_err2 (Optional[NDArray]): Squared error on the background counts.
        _ibins (Optional[List[NDArray]]): List of arrays, where each array contains the
                                             indices for the corresponding axis currently
                                             represented in the data arrays. Useful after compression.
        _backend (str): The current array backend ('numpy' or 'torch').
        _device (str): The current device ('cpu' or 'cuda').
    """
    def __init__(self) -> None:
        """Initializes the binned data object."""
        super().__init__() # Call base class __init__ if it exists/is needed
        self._name: str = "base_data_binned" # More specific default name

        # Data arrays, initialized to None
        self._hnd_on: Optional[NDArray] = None
        self._hnd_bk: Optional[NDArray] = None
        self._hnd_valid: Union[NDArray, Literal[Ellipsis], None] = None # Start as None, becomes Ellipsis or array
        self._hnd_bk_err2: Optional[NDArray] = None

        # List of bin indices for each axis (e.g., [energy_indices, ra_indices, dec_indices])
        self._ibins: Optional[List[NDArray]] = None

        # Determine default backend and device
        if _torch_available and torch.cuda.is_available():
            self._backend: str = "torch"
            self._device: str = "cuda"
        elif _torch_available:
            self._backend: str = "torch"
            self._device: str = "cpu"
        else:
            # Fallback to numpy if torch is not available
            self._backend: str = "numpy"
            self._device: str = "cpu"

        logger.debug(f"Initialized {self._name} with backend='{self._backend}' and device='{self._device}'")


    # --- Data Array Properties ---
    @property
    def hnd_on(self) -> NDArray:
        """Gets the 'on' counts histogram. Raises RuntimeError if not set."""
        if self._hnd_on is None:
            raise RuntimeError(f"'hnd_on' is not set for data object '{self.name}'")
        return self._hnd_on

    @property
    def hnd_bk(self) -> NDArray:
        """Gets the background counts histogram. Raises RuntimeError if not set."""
        if self._hnd_bk is None:
            raise RuntimeError(f"'hnd_bk' is not set for data object '{self.name}'")
        return self._hnd_bk

    @property
    def hnd_valid(self) -> Union[NDArray, Literal[Ellipsis]]:
        """
        Gets the validity mask. Returns Ellipsis if all bins are valid.
        Raises RuntimeError if not set (neither array nor Ellipsis).
        """
        if self._hnd_valid is None: # Check for None explicitly
             raise RuntimeError(f"'hnd_valid' is not set for data object '{self.name}'")
        return self._hnd_valid

    @hnd_valid.setter
    def hnd_valid(self, value: Union[NDArray, Literal[Ellipsis]]) -> None:
        """
        Sets the validity mask and triggers compression.

        Args:
            value: A boolean array of the same shape as hnd_on/hnd_bk,
                   or Ellipsis (...) if all bins are valid.
        """
        # Optional: Add shape validation if value is an array
        # if isinstance(value, NDArray) and self._hnd_on is not None:
        #    if value.shape != self._hnd_on.shape:
        #        raise ValueError("Shape of hnd_valid must match hnd_on")
        logger.debug(f"Setting hnd_valid for '{self.name}'. Triggering compression.")
        self._hnd_valid = value
        self._compress() # Compress data after validity mask is updated

    @property
    def hnd_bk_err2(self) -> NDArray:
        """Gets the squared background error. Raises RuntimeError if not set."""
        if self._hnd_bk_err2 is None:
            # Provide a default (e.g., background itself) if appropriate and documented?
            # Or require it to be set explicitly.
            raise RuntimeError(f"'hnd_bk_err2' is not set for data object '{self.name}'")
        return self._hnd_bk_err2

    # --- Backend and Device Properties ---
    @property
    def device(self) -> str:
        """Gets the current device ('cpu' or 'cuda')."""
        return self._device

    @device.setter
    def device(self, device: str) -> None:
        """
        Sets the target device ('cpu' or 'cuda') and moves data accordingly.

        Updates the backend if necessary (e.g., moving to 'cuda' requires 'torch').

        Args:
            device: The target device ("cpu" or "cuda").

        Raises:
            ValueError: If the device is not 'cpu' or 'cuda'.
            ImportError: If moving to 'cuda' requires 'torch' but it's not installed.
        """
        if device not in ["cpu", "cuda"]:
            raise ValueError(f"Device must be 'cpu' or 'cuda', got '{device}'")

        target_backend = self._backend
        if device == "cuda":
            if not _torch_available:
                raise ImportError("Cannot move data to 'cuda' device without 'torch' installed.")
            target_backend = "torch" # Moving to CUDA implies using torch backend via autoray
        elif device == "cpu":
            # If currently on torch/cuda, can move to torch/cpu or numpy/cpu
            # Let's default to moving back to numpy if switching to cpu from torch/cuda
            if self._backend == "torch":
                 # target_backend = "numpy" # Or keep as torch? Decide convention.
                 # Keeping torch/cpu is often useful. Let _to_backend handle it.
                 pass


        self._to_backend_and_device(target_backend, device)

    @property
    def backend(self) -> str:
        """Gets the current backend ('numpy' or 'torch')."""
        return self._backend

    @backend.setter
    def backend(self, backend: str) -> None:
        """
        Sets the target backend ('numpy' or 'torch') and moves data accordingly.

        Updates the device if necessary (e.g., 'numpy' backend requires 'cpu').

        Args:
            backend: The target backend ('numpy' or 'torch').

        Raises:
            ValueError: If the backend is not 'numpy' or 'torch'.
            ImportError: If switching to 'torch' but it's not installed.
        """
        if backend not in ["numpy", "torch"]:
            # Add support for "cupy" explicitly if autoray handles it well?
            raise ValueError(f"Backend must be 'numpy' or 'torch', got '{backend}'")

        if backend == "torch" and not _torch_available:
            raise ImportError("Cannot switch backend to 'torch' because it is not installed.")

        target_device = self._device
        if backend == "numpy":
            target_device = "cpu" # Numpy only runs on CPU
        elif backend == "torch":
            # If switching to torch, keep current device if possible (cpu or cuda)
            # If current device is cuda, it's already compatible.
            # If current device is cpu, it's compatible.
            pass

        self._to_backend_and_device(backend, target_device)

    def _to_backend_and_device(self, target_backend: str, target_device: str) -> None:
        """
        Internal method to move data arrays and ibins to the target backend and device.

        Uses autoray's `anp.asarray` for conversion.

        Args:
            target_backend: The target backend ('numpy' or 'torch').
            target_device: The target device ('cpu' or 'cuda').
        """
        if target_backend == self._backend and target_device == self._device:
            logger.debug(f"Data '{self.name}' already on backend='{target_backend}', device='{target_device}'. No change needed.")
            return

        logger.info(f"Moving data '{self.name}' from backend='{self._backend}' device='{self._device}' to backend='{target_backend}' device='{target_device}'")

        # --- Validate Compatibility ---
        if target_backend == "numpy" and target_device != "cpu":
            logger.warning(f"Numpy backend only supports 'cpu' device. Forcing device to 'cpu'.")
            target_device = "cpu"
        if target_backend == "torch" and target_device == "cuda" and (not _torch_available or not torch.cuda.is_available()):
            logger.warning(f"Cannot move to torch/cuda (torch installed: {_torch_available}, cuda available: {torch.cuda.is_available() if _torch_available else False}). Moving to torch/cpu instead.")
            target_device = "cpu"

        # --- Convert Arrays ---
        # Attributes to convert
        keys_to_convert = ["_hnd_on", "_hnd_bk", "_hnd_bk_err2", "_hnd_valid"]

        try:
            for key in keys_to_convert:
                current_val = getattr(self, key)
                # Check if it's an array-like object that needs conversion
                # Exclude None and Ellipsis
                if current_val is not None and current_val is not ...:
                     # Use autoray's asarray for conversion
                     # Need to handle device placement explicitly for torch
                     if target_backend == "torch":
                         # Convert to torch tensor first (if not already) then move device
                         torch_tensor = anp.asarray(current_val, like="torch")
                         new_val = torch_tensor.to(target_device)
                     else: # target_backend == "numpy"
                         new_val = anp.asarray(current_val, like="numpy") # device is implicitly cpu

                     setattr(self, key, new_val)
                     logger.debug(f"Converted attribute {key} to backend='{target_backend}' device='{target_device}'")

            # Convert ibins (list of arrays)
            if self._ibins is not None:
                new_ibins = []
                for ibin_array in self._ibins:
                    if ibin_array is not None: # Should not be None, but check
                        if target_backend == "torch":
                             torch_tensor = anp.asarray(ibin_array, like="torch")
                             new_ibin = torch_tensor.to(target_device)
                        else:
                             new_ibin = anp.asarray(ibin_array, like="numpy")
                        new_ibins.append(new_ibin)
                    else:
                        new_ibins.append(None) # Should not happen
                self._ibins = new_ibins
                logger.debug(f"Converted attribute _ibins to backend='{target_backend}' device='{target_device}'")

        except Exception as e:
            logger.error(f"Error during backend/device conversion for '{self.name}': {e}")
            # Consider reverting changes or raising the error
            raise

        # Update internal state
        self._backend = target_backend
        self._device = target_device
        logger.info(f"Data '{self.name}' successfully moved to backend='{self._backend}' device='{self._device}'")


    def _compress(self) -> 'base_data_binned':
        """
        Compresses the data inplace by removing bins where the validity mask is False.

        Updates `_hnd_*` arrays and `_ibins` to reflect the compressed data.
        If all remaining bins are valid, `_hnd_valid` is set to Ellipsis.

        Returns:
            The instance itself (self) after modification.
        """
        logger.debug(f"Starting compression for data object '{self.name}'...")

        # --- Pre-checks ---
        if self._hnd_valid is ...:
            logger.debug("Compression skipped: hnd_valid is Ellipsis (all valid).")
            return self
        if self._hnd_valid is None:
             logger.warning("Compression skipped: hnd_valid is None.")
             return self
        if self._ibins is None:
             logger.warning("Compression skipped: _ibins is None.")
             return self

        # Ensure hnd_valid is a boolean array
        try:
            hnd_valid_bool = anp.astype(self._hnd_valid, bool, like=self._backend)
            # Ensure device consistency if needed (autoray might handle this)
            if self._backend == "torch":
                 hnd_valid_bool = hnd_valid_bool.to(self._device)

        except Exception as e:
             logger.error(f"Could not convert _hnd_valid to boolean array for compression: {e}")
             return self

        if not anp.any(hnd_valid_bool):
            logger.warning(f"No valid data bins found for '{self.name}' during compression. Data arrays might become empty.")
            # Decide how to handle this: clear arrays, raise error, or proceed?
            # Proceeding might lead to empty arrays. Let's clear them.
            shape_zero = list(hnd_valid_bool.shape)
            for i in range(len(shape_zero)): shape_zero[i]=0 # Make dim size 0
            empty_array = anp.zeros(tuple(shape_zero), like=self._backend, device=self._device)
            self._hnd_on = copy.deepcopy(empty_array)
            self._hnd_bk = copy.deepcopy(empty_array)
            self._hnd_bk_err2 = copy.deepcopy(empty_array) if self._hnd_bk_err2 is not None else None
            self._hnd_valid = copy.deepcopy(empty_array.astype(bool)) # Empty boolean array
            # Update ibins to reflect zero size? Or set to None?
            self._ibins = [anp.array([], dtype=int, like=self._backend, device=self._device) for _ in self._ibins] # Empty index arrays
            return self


        # --- Calculate Slices ---
        slice_sel = []
        ndim = len(self._ibins)
        if hnd_valid_bool.ndim != ndim:
             logger.error(f"Dimension mismatch: hnd_valid ({hnd_valid_bool.ndim}D) vs _ibins ({ndim} axes). Cannot compress.")
             return self

        for i in range(ndim):
            # Axes to sum over (all except the current one)
            axis = tuple(j for j in range(ndim) if j != i)
            # Project validity onto the current axis
            h1d_valid = anp.sum(hnd_valid_bool, axis=axis) > 0 # Check if any bin along other axes is valid

            # Find the first and last valid indices along this axis
            if self._backend == "torch":
                # nonzero returns tuple of tensors, take the first tensor for the single dimension
                valid_indices = anp.nonzero(h1d_valid, as_tuple=True)[0]
            else: # numpy/cupy
                valid_indices = anp.nonzero(h1d_valid)[0]

            if len(valid_indices) == 0:
                 # This shouldn't happen if anp.any(hnd_valid_bool) was True, but safety check
                 logger.warning(f"Axis {i} has no valid bins after projection, despite overall valid bins existing.")
                 # Fallback: create an empty slice? Or use full slice? Using empty slice.
                 slice_sel.append(slice(0, 0)) # Empty slice
                 continue


            index_0 = anp.min(valid_indices).item() # Get integer value
            index_1 = anp.max(valid_indices).item() # Get integer value

            slice_sel.append(slice(index_0, index_1 + 1)) # Slice includes index_1

        slice_sel = tuple(slice_sel)
        logger.debug(f"Calculated compression slice: {slice_sel}")

        # --- Apply Slices ---
        new_ibins = []
        try:
            for i in range(ndim):
                # Apply slice to the original index array for this dimension
                original_ibin = self._ibins[i]
                compressed_ibin = original_ibin[slice_sel[i]]
                new_ibins.append(copy.deepcopy(compressed_ibin)) # Store deep copy
            self._ibins = new_ibins
            logger.debug("Applied compression slice to _ibins.")

            # Apply slice to data arrays
            keys_to_slice = ["_hnd_on", "_hnd_bk", "_hnd_bk_err2", "_hnd_valid"]
            for key in keys_to_slice:
                hnd = getattr(self, key)
                # Only slice if it's an array (not None or Ellipsis)
                if hnd is not None and hnd is not ...:
                    # Check if the array actually has data before slicing
                    if anp.size(hnd) > 0:
                        # Ensure slice dimensions match array dimensions
                        if len(slice_sel) == hnd.ndim:
                             compressed_hnd = hnd[slice_sel]
                             setattr(self, key, copy.deepcopy(compressed_hnd)) # Store deep copy
                             logger.debug(f"Applied compression slice to {key}.")
                        else:
                             logger.warning(f"Dimension mismatch when slicing {key}: slice {len(slice_sel)}D, array {hnd.ndim}D. Skipping slice for this array.")
                    else:
                         logger.debug(f"Skipping slice for {key} as it is already empty.")


        except IndexError as e:
             logger.error(f"Error applying compression slice {slice_sel}: {e}. Compression aborted.")
             # Consider reverting changes made so far? Difficult state to recover.
             return self
        except Exception as e:
             logger.error(f"Unexpected error during compression: {e}. Compression aborted.")
             return self


        # --- Final Check: Set hnd_valid to Ellipsis if all remaining bins are valid ---
        final_hnd_valid = getattr(self, "_hnd_valid")
        if final_hnd_valid is not ... and final_hnd_valid is not None:
             if anp.all(final_hnd_valid):
                 logger.debug("All remaining bins are valid. Setting _hnd_valid to Ellipsis.")
                 self._hnd_valid = ...

        #logger.info(f"Compression finished for data object '{self.name}'.")
        return self

    def __getitem__(self, indexes: Union[int, slice, Tuple[Union[int, slice], ...]]) -> 'base_data_binned':
        """
        Provides slicing capabilities for the binned data.

        Creates a *new*, independent `base_data_binned` object containing the
        sliced data arrays and corresponding sliced bin indices.

        Args:
            indexes: Index or slice tuple, similar to numpy array indexing.

        Returns:
            A new base_data_binned instance containing the sliced data.

        Raises:
            RuntimeError: If data arrays or ibins are not set before slicing.
            IndexError: If the provided indexes are invalid for the data dimensions.
        """
        logger.debug(f"Slicing data object '{self.name}' with indexes: {indexes}")

        # --- Pre-checks ---
        if self._hnd_on is None or self._ibins is None:
            raise RuntimeError(f"Cannot slice '{self.name}': Data arrays (e.g., hnd_on) or ibins are not set.")

        # --- Input Validation and Normalization (similar to data_hu.__getitem__) ---
        if not isinstance(indexes, tuple):
            indexes = (indexes,)

        current_ndim = len(self._ibins)
        if len(indexes) > current_ndim:
            raise IndexError(f"Too many indices ({len(indexes)}) for data with dimension {current_ndim}")

        # Pad with slice(None) for trailing dimensions
        indexes = indexes + (slice(None),) * (current_ndim - len(indexes))

        # Replace integers with slices
        indexes = tuple(slice(item, item + 1, 1) if isinstance(item, int) else item for item in indexes)

        # --- Create New Object and Slice Data ---
        obj = base_data_binned() # Create a new instance of the base class
        obj._name = self.name + "_slice" # Modify name
        obj._backend = self._backend # Inherit backend/device
        obj._device = self._device

        try:
            # Slice ibins first to ensure consistency
            new_ibins = []
            # Corrected loop: iterate through indexes along with their dimension index
            for i, index_slice in enumerate(indexes):
                 original_ibin = self._ibins[i]
                 # Ensure index_slice is actually a slice before using it to index
                 # The normalization step above should guarantee this
                 sliced_ibin = original_ibin[index_slice]
                 new_ibins.append(copy.deepcopy(sliced_ibin))
            obj._ibins = new_ibins

            # Slice data arrays
            obj._hnd_on = copy.deepcopy(self.hnd_on[indexes])
            obj._hnd_bk = copy.deepcopy(self.hnd_bk[indexes])

            if self._hnd_bk_err2 is not None:
                obj._hnd_bk_err2 = copy.deepcopy(self._hnd_bk_err2[indexes])
            else:
                obj._hnd_bk_err2 = None

            if self._hnd_valid is not ...:
                 # Check if hnd_valid is actually an array before slicing
                 if hasattr(self._hnd_valid, '__getitem__'):
                     obj._hnd_valid = copy.deepcopy(self._hnd_valid[indexes])
                     # Check if the sliced validity mask is now all True
                     if obj._hnd_valid is not ... and anp.all(obj._hnd_valid):
                          obj._hnd_valid = ... # Set to Ellipsis if all true
                 else: # Should not happen if validation is correct, but safety check
                     obj._hnd_valid = self._hnd_valid # Keep Ellipsis if it was Ellipsis
            else:
                 obj._hnd_valid = ... # Preserve Ellipsis

        except IndexError as e:
            logger.error(f"Error applying slice {indexes} to data/ibins of '{self.name}': {e}")
            raise IndexError(f"Error applying slice {indexes}: {e}")
        except Exception as e:
            logger.error(f"Unexpected error during slicing of '{self.name}': {e}")
            raise

        logger.debug(f"Created sliced data object '{obj.name}'")
        return obj


    # __repr__ is inherited from base_data


# --- Selector Classes (Example Structure) ---
# These were previously defined outside the base classes.
# Keeping them separate might be better unless they are tightly coupled.

class base_selector(ABC): # Abstract base for selectors
     """Abstract base class for data selectors."""
     @abstractmethod
     def apply(self, data: base_data) -> base_data:
         """Applies the selection logic to a data object."""
         pass

class base_selector_binned(base_selector):
    """
    Base class for selectors operating on binned data.
    Allows selection based on bin indices and/or custom functions.
    """
    def __init__(self, *ibins: Optional[np.ndarray]) -> None:
        """
        Initializes the selector with target bin indices for each dimension.

        Args:
            *ibins: A sequence of optional numpy arrays. Each array corresponds
                    to an axis and contains the integer indices to select along
                    that axis. Use None to select all bins along an axis.
        """
        # Store indices using numpy for potential boolean indexing later
        self.ibins_select: List[Optional[np.ndarray]] = [
            np.asarray(item) if item is not None else None for item in ibins
        ]
        self._fun_sel: Optional[Callable[..., NDArray]] = None # Custom selection function

    def set_fun_sel(self, fun_sel: Callable[..., NDArray]) -> None:
        """
        Sets a custom selection function.

        The function should accept index arrays for each dimension as input
        (matching the dimensions of the data being filtered) and return a
        boolean array of the same shape, indicating which elements to keep.

        Args:
            fun_sel: A callable function. Example signature:
                     `def my_func(idx_dim0, idx_dim1, ...): -> bool_array`
        """
        self._fun_sel = fun_sel

    def apply(self, data: base_data_binned) -> base_data_binned:
        """
        Applies the selection criteria to a binned data object.

        This method modifies the `hnd_valid` mask of the data object inplace
        based on the selector's criteria. It then calls `_compress`.

        Args:
            data: The base_data_binned object to apply the selection to.

        Returns:
            The modified data object.

        Raises:
            ValueError: If the dimensionality of the selector doesn't match the data.
            RuntimeError: If the data object is not properly initialized.
        """
        logger.debug(f"Applying selector {self!r} to data '{data.name}'")

        if data._ibins is None or data._hnd_on is None:
             raise RuntimeError(f"Cannot apply selector: Data object '{data.name}' (ibins or hnd_on) not initialized.")

        ndim_data = len(data._ibins)
        ndim_selector = len(self.ibins_select)

        if ndim_selector != ndim_data:
            raise ValueError(f"Selector dimension ({ndim_selector}) does not match data dimension ({ndim_data}).")

        # --- Generate Full Index Grid ---
        # We need the indices corresponding to the *current* data bins (after potential compression)
        # Use meshgrid with the current _ibins arrays
        # Note: meshgrid can be memory intensive for large dimensions/bins
        try:
            current_indices_grid = anp.meshgrid(*data._ibins, indexing="ij", sparse=False)
            # Ensure grid is on the correct device/backend
            current_indices_grid = [anp.asarray(grid, like=data.backend, device=data.device) for grid in current_indices_grid]
        except MemoryError:
             logger.error("MemoryError creating index grid for selection. Data might be too large.")
             raise
        except Exception as e:
             logger.error(f"Error creating index grid: {e}")
             raise


        # --- Calculate Selection Mask ---
        # Start with an all-True mask matching the current data shape
        current_shape = data.hnd_on.shape
        selection_mask = anp.full(current_shape, True, dtype=bool, like=data.backend, device=data.device)

        # Apply bin index selection
        for i in range(ndim_data):
            ibin_select_arr = self.ibins_select[i]
            if ibin_select_arr is not None:
                # Check which elements of the grid for this dimension are in the selection list
                axis_mask = anp.isin(current_indices_grid[i], ibin_select_arr)
                selection_mask &= axis_mask # Combine with overall mask

        # Apply custom function selection
        if self._fun_sel is not None:
            try:
                # Pass the index grid arrays to the custom function
                fun_mask = self._fun_sel(*current_indices_grid)
                if fun_mask.shape != current_shape:
                     raise ValueError(f"Custom selection function returned mask with wrong shape ({fun_mask.shape}), expected {current_shape}")
                selection_mask &= anp.asarray(fun_mask, dtype=bool, like=data.backend, device=data.device)
            except Exception as e:
                 logger.error(f"Error applying custom selection function: {e}")
                 raise # Or handle more gracefully?

        # --- Combine with Existing Validity Mask ---
        current_valid_mask = data.hnd_valid
        if current_valid_mask is ...:
            # If currently all valid, the new mask is just the selection mask
            new_valid_mask = selection_mask
        elif current_valid_mask is None:
             logger.warning(f"Data object '{data.name}' has hnd_valid=None. Cannot apply selector.")
             return data # Or raise error?
        else:
            # Combine the existing validity mask with the new selection mask
            # Ensure they are compatible (same backend/device) - should be if data methods work
            new_valid_mask = current_valid_mask & selection_mask

        # --- Update Data Object ---
        # Set the new validity mask, which triggers compression
        data.hnd_valid = new_valid_mask

        logger.debug(f"Finished applying selector to data '{data.name}'.")
        return data

    def __repr__(self) -> str:
        """String representation of the selector."""
        ibin_repr = ", ".join([f"{a.tolist() if a is not None else None}" for a in self.ibins_select])
        fun_repr = f", fun_sel={self._fun_sel.__name__}" if self._fun_sel else ""
        return f"<{self.__class__.__name__} ibins=[{ibin_repr}]{fun_repr}>"

