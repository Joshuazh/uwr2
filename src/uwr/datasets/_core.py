"""
Core module for dataset handling in the uwr package.

Defines abstract base classes for data representation (`base_data`),
binned data (`base_data_binned`), and data selection (`base_selector`,
`base_selector_binned`). These classes provide foundational structures
and functionalities like saving/loading, backend/device management,
data compression, and selection application.

The module implements a hierarchical structure:
- `base_data`: Abstract base class for all data objects with save/load functionality
- `base_data_binned`: Extension of `base_data` for n-dimensional binned data
- `base_selector`: Abstract base class for data selection operations
- `base_selector_binned`: Extension of `base_selector` for binned data selection

This module serves as the foundation for more specific dataset implementations
in the uwr package, providing common interfaces and behaviors.
"""
from abc import ABC, abstractmethod
import pickle
import os
import copy
from typing import Type, TypeVar, Optional, List, Union, Tuple, Callable, Literal, Any  # Added Any
import numpy as np
import logging
import lazy_loader

# Use try-except for optional torch import
try:
    import torch
    _torch_available = True
except ImportError:
    _torch_available = False
    torch = None  # Define torch as None if not available


from autoray import numpy as anp  # Use autoray for backend-agnostic array operations
from .. import util

NDArray = util.constants.NDArray


logger = logging.getLogger(__name__)

# Type variable for the class itself, used in classmethods like load
T_base_data = TypeVar("T_base_data", bound="base_data")
T_base_data_binned = TypeVar("T_base_data_binned", bound="base_data_binned")


class base_data(ABC):  # Inherit from ABC (Abstract Base Class)
    """
    Abstract base class for handling dataset loading and saving.

    Provides common save/load functionality using pickle serialization.
    Subclasses are expected to define the actual data structure and
    any specific loading logic beyond simple unpickling.

    This class serves as the foundation for all data objects in the uwr package,
    establishing a consistent interface for serialization and identification.
    All derived classes should maintain compatibility with the pickle-based
    save/load mechanism.

    Attributes:
        _name (str): Internal storage for the name of the data object.
    """

    _name: str = "base_data"  # Default name for instances of this base class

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

        Uses the highest pickle protocol for efficiency and compatibility.
        Ensures the output directory exists before attempting to save.

        Args:
            outfile: The path to the file where the object should be saved.

        Raises:
            IOError: If there is an error writing the file (e.g., permissions).
            pickle.PicklingError: If the object cannot be pickled.
            Exception: Other potential exceptions during file operations.
        """
        logger.info(
            f"Attempting to save data object '{self.name}' to {outfile} using pickle"
        )
        # Ensure the output directory exists
        outdir = os.path.dirname(outfile)
        if outdir:  # Only create if outfile includes a directory part
            os.makedirs(outdir, exist_ok=True)

        try:
            with open(outfile, "wb") as f:
                # Use the highest available pickle protocol
                pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
            logger.info(f"Data object '{self.name}' saved successfully to {outfile}")
        except (IOError, pickle.PicklingError) as e:
            logger.error(f"Failed to save data object '{self.name}' to {outfile}: {e}")
            raise  # Re-raise the caught exception
        except Exception as e:
            logger.error(f"An unexpected error occurred during save: {e}")
            raise # Re-raise unexpected exceptions

    @classmethod
    def load(cls: Type[T_base_data], infile: str) -> T_base_data:
        """
        Loads a data object instance from a pickle file.

        Performs type checking to ensure the loaded object is an instance
        of the class (or a subclass) from which this method is called.

        Args:
            infile: The path to the pickle file.

        Returns:
            An instance of the class (or subclass specified by `cls`),
            loaded from the file.

        Raises:
            FileNotFoundError: If the input file does not exist.
            IOError: If there is an error reading the file.
            pickle.UnpicklingError: If the file content cannot be unpickled
                                    (e.g., corrupted file, incompatible pickle version).
            EOFError: If the file is empty or truncated.
            TypeError: If the unpickled object is not an instance of `cls`.
            Exception: Other potential exceptions during file operations or unpickling.
        """
        logger.info(
            f"Attempting to load {cls.__name__} object from {infile} using pickle"
        )
        if not os.path.exists(infile):
            logger.error(f"File not found: {infile}")
            raise FileNotFoundError(f"File not found: {infile}")

        try:
            with open(infile, "rb") as f:
                obj = pickle.load(f)

            # Validate the type of the loaded object
            if not isinstance(obj, cls):
                logger.error(
                    f"Loaded object type mismatch: expected {cls.__name__} or subclass, got {type(obj).__name__}"
                )
                raise TypeError(
                    f"Loaded object is type {type(obj).__name__}, expected {cls.__name__} or subclass"
                )

            logger.info(
                f"Data object '{obj.name}' (type: {type(obj).__name__}) loaded successfully from {infile}"
            )
            return obj
        except (IOError, pickle.UnpicklingError, EOFError) as e:
            logger.error(f"Failed to load data object from {infile}: {e}")
            raise  # Re-raise the caught exception
        except TypeError as e: # Catch the type error we might raise explicitly
             logger.error(f"Type validation failed after loading from {infile}: {e}")
             raise
        except Exception as e:
            logger.error(f"An unexpected error occurred during load: {e}")
            raise # Re-raise unexpected exceptions


    def __repr__(self) -> str:
        """
        Provides a developer-friendly string representation.
        
        Returns:
            str: A string representation of the object showing its class name and name attribute.
        """
        return f"<{self.__class__.__name__} name='{self.name}'>"


class base_data_binned(base_data):
    """
    Base class for n-dimensional binned data, extending `base_data`.

    Manages histogram-like data arrays ('on' counts, background counts,
    validity mask, background errors) and supports operations across
    different numerical backends (NumPy, PyTorch) and devices (CPU, CUDA)
    using `autoray`. Includes functionality for data compression based on
    a validity mask.

    Attributes:
        _hnd_on (Optional[NDArray]): N-dimensional array of 'on' region counts.
        _hnd_bk (Optional[NDArray]): N-dimensional array of background counts.
        _hnd_valid (Union[NDArray, Any, None]):
            Boolean mask indicating valid bins. Shape must match `_hnd_on`.
            `Ellipsis (...)` indicates all bins are valid. `None` means unset.
        _hnd_bk_err2 (Optional[NDArray]): N-dimensional array of squared errors
            on the background counts. Shape must match `_hnd_on`.
        _ibins (Optional[List[NDArray]]): List of 1D arrays, where each array
            contains the original indices for the corresponding axis after
            compression. `None` if data is not compressed or structure unknown.
        _backend (str): The current array backend ('numpy' or 'torch').
                        Determined automatically or set explicitly.
        _device (str): The current compute device ('cpu' or 'cuda').
                       Determined automatically or set explicitly.
    """

    def __init__(self) -> None:
        """
        Initializes the binned data object.

        Sets the default name and determines the initial backend and device
        based on PyTorch availability and CUDA capability. Data arrays are
        initialized to None.
        """
        super().__init__()  # Call base class __init__
        self._name: str = "base_data_binned"  # More specific default name

        # Data arrays, initialized to None
        self._hnd_on: Optional[NDArray] = None
        self._hnd_bk: Optional[NDArray] = None
        self._hnd_valid: Union[NDArray, Any, None] = (
            None  # Start as None, becomes Ellipsis or array upon setting # Changed type(Ellipsis) to Any
        )
        self._hnd_bk_err2: Optional[NDArray] = None

        # List of original bin indices for each axis after compression
        self._ibins: Optional[List[NDArray]] = None

        # Determine default backend and device based on environment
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

        logger.debug(
            f"Initialized {self._name} with backend='{self._backend}' and device='{self._device}'"
        )

    # --- Data Array Properties ---
    @property
    def hnd_on(self) -> NDArray:
        """
        Gets the 'on' counts histogram array.

        Raises:
            RuntimeError: If the `_hnd_on` attribute has not been set.
        """
        if self._hnd_on is None:
            raise RuntimeError(f"'hnd_on' is not set for data object '{self.name}'")
        return self._hnd_on

    @property
    def hnd_bk(self) -> NDArray:
        """
        Gets the background counts histogram array.

        Raises:
            RuntimeError: If the `_hnd_bk` attribute has not been set.
        """
        if self._hnd_bk is None:
            raise RuntimeError(f"'hnd_bk' is not set for data object '{self.name}'")
        return self._hnd_bk

    @property
    def hnd_valid(self) -> Union[NDArray, Any]: # Changed type(Ellipsis) to Any
        """
        Gets the validity mask array or Ellipsis.

        Returns `Ellipsis` if all bins are considered valid (implicitly or
        explicitly set).

        Raises:
            RuntimeError: If the `_hnd_valid` attribute is still `None` (unset).
        """
        if self._hnd_valid is None:  # Check for None explicitly
            raise RuntimeError(f"'hnd_valid' is not set for data object '{self.name}'")
        return self._hnd_valid

    @hnd_valid.setter
    def hnd_valid(self, value: Union[NDArray, Any]) -> None: # Changed type(Ellipsis) to Any
        """
        Sets the validity mask and triggers data compression.

        The validity mask determines which bins are considered in analyses.
        Setting this property automatically calls the `_compress` method
        to potentially reduce the size of the data arrays based on the mask.

        Args:
            value: A boolean array of the same shape as `hnd_on`/`hnd_bk`,
                   or `Ellipsis (...)` if all bins are valid.

        Raises:
            ValueError: If `value` is an array and its shape doesn't match
                        `hnd_on` (if `hnd_on` is already set).
                        (Note: Shape validation is currently commented out).
        """
        # Optional: Add shape validation if value is an array
        # if isinstance(value, NDArray) and self._hnd_on is not None:
        #    if value.shape != self._hnd_on.shape:
        #        raise ValueError(f"Shape of hnd_valid ({value.shape}) must match hnd_on ({self._hnd_on.shape})")

        logger.debug(f"Setting hnd_valid for '{self.name}'. Triggering compression.")
        self._hnd_valid = value
        self._compress()  # Compress data arrays based on the new validity mask

    @property
    def hnd_bk_err2(self) -> NDArray:
        """
        Gets the squared background error array.

        Raises:
            RuntimeError: If the `_hnd_bk_err2` attribute has not been set.
        """
        if self._hnd_bk_err2 is None:
            # Consider if a default calculation (e.g., Poisson error = background)
            # should be implemented here if not set, or if it must always be
            # provided explicitly. Currently, it must be set explicitly.
            raise RuntimeError(
                f"'hnd_bk_err2' is not set for data object '{self.name}'"
            )
        return self._hnd_bk_err2

    # --- Backend and Device Properties ---
    @property
    def device(self) -> str:
        """Gets the current compute device ('cpu' or 'cuda')."""
        return self._device

    @device.setter
    def device(self, device: str) -> None:
        """
        Sets the target compute device ('cpu' or 'cuda') and moves data.

        Moves all internal data arrays (`_hnd_on`, `_hnd_bk`, `_hnd_valid`,
        `_hnd_bk_err2`, `_ibins`) to the specified device.

        Automatically updates the backend via `_to_backend_and_device` if
        necessary (e.g., moving to 'cuda' requires the 'torch' backend).

        Args:
            device: The target device ("cpu" or "cuda").

        Raises:
            ValueError: If the specified `device` is not 'cpu' or 'cuda'.
            ImportError: If moving to 'cuda' requires PyTorch but it's not installed
                         or CUDA is unavailable.
        """
        if device not in ["cpu", "cuda"]:
            raise ValueError(f"Device must be 'cpu' or 'cuda', got '{device}'")

        target_backend = self._backend
        # Moving to CUDA requires the torch backend
        if device == "cuda":
            if not _torch_available:
                raise ImportError(
                    "Cannot move data to 'cuda' device without 'torch' installed."
                )
            if not torch.cuda.is_available():
                 raise RuntimeError(
                    "Cannot move data to 'cuda' device as CUDA is not available."
                 )
            target_backend = "torch"
        # Moving to CPU: If currently on torch, stay on torch/cpu by default.
        # If currently on numpy, stay on numpy/cpu.
        # _to_backend_and_device handles the conversion logic.

        self._to_backend_and_device(target_backend, device)

    @property
    def backend(self) -> str:
        """Gets the current array backend ('numpy' or 'torch')."""
        return self._backend

    @backend.setter
    def backend(self, backend: str) -> None:
        """
        Sets the target array backend ('numpy' or 'torch') and moves data.

        Moves all internal data arrays (`_hnd_on`, `_hnd_bk`, `_hnd_valid`,
        `_hnd_bk_err2`, `_ibins`) to the specified backend.

        Automatically updates the device via `_to_backend_and_device` if
        necessary (e.g., the 'numpy' backend requires the 'cpu' device).

        Args:
            backend: The target backend ('numpy' or 'torch').

        Raises:
            ValueError: If the specified `backend` is not 'numpy' or 'torch'.
            ImportError: If switching to 'torch' but PyTorch is not installed.
        """
        if backend not in ["numpy", "torch"]:
            # Future: Could potentially add "cupy" if autoray handles it seamlessly.
            raise ValueError(f"Backend must be 'numpy' or 'torch', got '{backend}'")

        if backend == "torch" and not _torch_available:
            raise ImportError(
                "Cannot switch backend to 'torch' because it is not installed."
            )

        target_device = self._device
        # Numpy backend only runs on CPU
        if backend == "numpy":
            target_device = "cpu"
        # Switching to torch: Keep current device if possible (cpu or cuda).
        # _to_backend_and_device handles validation and conversion.

        self._to_backend_and_device(backend, target_device)

    def _to_backend_and_device(self, target_backend: str, target_device: str) -> None:
        """
        Internal method to move data arrays and ibins to the target backend/device.

        Uses `autoray.numpy.asarray` for backend conversion and PyTorch's `.to()`
        method for device placement when the target is 'torch'. Handles validation
        of backend/device compatibility.

        Args:
            target_backend: The target backend ('numpy' or 'torch').
            target_device: The target device ('cpu' or 'cuda').

        Raises:
            RuntimeError: If conversion fails for any reason.
        """
        if target_backend == self._backend and target_device == self._device:
            logger.debug(
                f"Data '{self.name}' already on backend='{target_backend}', device='{target_device}'. No change needed."
            )
            return

        logger.info(
            f"Moving data '{self.name}' from backend='{self._backend}' device='{self._device}' to backend='{target_backend}' device='{target_device}'"
        )

        # --- Validate Compatibility and Adjust Targets ---
        if target_backend == "numpy" and target_device != "cpu":
            logger.warning(
                "Numpy backend only supports 'cpu' device. Forcing device to 'cpu'."
            )
            target_device = "cpu" # Force CPU for numpy

        if target_backend == "torch":
            if not _torch_available:
                 # This should ideally be caught by the setter, but double-check
                 logger.error("Cannot move to torch backend: PyTorch not installed.")
                 raise ImportError("Cannot move to torch backend: PyTorch not installed.")
            if target_device == "cuda" and not torch.cuda.is_available():
                logger.warning(
                    f"Cannot move to torch/cuda (CUDA not available). Moving to torch/cpu instead."
                )
                target_device = "cpu" # Fallback to CPU if CUDA requested but unavailable

        # --- Convert Arrays ---
        # List of attribute names holding array data to be converted
        keys_to_convert = ["_hnd_on", "_hnd_bk", "_hnd_bk_err2", "_hnd_valid"]

        try:
            # Convert main data arrays
            for key in keys_to_convert:
                current_val = getattr(self, key)
                # Check if it's an array-like object that needs conversion
                # Exclude None and Ellipsis (which doesn't need conversion)
                if current_val is not None and current_val is not ...:
                    # Use autoray's asarray for backend conversion
                    # Handle device placement explicitly for torch
                    if target_backend == "torch":
                        # Convert to torch tensor first (if not already), then move device
                        torch_tensor = anp.asarray(current_val, like="torch")
                        new_val = torch_tensor.to(target_device)
                    else:  # target_backend == "numpy"
                        # Convert to numpy array (device is implicitly cpu)
                        new_val = anp.asarray(current_val, like="numpy")

                    setattr(self, key, new_val)
                    logger.debug(
                        f"Converted attribute {key} to backend='{target_backend}' device='{target_device}'"
                    )

            # Convert _ibins (list of arrays)
            if self._ibins is not None:
                new_ibins = []
                for ibin_array in self._ibins:
                    if ibin_array is not None: # Each element should be an array
                        if target_backend == "torch":
                            torch_tensor = anp.asarray(ibin_array, like="torch")
                            new_ibin = torch_tensor.to(target_device)
                        else: # target_backend == "numpy"
                            new_ibin = anp.asarray(ibin_array, like="numpy")
                        new_ibins.append(new_ibin)
                    else:
                        # This case should ideally not happen if _ibins is properly managed
                        new_ibins.append(None)
                        logger.warning(f"Found None element in _ibins during conversion for '{self.name}'.")
                self._ibins = new_ibins
                logger.debug(
                    f"Converted attribute _ibins to backend='{target_backend}' device='{target_device}'"
                )

        except Exception as e:
            logger.error(
                f"Error during backend/device conversion for '{self.name}': {e}"
            )
            # Consider attempting to revert changes or simply raise the error
            raise RuntimeError(f"Failed to convert data for '{self.name}' to {target_backend}/{target_device}") from e

        # Update internal state tracking backend and device
        self._backend = target_backend
        self._device = target_device
        logger.info(
            f"Data '{self.name}' successfully moved to backend='{self._backend}' device='{self._device}'"
        )

    def _compress(self) -> "base_data_binned":
        """
        Compresses the data inplace based on the `_hnd_valid` mask.

        Removes bins where the validity mask is False across all dimensions.
        Updates `_hnd_on`, `_hnd_bk`, `_hnd_bk_err2`, `_hnd_valid`, and `_ibins`
        to reflect the compressed data structure.

        If, after projection, all remaining bins along an axis are valid,
        the corresponding slice becomes `slice(None)`. If the final `_hnd_valid`
        array contains only True values, it is replaced with `Ellipsis`.

        The `_ibins` attribute stores the original indices corresponding to the
        bins kept after compression for each dimension.

        Returns:
            The instance itself (`self`) after modification.

        Raises:
            RuntimeError: If compression fails due to dimension mismatches or
                          other processing errors.
        """
        logger.debug(f"Starting compression for data object '{self.name}'...")

        # --- Pre-checks ---
        if self._hnd_valid is ...:
            logger.debug("Compression skipped: hnd_valid is Ellipsis (all valid).")
            # Ensure ibins reflects the full range if it's None or inconsistent
            if self._ibins is None and self._hnd_on is not None:
                 self._ibins = [anp.arange(s, like=self._backend, device=self._device) for s in self._hnd_on.shape]
                 logger.debug("Initialized _ibins for uncompressed data.")
            return self
        if self._hnd_valid is None:
            logger.warning("Compression skipped: hnd_valid is None. Cannot determine valid bins.")
            return self
        # ibins should ideally be set before or during the first compression
        # If hnd_on exists but ibins doesn't, initialize ibins before compressing
        if self._ibins is None and self._hnd_on is not None:
             self._ibins = [anp.arange(s, like=self._backend, device=self._device) for s in self._hnd_on.shape]
             logger.debug("Initialized _ibins before compression.")
        elif self._ibins is None:
             logger.warning("Compression skipped: _ibins is None and shape information unavailable.")
             return self


        # Ensure hnd_valid is a boolean array on the correct backend/device
        try:
            hnd_valid_bool = anp.asarray(self._hnd_valid, dtype=bool, like=self._backend)
            if self._backend == "torch":
                hnd_valid_bool = hnd_valid_bool.to(self._device)
        except Exception as e:
            logger.error(
                f"Could not convert _hnd_valid to boolean array for compression: {e}"
            )
            raise RuntimeError("Failed to prepare validity mask for compression") from e

        # Check if there are any valid bins at all
        if not anp.any(hnd_valid_bool):
            logger.warning(
                f"No valid data bins found for '{self.name}' during compression. Data arrays will become empty."
            )
            # Handle the case of no valid bins: create empty arrays with correct ndim
            original_ndim = hnd_valid_bool.ndim
            empty_shape = (0,) * original_ndim
            empty_array_float = anp.zeros(empty_shape, dtype=float, like=self._backend, device=self._device) # Assuming float for counts/errors
            empty_array_bool = anp.zeros(empty_shape, dtype=bool, like=self._backend, device=self._device)

            self._hnd_on = copy.deepcopy(empty_array_float)
            self._hnd_bk = copy.deepcopy(empty_array_float)
            self._hnd_bk_err2 = (
                copy.deepcopy(empty_array_float) if self._hnd_bk_err2 is not None else None
            )
            self._hnd_valid = copy.deepcopy(empty_array_bool) # Empty boolean array
            # Update ibins to be empty arrays
            self._ibins = [
                anp.array([], dtype=int, like=self._backend, device=self._device)
                for _ in range(original_ndim)
            ]
            logger.info(f"Data arrays and ibins for '{self.name}' cleared due to no valid bins.")
            return self

        # --- Calculate Slices and New Indices ---
        slice_sel = [] # Will store slices for indexing the main arrays
        new_ibins = [] # Will store the updated index arrays for _ibins
        ndim = hnd_valid_bool.ndim

        if len(self._ibins) != ndim:
             logger.error(
                 f"Dimension mismatch: _hnd_valid ({ndim}D) vs _ibins ({len(self._ibins)} axes). Cannot compress."
             )
             raise RuntimeError("Dimension mismatch prevents compression.")

        try:
            for i in range(ndim):
                # Axes to sum over (all except the current one)
                axis_to_sum = tuple(j for j in range(ndim) if j != i)
                # Project validity onto the current axis: check if any bin along other axes is valid for each slice in this dim
                h1d_valid = anp.sum(hnd_valid_bool, axis=axis_to_sum) > 0

                # Get the indices where the projected validity is True
                if self._backend == "torch":
                    # nonzero returns a tuple of tensors, one for each dimension
                    valid_indices_axis = anp.nonzero(h1d_valid, as_tuple=True)[0]
                else:  # numpy/cupy
                    valid_indices_axis = anp.nonzero(h1d_valid)[0]

                if len(valid_indices_axis) == 0:
                    # This case should be caught by the anp.any(hnd_valid_bool) check earlier,
                    # but handle defensively.
                    logger.warning(f"Axis {i} has no valid bins after projection during compression for '{self.name}'. This might indicate an issue.")
                    # Create an empty slice/indices for this dimension
                    slice_sel.append(slice(0, 0)) # Empty slice
                    new_ibins.append(anp.array([], dtype=int, like=self._backend, device=self._device))
                    continue # Proceed to next dimension

                # Store the slice corresponding to the valid indices for this dimension
                # Note: Using advanced indexing with the boolean array `h1d_valid` directly
                # might be more efficient than creating slices if non-contiguous.
                # However, for simplicity and potential slicing later, we find min/max
                # ONLY IF the valid indices are contiguous. Otherwise, use boolean mask.

                # Check for contiguity (more complex than just min/max)
                # Let's use the boolean mask `h1d_valid` directly for indexing this axis.
                # This handles non-contiguous selections correctly.
                slice_sel.append(h1d_valid) # Use the boolean mask for selection

                # Update the corresponding ibins array
                original_ibin_axis = self._ibins[i]
                if original_ibin_axis is None:
                     logger.error(f"Cannot compress: _ibins[{i}] is None for '{self.name}'.")
                     raise RuntimeError(f"Missing original index information for axis {i}")
                # Select the original indices that correspond to the valid bins
                new_ibin_axis = original_ibin_axis[h1d_valid]
                new_ibins.append(new_ibin_axis)

            # --- Apply Compression ---
            selection_tuple = tuple(slice_sel)

            # Apply the selection to data arrays
            if self._hnd_on is not None:
                self._hnd_on = self._hnd_on[selection_tuple]
            if self._hnd_bk is not None:
                self._hnd_bk = self._hnd_bk[selection_tuple]
            if self._hnd_bk_err2 is not None:
                self._hnd_bk_err2 = self._hnd_bk_err2[selection_tuple]

            # Apply the selection to the validity mask itself
            self._hnd_valid = hnd_valid_bool[selection_tuple]

            # Update the ibins list
            self._ibins = new_ibins

            # Check if the resulting validity mask is now all True
            if anp.all(self._hnd_valid):
                logger.debug(f"All remaining bins are valid for '{self.name}'. Setting hnd_valid to Ellipsis.")
                self._hnd_valid = ... # Replace with Ellipsis if all true

            logger.info(f"Compression applied successfully to '{self.name}'. New shape (if applicable): {self._hnd_on.shape if self._hnd_on is not None else 'N/A'}")

        except Exception as e:
            logger.error(f"Error during compression calculation or application for '{self.name}': {e}")
            # Consider reverting changes or raising
            raise RuntimeError("Failed to apply compression") from e

        return self

    def __getitem__(
        self, item: Union[int, slice, Tuple[Union[int, slice], ...]]
    ) -> "base_data_binned":
        """
        Allows slicing the binned data object.

        Creates a new `base_data_binned` object containing a subset of the
        data defined by the slice `item`. Handles slicing of all data arrays
        (`_hnd_on`, `_hnd_bk`, `_hnd_valid`, `_hnd_bk_err2`) and updates
        `_ibins` accordingly.

        Args:
            item: An integer, slice, or tuple of integers/slices used for indexing
                  the data arrays along their dimensions.

        Returns:
            A new `base_data_binned` instance containing the sliced data.

        Raises:
            IndexError: If the slice `item` is invalid for the data dimensions.
            RuntimeError: If essential data arrays (`_hnd_on`, `_ibins`) are not set.
            TypeError: If `item` is not of a supported type.
        """
        logger.debug(f"Slicing data object '{self.name}' with item: {item}")

        # Ensure essential data is present
        if self._hnd_on is None:
            raise RuntimeError(f"Cannot slice '{self.name}': _hnd_on is not set.")
        if self._ibins is None:
             # Attempt to initialize ibins if possible, otherwise raise error
             if self._hnd_on is not None:
                 self._ibins = [anp.arange(s, like=self._backend, device=self._device) for s in self._hnd_on.shape]
                 logger.debug("Initialized _ibins before slicing.")
             else:
                 raise RuntimeError(f"Cannot slice '{self.name}': _ibins is not set and shape unknown.")


        # Create a new instance for the sliced data
        new_data = copy.deepcopy(self) # Start with a deep copy
        new_data.name = f"{self.name}_slice" # Give the new object a modified name

        try:
            # Apply the slice to the main data arrays
            new_data._hnd_on = self.hnd_on[item]
            if self._hnd_bk is not None:
                new_data._hnd_bk = self.hnd_bk[item]
            if self._hnd_bk_err2 is not None:
                new_data._hnd_bk_err2 = self.hnd_bk_err2[item]

            # Apply the slice to the validity mask if it's an array
            if self._hnd_valid is not ... and self._hnd_valid is not None:
                new_data._hnd_valid = self.hnd_valid[item]
            # If hnd_valid was Ellipsis, it remains Ellipsis for the slice

            # Apply the slice to the ibins (index arrays)
            new_ibins = []
            # Ensure 'item' is a tuple for consistent processing
            if not isinstance(item, tuple):
                item_tuple = (item,)
            else:
                item_tuple = item

            if len(item_tuple) > len(self._ibins):
                 raise IndexError(f"Too many indices for array: array is {len(self._ibins)}-dimensional, but {len(item_tuple)} were indexed")

            # Iterate through dimensions being sliced
            for i, slice_dim in enumerate(item_tuple):
                if i < len(self._ibins): # Check if index is within bounds of ibins
                     original_ibin_axis = self._ibins[i]
                     if original_ibin_axis is None:
                          raise RuntimeError(f"Cannot slice '{self.name}': _ibins[{i}] is None.")
                     # Apply the slice/index for this dimension to the corresponding ibin array
                     new_ibin_axis = original_ibin_axis[slice_dim]
                     new_ibins.append(new_ibin_axis)
                else:
                     # This case should be caught by the dimension check above
                     raise IndexError("Indexing error during ibins slicing.")

            # Keep remaining ibins dimensions that were not sliced
            if len(self._ibins) > len(item_tuple):
                 new_ibins.extend(self._ibins[len(item_tuple):])

            new_data._ibins = new_ibins

            # After slicing, the new data might be fully valid within its bounds
            if new_data._hnd_valid is not ... and new_data._hnd_valid is not None:
                 if anp.all(new_data._hnd_valid):
                      new_data._hnd_valid = ...

            logger.debug(f"Slice created: '{new_data.name}' with shape {new_data._hnd_on.shape}")
            return new_data

        except (IndexError, TypeError) as e:
            logger.error(f"Invalid slice operation on '{self.name}' with item {item}: {e}")
            raise # Re-raise slicing errors
        except Exception as e:
            logger.error(f"Unexpected error during slicing of '{self.name}': {e}")
            raise RuntimeError("Failed to create slice") from e


    def __repr__(self) -> str:
        """Provides a developer-friendly string representation for binned data."""
        shape_str = f"shape={self._hnd_on.shape}" if self._hnd_on is not None else "shape=unset"
        backend_str = f"backend='{self._backend}'"
        device_str = f"device='{self._device}'"
        valid_str = "valid=all" if self._hnd_valid is ... else (f"valid_shape={self._hnd_valid.shape}" if self._hnd_valid is not None else "valid=unset")
        return f"<{self.__class__.__name__} name='{self.name}', {shape_str}, {valid_str}, {backend_str}, {device_str}>"


# --- Selector Classes ---

class base_selector(ABC):  # Abstract base for selectors
    """
    Abstract base class for data selectors.

    Selectors define criteria or methods to choose specific subsets or aspects
    of a dataset. Subclasses must implement the `apply` method.
    
    This class establishes the interface for all selector objects in the uwr package,
    which are responsible for filtering or transforming data objects based on
    specific criteria. The selector pattern allows for flexible and composable
    data selection operations.
    """

    @abstractmethod
    def apply(self, data: base_data) -> base_data:
        """
        Applies the selection logic to the given data object.

        Args:
            data: The data object (`base_data` or subclass) to apply selection to.

        Returns:
            A new data object representing the selected subset or modified data.
            The exact type depends on the input data and selector implementation.
        """
        pass

    def __repr__(self) -> str:
        """
        Provides a basic developer-friendly string representation.
        
        Returns:
            str: A string representation of the selector showing its class name.
        """
        return f"<{self.__class__.__name__}>"


class base_selector_binned(base_selector):
    """
    Base class for selectors operating on `base_data_binned` objects.

    Provides functionality to apply a selection function based on the
    original bin indices (`_ibins`) of the binned data.

    Attributes:
        _ibins (Tuple[Optional[np.ndarray], ...]): Stores the original bin indices
            provided during initialization. These define the coordinate system
            for the selection function.
        _fun_sel (Optional[Callable[..., NDArray]]): The selection function.
            It should accept arrays corresponding to the axes defined by `_ibins`
            and return a boolean array indicating the selected bins.
    """

    def __init__(self, *ibins: Optional[np.ndarray]) -> None:
        """
        Initializes the binned selector.

        Args:
            *ibins: A variable number of optional NumPy arrays. Each array
                    represents the original indices for one dimension of the
                    data space the selector operates on. `None` can be used
                    as a placeholder if indices for a dimension are not needed
                    by the selection function.
        """
        super().__init__()
        # Store the provided original bin indices
        self._ibins: Tuple[Optional[np.ndarray], ...] = ibins
        # Initialize the selection function to None
        self._fun_sel: Optional[Callable[..., NDArray]] = None
        logger.debug(f"Initialized {self.__class__.__name__} with {len(ibins)} index arrays.")

    def set_fun_sel(self, fun_sel: Callable[..., NDArray]) -> None:
        """
        Sets the selection function.

        The function provided will be used in the `apply` method to determine
        which bins to keep. It should accept arguments corresponding to the
        dimensions defined by `_ibins` during initialization and return a
        boolean array.

        Args:
            fun_sel: A callable function that takes coordinate arrays as input
                     and returns a boolean mask.
        """
        self._fun_sel = fun_sel
        logger.debug(f"Selection function set for {self.__class__.__name__}.")


    def apply(self, data: base_data_binned) -> base_data_binned:
        """
        Applies the selection function to a `base_data_binned` object.

        This method generates a new validity mask based on the selector's
        `_fun_sel` and the data's current `_ibins`. It creates a copy of the
        input data and sets the new validity mask on the copy, triggering
        its `_compress` method.

        Args:
            data: The `base_data_binned` object to apply the selection to.

        Returns:
            A new `base_data_binned` object with the selection applied. The
            data arrays within the new object might be compressed based on the
            resulting validity mask.

        Raises:
            RuntimeError: If the selection function `_fun_sel` has not been set,
                          or if the data's `_ibins` are missing or incompatible
                          with the selector's `_ibins`.
            ValueError: If the dimensions of the selector's `_ibins` do not match
                        the dimensions of the data's `_ibins`.
            Exception: If errors occur during meshgrid creation or function evaluation.
        """
        logger.debug(f"Applying selector {self.__class__.__name__} to data '{data.name}'")

        # --- Input Validation ---
        if self._fun_sel is None:
            raise RuntimeError("Selection function (_fun_sel) is not set.")
        if data._ibins is None:
            raise RuntimeError(f"Cannot apply selector: Data '{data.name}' has no _ibins information.")
        if len(self._ibins) != len(data._ibins):
            raise ValueError(
                f"Dimension mismatch: Selector expects {len(self._ibins)} dimensions, "
                f"but data '{data.name}' has {len(data._ibins)} (_ibins)."
            )

        # --- Prepare Coordinates for Selection Function ---
        # Use the _ibins from the *data* object, as these represent the
        # coordinates of the *current* data bins after any previous compression.
        coords_for_func = []
        valid_dims_indices = [] # Keep track of which dimensions had non-None ibins in selector
        for i, sel_ibin in enumerate(self._ibins):
            data_ibin = data._ibins[i]
            if data_ibin is None:
                 raise RuntimeError(f"Cannot apply selector: Data '{data.name}' _ibins[{i}] is None.")
            if sel_ibin is not None: # Only pass coordinates if selector expects them
                coords_for_func.append(data_ibin)
                valid_dims_indices.append(i)

        if not coords_for_func:
             logger.warning("Selector's _ibins are all None. Applying selection without coordinate dependency.")
             # In this case, fun_sel should perhaps take no arguments or handle this.
             # Assuming fun_sel might still return a scalar boolean or compatible array.
             try:
                  new_valid_mask_flat = self._fun_sel()
                  # Need to reshape this if it's meant to apply to the data grid
                  if isinstance(new_valid_mask_flat, bool) or anp.isscalar(new_valid_mask_flat):
                       # If scalar, broadcast to the shape of the data's validity mask
                       if data.hnd_valid is ...:
                            # If data is all valid, create a boolean array of the right shape
                            if data.hnd_on is not None:
                                 new_valid_mask = anp.full(data.hnd_on.shape, bool(new_valid_mask_flat), dtype=bool, like=data.backend, device=data.device)
                            else:
                                 raise RuntimeError("Cannot determine shape to broadcast scalar selection result.")
                       elif data.hnd_valid is not None:
                            new_valid_mask = anp.full(data.hnd_valid.shape, bool(new_valid_mask_flat), dtype=bool, like=data.backend, device=data.device)
                       else:
                            raise RuntimeError("Cannot determine shape to broadcast scalar selection result.")
                  else:
                       # Assume the function returned an array compatible with broadcasting or direct use
                       # This path is ambiguous without clearer definition of fun_sel behavior when coords_for_func is empty.
                       # Let's assume it must return a shape compatible with data.hnd_valid
                       new_valid_mask = anp.asarray(new_valid_mask_flat, dtype=bool, like=data.backend)
                       if data.hnd_valid is not ... and data.hnd_valid is not None and new_valid_mask.shape != data.hnd_valid.shape:
                            raise ValueError("Shape mismatch between selection result and data validity mask.")
                       elif data.hnd_valid is ... and data.hnd_on is not None and new_valid_mask.shape != data.hnd_on.shape:
                            raise ValueError("Shape mismatch between selection result and data shape.")


             except Exception as e:
                  logger.error(f"Error evaluating selection function without coordinates: {e}")
                  raise RuntimeError("Failed to evaluate coordinate-independent selection function") from e

        else:
            # --- Create Meshgrid and Evaluate Selection Function ---
            try:
                # Create a meshgrid of the *current* data coordinates for the relevant dimensions
                # Use sparse=True for memory efficiency if fun_sel supports broadcasting
                current_indices_grid = anp.meshgrid(*coords_for_func, indexing="ij", sparse=True)

                # Evaluate the selection function on the grid coordinates
                # fun_sel should return a boolean array with dimensions corresponding
                # ONLY to the axes in coords_for_func.
                selection_result = self._fun_sel(*current_indices_grid)

                # Ensure the result is a boolean array on the correct backend/device
                selection_mask_partial = anp.asarray(selection_result, dtype=bool, like=data.backend)
                if data.backend == "torch":
                    selection_mask_partial = selection_mask_partial.to(data.device)

                # --- Expand/Broadcast the Mask to Full Data Dimensions ---
                # The selection_mask_partial only has dimensions corresponding to valid_dims_indices.
                # We need to broadcast it back to the full dimensionality of the data.
                full_shape = data.hnd_on.shape # Get the shape of the current data
                full_ndim = len(full_shape)
                new_valid_mask = selection_mask_partial # Start with the partial mask

                # Add new axes for dimensions that were *not* used by the selector
                # and ensure broadcasting works correctly.
                # Example: data is (E, RA, Dec), selector uses (RA, Dec).
                # valid_dims_indices = [1, 2]. selection_mask_partial is (shape_RA, shape_Dec).
                # Need to reshape/broadcast to (1, shape_RA, shape_Dec) then let it broadcast along axis 0.
                reshape_dims = []
                current_partial_dim = 0
                for i in range(full_ndim):
                     if i in valid_dims_indices:
                          # This dimension exists in selection_mask_partial
                          reshape_dims.append(full_shape[i]) # Keep original size
                          current_partial_dim += 1
                     else:
                          # This dimension was not used by selector, add size 1 for broadcasting
                          reshape_dims.append(1)

                # Reshape the partial mask to allow broadcasting to the full shape
                new_valid_mask = anp.reshape(new_valid_mask, tuple(reshape_dims))
                # Broadcasting should now happen automatically when combined with existing mask

            except Exception as e:
                logger.error(f"Error during meshgrid creation or selection function evaluation: {e}")
                raise RuntimeError("Failed to evaluate selection function on coordinate grid") from e

        # --- Combine with Existing Validity Mask ---
        # The new mask represents the selector's criteria. Combine with the data's
        # existing validity mask (if it's not Ellipsis).
        if data.hnd_valid is ...:
            # If data was all valid, the new mask is the result of the selector
            final_valid_mask = new_valid_mask
        elif data.hnd_valid is not None:
            # Combine masks: a bin is valid if it was valid before AND meets selector criteria
            try:
                 # Ensure shapes are compatible for broadcasting before logical_and
                 # new_valid_mask should already be broadcastable due to reshaping above
                 final_valid_mask = anp.logical_and(data.hnd_valid, new_valid_mask)
            except Exception as e:
                 logger.error(f"Error combining selector mask with existing data mask: {e}. "
                              f"Data mask shape: {data.hnd_valid.shape}, Selector mask shape: {new_valid_mask.shape}")
                 raise RuntimeError("Failed to combine validity masks") from e
        else:
            # This case (data.hnd_valid is None) should be caught earlier
             raise RuntimeError("Data validity mask is unexpectedly None during final combination.")


        # --- Create New Data Object and Apply Mask ---
        # Create a deep copy to avoid modifying the original data object
        new_data = copy.deepcopy(data)
        new_data.name = f"{data.name}_selected" # Update name for the new object

        # Set the final combined validity mask on the new object.
        # This will trigger the _compress method within the new object.
        new_data.hnd_valid = final_valid_mask

        logger.info(f"Selector {self.__class__.__name__} applied to create '{new_data.name}'.")
        return new_data

    def __repr__(self) -> str:
        """Provides a developer-friendly string representation for binned selectors."""
        dims = len(self._ibins)
        func_state = "set" if self._fun_sel is not None else "unset"
        return f"<{self.__class__.__name__} dimensions={dims}, function={func_state}>"
