from autoray import numpy as anp
import copy
from typing import Type, TypeVar, Union

# Assuming _core and _data_hu are imported correctly and have necessary types
from . import _core
from . import _data_hu
from autoray import numpy as anp # Assuming anp is an alias for numpy/cupy/torch array lib

# Type variable for the class itself, used in classmethods
T = TypeVar('T', bound='data_sed')


class data_sed(_core.base_data_binned):
    """
    Represents Spectral Energy Distribution (SED) data, derived from other data types.
    Inherits from base_data_binned for core binned data functionality.
    """

    # Private attributes specific to data_hu conversion
    _config_nergest: Union[int, None] # Assuming type based on _data_hu
    _detector: Union[str, None]
    _detector_h1d_ra_lhaaso: object # Replace 'object' with actual type if known
    _detector_edge_ra_lhaaso: object # Replace 'object' with actual type if known
    _detector_transit: object # Replace 'object' with actual type if known


    @classmethod
    def _from_data_hu(cls: Type[T], data: '_data_hu.data_hu') -> T:
        """
        Internal class method to create a data_sed instance from a data_hu instance.

        Args:
            data: An instance of the data_hu class.

        Returns:
            A new instance of data_sed populated with data derived from data_hu.
        """
        obj = cls()
        # Sum over spatial dimensions (assuming axis 1 and 2 are spatial)
        # Multiply by valid mask before summing
        obj._hnd_on = anp.sum(data.hnd_on * data.hnd_valid, axis=(1, 2))
        obj._hnd_bk = anp.sum(data.hnd_bk * data.hnd_valid, axis=(1, 2))
        # Validity is now 1D (energy axis), True if any spatial bin was valid
        obj._hnd_valid = anp.sum(data.hnd_valid, axis=(1, 2)).astype(bool)
        obj._hnd_bk_err2 = anp.sum(data.hnd_bk_err2 * data.hnd_valid, axis=(1, 2))

        # Keep only the energy bin information
        obj._ibins = data._ibins[:1]
        obj._backend = data._backend
        obj._device = data._device
        obj._name = "data_sed_from_" + data.name # Use f-string

        # Copy special attributes from data_hu
        obj._config_nergest = data._config_nergest
        obj._detector = data._detector
        obj._detector_h1d_ra_lhaaso = data._detector_h1d_ra_lhaaso
        obj._detector_edge_ra_lhaaso = data._detector_edge_ra_lhaaso
        obj._detector_transit = data._detector_transit

        obj._compress() # Compress data based on the new validity mask

        return obj

    @classmethod
    def create(cls: Type[T], data: Union['_data_hu.data_hu', object]) -> T:
        """
        Factory class method to create a data_sed instance from supported data types.

        Args:
            data: The input data object (currently supports data_hu).

        Returns:
            A new instance of data_sed.

        Raises:
            ValueError: If the input data type is not recognized or supported.
        """
        if isinstance(data, _data_hu.data_hu):
            return cls._from_data_hu(data)
        else:
            # Consider supporting more types or providing a more informative error
            raise ValueError(f"Data type '{type(data).__name__}' not recognized for creating data_sed.")

    @property
    def config_nergest(self) -> int:
        """Gets the energy bin configuration value."""
        # Consider adding a check if the attribute exists if it's optional
        return self._config_nergest

    @property
    def hnd_on(self) -> anp.ndarray:
        """Gets the 'on' counts histogram (1D energy)."""
        return self._hnd_on

    @property
    def hnd_bk(self) -> anp.ndarray:
        """Gets the background counts histogram (1D energy)."""
        return self._hnd_bk

    @property
    def hnd_valid(self) -> Union[anp.ndarray, Ellipsis.__class__]:
        """Gets the validity mask (1D energy or Ellipsis if all valid)."""
        return self._hnd_valid

    @property
    def hnd_bk_err2(self) -> anp.ndarray:
        """Gets the squared error of the background counts histogram (1D energy)."""
        return self._hnd_bk_err2

    @property
    def iergests(self) -> anp.ndarray:
        """
        Gets a deep copy of the energy bin indices array.

        Returns:
            A deep copy of the array containing the indices for the energy bins.
        """
        # Ensure _ibins is not None and has at least one element
        if self._ibins is None or not self._ibins:
             raise AttributeError("Energy bin indices (_ibins) are not initialized.")
        return copy.deepcopy(self._ibins[0])


