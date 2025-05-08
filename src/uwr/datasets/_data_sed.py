# -*- coding: utf-8 -*-
"""
Module for handling Spectral Energy Distribution (SED) data.

This module defines the `data_sed` class, which represents binned SED data,
typically derived by integrating over spatial dimensions from other data formats
like `data_hu`. It provides methods for creating SED data and accessing
energy-binned counts and related information.

SED (Spectral Energy Distribution) data is a fundamental representation in
astrophysics that shows how energy is distributed across different wavelengths
or energy bands. In this module, SED data is represented as one-dimensional
binned data across energy levels, often created by integrating higher-dimensional
data over spatial dimensions.

The module provides:
- A specialized `data_sed` class extending `base_data_binned`
- Factory methods for creating SED data from other data formats
- Properties for accessing energy bin information and count data
"""
from autoray import numpy as anp
import copy
from typing import Type, TypeVar, Union

# Assuming _core and _data_hu are imported correctly and have necessary types
# Use absolute import based on project structure if possible
from . import _core
from . import _data_hu

# Type variable for the class itself, used in classmethods like _from_data_hu
T = TypeVar("T", bound="data_sed")


class data_sed(_core.base_data_binned):
    """
    Represents binned Spectral Energy Distribution (SED) data.

    This class stores SED data, which is typically one-dimensional (energy).
    It often results from integrating higher-dimensional data (like energy,
    longitude, latitude from `data_hu`) over the spatial dimensions.
    It inherits core functionality for binned data from `base_data_binned`.

    Attributes:
        _hnd_on (anp.ndarray): 1D array of 'on' source counts per energy bin.
        _hnd_bk (anp.ndarray): 1D array of background counts per energy bin.
        _hnd_valid (anp.ndarray | Ellipsis): Boolean mask indicating valid energy bins.
                                            Ellipsis if all bins are valid.
        _hnd_bk_err2 (anp.ndarray): 1D array of squared errors for background counts.
        _ibins (list[anp.ndarray]): List containing one array: the energy bin indices.
        _name (str): Name of the dataset, often indicating its origin.
        _backend (str): Computation backend (e.g., 'numpy', 'torch').
        _device (str): Computation device (e.g., 'cpu', 'cuda').
        # Attributes copied from source data (e.g., data_hu) if applicable:
        _config_nergest (Union[int, None]): Configuration related to energy grouping.
        _detector (Union[str, None]): Name or identifier of the detector.
        _detector_h1d_ra_lhaaso (object): Detector-specific info (replace object).
        _detector_edge_ra_lhaaso (object): Detector-specific info (replace object).
        _detector_transit (object): Detector-specific info (replace object).
    """

    # Private attributes specific to data_hu conversion or other potential sources
    # These might hold metadata copied from the original data source.
    _config_nergest: Union[int, None] = None # Configuration for energy grouping/nesting
    _detector: Union[str, None] = None # Detector name/identifier
    # TODO: Replace 'object' with specific types if known for these detector attributes
    _detector_h1d_ra_lhaaso: object = None # LHAASO specific RA histogram?
    _detector_edge_ra_lhaaso: object = None # LHAASO specific RA edge info?
    _detector_transit: object = None # Transit information?

    @classmethod
    def _from_data_hu(cls: Type[T], data: "_data_hu.data_hu") -> T:
        """
        Internal: Create a data_sed instance by integrating a data_hu instance.

        This method sums the counts (`hnd_on`, `hnd_bk`, `hnd_bk_err2`) from
        the input `data_hu` object over its spatial dimensions (assumed to be
        axes 1 and 2) to produce 1D energy-binned data. Only valid bins
        in the original data contribute to the sum.

        The integration process:
        1. Multiplies each data array by the validity mask to zero out invalid bins
        2. Sums over spatial dimensions (axes 1 and 2)
        3. Creates a new validity mask for energy bins (valid if any spatial bin was valid)
        4. Copies relevant metadata from the source object
        5. Applies compression to remove any invalid energy bins

        Args:
            cls (Type[T]): The class itself (data_sed).
            data (_data_hu.data_hu): The input 3D data object (Energy, Dim1, Dim2).

        Returns:
            T: A new instance of data_sed containing the integrated SED data.
        """
        obj = cls() # Create a new instance of data_sed

        # Integrate over spatial dimensions (axes 1 and 2)
        # Multiply by the validity mask before summing to exclude invalid bins.
        obj._hnd_on = anp.sum(data.hnd_on * data.hnd_valid, axis=(1, 2))
        obj._hnd_bk = anp.sum(data.hnd_bk * data.hnd_valid, axis=(1, 2))

        # Calculate the 1D validity mask for energy bins.
        # An energy bin is valid if *any* spatial bin within it was valid.
        obj._hnd_valid = anp.sum(data.hnd_valid, axis=(1, 2)).astype(bool)

        # Sum the squared background errors over spatial dimensions.
        # Assuming errors add in quadrature when summing counts.
        obj._hnd_bk_err2 = anp.sum(data.hnd_bk_err2 * data.hnd_valid, axis=(1, 2))

        # Keep only the energy bin information (assuming it's the first dimension)
        obj._ibins = data._ibins[:1]

        # Copy essential metadata from the source data_hu object
        obj._backend = data._backend
        obj._device = data._device
        obj._name = f"data_sed_from_{data.name}" # Construct a descriptive name

        # Copy specific configuration/detector attributes from data_hu
        # Use getattr for safety in case attributes don't exist on source object
        obj._config_nergest = getattr(data, '_config_nergest', None)
        obj._detector = getattr(data, '_detector', None)
        obj._detector_h1d_ra_lhaaso = getattr(data, '_detector_h1d_ra_lhaaso', None)
        obj._detector_edge_ra_lhaaso = getattr(data, '_detector_edge_ra_lhaaso', None)
        obj._detector_transit = getattr(data, '_detector_transit', None)

        # Apply compression based on the new 1D validity mask
        obj._compress()

        return obj

    @classmethod
    def create(cls: Type[T], data: Union["_data_hu.data_hu", object]) -> T:
        """
        Factory method to create a data_sed instance from various data sources.

        This is the primary public interface for creating SED data objects.
        Currently supports creating SED data by integrating a `data_hu` object.
        The method is designed to be extensible, allowing for additional data
        source types to be supported in the future by adding new conversion
        methods and type checks.

        Args:
            cls (Type[T]): The class itself (data_sed).
            data (Union[_data_hu.data_hu, object]): The input data object.
                Currently, only instances of `_data_hu.data_hu` are supported.

        Returns:
            T: A new instance of data_sed.

        Raises:
            ValueError: If the type of the input `data` is not supported.
        """
        if isinstance(data, _data_hu.data_hu):
            # If input is data_hu, use the specific conversion method
            return cls._from_data_hu(data)
        # TODO: Add support for other potential input types here
        # elif isinstance(data, SomeOtherType):
        #     return cls._from_some_other_type(data)
        else:
            # Raise an error for unsupported types
            raise ValueError(
                f"Data type '{type(data).__name__}' not recognized for creating data_sed."
            )

    @property
    def config_nergest(self) -> Union[int, None]:
        """
        Get the configuration value related to energy grouping/nesting.

        Returns:
            Union[int, None]: The energy configuration value, or None if not set.
        """
        # Consider adding a check if the attribute exists if it's truly optional
        # or ensure it's always initialized (e.g., to None).
        return self._config_nergest

    @property
    def hnd_on(self) -> anp.ndarray:
        """
        Get the 1D histogram of 'on' source counts per energy bin.

        Returns:
            anp.ndarray: Array of 'on' counts for each valid energy bin.
        """
        return self._hnd_on

    @property
    def hnd_bk(self) -> anp.ndarray:
        """
        Get the 1D histogram of background counts per energy bin.

        Returns:
            anp.ndarray: Array of background counts for each valid energy bin.
        """
        return self._hnd_bk

    @property
    def hnd_valid(self) -> Union[anp.ndarray, Ellipsis.__class__]:
        """
        Get the validity mask for the energy bins.

        Returns:
            Union[anp.ndarray, Ellipsis.__class__]:
                A boolean array indicating valid energy bins, or Ellipsis
                if all bins are considered valid after potential compression.
        """
        return self._hnd_valid

    @property
    def hnd_bk_err2(self) -> anp.ndarray:
        """
        Get the 1D histogram of squared errors for background counts.

        Returns:
            anp.ndarray: Array of squared background errors for each valid energy bin.
        """
        return self._hnd_bk_err2

    @property
    def iergests(self) -> anp.ndarray:
        """
        Get a deep copy of the energy bin indices array.

        This provides the indices corresponding to the energy bins stored
        in this SED object. A deep copy is returned to prevent accidental
        modification of the internal state.

        The energy bin indices represent the mapping between the bins in this
        SED object and the original energy bins from which it was derived.
        This is particularly important when the SED was created by integrating
        over spatial dimensions from another data source, as it maintains the
        connection to the original energy binning scheme.

        Returns:
            anp.ndarray: A deep copy of the array containing energy bin indices.

        Raises:
            AttributeError: If the internal `_ibins` attribute is not properly
                            initialized or is empty.
        """
        # Ensure _ibins is initialized and contains the energy bin array
        if self._ibins is None or not self._ibins:
            raise AttributeError("Energy bin indices (_ibins) are not initialized.")
        # Return a deep copy to prevent modifying the internal array via the property
        return copy.deepcopy(self._ibins[0])
