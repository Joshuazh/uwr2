"""
Module defining the base class for time-dependent Spectral Energy Distribution (SED) models.

This module provides the abstract base class `base_sed_time` which serves as a
foundation for implementing specific time-evolving SED models used in astrophysical
analysis. It inherits from `_core_model.base_model` and defines the basic
structure and required methods for such models.
"""
from abc import abstractmethod

from . import _core_model

import logging

logger = logging.getLogger(__name__)


class base_sed_time(_core_model.base_model):
    """
    Abstract base class for time-dependent Spectral Energy Distribution (SED) models.

    This class provides a common interface for models describing the flux of an
    astrophysical source as a function of both energy and time. It handles
    common configuration parameters like flux units and pivot energy.

    Attributes:
        _config (dict): Configuration dictionary storing model parameters.
            Inherited from `base_model` and updated with defaults for 'unit'
            and 'epiv'.
    """
    def __init__(self, *args, **kw) -> None:
        """
        Initialize the base_sed_time model.

        Args:
            *args: Positional arguments passed to the parent `base_model`.
            **kw: Keyword arguments passed to the parent `base_model`.
                Can include 'unit' and 'epiv' to override defaults.
                
                * unit (float, optional): Normalization flux unit.
                  Defaults to 1e-14 (e.g., 1e-14 ph / (TeV cm^2 s)).
                * epiv (float, optional): Pivot energy in TeV.
                  Defaults to 10 TeV.
        """
        # Initialize the parent base_model
        super().__init__(*args, **kw)

        # Set default configuration values if not provided
        # Default flux normalization unit (e.g., 1e-14 ph / (TeV cm^2 s))
        self._config.setdefault("unit", 1e-14)
        # Default pivot energy in TeV
        self._config.setdefault("epiv", 10)

    @abstractmethod
    def flux(self, *, tevs=None, edge_tevs=None):
        """
        Calculate the differential or integral flux at given energies and times.

        This is an abstract method that must be implemented by subclasses.
        It should return the flux based on the specific time-dependent SED model.
        The time component is typically handled implicitly through model parameters
        that might vary with time or by evaluating the model at specific time points
        defined elsewhere.

        Args:
            tevs (array-like, optional): Array of energy points (in TeV) at which
                to calculate the differential flux. If provided, the method should
                return the flux density (e.g., in ph / (TeV cm^2 s)).
            edge_tevs (array-like, optional): Array of energy bin edges (shape (N, 2),
                in TeV) over which to calculate the integral flux. If provided,
                the method should return the integrated flux within each bin
                (e.g., in ph / (cm^2 s)).

        Returns:
            numpy.ndarray: The calculated differential or integral flux values.

        Raises:
            NotImplementedError: If the subclass does not implement this method.
        """
        # This method must be overridden by subclasses to define the specific
        # flux calculation based on the model's energy and time dependence.
        pass
