"""
Module defining base classes and structures for Gamma-Ray Burst (GRB) models.

This module provides the foundational abstract base class for specific GRB
emission models used within the uwr analysis framework. It ensures that
all GRB models implement essential methods, such as flux calculation,
and handle common parameters like redshift.
"""
from . import _core_model

from abc import abstractmethod


class base(_core_model.base_model):
    """
    Abstract base class for Gamma-Ray Burst (GRB) models.

    This class serves as the foundation for all specific GRB emission models.
    It inherits from `_core_model.base_model` and adds GRB-specific
    considerations, such as handling the redshift 'z'. Subclasses must
    implement the `flux` method.

    Attributes:
        z (float, optional): The redshift of the GRB. Defaults to None if not provided.
                           Redshift is crucial for cosmological distance and time dilation effects.
    """
    def __init__(self, *args, **kw):
        """
        Initialize the base GRB model.

        Args:
            *args: Positional arguments passed to the parent class initializer.
            **kw: Keyword arguments passed to the parent class initializer.
                  'z' (float, optional): Redshift of the GRB. If not provided,
                                         it defaults to None.
        """
        # Set default redshift 'z' if not provided. Redshift is important for GRB analysis.
        kw.setdefault("z", None)
        super().__init__(*args, **kw)

    @abstractmethod
    def flux(self, tevs, secs):
        """
        Calculate the differential photon flux (dN/dE/dA/dt).

        This is an abstract method that must be implemented by subclasses.
        It should return the expected photon flux at given energies and times,
        based on the specific GRB emission model.

        Args:
            tevs (numpy.ndarray): Array of photon energies in TeV.
            secs (numpy.ndarray): Array of observer frame times in seconds.

        Returns:
            numpy.ndarray: The calculated differential photon flux in units of
                           photons / (TeV * cm^2 * s).
        """
        pass
