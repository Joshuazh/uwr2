"""
Core module for handling instrument responses.

This module defines the base classes and fundamental structures
for representing and processing instrument response functions,
such as effective area, point spread function (PSF), and energy dispersion.
"""
from abc import abstractmethod
import copy
import logging

logger = logging.getLogger(__name__)

# from .. import datasets # Potential future import


class base(object):
    """
    Base class for instrument response handlers.

    This abstract class provides a common interface and basic functionality
    for different types of instrument responses. Subclasses should implement
    the specific logic for their response type.

    Attributes:
        model: The model associated with this response (e.g., a spectral model).
               A deep copy is made during initialization to avoid side effects.
        data: The data associated with this response (e.g., observation data).
        _cache (dict): A dictionary for caching intermediate results.
    """
    @staticmethod
    def is_feasible(model, data):
        """
        Check if the combination of model and data is feasible for this response type.

        This is a placeholder method and should be overridden by subclasses
        to implement specific feasibility checks.

        Args:
            model: The model object.
            data: The data object.

        Returns:
            bool: False by default, indicating infeasibility. Subclasses should
                  return True if the combination is feasible.
        """
        return False

    def __init__(self, model, data, **kw) -> None:
        """
        Initialize the base response handler.

        Args:
            model: The model object to associate with the response.
            data: The data object to associate with the response.
            **kw: Additional keyword arguments to set as attributes on the instance.
        """
        # Create a deep copy of the model to prevent modifications
        # to the original model object passed by the user.
        model = copy.deepcopy(model)

        self.model = model
        self.data = data

        # Initialize a cache for potential performance optimizations.
        self._cache = {}

        # Set any additional keyword arguments as attributes.
        for key, value in kw.items():
            setattr(self, key, value)

    @abstractmethod
    def resp(self):
        """
        Calculate and return the instrument response.

        This is an abstract method that must be implemented by subclasses.
        It should compute the response based on the associated model and data.

        Returns:
            The calculated instrument response (format depends on subclass implementation,
            e.g., a numerical array, a function, etc.).
        """
        # Placeholder docstring, actual return value depends on implementation.
        # Example: return hnd (handler or numerical data)
        pass

    # @abstractmethod # This method provides a default implementation
    def resp_with_err2(self):
        """
        Calculate and return the instrument response and its squared error.

        Provides a default implementation that returns the response calculated
        by `resp()` and a zero error. Subclasses can override this method
        if error propagation is needed.

        Returns:
            tuple: A tuple containing:
                - The calculated instrument response (same as `resp()`).
                - The squared error of the response (defaults to 0).
        """
        # Example: return hnd, hnd_err2
        return self.resp(), 0
