"""
This package provides functionalities for handling instrument responses.

This __init__ file serves as the public API for the 'responses' package,
exposing key functions and classes related to instrument response calculations
and selections. It imports necessary components from submodules and defines
utility functions to access available response types.
"""
import logging

# Import utility functions from the parent package
from .. import util
# Import specific response implementations
from .m3d import m3d
from .sed_space import sed_space

# Set up a logger for this module
logger = logging.getLogger(__name__)


def get_responses():
    """
    Returns a list of available response classes.

    Currently includes 'sed_space' and 'm3d' response types.

    Returns:
        list: A list containing the available response class objects.
    """
    return [sed_space, m3d]


def get_response(model, data):
    """
    Selects the appropriate response class based on the model and data.

    Iterates through the available response types and checks if each one
    is feasible for the given model and data using its 'is_feasible' method.

    Args:
        model: The model object to be used for response calculation.
        data: The data object associated with the observation.

    Returns:
        object or None: The selected response class object if a feasible one
                      is found, otherwise None.
    """
    r_class = None  # Initialize selected response class to None
    rs = get_responses() # Get the list of available response classes
    # Iterate through each available response class
    for resp in rs:
        # Check if the current response class is feasible for the given model and data
        if resp.is_feasible(model, data):
            r_class = resp  # Assign the feasible response class
            break  # Stop searching once a feasible response is found
        else:
            # Log if a response class is not feasible
            logger.debug(f"response {resp} test failed: {model} {data}")

    # Log if no suitable response class was found
    if r_class is None:
        logger.debug(f"No suitable response class found for: {model} {data}")
    return r_class


# Define the public API of the 'responses' package
# This list specifies which names are imported when 'from uwr.responses import *' is used.
__all__ = ["get_response", "get_responses", "m3d", "sed_space"]
