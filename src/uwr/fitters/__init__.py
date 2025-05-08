"""
Initialize the fitters package.

This module makes the core components of the fitting framework available
directly under the `uwr.fitters` namespace. It imports and exports
essential cost functions, the main fitter class, and utility functions
for interacting with the Minuit optimizer.

The fitters package provides a flexible framework for fitting models to data
using various statistical methods. It supports both chi-squared and likelihood
statistics, and interfaces with the iminuit Minuit optimizer for efficient
parameter estimation.

Key components:
- cost: Generic cost function class that evaluates model-data fit quality
- cost_chi2: Chi-squared statistic implementation for Gaussian-distributed data
- cost_likelihood: Poisson likelihood statistic for count data
- fitter: Main interface to the Minuit optimizer
- get_minuit: Utility function to create a configured Minuit object
- vas_transfer: Utility for transferring parameter values between models and optimizers
"""
import logging

# Import the Minuit optimizer, a standard tool for function minimization
from iminuit import Minuit

# Import model definitions from the parent package
from .. import models
# Import core fitting components from the internal _fitter module
from ._fitter import cost, cost_chi2, cost_likelihood, fitter

# Set up a logger for this module
logger = logging.getLogger(__name__)


def get_minuit(cost):
    """
    Get a Minuit object configured for the given cost function.

    Creates and returns a properly configured iminuit.Minuit object for the
    provided cost function. The Minuit object is initialized with parameter
    values, errors, limits, and fixed status from the cost function's variables.

    Args:
        cost: The cost function to be minimized. This can be any cost_base
              derived object (cost_chi2, cost_likelihood, cost_sum, etc.).

    Returns:
        iminuit.Minuit: A Minuit optimizer instance ready for fitting.
    """
    return fitter.get_minuit(cost)


def vas_transfer(obj1, obj2):
    """
    Transfer parameter values between a Minuit object and a model object.

    This function facilitates updating a model's parameters with the results
    from a Minuit fit, or initializing Minuit with a model's parameters.
    The direction of transfer depends on the types of obj1 and obj2.

    The function transfers parameter values, errors, limits, and fixed status
    between the two objects. This is useful for:
    1. Initializing a Minuit optimizer with a model's current parameter values
    2. Updating a model with the optimized parameter values after fitting

    Args:
        obj1: The source or target object (Minuit or model).
        obj2: The target or source object (model or Minuit).

    Returns:
        The updated target object (model or Minuit), or None if types are incorrect.
    """
    # Check if transferring from Minuit to model
    if isinstance(obj1, Minuit) and isinstance(obj2, models._core_model.base_model):
        return fitter.optimizer2model(obj1, obj2)
    # Check if transferring from model to Minuit
    elif isinstance(obj2, Minuit) and isinstance(obj1, models._core_model.base_model):
        # Note: The original code called optimizer2model here as well.
        # Assuming this is intended, although model2optimizer might be expected.
        # If model parameters should initialize Minuit, fitter.model2optimizer might be needed.
        return fitter.optimizer2model(obj2, obj1) # Potentially needs review: model2optimizer?
    else:
        # Log an error if the object types are not a valid combination
        logger.error(f"input is wrong, cannot transfer between {type(obj1)} and {type(obj2)}")
        return None # Explicitly return None on error


# Define the public API of the fitters module
# These names will be imported when using 'from uwr.fitters import *'
__all__ = [
    "cost",             # Generic cost function
    "cost_chi2",        # Chi-squared cost function
    "cost_likelihood",  # Likelihood cost function
    "fitter",           # The main fitter object/class
    "get_minuit",       # Utility function to get a configured Minuit object
    "vas_transfer",     # Utility function for parameter transfer
]
