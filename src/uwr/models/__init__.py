"""
uwr.models Package Initialization

This module serves as the entry point for the uwr.models package.
It imports and exposes the core components, classes, and functions
related to astrophysical source modeling, including spectral energy
distribution (SED) models, spatial models, variable definitions,
and model manipulation utilities.

The primary purpose is to define the public API of the models package,
making essential elements easily accessible via `from uwr.models import ...`.
"""
# Import submodules to make them available within the package namespace
# and potentially for internal use or explicit import by users.
from . import _core_model
from . import sed
from . import space
#from . import grb
from . import base_variable  # Module defining model variables and expressions
from . import predefined  # Module containing predefined composite mod18589724678els


# Import specific components from submodules into the package's top-level namespace
# for easier access by users. These represent the core building blocks.

# Variables and variable manipulation tools
from .base_variable import variable, variable_expr, variable_func
# Spatial model components (e.g., point source, Gaussian, disk)
from .space import point, gaus, ellipse, disk, dust, template
# Spectral Energy Distribution (SED) model components (e.g., power-law, log-parabola)
from .sed import powerlaw, logparabola, powerecut
# Predefined model structures
from .predefined import predefined_models

# Import core model functionalities (loading, base classes, creation, combination)
from ._core_model import (
    load,          # Function to load models from file
    base_model,    # Base class for all models
    model_expr,    # Class for model expressions (combinations)
    create,        # Factory function to create models
    model_sum,     # Function/Class to sum models
    model_scale,   # Function/Class to scale models
    model_mul,     # Function/Class to multiply models (e.g., SED * Space)
    sed_space,     # Specific class or function for combining SED and spatial models
)

# Define the public API of the module. Only names listed here will be imported
# when using `from uwr.models import *`. It also serves as documentation
# for what is intended to be publicly accessible.
__all__ = [
    # from .base_variable: Variable definitions and operations
    "variable",
    "variable_expr",
    "variable_func",

    # from .space: Spatial model types
    "point",
    "gaus",
    "ellipse",
    "disk",
    "dust",        # Dust emission/absorption spatial model
    "template",    # Template-based spatial model

    # from .sed: Spectral Energy Distribution (SED) model types
    "powerlaw",
    "logparabola",
    "powerecut",   # Power-law with exponential cutoff

    # from .predefined: Pre-built model configurations
    "predefined_models",

    # from ._core_model: Core model handling functions and classes
    "load",
    "base_model",
    "model_expr",
    "create",
    "model_sum",
    "model_scale",
    "model_mul",
    "sed_space",

    # local definition: Functions defined directly in this __init__.py
    "save",

    # imported modules (optional, but good practice if they are part of public API)
    # Exposing submodules allows users to access components not explicitly listed above,
    # e.g., `uwr.models.sed.some_other_sed_function`.
    "_core_model",
    "sed",
    "space",
    "grb",           # Gamma-Ray Burst specific models (if applicable)
    "base_variable",
    "predefined",
]


def save(outfile, obj, **kw):
    """
    Save a model object to a file.

    This is a convenience wrapper around the object's own save method.

    Args:
        outfile (str or file-like): The path or file object to save to.
        obj (object): The model object possessing a `save` method.
        **kw: Additional keyword arguments passed to the object's `save` method.
    """
    # Delegate the saving operation to the object's `save` method.
    obj.save(outfile, **kw)
