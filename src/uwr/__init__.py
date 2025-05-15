import gettext
from typing import Optional, Any, Union
# -*- coding: utf-8 -*-
import importlib.metadata

try:
    __version__ = importlib.metadata.version("uwr")
except importlib.metadata.PackageNotFoundError:
    # Fallback if the package is not installed, e.g., when running from source
    __version__ = "2.1.0-dev"  # Matches pyproject.toml version
"""
Entry point for the uwr package.

This package provides tools for scientific data fitting and visualization.
It includes the following main submodules:
- datasets: Data loading and management.
- models: Definition of various physical models.
- fitters: Implementation of fitting algorithms.
- visualizer: Tools for data and model visualization.
- util: General utility functions.
- responses: Functionality related to instrument responses.
- interface: Interfaces with other libraries or formats.

Core functionalities exposed directly include:
- load: Load datasets or models.
- save: Save models or other objects.
- configure_logging: Set up package-level logging.
- list_datasets: List available datasets.
- vas_transfer: Transfer variable states between objects (e.g., model, optimizer).
- display: Display objects in environments like IPython.
- plot: Plot data or models.
"""
import os
import logging
import pathlib # Changed from Path
import json # Added
import locale # Added for clarity, though it might be implicitly available
# from typing import Any, Optional, Type, Union # Already imported

# --- Configuration and Internationalization Setup ---
# CONFIG_DIR = Path.home() / ".uwr" # Old config path
# CONFIG_FILE = CONFIG_DIR / "config.json" # Old config file
SETTINGS_FILE_PATH = pathlib.Path.home() / ".config/uwr/settings.json" # New settings file path
LOCALE_DIR = pathlib.Path(__file__).parent / "locales" # More robust path to locales
DOMAIN = 'messages'

def get_configured_language() -> Optional[str]:
    """
    Reads the language preference from the settings file (~/.config/uwr/settings.json).
    If not found or invalid, returns None.
    """
    if SETTINGS_FILE_PATH.exists():
        try:
            with open(SETTINGS_FILE_PATH, "r", encoding="utf-8") as f:
                settings_data = json.load(f)
                lang = settings_data.get("language")
                if lang in ["en", "zh"]:
                    return lang
                else:
                    # print(f"Debug: Invalid language '{lang}' in settings file. Ignoring.")
                    pass # Invalid language value
        except (json.JSONDecodeError, IOError) as e:
            # Log this error or handle it silently
            # print(f"Debug: Error reading settings file {SETTINGS_FILE_PATH}: {e}")
            pass
    return None

def get_system_language_preference() -> list[str]:
    """
    Tries to determine the system language preference order.
    Returns a list of language codes, e.g., ['zh_CN', 'zh', 'en'].
    """
    system_langs = []
    try:
        # Try locale.getlocale for LC_MESSAGES
        loc_tuple = locale.getlocale(locale.LC_MESSAGES)
        if loc_tuple and loc_tuple[0]:
            lang_code = loc_tuple[0]
            system_langs.append(lang_code) # e.g., 'zh_CN'
            if '_' in lang_code:
                system_langs.append(lang_code.split('_')[0]) # e.g., 'zh'
    except Exception:
        pass # Silently ignore errors in detecting system locale

    # Try LANG environment variable
    env_lang = os.environ.get('LANG')
    if env_lang:
        lang_code = env_lang.split('.')[0] # e.g., 'zh_CN' from 'zh_CN.UTF-8'
        if lang_code not in system_langs:
            system_langs.append(lang_code)
        if '_' in lang_code:
            base_lang = lang_code.split('_')[0]
            if base_lang not in system_langs:
                system_langs.append(base_lang)
    
    # Add 'en' as a final fallback if not already present
    if 'en' not in system_langs:
        system_langs.append('en')
    return system_langs

# Determine the language to use
# Priority: 1. Config file, 2. System locale/LANG env, 3. Default (en)
final_lang_codes_to_try = ['en'] # Default fallback

configured_lang = get_configured_language()
# print(f"DEBUG: Configured language from ~/.uwr/config.json: {configured_lang}")

if configured_lang:
    # If a language is configured, prioritize it.
    # We still want fallbacks, so we prepend it to system preferences.
    # Ensure it's in a list and handle specific vs. general codes.
    preferred_langs = [configured_lang]
    if '_' in configured_lang:
        preferred_langs.append(configured_lang.split('_')[0])
    
    system_prefs = get_system_language_preference()
    # Combine, ensuring configured lang is first, then system, then 'en'
    # Remove duplicates while preserving order (for configured part)
    combined_langs = []
    for lang_item in preferred_langs:
        if lang_item not in combined_langs:
            combined_langs.append(lang_item)
    for lang_item in system_prefs:
        if lang_item not in combined_langs:
            combined_langs.append(lang_item)
    final_lang_codes_to_try = combined_langs
else:
    # No specific configuration, use system preferences
    final_lang_codes_to_try = get_system_language_preference()

# print(f"DEBUG: Final language codes to try for gettext: {final_lang_codes_to_try}")

# Initialize gettext
try:
    # fallback=True ensures that if a specific locale (e.g., zh_CN) is not found,
    # it will try the next one in the list (e.g., zh), and finally 'en' (if messages.pot is effectively en).
    # If even 'en' (or the base messages.pot strings) are not found via a .mo file,
    # gettext.NullTranslations() would be used by gettext itself if no .mo files match.
    translation = gettext.translation(DOMAIN, localedir=str(LOCALE_DIR), languages=final_lang_codes_to_try, fallback=True)
    # print(f"DEBUG: Loaded translation: {translation}")
except FileNotFoundError:
    # This means no .mo files were found for ANY of the languages in the list,
    # or the localedir is wrong.
    # print(f"DEBUG: FileNotFoundError for gettext.translation. Using NullTranslations.")
    translation = gettext.NullTranslations()
except Exception as e:
    # Catch any other unexpected errors during gettext.translation
    # print(f"DEBUG: Exception during gettext.translation: {e}. Using NullTranslations.")
    translation = gettext.NullTranslations()

# Install the translation globally for _()
translation.install()
_ = translation.gettext

# Ensure _ is available in builtins, especially if code might run in environments
# where builtins are managed differently (e.g., some interactive shells or testing setups).
# This is generally good practice for libraries.
if '_' not in __builtins__ or __builtins__['_'] != _:
    __builtins__['_'] = _

# N_ is a marker for translatable strings that are not translated at the point of definition
# but are extracted by pybabel. Useful for things like Typer help texts that are evaluated later.
N_ = lambda text: text

# --- Core Layers ---
# Base layer: Pure utility functions (no business logic dependency)
from .util import constants, py

# Data layer: Basic modules related to data handling
from . import datasets
from . import interface

# Model layer: Core model definitions and components
from .models import (
    variable as v,          # Alias for convenience
    variable_expr,
    variable_func,
    point,
    gaus,
    ellipse,
    disk,
    powerlaw,
    logparabola,
    powerecut,
    _core_model             # Import base_model for type hinting and internal checks
)

# Service layer: High-level functional modules implementing core logic
from . import fitters
from . import responses
from . import visualizer

# Utility layer: Additional utilities (e.g., geo-related, imported last)
from . import util

# --- Submodule Imports for Direct Access ---
# Make key components from submodules directly available under the uwr namespace
# Fitter submodules
from .fitters import fitter, cost_likelihood, cost_chi2

# Visualizer submodules (Placeholder for potential future direct imports)
# from .visualizer import some_visualizer_function

# --- Logging Configuration ---
logger = logging.getLogger(__name__) # Get a logger instance specific to this module

# --- Initialization and Configuration ---
def configure_logging(level: int = logging.INFO) -> None:
    """
    Configures package-level logging.

    Sets up a stream handler with a specific format for log messages
    and adds it to the package's root logger (`uwr`). This ensures
    consistent logging across the package.

    Args:
        level: The logging level threshold (e.g., logging.INFO, logging.DEBUG).
               Messages below this level will be ignored. Defaults to logging.INFO.
    """
    # Avoid adding multiple handlers if this function is called more than once.
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            _("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.debug(_("Logging handler added with level {level_name}.").format(level_name=logging.getLevelName(level)))
    else:
        # If handlers already exist, just update the level.
        logger.setLevel(level)
        logger.debug(_("Logging level updated to {level_name}.").format(level_name=logging.getLevelName(level)))


# --- Core Public Functions ---
def list_datasets() -> list:
    """
    Lists available datasets managed by the `datasets` submodule.

    Delegates the call to `uwr.datasets.list_datasets()`.

    Returns:
        A list of names or identifiers for the available datasets.
    """
    # Delegate the actual listing to the datasets submodule
    return datasets.list_datasets()


def load(infile: str, **kw: Any) -> Optional[Any]:
    """
    Reads an input file and attempts to load the corresponding object.

    This function acts as a dispatcher, trying different loading mechanisms
    based on file type or content:
    
        1. Tries loading as a dataset using `uwr.datasets.load`.
        2. If it's a JSON file, tries creating a `uwr.models` instance or a
           `uwr.visualizer` instance from the configuration.
        3. As a fallback, attempts to unpickle a Python object.

    Args:
        infile: The path to the input file.
        **kw: Additional keyword arguments passed down to the specific
              loading functions (e.g., `datasets.load`, `models.create`,
              `visualizer.create`).

    Returns:
        The loaded object (e.g., a dataset, model, visualizer instance)
        or None if loading fails or the file type is unsupported.
    """
    out = None

    # 1. Try loading as a dataset first. Datasets often have specific formats.
    try:
        out = datasets.load(infile, **kw)
        if out is not None:
            logger.debug(_("Successfully loaded '{file}' as a dataset.").format(file=infile))
            return out
    except Exception as e:
        # Log dataset loading failure but continue, as it might be another type.
        logger.debug(_("Failed to load '{file}' as dataset (will try other types): {error}").format(file=infile, error=e))

    # Basic file existence and type check before proceeding
    if not os.path.exists(infile):
        logger.error(_("File not found: {file}").format(file=infile))
        return None
    if not os.path.isfile(infile):
        logger.error(_("Input path is not a file: {file}").format(file=infile))
        return None

    # 2. Try loading from JSON (Common format for models or visualizer configs)
    if infile.endswith(".json"):
        logger.debug(_("Attempting to load '{file}' as JSON.").format(file=infile))
        try:
            with open(infile, "r") as f:
                config = json.load(f)

            # Try creating a model from the JSON config
            # The 'noqa: F821' suppresses potential linter errors if 'models'
            # is not recognized in this specific context due to import structure.
            out = models.create(config, **kw) # noqa: F821
            if out is not None:
                logger.debug(_("Loaded '{file}' as a model from JSON.").format(file=infile))
                return out

            # If not a model, try creating a visualizer from the JSON config
            out = visualizer.create(config, **kw)
            if out is not None:
                logger.debug(_("Loaded '{file}' as a visualizer from JSON.").format(file=infile))
                return out

            # If JSON loaded but didn't match known structures
            logger.warning(_("JSON file '{file}' loaded but did not match known model or visualizer structure.").format(file=infile))

        except json.JSONDecodeError as e:
            logger.error(_("Failed to decode JSON from '{file}': {error}").format(file=infile, error=e))
            return None
        except Exception as e:
            # Catch other errors during JSON processing (e.g., file read issues, creation errors)
            logger.error(_("Error processing JSON file '{file}': {error}").format(file=infile, error=e))
            return None

    # 3. Fallback: Try loading as a pickled Python object
    else:
        logger.debug(_("Attempting to load '{file}' as a pickled object (fallback).").format(file=infile))
        # Import pickle only when needed to avoid unnecessary overhead
        import pickle
        try:
            with open(infile, "rb") as f: # Read in binary mode for pickle
                out = pickle.load(f)
            logger.debug(_("Successfully loaded pickled object from '{file}'.").format(file=infile))
            return out
        except pickle.UnpicklingError as e:
            logger.error(_("Failed to unpickle object from '{file}': {error}").format(file=infile, error=e))
            return None
        except FileNotFoundError: # Should have been caught earlier, but good practice
             logger.error(_("File not found during pickle load attempt: {file}").format(file=infile))
             return None
        except Exception as e:
            # Catch other potential errors during file reading or unpickling
            logger.error(_("Error loading pickled file '{file}': {error}").format(file=infile, error=e))
            return None

    # If all loading attempts failed
    logger.error(_("Could not determine object type or failed to load '{file}' using available methods.").format(file=infile))
    return None


def save(outfile: str, obj: Any, **kw: Any) -> Optional[str]:
    """
    Saves a given Python object to an output file.

    Prioritizes using an object's own `save` method if it exists and is callable.
    This allows objects (like models) to define their preferred serialization format
    (e.g., JSON). If no specific `save` method is found, it falls back to using
    Python's `pickle` module for general object serialization.

    Args:
        outfile: The path to the output file where the object will be saved.
        obj: The Python object to save.
        **kw: Additional keyword arguments passed down to the object's
              `save` method, if it is used.

    Returns:
        The output file path (`outfile`) if saving was successful, otherwise None.
    """
    # 1. Prefer using the object's own save method if available.
    if hasattr(obj, "save") and callable(obj.save):
        try:
            # Call the object's save method, passing the filename and any extra args
            result = obj.save(outfile, **kw)
            logger.info(_("Object saved to '{file}' using its custom save method.").format(file=outfile))
            # Assume the method returns the outfile path on success, or handle its specific return value.
            # If it returns something other than a string, still return the intended outfile path.
            return result if isinstance(result, str) else outfile
        except Exception as e:
            logger.error(_("Object's custom save method failed for '{file}': {error}").format(file=outfile, error=e))
            return None # Indicate failure

    # 2. Fallback to pickle for general object types.
    else:
        logger.info(_("Object of type {type} has no custom 'save' method. Using pickle as fallback.").format(type=type(obj)))
        # Import pickle only when needed
        import pickle
        try:
            with open(outfile, "wb") as f: # Write in binary mode for pickle
                pickle.dump(obj, f)
            logger.info(_("Object successfully pickled to '{file}'.").format(file=outfile))
            return outfile # Indicate success
        except pickle.PicklingError as e:
            logger.error(_("Failed to pickle object to '{file}': {error}").format(file=outfile, error=e))
            return None # Indicate failure
        except Exception as e:
            # Catch other potential errors during file writing or pickling
            logger.error(_("Error saving file '{file}' using pickle: {error}").format(file=outfile, error=e))
            return None # Indicate failure


# --- Optional Dependency Handling ---
# Check for the presence of iminuit, used by some fitting algorithms.
try:
    from iminuit import Minuit
    MINUIT_AVAILABLE = True
    logger.debug(_("Optional dependency 'iminuit' found and imported successfully."))
except ImportError as e:
    logger.warning(
        _("Optional dependency 'iminuit' not found: {error}. "
        "Fitting features relying on Minuit will be unavailable.").format(error=e)
    )
    Minuit = None  # Set Minuit to None so type checks don't raise NameErrors later
    MINUIT_AVAILABLE = False


# --- Inter-Object Operations ---
# Define BaseModelType for cleaner type hints, using the imported _core_model
# This avoids repeating models._core_model.base_model everywhere.
BaseModelType = _core_model.base_model

def vas_transfer(obj1: Union[BaseModelType, Any], obj2: Union[BaseModelType, Any]) -> Optional[Any]:
    """
    Transfers variable states (values, bounds, fixed status) between compatible objects.

    This is useful for synchronizing parameters between a model and an optimizer,
    or between two related models.

    Currently supports transferring between:
    
        - Two model instances derived from `uwr.models._core_model.base_model`.
        - An `iminuit.Minuit` optimizer instance and a `uwr` model instance (in either direction).
          Requires `iminuit` to be installed.

    Args:
        obj1: The source or target object for the transfer.
        obj2: The target or source object for the transfer.

    Returns:
        The result of the transfer operation (often the modified target object,
        depending on the underlying implementation), or None if the transfer
        is not supported for the given object types or if it fails.
    """
    # Case 1: Model <-> Model transfer
    # Check if both objects are instances of the base model class defined in _core_model
    if isinstance(obj1, BaseModelType) and isinstance(obj2, BaseModelType):
        logger.debug(_("Performing model-to-model variable transfer between {type1} and {type2}.").format(
            type1=type(obj1).__name__, type2=type(obj2).__name__))
        # Delegate to the specific transfer function within the models submodule's core.
        # noqa: F821 might be needed if linters struggle with _core_model resolution here.
        return models._core_model.vas_transfer(obj1, obj2) # noqa: F821

    # Case 2: Minuit <-> Model transfer (only if Minuit is available)
    elif MINUIT_AVAILABLE:
        # Check for Minuit -> Model transfer
        if isinstance(obj1, Minuit) and isinstance(obj2, BaseModelType):
            logger.debug(_("Performing Minuit-to-model variable transfer (to {type}).").format(type=type(obj2).__name__))
            # Delegate to the fitter's transfer function
            return fitters.vas_transfer(obj1, obj2)
        # Check for Model -> Minuit transfer
        elif isinstance(obj2, Minuit) and isinstance(obj1, BaseModelType):
            logger.debug(_("Performing model-to-Minuit variable transfer (from {type}).").format(type=type(obj1).__name__))
            # Delegate, ensuring consistent argument order for the fitter function.
            # Assuming fitters.vas_transfer expects (Minuit instance, Model instance) order.
            return fitters.vas_transfer(obj2, obj1)

    # Error case: Unsupported types or Minuit unavailable for relevant cases
    minuit_status = "" if MINUIT_AVAILABLE else " (iminuit is not available)"
    logger.error(
        _("Variable transfer not supported between types {type1} and "
        "{type2}{status}.").format(
            type1=type(obj1).__name__,
            type2=type(obj2).__name__,
            status=minuit_status
        )
    )
    return None


# --- Display and Plotting ---
def display(obj: Any) -> None:
    """
    Displays a representation of the object, optimized for interactive environments.

    Primarily designed for use in IPython/Jupyter notebooks. It uses
    `IPython.display.display` for rich output.
    Provides special handling for `uwr` model objects by creating an interactive
    widget using the `visualizer` submodule, allowing parameter inspection/modification.
    For other object types, it falls back to the default IPython display behavior.
    If IPython is not available, it prints the object's string representation.

    Args:
        obj: The Python object to display.
    """
    try:
        # Attempt to import IPython's display function
        from IPython.display import display as idisplay
        logger.debug(_("Attempting to display object of type {type} using IPython.").format(type=type(obj).__name__))

        # Special display logic for uwr model objects
        # noqa: F821 suppresses potential linter error if BaseModelType isn't resolved here.
        if isinstance(obj, BaseModelType): # noqa: F821
            logger.debug(_("Object is a model. Using visualizer.ipython to create interactive widget."))
            # Assumes visualizer.ipython submodule exists and has the function
            try:
                widget = visualizer.ipython.create_widget_from_model(obj)
                idisplay(widget) # Display the created widget
            except AttributeError:
                logger.error(_("Failed to find 'create_widget_from_model' in visualizer.ipython. Falling back to default display."))
                idisplay(obj) # Fallback to default display if widget creation fails
            except Exception as e_widget:
                logger.error(_("Error creating visualizer widget for model: {error}. Falling back to default display.").format(error=e_widget))
                idisplay(obj) # Fallback on any other widget creation error
        # Placeholder for potential special handling of other custom types (e.g., datasets)
        # elif isinstance(obj, datasets.SomeDatasetClass):
        #     logger.debug("Using custom display logic for dataset.")
        #     # Example: display a summary table or a specific representation
        #     idisplay(obj.representation_for_display())
        else:
            # Use default IPython display for all other types
            logger.debug(_("Using default IPython display for object."))
            idisplay(obj)

    except ImportError:
        # Fallback if IPython is not installed or not in the current environment
        logger.warning(_("IPython.display not found. Cannot provide rich display. Printing object representation instead."))
        print(obj)
    except Exception as e:
        # Catch any other unexpected errors during the display process
        logger.error(_("An unexpected error occurred during display of object {obj}: {error}").format(obj=obj, error=e))


def plot(obj: Any, **kwargs: Any) -> None:
    """
    Generates and displays a plot for the given object using the `visualizer` submodule.

    This function acts as a high-level interface to the plotting capabilities
    defined in `uwr.visualizer`. It delegates the actual plotting work to
    `uwr.visualizer.plot`, passing the object and any additional keyword arguments.

    Args:
        obj: The object to plot (e.g., a `uwr` model, dataset, or fitter result).
             The `visualizer.plot` function determines how to plot based on the
             object's type.
        **kwargs: Additional keyword arguments passed directly to the
                  `uwr.visualizer.plot` function. These can control plot
                  appearance, specific plot types, etc.
    """
    try:
        # Import the plotting function specifically from the visualizer submodule
        from .visualizer import plot as visualizer_plot
        logger.debug(_("Calling visualizer.plot for object of type {type}.").format(type=type(obj).__name__))
        # Call the visualizer's plot function with the object and any extra arguments
        visualizer_plot(obj, **kwargs)
    except ImportError:
        logger.error(_("Failed to import the 'plot' function from the 'uwr.visualizer' submodule. Plotting is unavailable."))
    except Exception as e:
        # Catch errors that might occur within the visualizer's plot function
        logger.error(_("An error occurred during plotting of object {obj}: {error}").format(obj=obj, error=e))


# --- Public API Definition ---
# Explicitly define which names are considered part of the public API
# when using `from uwr import *`. Also helps tools like linters and IDEs.
__all__ = [
    # Core functions exposed at the top level
    "load",
    "save",
    "configure_logging",
    "list_datasets",
    "vas_transfer",
    "display",
    "plot",

    # Model variables and common model types (re-exported for convenience)
    "v",                # Alias for models.variable
    "variable_expr",
    "variable_func",
    "point",
    "gaus",
    "ellipse",
    "disk",
    "powerlaw",
    "logparabola",
    "powerecut",
    # Note: Base model class itself (_core_model.base_model) is not typically part of public API

    # Key fitter components (re-exported)
    "fitter",
    "cost_likelihood",
    "cost_chi2",

    # Main submodules (users can access them via uwr.datasets, uwr.models, etc.)
    "datasets",
    "models",
    "fitters",
    "visualizer",
    "util",
    "responses",
    "interface",

    # Core utility constants/functions (re-exported)
    "constants",
    "py",

    # Optional: Expose the check for Minuit availability if useful for users
    # "MINUIT_AVAILABLE",
]

# --- Package Docstring ---
# A concise description of the package, often used by help() and documentation tools.
# This overrides the initial multi-line docstring at the top for some tools.
__doc__ = _("""
uwr: A Unified Wrapper for scientific data fitting and visualization.

This package provides a framework for loading scientific data (especially
astronomical data), defining complex physical models, performing statistical fits
using various optimization backends (like iminuit), and visualizing the data,
models, and fit results.
""")

# --- Initial Configuration Call ---
# Configure logging with default settings when the package is imported.
# Users can override this later by calling configure_logging() again with different settings.
configure_logging()
logger.debug(_("uwr package initialized. Default logging configured."))
