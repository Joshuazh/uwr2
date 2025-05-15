"""
Initializes the uwr.datasets package.

This package provides the core infrastructure for managing, discovering, and loading
various types of datasets used within the uwr framework. It defines base data
structures, specific dataset implementations (like 'data_hu'), and a unified
interface (`DatasetLoader`, `load_dataset`) for accessing datasets from different
sources (directories, files, predefined library locations).

The `__init__.py` file serves several key purposes:
1. Imports core components (`base_data`, `base_data_binned`) and specific dataset
   types (`data_hu`) from submodules, making them accessible at the package level.
2. Defines constants like default search paths (`DEFAULT_DATASET_LIB_DIRS`) and
   a mapping of dataset type names to classes (`KNOWN_DATASET_TYPES`).
3. Implements the `DatasetLoader` class, which encapsulates the logic for finding
   and loading datasets based on identifiers (paths or names).
4. Exposes a public API (`list_datasets`, `load_dataset`) for external use.
5. Manages the package's public namespace using `__all__`.
"""

import json
import logging
import os
import pickle
import warnings  # Used for deprecation warnings
from typing import Any, Dict, List, Optional, Type

# Import specific data classes and core components from internal modules
from ._core import base_data, base_data_binned  # Base classes for all datasets
from ._data_hu import data_hu  # Specific dataset implementation

logger = logging.getLogger(__name__)

# --- Default Dataset Library Paths ---
# Defines standard locations where the framework looks for dataset directories.
# This makes dataset discovery more predictable.
# Consider making this configurable, e.g., via environment variable or function argument
DEFAULT_DATASET_LIB_DIRS = [
    # Point to the top-level 'data' directory relative to this file's location
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
]

# --- Known Dataset Types Mapping ---
# Maps the 'type' string found in a dataset's config.json to the corresponding Python class.
# This registry allows the loader to instantiate the correct dataset class dynamically.
# Add new dataset types here as they are created to make them discoverable.
KNOWN_DATASET_TYPES: Dict[str, Type[base_data]] = {
    "dataset_hu": data_hu,
    # Example: "my_new_dataset_type": MyNewDatasetClass,
}


class DatasetLoader:
    """
    Handles the discovery and loading of datasets from various sources.

    Provides static methods to list available datasets in specified library paths
    and load datasets based on directory paths, file paths, or dataset names.
    It uses a configuration file (`config.json`) within dataset directories
    to determine the dataset type and how to load it.
    """

    @staticmethod
    def _get_library_paths(extra_paths: Optional[List[str]] = None) -> List[str]:
        """
        Determines the complete list of search paths for dataset libraries.

        Combines default library paths, the current working directory, and any
        user-provided extra paths. Ensures paths are absolute and removes duplicates.

        Args:
            extra_paths: An optional list of additional directory paths to search.

        Returns:
            A list of unique, absolute directory paths to search for datasets.
        """
        search_paths = []
        if extra_paths:
            # Add user-provided paths first
            search_paths.extend(extra_paths)

        # Add default library locations defined in this module
        search_paths.extend(DEFAULT_DATASET_LIB_DIRS)

        # Add current working directory as a potential source
        search_paths.append(os.getcwd())
        search_paths.append(os.path.join(os.getcwd(),"data"))

        # Resolve to absolute paths and remove duplicates while preserving order (approximately)
        abs_paths = []
        seen_paths = set()
        for p in search_paths:
            abs_p = os.path.abspath(p)
            if abs_p not in seen_paths:
                seen_paths.add(abs_p)
                abs_paths.append(abs_p)

        # Optional: Filter out non-existent paths? Could hide configuration issues.
        # existing_paths = [p for p in abs_paths if os.path.isdir(p)]
        # logger.debug(f"Dataset search paths (existing only): {existing_paths}")
        # return existing_paths

        logger.debug(f"Effective dataset search paths: {abs_paths}")
        return abs_paths

    @staticmethod
    def list_datasets(library_paths: Optional[List[str]] = None) -> Dict[str, str]:
        """
        Scans specified library paths and identifies potential dataset directories.

        A directory is considered a potential dataset if it directly contains a
        'config.json' file. It aggregates findings from all search paths.

        Args:
            library_paths: Optional list of directories to search. If None, uses
                           the paths determined by `_get_library_paths()`.

        Returns:
            A dictionary mapping unique dataset names (directory basenames) to
            their absolute paths. If duplicates are found, the first one
            encountered is kept.
        """
        search_paths = DatasetLoader._get_library_paths(library_paths)
        datasets_found: Dict[str, str] = {}

        for path in search_paths:
            if not os.path.isdir(path):
                logger.debug(f"Skipping non-directory path during scan: {path}")
                continue
            try:
                # Iterate through items (files/dirs) in the current search path
                for item in os.listdir(path):
                    potential_dataset_path = os.path.join(path, item)
                    # Check if the item is a directory
                    if os.path.isdir(potential_dataset_path):
                        # Check for the existence of the config file marker
                        config_file = os.path.join(
                            potential_dataset_path, "config.json"
                        )
                        if os.path.isfile(config_file):
                            dataset_name = item  # Use directory name as the dataset identifier
                            # Add to found datasets if not already present (first-found wins)
                            if dataset_name not in datasets_found:
                                abs_dataset_path = os.path.abspath(
                                    potential_dataset_path
                                )
                                datasets_found[dataset_name] = abs_dataset_path
                                logger.debug(
                                    f"Found potential dataset '{dataset_name}' at {abs_dataset_path}"
                                )
                            else:
                                # Log if a dataset with the same name is found elsewhere
                                logger.debug(
                                    f"Dataset '{dataset_name}' already found at {datasets_found[dataset_name]}, ignoring duplicate at {potential_dataset_path}"
                                )
            except OSError as e:
                # Log issues accessing directories (e.g., permissions)
                logger.warning(f"Could not list directory contents {path}: {e}")

        logger.info(
            f"Found {len(datasets_found)} potential datasets across all search paths."
        )
        return datasets_found

    @staticmethod
    def _load_from_directory(dir_path: str) -> Optional[base_data]:
        """
        Loads a dataset instance based on 'config.json' found in a specific directory.

        Reads the 'type' from config.json, looks up the corresponding class in
        `KNOWN_DATASET_TYPES`, and instantiates it, passing the directory path.
        Prefers using a `from_dataset` classmethod if available.

        Args:
            dir_path: The absolute path to the dataset directory containing config.json.

        Returns:
            A loaded data object (an instance of a `base_data` subclass) or
            None if the config is missing, invalid, specifies an unknown type,
            or if instantiation fails.
        """
        logger.debug(f"Attempting to load dataset from directory: {dir_path}")
        config_path = os.path.join(dir_path, "config.json")

        if not os.path.isfile(config_path):
            logger.warning(f"Mandatory config.json not found in directory: {dir_path}")
            return None

        try:
            with open(config_path, "r") as f:
                config = json.load(f)

            # Get the dataset type identifier from the config
            dataset_type_name = config.get("type")
            if not dataset_type_name:
                logger.error(
                    f"Dataset 'type' key not specified in config file: {config_path}"
                )
                return None

            # Look up the actual Python class based on the type name
            dataset_class = KNOWN_DATASET_TYPES.get(dataset_type_name)
            if dataset_class is None:
                logger.error(
                    f"Unknown or unsupported dataset type '{dataset_type_name}' encountered. "
                    f"Ensure it's registered in KNOWN_DATASET_TYPES. Config: {config_path}"
                )
                return None

            # Instantiate the dataset class.
            # Prefer a factory classmethod 'from_dataset' if the class defines it,
            # otherwise fall back to direct instantiation assuming Class(path).
            # TODO: Refine this if classes need more complex initialization logic based on config.
            if hasattr(
                dataset_class, "from_dataset"
            ):  # Check for factory method presence
                logger.debug(
                    f"Using '{dataset_class.__name__}.from_dataset' factory method."
                )
                data_obj = dataset_class.from_dataset(dir_path)
            else:  # Fallback to direct instantiation
                logger.debug(
                    f"Using standard constructor '{dataset_class.__name__}(path)'."
                )
                data_obj = dataset_class(dir_path)

            logger.info(
                f"Successfully loaded dataset '{getattr(data_obj, 'name', 'N/A')}' "
                f"(type: {dataset_type_name}) from directory: {dir_path}"
            )
            return data_obj

        except json.JSONDecodeError:
            logger.error(f"Error decoding JSON in config file: {config_path}")
            return None
        except Exception as e:
            # Catch potential errors during class instantiation or other file operations
            logger.error(
                f"Error loading dataset from directory {dir_path} "
                f"(type: {config.get('type', 'N/A')}): {e}",
                exc_info=True,  # Include traceback for detailed debugging
            )
            return None

    @staticmethod
    def _load_by_name(
        name: str, library_paths: Optional[List[str]] = None
    ) -> Optional[base_data]:
        """
        Searches library paths for a dataset directory matching the given name and loads it.

        First, it lists all available datasets using `list_datasets`. Then, it looks
        for the specified name in the results. If found, it attempts to load the
        dataset from the corresponding directory path using `_load_from_directory`.

        Args:
            name: The name (basename of the directory) of the dataset to find and load.
            library_paths: Optional list of directories to search. If None, uses defaults.

        Returns:
            The loaded data object or None if the dataset name is not found in any
            library path or if loading from the found directory fails.
        """
        logger.debug(f"Attempting to load dataset by name: '{name}'")
        # Discover all datasets in the specified (or default) locations
        found_datasets = DatasetLoader.list_datasets(library_paths)

        # Get the path associated with the requested name
        dataset_path = found_datasets.get(name)

        if not dataset_path:
            # Log clearly if the named dataset wasn't found
            search_paths_str = ", ".join(
                DatasetLoader._get_library_paths(library_paths)
            )
            logger.warning(
                f"Dataset directory named '{name}' not found in the searched "
                f"library paths: [{search_paths_str}]"
            )
            return None

        # If found, delegate loading to the directory loading method
        logger.debug(f"Found dataset '{name}' at path: {dataset_path}")
        return DatasetLoader._load_from_directory(dataset_path)

    @staticmethod
    def _load_from_file(file_path: str) -> Optional[base_data]:
        """
        Loads a data object directly from a serialized file (e.g., pickle).

        Uses the `base_data.load` classmethod, which is expected to handle
        deserialization (like unpickling) and potentially type checking.

        Args:
            file_path: The absolute path to the serialized data file (e.g., a .pkl file).

        Returns:
            The loaded data object (should be an instance of a `base_data` subclass)
            or None if the file is not found, cannot be read, or if deserialization fails.
        """
        logger.debug(f"Attempting to load data object directly from file: {file_path}")
        if not os.path.isfile(file_path):
            logger.warning(f"File not found: {file_path}")
            return None

        try:
            # Delegate loading to the base class's static/class method.
            # This assumes base_data provides a standardized way to load serialized instances.
            data_obj = base_data.load(file_path)  # Calls the classmethod

            # Basic check: Ensure the loaded object is actually a subclass of base_data
            if not isinstance(data_obj, base_data):
                logger.error(
                    f"Loaded object from {file_path} is not an instance of base_data "
                    f"(type: {type(data_obj).__name__}). Load failed."
                )
                return None

            logger.info(
                f"Successfully loaded data object '{getattr(data_obj, 'name', 'N/A')}' "
                f"from file: {file_path}"
            )
            return data_obj
        except (
            FileNotFoundError,  # Should be caught above, but belt-and-suspenders
            IOError,  # General I/O errors
            pickle.UnpicklingError,  # Errors during deserialization
            TypeError,  # Potential issues if load method expects different args
            EOFError,  # Incomplete pickle file
            AttributeError, # If loaded object lacks expected attributes (e.g. name)
        ) as e:
            # Catch specific, expected errors related to file loading/deserialization
            logger.error(f"Failed to load data object from file {file_path}: {e}")
            return None
        except Exception as e:
            # Catch any other unexpected errors during loading
            logger.error(
                f"Unexpected error loading data object from file {file_path}: {e}",
                exc_info=True, # Include traceback
            )
            return None

    @staticmethod
    def load(
        identifier: str, library_paths: Optional[List[str]] = None, **kwargs: Any
    ) -> Optional[base_data]:
        """
        Loads a dataset or data object based on a flexible identifier.

        This is the main entry point for loading. It determines the type of
        identifier provided and delegates to the appropriate internal loading method:
        1. If `identifier` is an existing directory path: Calls `_load_from_directory`.
        2. If `identifier` is an existing file path: Calls `_load_from_file`.
        3. Otherwise, assumes `identifier` is a dataset name: Calls `_load_by_name`.

        Args:
            identifier: The path (absolute or relative) to a dataset directory
                        or file, or the name of a dataset directory to be
                        searched for in library paths.
            library_paths: Optional list of directories to search if the
                           identifier is treated as a name.
            **kwargs: Additional keyword arguments (currently unused, reserved for
                      future extensions, e.g., passing parameters to dataset constructors).

        Returns:
            The loaded data object (an instance of a `base_data` subclass) or
            None if the identifier cannot be resolved or loading fails for any reason.
        """
        logger.info(f"Request received to load dataset/object using identifier: '{identifier}'")
        data_obj: Optional[base_data] = None
        # Resolve identifier to an absolute path for consistent checking
        abs_identifier = os.path.abspath(identifier)

        # Check if the identifier points to an existing directory
        if os.path.isdir(abs_identifier):
            logger.debug(
                f"Identifier '{identifier}' resolved to an existing directory: {abs_identifier}. Attempting load from directory."
            )
            data_obj = DatasetLoader._load_from_directory(abs_identifier)
        # Check if the identifier points to an existing file
        elif os.path.isfile(abs_identifier):
            logger.debug(
                f"Identifier '{identifier}' resolved to an existing file: {abs_identifier}. Attempting load from file."
            )
            data_obj = DatasetLoader._load_from_file(abs_identifier)
        # If it's neither a directory nor a file, treat it as a dataset name
        else:
            logger.debug(
                f"Identifier '{identifier}' does not correspond to an existing path. Attempting to load by name from library paths."
            )
            # Use the original identifier string as the name to search for
            data_obj = DatasetLoader._load_by_name(
                identifier, library_paths
            )

        if data_obj is None:
            # Log failure if none of the loading methods succeeded
            logger.warning(
                f"Failed to load dataset or data object using identifier: '{identifier}' after trying path and name resolution."
            )
        # else:
        # Success messages are logged within the specific _load_* methods

        # Log if any unused keyword arguments were passed
        if kwargs:
            logger.warning(f"Unused keyword arguments provided to load function: {kwargs}")

        return data_obj


# --- Public API Functions ---
# These functions provide a simpler interface to the DatasetLoader's capabilities.


def list_datasets(library_paths: Optional[List[str]] = None) -> Dict[str, str]:
    """
    Lists available datasets found in the specified library paths.

    Scans standard locations and any additional provided paths for directories
    containing a 'config.json' file, identifying them as datasets.

    Args:
        library_paths: Optional list of directories to search. If None, uses
                       default paths (including './data', cwd).

    Returns:
        A dictionary mapping discovered dataset names (directory basenames) to
        their absolute paths.
    """
    # Simply delegates to the DatasetLoader method
    return DatasetLoader.list_datasets(library_paths)


def load_dataset(
    identifier: str, library_paths: Optional[List[str]] = None, **kwargs: Any
) -> Optional[base_data]:
    """
    Loads a specific dataset or data object based on its identifier.

    This is the primary function for users to load datasets. It acts as a
    convenient wrapper around `DatasetLoader.load`, handling path resolution
    (directory vs. file) and name lookup automatically.

    Args:
        identifier: The path (absolute or relative) to a dataset directory
                    or file, or the name of a dataset to load from library paths.
        library_paths: Optional list of directories to search if the identifier
                       is treated as a name.
        **kwargs: Additional keyword arguments passed down to the loader
                  (currently unused, for future flexibility).

    Returns:
        The loaded data object (an instance of a `base_data` subclass) or None
        if loading fails.
    """
    # Simply delegates to the DatasetLoader method
    return DatasetLoader.load(identifier, library_paths, **kwargs)


# --- Compatibility Shim ---
# Provides backward compatibility with a potentially older API.


def load(name_dataset=None, **kw):
    """
    Deprecated alias for `load_dataset`.

    This function is kept for backward compatibility. Please use `load_dataset`
    in new code. It issues a `DeprecationWarning`.

    Args:
        name_dataset: The identifier (path or name) passed to `load_dataset`.
        **kw: Additional keyword arguments passed to `load_dataset`.

    Returns:
        The result of calling `load_dataset`.
    """
    # Issue a warning that this function is deprecated
    # warnings.warn(
    #     "'load' function is deprecated and will be removed in a future version. "
    #     "Use 'load_dataset' instead.",
    #     DeprecationWarning,
    #     stacklevel=2,  # Point the warning to the caller of load()
    # )
    # Basic check for the required argument
    if name_dataset is None:
        logger.error("Identifier ('name_dataset') must be provided to the deprecated 'load' function.")
        return None
    # Call the new function with the provided arguments
    return load_dataset(identifier=name_dataset, **kw)


# --- __all__ definition ---
# Explicitly defines the public API of the uwr.datasets package when using
# 'from uwr.datasets import *'. It helps control the namespace and documents
# what is intended for public use.
__all__ = [
    # Core base classes
    "base_data",
    "base_data_binned",
    # Specific dataset implementations
    "data_hu",
    # Public API functions
    "list_datasets",
    "load_dataset",
    # Deprecated function (kept for compatibility)
    "load",
]
