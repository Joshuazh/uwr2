import os
import json
import logging
import pickle
from typing import Optional, List, Union, Type, Dict, Any

# Import specific data classes and core components
from ._data_hu import data_hu
from ._core import base_data, base_data_binned
# Conditionally import other data types if they become complete
# from ._data_grb_not_finish import data_grb
# from ._data_sed import data_sed
# from ._data_pse import data_pse # Assuming this exists or will exist

logger = logging.getLogger(__name__)

# --- Default Dataset Library Paths ---
# Consider making this configurable, e.g., via environment variable or function argument
DEFAULT_DATASET_LIB_DIRS = [
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset_lib"))
]

# --- Known Dataset Types Mapping ---
# Map type names (from config.json) to actual classes
# This avoids reflection/subclass searching which can be fragile.
# Add new dataset types here as they are created.
KNOWN_DATASET_TYPES: Dict[str, Type[base_data]] = {
    "dataset_hu": data_hu,
    # "data_grb": data_grb, # Add when complete
    # "data_sed": data_sed, # Add if it has a direct loading mechanism/config type
    # "data_pse": data_pse, # Add if it has a direct loading mechanism/config type
}


class DatasetLoader:
    """Handles discovery and loading of datasets from various sources."""

    @staticmethod
    def _get_library_paths(extra_paths: Optional[List[str]] = None) -> List[str]:
        """
        Determines the search paths for dataset libraries.

        Includes default paths, the current working directory, and any extra paths provided.

        Args:
            extra_paths: An optional list of additional directory paths to search.

        Returns:
            A list of absolute paths to search for datasets.
        """
        search_paths = []
        if extra_paths:
            search_paths.extend(extra_paths)

        # Add default library locations
        search_paths.extend(DEFAULT_DATASET_LIB_DIRS)

        # Add current working directory
        search_paths.append(os.getcwd())

        # Resolve to absolute paths and remove duplicates while preserving order (approx)
        abs_paths = []
        seen_paths = set()
        for p in search_paths:
            abs_p = os.path.abspath(p)
            if abs_p not in seen_paths:
                seen_paths.add(abs_p)
                abs_paths.append(abs_p)

        # Filter out non-existent paths? Optional, might hide config issues.
        # existing_paths = [p for p in abs_paths if os.path.isdir(p)]
        # logger.debug(f"Dataset search paths: {existing_paths}")
        # return existing_paths
        logger.debug(f"Dataset search paths: {abs_paths}")
        return abs_paths

    @staticmethod
    def list_datasets(library_paths: Optional[List[str]] = None) -> Dict[str, str]:
        """
        Scans library paths and identifies potential dataset directories.

        A directory is considered a potential dataset if it contains a 'config.json' file.

        Args:
            library_paths: Optional list of directories to search. If None, uses default paths.

        Returns:
            A dictionary mapping dataset names (directory basenames) to their absolute paths.
        """
        search_paths = DatasetLoader._get_library_paths(library_paths)
        datasets_found: Dict[str, str] = {}

        for path in search_paths:
            if not os.path.isdir(path):
                logger.debug(f"Skipping non-directory path: {path}")
                continue
            try:
                for item in os.listdir(path):
                    potential_dataset_path = os.path.join(path, item)
                    if os.path.isdir(potential_dataset_path):
                        config_file = os.path.join(potential_dataset_path, "config.json")
                        if os.path.isfile(config_file):
                            dataset_name = item # Use directory name as dataset name
                            if dataset_name not in datasets_found:
                                datasets_found[dataset_name] = os.path.abspath(potential_dataset_path)
                                logger.debug(f"Found potential dataset '{dataset_name}' at {datasets_found[dataset_name]}")
                            else:
                                # Handle duplicates? Log warning, prioritize first found, etc.
                                logger.debug(f"Dataset '{dataset_name}' already found at {datasets_found[dataset_name]}, ignoring duplicate at {potential_dataset_path}")
            except OSError as e:
                logger.warning(f"Could not list directory {path}: {e}")

        logger.info(f"Found {len(datasets_found)} potential datasets in specified paths.")
        return datasets_found

    @staticmethod
    def _load_from_directory(dir_path: str) -> Optional[base_data]:
        """
        Loads a dataset based on 'config.json' found in the specified directory.

        Args:
            dir_path: The absolute path to the dataset directory.

        Returns:
            A loaded data object (subclass of base_data) or None if loading fails.
        """
        logger.debug(f"Attempting to load dataset from directory: {dir_path}")
        config_path = os.path.join(dir_path, "config.json")

        if not os.path.isfile(config_path):
            logger.warning(f"config.json not found in directory: {dir_path}")
            return None

        try:
            with open(config_path, 'r') as f:
                config = json.load(f)

            dataset_type_name = config.get("type")
            if not dataset_type_name:
                logger.error(f"Dataset 'type' not specified in config: {config_path}")
                return None

            # Look up the class based on the type name
            dataset_class = KNOWN_DATASET_TYPES.get(dataset_type_name)
            if dataset_class is None:
                logger.error(f"Unknown or unsupported dataset type '{dataset_type_name}' defined in KNOWN_DATASET_TYPES. Config: {config_path}")
                return None

            # Instantiate the class. Assume constructor takes the directory path.
            # Specific classes might need different initialization based on config.
            # For now, assume a common pattern: Class(path)
            # TODO: Refine this if classes need more complex init from config.
            if hasattr(dataset_class, 'from_dataset'): # Prefer a factory method if available
                 data_obj = dataset_class.from_dataset(dir_path)
            else: # Fallback to direct instantiation
                 data_obj = dataset_class(dir_path)

            logger.info(f"Successfully loaded dataset '{data_obj.name}' (type: {dataset_type_name}) from directory: {dir_path}")
            return data_obj

        except json.JSONDecodeError:
            logger.error(f"Error decoding JSON in config file: {config_path}")
            return None
        except Exception as e:
            # Catch potential errors during class instantiation or file reading
            logger.error(f"Error loading dataset from directory {dir_path} (type: {config.get('type', 'N/A')}): {e}", exc_info=True) # Add traceback
            return None

    @staticmethod
    def _load_by_name(name: str, library_paths: Optional[List[str]] = None) -> Optional[base_data]:
        """
        Searches library paths for a dataset directory by name and loads it.

        Args:
            name: The name (basename of the directory) of the dataset to load.
            library_paths: Optional list of directories to search.

        Returns:
            The loaded data object or None if not found or loading fails.
        """
        logger.debug(f"Attempting to load dataset by name: '{name}'")
        found_datasets = DatasetLoader.list_datasets(library_paths)

        dataset_path = found_datasets.get(name)

        if not dataset_path:
            search_paths_str = ", ".join(DatasetLoader._get_library_paths(library_paths))
            logger.warning(f"Dataset directory '{name}' not found in library paths: [{search_paths_str}]")
            return None

        # Found the path, now attempt to load from that directory
        return DatasetLoader._load_from_directory(dataset_path)

    @staticmethod
    def _load_from_file(file_path: str) -> Optional[base_data]:
        """
        Loads a data object directly from a file using base_data.load (pickle).

        Args:
            file_path: The absolute path to the file (e.g., a .pkl file).

        Returns:
            The loaded data object or None if loading fails.
        """
        logger.debug(f"Attempting to load data object directly from file: {file_path}")
        try:
            # Use the base class's load method. It handles FileNotFoundError and pickle errors.
            # We don't know the specific class type beforehand, so we load as base_data.
            # The base_data.load method should ideally check the type of the loaded object.
            data_obj = base_data.load(file_path) # Calls the classmethod
            # Type check is done within base_data.load if implemented correctly
            logger.info(f"Successfully loaded data object '{data_obj.name}' from file: {file_path}")
            return data_obj
        except (FileNotFoundError, IOError, pickle.UnpicklingError, TypeError, EOFError) as e:
            # Catch specific errors from base_data.load
            logger.debug(f"Failed to load data object from file {file_path}: {e}")
            return None
        except Exception as e:
            # Catch any other unexpected errors
            logger.error(f"Unexpected error loading data object from file {file_path}: {e}", exc_info=True)
            return None

    @staticmethod
    def load(identifier: str, library_paths: Optional[List[str]] = None, **kwargs: Any) -> Optional[base_data]:
        """
        Loads a dataset or data object based on the provided identifier.

        The identifier can be:
        1. A path to a dataset directory (containing 'config.json').
        2. A path to a saved data file (e.g., a pickle file).
        3. The name of a dataset directory to be searched for in library paths.

        Args:
            identifier: The path or name of the dataset/object to load.
            library_paths: Optional list of directories to search if identifier is a name.
            **kwargs: Additional keyword arguments (currently unused, for future flexibility).

        Returns:
            The loaded data object (subclass of base_data) or None if loading fails.
        """
        logger.info(f"Request to load dataset/object using identifier: '{identifier}'")
        data_obj: Optional[base_data] = None
        abs_identifier = os.path.abspath(identifier)

        if os.path.isdir(abs_identifier):
            logger.debug(f"Identifier '{identifier}' resolved to a directory: {abs_identifier}")
            data_obj = DatasetLoader._load_from_directory(abs_identifier)
        elif os.path.isfile(abs_identifier):
            logger.debug(f"Identifier '{identifier}' resolved to a file: {abs_identifier}")
            data_obj = DatasetLoader._load_from_file(abs_identifier)
        else:
            # Identifier does not exist as a direct path, try loading by name
            logger.debug(f"Identifier '{identifier}' does not exist as path, attempting to load by name.")
            data_obj = DatasetLoader._load_by_name(identifier, library_paths) # Use original identifier as name

        if data_obj is None:
            logger.debug(f"Failed to load dataset or data object from identifier: '{identifier}'")
        # else:
            # Success messages logged within specific load methods

        # Handle kwargs if needed in the future
        if kwargs:
             logger.warning(f"Unused keyword arguments provided to load: {kwargs}")

        return data_obj


# --- Public API Functions ---

def list_datasets(library_paths: Optional[List[str]] = None) -> Dict[str, str]:
    """
    Lists available datasets found in the specified library paths.

    Args:
        library_paths: Optional list of directories to search. If None, uses defaults.

    Returns:
        A dictionary mapping dataset names to their absolute paths.
    """
    return DatasetLoader.list_datasets(library_paths)

def load_dataset(identifier: str, library_paths: Optional[List[str]] = None, **kwargs: Any) -> Optional[base_data]:
    """
    Loads a dataset or data object.

    Wrapper around DatasetLoader.load.

    Args:
        identifier: Path or name of the dataset/object.
        library_paths: Optional list of directories to search if identifier is a name.
        **kwargs: Additional keyword arguments passed to the loader (currently unused).

    Returns:
        The loaded data object or None.
    """
    return DatasetLoader.load(identifier, library_paths, **kwargs)


# --- Maintain compatibility with old function name if necessary ---
# Deprecated: Use load_dataset instead.
def load(name_dataset=None, **kw):
    if name_dataset is None:
        logger.error("Identifier must be provided to load_dataset.")
        return None
    # Pass arguments to the new function
    return load_dataset(identifier=name_dataset, **kw)


# --- __all__ definition ---
# List public components intended for import using 'from uwr.datasets import *'
__all__ = [
    "load_dataset",
    "list_datasets",
    "base_data",
    "base_data_binned",
    "data_hu",
    # Add other complete data classes here:
    # "data_grb",
    # "data_sed",
    # "data_pse",
    # Deprecated:
    "load",
]