from typing import List, Optional
from pathlib import Path
import os
import copy 
import json
import logging


import yaml # Added for YAML support

from .. import models
from . import config_hu
from ..util import setup_logger

logger = setup_logger(__name__, "logs/routine_io.log")

def load_models_from_paths(infile_paths: List[Path]) -> List: # Added logger type hint
    """
    Loads models from a list of JSON or YAML file paths.

    Args:
        infile_paths: A list of Path objects pointing to JSON or YAML model files.
        logger: The logger instance to use for messages.

    Returns:
        A list of loaded model objects. Returns an empty list if no models
        could be loaded successfully.
    """
    loaded_models = []
    if not infile_paths:
        logger.warning("No input model files provided.")
        return loaded_models

    for model_path in infile_paths:
        if not model_path.is_file():
            logger.error(f"Input file not found or is not a file: {model_path}")
            continue

        logger.info(f"Processing model file: {model_path}")
        model_config = None
        file_suffix = model_path.suffix.lower()
        try:
            # Use Path object with open
            with open(model_path, 'r', encoding='utf-8') as f: # Added encoding
                if file_suffix == '.json':
                    model_config = json.load(f)
                    model=models.create(model_config)
                    # Assign a default name if missing, using the file's stem
                    # Use getattr for safer access and check if the retrieved name is falsy
                    model_name = getattr(model, '_name', None)
                    if not model_name:
                            model.name = f"{model_path.stem}" # Use stem for cleaner name
                    logger.info(f"Successfully loaded model: {model.name} ({model.__class__.__name__}) from {model_path.name}")
                    loaded_models.append(model)

                elif file_suffix in ['.yaml', '.yml']:
                    model_config = yaml.safe_load(f) # Use safe_load for security
                    con=config_hu.config_model(model_config)
                    m_diff=con.pop_diff()
                    m_src=con.pop_src()
                    model=sum(item for item in [m_diff,m_src] if item is not None)
                    loaded_models.append(model)
                else:
                    logger.error(f"Unsupported file type '{file_suffix}' for model file: {model_path}. Skipping.")
                    continue # Skip to next file

        except json.JSONDecodeError as e:
             logger.error(f"Failed to parse JSON model file {model_path}: {e}", exc_info=True)
             continue # Skip to next file
        except yaml.YAMLError as e: # Added YAML error handling
             logger.error(f"Failed to parse YAML model file {model_path}: {e}", exc_info=True)
             continue # Skip to next file
        except IOError as e:
             logger.error(f"Failed to read model file {model_path}: {e}", exc_info=True)
             continue # Skip to next file
        except Exception as e:
             logger.error(f"An unexpected error occurred while reading {model_path}: {e}", exc_info=True)
             continue # Skip to next file

        if model_config is None: # Should not happen if suffix check passed, but defensive check
            logger.error(f"Failed to load configuration from {model_path} (model_config is None).")
            continue



    if not loaded_models:
        logger.warning("No models were successfully loaded from the provided file(s).")

    return loaded_models

