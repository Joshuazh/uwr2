#!/usr/bin/env python3
"""
Converts dataset configuration from a YAML file (Hu's format) to a standardized
directory structure compatible with the uwr analysis framework.

This script reads a YAML configuration file specifying paths to WCDA or KM2A
data files (Mapfile, Responsefile(s)) and associated parameters. It then
creates an output directory containing:
  - A `config.json` file summarizing the dataset properties.
  - Symbolic links (or copies) of the essential data files (`data.root`,
    `response*.root`).
  - A copy of the original input YAML file for reference.

Usage:
  python -m uwr convert-dataset <infile_yml> <output_dir> [OPTIONS]
"""

import os
import yaml
import json
import shutil
from pathlib import Path
import re

import numpy as np

import typer
import logging

# Configure logger at module level
# Basic configuration, might be overridden by main app's setup if imported elsewhere.
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def detect_detector_type(config: dict) -> str:
    """
    Detects whether the configuration is for KM2A or WCDA based on keys.

    Args:
        config: The loaded YAML configuration dictionary.

    Returns:
        A string indicating the detector type ('km2a', 'wcda_cod', 'wcda_mk',
        'wcda', or 'Unknown').
    """

    # KM2A specific key
    if "KNEbin" in config:
        return "km2a"

    # WCDA specific key with versions
    if "Version" in config:
        version_lower = config["Version"].lower()
        if version_lower == "cod":
            return "wcda_cod"
        elif version_lower == "mk":
            return "wcda_mk"
        else:
            # Fallback for other potential WCDA versions or generic 'wcda'
            logger.warning(_(f"Unrecognized WCDA version '{config['Version']}'. Defaulting to 'wcda'."))
            return "wcda"

    # Default if no specific keys are found
    logger.warning(_("Could not determine detector type from config keys. Returning 'Unknown'."))
    return "Unknown"


def load_yaml_config(infile_yml: str) -> dict:
    """
    Loads the YAML configuration file and performs initial processing.

    Args:
        infile_yml: Path to the input YAML configuration file.

    Returns:
        The loaded configuration dictionary, augmented with 'infile_yml' path
        and detected 'detector_type'.

    Raises:
        ValueError: If the YAML file cannot be loaded or parsed.
    """
    try:
        with open(infile_yml, "r") as f:
            config = yaml.safe_load(f)
        if not isinstance(config, dict):
            raise ValueError("YAML content is not a dictionary.")

        # Store the original YAML path and detect type
        config["infile_yml"] = infile_yml
        config["detector_type"] = detect_detector_type(config)

        return config
    except FileNotFoundError:
        logger.error(_(f"YAML configuration file not found: {infile_yml}"))
        raise
    except yaml.YAMLError as e:
        logger.error(_(f"Error parsing YAML file {infile_yml}: {e}"))
        raise ValueError(f"Error parsing YAML file: {e}") from e
    except Exception as e:
        logger.error(_(f"Unexpected error loading YAML file {infile_yml}: {e}"))
        raise ValueError(f"Unexpected error loading YAML file: {e}") from e


def verify_required_files(config: dict, ignore_missing: bool = False) -> list:
    """
    Verifies that required source data files specified in the config exist.

    Checks for 'Mapfile' and detector-specific 'Responsefile' entries.

    Args:
        config: The loaded configuration dictionary.
        ignore_missing: If True, logs warnings for missing files but does not
                        raise an error. If False, raises FileNotFoundError
                        if any required files are missing.

    Returns:
        A list of tuples `(key, path)` for missing files. Empty if all
        required files are found.

    Raises:
        ValueError: If essential keys like 'Mapfile' or 'Responsefile'
                    (for the specific detector type) are missing from the config.
        FileNotFoundError: If `ignore_missing` is False and required files
                           do not exist.
    """

    detector_type = config.get("detector_type", "Unknown") # Use .get for safety
    missing_files = []

    # 1. Check Mapfile (always required)
    mapfile_path = config.get("Mapfile")
    if mapfile_path:
        if not os.path.exists(mapfile_path):
            missing_files.append(("Mapfile", mapfile_path))
    else:
        logger.error(_("'Mapfile' key not found in configuration."))
        raise ValueError("'Mapfile' key not specified in configuration.")

    # 2. Check Responsefile(s) based on detector type
    if detector_type == "km2a":
        response_path = config.get("Responsefile")
        if response_path:
            if not os.path.exists(response_path):
                missing_files.append(("Responsefile", response_path))
        else:
            logger.error(_("'Responsefile' key not found in configuration for km2a."))
            raise ValueError("'Responsefile' key not specified for km2a.")
    elif detector_type.startswith("wcda"): # Covers wcda, wcda_cod, wcda_mk
        found_response = False
        # Check for Responsefile, Responsefile1, Responsefile2, ...
        # Allow either a single "Responsefile" or numbered ones for WCDA
        single_response_key = "Responsefile"
        if single_response_key in config:
            found_response = True
            response_path = config[single_response_key]
            if not os.path.exists(response_path):
                missing_files.append((single_response_key, response_path))
        else:
            # Check for numbered response files if single one isn't present
            for i in range(1, 10): # Check for up to 9 numbered response files
                key = f"Responsefile{i}"
                if key in config:
                    found_response = True
                    response_path = config[key]
                    if not os.path.exists(response_path):
                        missing_files.append((key, response_path))

        if not found_response:
            logger.error(_("No 'Responsefile' or 'Responsefile[1-9]' entries found in configuration for WCDA."))
            raise ValueError("No Responsefile entries found for WCDA.")
    else: # Unknown detector type
        logger.warning(_(f"Skipping Responsefile check for unknown detector type: {detector_type}"))

    # 3. Handle missing files based on ignore_missing flag
    if missing_files:
        error_msg = _("The following required source files do not exist:\n")
        for key, path in missing_files:
            error_msg += f"  - {key}: {path}\n"

        if ignore_missing:
            logger.warning(error_msg.strip())
            logger.warning(_("Proceeding despite missing files due to --ignore-missing flag."))
        else:
            logger.error(error_msg.strip())
            raise FileNotFoundError(error_msg)

    return missing_files


def calculate_edge_ergest(config: dict) -> list:
    """
    Calculates the energy bin edges ('edge_ergest') based on the configuration.

    The calculation method depends on the detector type:
    - KM2A: Uses 'DataErange'/'Erange' and 'KNEbin' for log-spaced bins.
    - WCDA: Uses the 'Nhit' list directly.

    Args:
        config: The loaded configuration dictionary.

    Returns:
        A list of floats representing the energy bin edges.

    Raises:
        KeyError: If required keys (like 'KNEbin' for KM2A or 'Nhit' for WCDA)
                  are missing in the config.
        ValueError: If range values are invalid.
    """

    detector_type = config.get("detector_type", "Unknown")

    if detector_type == "km2a":
        try:
            # Prioritize 'DataErange' if available, fallback to 'Erange'
            erange = config.get("DataErange", config["Erange"])
            nbin = config["KNEbin"]

            if not isinstance(erange, list) or len(erange) < 2:
                raise ValueError(_(f"Invalid Erange/DataErange: {erange}. Expected list with min/max."))
            if not isinstance(nbin, int) or nbin <= 0:
                raise ValueError(_(f"Invalid KNEbin: {nbin}. Expected positive integer."))

            # Calculate log-spaced energy bins
            edge_ergest = list(
                10 ** np.linspace(erange[0], erange[-1], nbin + 1, endpoint=True)
            )
            logger.debug(f"Calculated KM2A edge_ergest: {edge_ergest}")
        except KeyError as e:
            logger.error(_(f"Missing required key for KM2A edge_ergest calculation: {e}"))
            raise
        except ValueError as e:
            logger.error(_(f"Error in KM2A edge_ergest calculation parameters: {e}"))
            raise

    elif detector_type.startswith("wcda"):
        try:
            edge_ergest = config["Nhit"]
            if not isinstance(edge_ergest, list) or not all(isinstance(x, (int, float)) for x in edge_ergest):
                raise ValueError(_(f"Invalid Nhit value: {edge_ergest}. Expected list of numbers."))
            logger.debug(f"Using WCDA Nhit as edge_ergest: {edge_ergest}")
        except KeyError:
            logger.error(_("Missing required key 'Nhit' for WCDA edge_ergest calculation."))
            raise
        except ValueError as e:
            logger.error(_(f"Error in WCDA edge_ergest parameter: {e}"))
            raise
    else:
        logger.error(_(f"Cannot calculate edge_ergest for unknown detector type: {detector_type}"))
        raise ValueError(f"Cannot calculate edge_ergest for unknown detector type: {detector_type}")

    return edge_ergest


def create_directory_structure(
    config: dict,
    output_dir: str,
    copy_files: bool = False,
    force: bool = False,
    ignore_missing: bool = False,
    verbose: bool = False,
) -> str:
    """
    Creates the dataset directory structure based on the configuration.

    Handles directory creation, file verification, config.json generation,
    and copying/linking of source data files.

    Args:
        config: The loaded and augmented configuration dictionary.
        output_dir: The path to the target output directory.
        copy_files: If True, copy source files instead of creating symlinks.
        force: If True, remove the output directory if it exists before creating.
        ignore_missing: If True, proceed even if some source files are missing.
        verbose: If True, print detailed progress messages.

    Returns:
        The absolute path to the created output directory as a string.

    Raises:
        FileExistsError: If output_dir exists and force is False.
        OSError: If directory creation fails.
        FileNotFoundError: If required source files are missing and ignore_missing is False.
        ValueError: If configuration keys are missing or invalid.
        Exception: For other unexpected errors during file operations.
    """
    output_path = Path(output_dir).resolve() # Use absolute path
    detector_type = config.get("detector_type", "Unknown") # Already detected in load_yaml_config

    # 1. Handle output directory existence
    if output_path.exists():
        if force:
            logger.warning(_(f"Force flag set. Removing existing output directory: {output_path}"))
            try:
                shutil.rmtree(output_path)
            except OSError as e:
                logger.error(_(f"Failed to remove existing directory {output_path}: {e}"))
                raise
        else:
            msg = _(f"Output directory '{output_path}' already exists. Use --force to overwrite.")
            logger.error(msg)
            raise FileExistsError(msg)

    # 2. Create output directory
    try:
        output_path.mkdir(parents=True, exist_ok=True) # exist_ok handles race conditions
        if verbose: logger.info(_(f"Created output directory: {output_path}"))
    except OSError as e:
        logger.error(_(f"Failed to create output directory {output_path}: {e}"))
        raise

    # 3. Verify required source files (critical step before proceeding)
    try:
        missing_files = verify_required_files(config, ignore_missing)
        # Warnings for missing files are handled within verify_required_files if ignore_missing is True
    except (FileNotFoundError, ValueError) as e:
        logger.error(_(f"Dataset creation aborted due to file verification failure: {e}"))
        # Attempt to clean up the partially created directory
        try:
            shutil.rmtree(output_path)
            logger.info(_(f"Cleaned up partially created directory: {output_path}"))
        except OSError as cleanup_e:
            logger.error(_(f"Failed to cleanup directory {output_path} after error: {cleanup_e}"))
        raise # Re-raise the original error

    # 4. Copy original YAML config file for reference
    infile_yml_path = config.get("infile_yml")
    if infile_yml_path:
        try:
            dest_yml_path = output_path / Path(infile_yml_path).name
            shutil.copy2(infile_yml_path, dest_yml_path)
            if verbose: logger.info(_(f"Copied source YAML: {infile_yml_path} -> {dest_yml_path}"))
        except Exception as e:
            # Log as warning, as this is not strictly critical for dataset function
            logger.warning(_(f"Could not copy source YAML {infile_yml_path} to {output_path}: {e}"))
    else:
        logger.warning(_("Source YAML path ('infile_yml') not found in config, cannot copy."))

    # 5. Generate config.json
    try:
        edge_ergest = calculate_edge_ergest(config)

        # Determine theta_deg_max from Zenrange, default to 50 if invalid/missing
        zenrange = config.get("Zenrange", [0, 50])
        theta_deg_max = 50
        if isinstance(zenrange, list) and len(zenrange) >= 2 and isinstance(zenrange[1], (int, float)):
            theta_deg_max = zenrange[1]
        else:
            logger.warning(_(f"Invalid or missing 'Zenrange' in config: {zenrange}. Using default theta_deg_max=50."))

        # Prepare config.json content
        config_json = {
            "type": "dataset_hu", # Indicates origin format
            "version": 2, # Schema version
            "edge_ergest": edge_ergest,
            "theta_deg_max": theta_deg_max,
            "comment": f"Generated from {Path(config.get('infile_yml', 'N/A')).name} using uwr convert-dataset",
            "detector": detector_type,
            "detector_version": config.get("Version", "N/A"), # Include original Version if present
        }

        # Add detector-specific simulation info
        if detector_type == "wcda_cod":
            config_json["simu"] = {"sample": "crab", "area": 4e10} # Example values
        elif detector_type == "wcda_mk":
            config_json["simu"] = {"sample": "fullsky", "area": 4e10} # Example values
        elif detector_type == "km2a":
            config_json["simu"] = {"sample": "fullsky", "area": 3.14159265358979324e10} # Example values
        else:
            logger.warning(_(f"No specific 'simu' info added for detector type: {detector_type}"))

        # Save config.json
        config_json_path = output_path / "config.json"
        with open(config_json_path, "w") as f:
            json.dump(config_json, f, indent=4)
        if verbose: logger.info(_(f"Generated config.json at {config_json_path}"))

    except (KeyError, ValueError) as e:
        logger.error(_(f"Failed to generate config.json due to missing/invalid config keys: {e}"))
        # Clean up and re-raise
        try: shutil.rmtree(output_path)
        except OSError: pass
        raise ValueError(f"Failed to generate config.json: {e}") from e
    except Exception as e:
        logger.error(_(f"Unexpected error generating config.json: {e}"))
        try: shutil.rmtree(output_path)
        except OSError: pass
        raise

    # 6. Process core data files (Mapfile, Responsefile*)
    # Define mapping from config keys to destination filenames
    # Handle both single "Responsefile" and numbered "ResponsefileX" for WCDA flexibility
    core_file_map = {
        "Mapfile": "data.root",
        "Responsefile": "response.root", # Default name if single response file used
        "Responsefile1": "response_low_dec.root", # Example name for numbered file 1
        "Responsefile2": "response_high_dec.root", # Example name for numbered file 2
        # Add more ResponsefileX mappings if needed (e.g., Responsefile3 -> response_other.root)
    }

    processed_response = False # Flag to track if any response file was processed

    for cfg_key, dest_filename in core_file_map.items():
        if cfg_key not in config:
            continue # Skip if this key isn't in the user's YAML

        # Special handling for WCDA: only process "Responsefile" if "Responsefile1" etc. are NOT present
        if detector_type.startswith("wcda") and cfg_key == "Responsefile":
            has_numbered_response = any(f"Responsefile{i}" in config for i in range(1, 10))
            if has_numbered_response:
                logger.debug(_(f"Skipping '{cfg_key}' because numbered ResponsefileX keys are present."))
                continue # Skip the generic "Responsefile" if numbered ones exist

        src_str = config[cfg_key]
        dst_path = output_path / dest_filename

        # Source existence check (should be guaranteed by verify_required_files unless ignore_missing=True)
        if not os.path.exists(src_str):
            if ignore_missing:
                logger.warning(_(f"Skipping link/copy for missing source file (ignored): {cfg_key} ({src_str})"))
                continue
            else:
                # This should not happen if verify_required_files worked correctly without ignore_missing
                logger.error(_(f"Required source file '{src_str}' for key '{cfg_key}' missing unexpectedly!"))
                # Clean up and raise
                try: shutil.rmtree(output_path)
                except OSError: pass
                raise FileNotFoundError(_(f"Required source file missing unexpectedly: {src_str}"))

        # Copy or create symbolic link
        try:
            # Ensure destination does not exist before copying/linking
            if dst_path.exists() or dst_path.is_symlink():
                logger.warning(_(f"Destination path {dst_path} already exists. Removing before proceeding."))
                dst_path.unlink()

            if copy_files:
                shutil.copy2(src_str, dst_path)
                if verbose: logger.info(_(f"Copied {cfg_key}: {src_str} -> {dst_path}"))
            else:
                # Symlink requires absolute source path for robustness, especially if output_dir is relative
                src_abs = os.path.abspath(src_str)
                os.symlink(src_abs, dst_path)
                if verbose: logger.info(_(f"Created symlink: {dst_path} -> {src_abs}"))

            if cfg_key.startswith("Responsefile"):
                processed_response = True

        except Exception as e:
            logger.error(_(f"Failed to copy/link {cfg_key} from {src_str} to {dst_path}: {e}"))
            # Clean up and re-raise as this is a critical failure
            try: shutil.rmtree(output_path)
            except OSError: pass
            raise

    # Final check: ensure at least one response file was processed if expected
    if not processed_response and detector_type != "Unknown":
        # This might indicate a logic error or unexpected config state if verify passed
        logger.warning(_(f"Verification passed, but no response files were actually linked/copied for detector {detector_type}."))

    if verbose: logger.info(_(f"Successfully created dataset structure in {output_path}"))
    return str(output_path) # Return the path as a string


# Define the Typer application/command
app = typer.Typer()

@app.command(name="convert-dataset")
def cmd_convert_dataset(
    infile_yml: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True, # Resolve to absolute path
        help=_("Path to the input YAML configuration file (Hu's format)."),
    ),
    output_dir: Path = typer.Argument(
        ...,
        file_okay=False,
        dir_okay=True,
        writable=True,
        resolve_path=True, # Resolve to absolute path
        help=_("Path to the output directory where the dataset structure will be created."),
    ),
    copy: bool = typer.Option(
        False,
        "--copy",
        help=_("Copy source files instead of creating symbolic links."),
    ),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help=_("Overwrite the output directory if it already exists."),
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help=_("Enable detailed verbose output."),
    ),
    ignore_missing: bool = typer.Option(
        False,
        "--ignore-missing",
        "-i",
        help=_("Ignore missing source files and proceed with dataset creation (use with caution)."),
    ),
):
    """
    Generates a uwr-compatible dataset directory from a YAML configuration file.

    This command takes a YAML file defining data sources (Mapfile, Responsefile)
    and creates a structured directory containing a config.json manifest and
    links/copies of the data files, ready for use with the uwr analysis tools.
    
    The command handles both WCDA (Water Cherenkov Detector Array) and KM2A (KiloMetre
    Square Array) detector types, automatically detecting the type from the configuration
    and applying appropriate processing rules. It also calculates energy bin edges
    based on detector-specific parameters and validates the existence of required files.
    """
    # Setup logger level based on verbose flag
    # Get the specific logger for this module, or configure the root logger
    current_logger = logging.getLogger(__name__) # Or logging.getLogger() for root
    log_level = logging.DEBUG if verbose else logging.INFO
    current_logger.setLevel(log_level)
    # Ensure handlers are set up if not already configured by a parent application
    if not current_logger.hasHandlers():
        handler = logging.StreamHandler()
        formatter = logging.Formatter("%(levelname)s: %(message)s")
        handler.setFormatter(formatter)
        current_logger.addHandler(handler)

    if verbose:
        current_logger.info(_("Verbose mode enabled."))
        current_logger.debug(f"Input YAML: {infile_yml}")
        current_logger.debug(f"Output Directory: {output_dir}")
        current_logger.debug(f"Copy files: {copy}")
        current_logger.debug(f"Force overwrite: {force}")
        current_logger.debug(f"Ignore missing files: {ignore_missing}")

    try:
        # Load configuration - infile_yml is already a resolved Path object
        config = load_yaml_config(str(infile_yml)) # Pass as string if function expects str

        # Create directory structure - output_dir is already a resolved Path object
        # Pass boolean flags directly
        created_dir_path = create_directory_structure(
            config,
            str(output_dir), # Pass as string if function expects str
            copy_files=copy,
            force=force,
            ignore_missing=ignore_missing,
            verbose=verbose,
        )
        # Use typer.secho for styled success output
        typer.secho(_(f"Successfully generated dataset: {created_dir_path}"), fg=typer.colors.GREEN)

    except (ValueError, FileNotFoundError, FileExistsError, OSError) as e:
        # Catch specific, expected errors raised by helper functions
        typer.secho(_(f"Dataset generation failed: {str(e)}"), fg=typer.colors.RED, err=True)
        if verbose:
            # Print traceback for debugging if verbose
            import traceback
            traceback.print_exc()
        raise typer.Abort() # Exit typer command with non-zero status
    except Exception as e:
        # Catch any other unexpected errors
        typer.secho(_(f"An unexpected error occurred: {str(e)}"), fg=typer.colors.RED, err=True)
        if verbose:
            import traceback
            traceback.print_exc()
        raise typer.Abort()

# Entry point for standalone execution (optional)
# if __name__ == "__main__":
#     app()
