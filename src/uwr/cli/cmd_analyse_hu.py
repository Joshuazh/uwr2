# -*- coding: utf-8 -*-
"""
Defines the Typer command-line interface for the 'analyse_hu' analysis workflow.

This module provides the `cmd_analyse_hu` function, which serves as the entry point
for running the analysis pipeline. It handles argument parsing, configuration loading,
data loading (or generation), model loading, logging setup, and invokes the core
analysis routine.
"""

# Remove click imports, add typer, typing, pathlib

# import rich_click as click # Removed
import typer  # Added
from typing import Optional, Any, Tuple # Added Tuple
from pathlib import Path  # Added
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from datetime import datetime
from rich.logging import RichHandler
from rich.syntax import Syntax  # Added for exception traceback

import logging

import os
import yaml
import json
import shutil  # Import shutil
import pickle  # Added
# import click # Removed

import uwr
from uwr import models  # Added
from uwr.routine import config_hu
from uwr.routine.analyse import analyse  # Added import

# Define logger and console at the module level for shared use
logger = logging.getLogger(__name__)
console = Console()


def _load_model_from_path(infile_model_path_str: str) -> Optional[Any]:
    """
    Attempts to load a uwr model object from the given file path.

    Supports loading models directly from JSON files (using uwr.models.create)
    or constructing models from YAML configuration files that define diffuse
    and/or source components via uwr.routine.config_hu.

    Logs messages using the module-level logger.

    Args:
        infile_model_path_str: The string path to the model file (.json or .yaml/.yml).

    Returns:
        The loaded uwr model object (e.g., SkyModel, CompoundSkyModel) or None
        if loading or construction fails.
    """
    logger.info(f"Attempting to load model from input: {infile_model_path_str}")
    model = None
    file_path = Path(infile_model_path_str)  # Work with Path object internally

    if not file_path.exists():
        logger.error(f"Model file not found: {file_path}")
        return None

    file_ext = file_path.suffix.lower()

    # --- Attempt 1: JSON Model File ---
    if file_ext == ".json":
        logger.info(f"Attempting to load model from JSON file: {file_path}")
        try:
            with open(file_path, "r") as f:
                model_config = json.load(f)
            # Use models.create to instantiate the model from the JSON config
            model = models.create(model_config)
            # Assign a default name if not present in the config
            if not hasattr(model, "name") or not model.name:
                model.name = f"model_from_{file_path.name}"
            logger.info(
                f"Successfully loaded model from JSON: {file_path} (Type: {type(model).__name__})"
            )
            return model
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON format in {file_path}: {e}")
            return None
        except Exception as e:
            logger.error(
                f"Failed to create model from JSON {file_path}: {e}", exc_info=True
            )
            return None

    # --- Attempt 2: YAML Configuration File ---
    elif file_ext in (".yml", ".yaml"):
        logger.info(f"Attempting to load model from YAML configuration: {file_path}")
        try:
            with open(file_path, "r") as f:
                config_model_yaml = yaml.load(f, Loader=yaml.FullLoader)

            # Use config_hu to parse the model components from YAML
            con_model = config_hu.config_model(config_model_yaml)
            model_diff = con_model.pop_diff()
            model_source = con_model.pop_src()

            # Construct the final model based on available components
            if model_diff is None and model_source is None:
                logger.error(
                    f"YAML file {file_path} did not define a valid model component (diff or source)."
                )
                return None
            elif model_diff is None:
                model = model_source # Only source component
                logger.info("Loaded source-only model from YAML.")
            elif model_source is None:
                # Assuming diffuse model can be treated as a SkyModel or similar base
                model = model_diff + 0 # Add 0 to ensure it's a valid operation if needed, adjust if direct assignment works
                logger.info("Loaded diff-only model from YAML.")
            else:
                # Combine diffuse and source components
                model = model_diff + model_source
                logger.info("Loaded combined diff+source model from YAML.")

            if model is not None:
                logger.info(f"Successfully constructed model from YAML: {file_path}")
                return model

        except Exception as e:
            logger.error(
                f"Failed to load or construct model from YAML {file_path}: {e}",
                exc_info=True,
            )
            return None

    # --- Unsupported Format ---
    else:
        logger.error(
            f"Unsupported file format for infile_model: {file_path}. Please provide a .json or .yaml/.yml file."
        )
        return None

    # Fallback return (should ideally not be reached)
    return model


def is_likely_pickle(filepath: Path) -> bool:
    """
    Checks if the given file is likely a pickle file based on its extension (.dat).

    Args:
        filepath: The path to the file.

    Returns:
        True if the file extension is '.dat' (case-insensitive), False otherwise.
    """
    return filepath.suffix.lower() == ".dat"  # Check for .dat extension


# Removed callback function validate_dataset_options


# Removed Click decorators, added Typer annotations
# @click.command(name='analyse')
# @click.argument('infile_model', type=click.Path(exists=True))
# ... rest of click decorators removed ...
def cmd_analyse_hu(
    infile_model: Path = typer.Argument(
        ...,
        exists=True,
        help=_("Path to the input model file (JSON model or YAML config)."),
        resolve_path=True, # Ensure path is absolute
    ),
    path_data: Path = typer.Argument(
        ...,
        exists=True,
        help=_("Path to the input data source: YAML config for data generation/loading, or a pickled data tuple (.dat)."),
        resolve_path=True,
    ),
    outdir: Path = typer.Argument(
        ...,
        help=_("Path to the output directory."),
        resolve_path=True,
    ),
    task_config: Optional[Path] = typer.Option(
        None,
        "--task-config",
        exists=True,
        help=_("Path to the task configuration file (YAML). Required if 'path_data' is a pickle file (.dat)."),
        resolve_path=True,
    ),
    dataset_wcda: Optional[Path] = typer.Option(
        None,
        "--dataset-wcda",
        help=_("Path to an existing WCDA dataset directory. Mutually exclusive with --force-transform and pickled 'path_data'."),
        resolve_path=True,
    ),
    dataset_km2a: Optional[Path] = typer.Option(
        None,
        "--dataset-km2a",
        help=_("Path to an existing KM2A dataset directory. Mutually exclusive with --force-transform and pickled 'path_data'."),
        resolve_path=True,
    ),
    force_transform: bool = typer.Option(
        False,
        "--force-transform",
        help=_("Force dataset generation based on the 'path_data' YAML config. Mutually exclusive with --dataset-* options and pickled 'path_data'."),
    ),
    recreate: bool = typer.Option(
        False,
        "--recreate",
        help=_("Recreate the output directory if it already exists (deletes existing content)."),
    ),
    verbose: str = typer.Option(
        "info",
        help=_("Set the logging verbosity level."),
        case_sensitive=False,
        show_choices=["debug", "info", "warning", "error"],
    ),
):
    """
    Main command function for the 'analyse_hu' workflow.

    This command orchestrates the analysis process by:
    1. Setting up logging (console and file).
    2. Validating input parameters and handling mutual exclusions.
    3. Determining the data source (pickle, existing dataset paths, or generation).
    4. Loading or generating the WCDA and/or KM2A datasets.
    5. Loading the sky model from the specified file (JSON or YAML).
    6. Loading the analysis task configuration.
    7. Executing the core analysis routine (`uwr.routine.analyse.analyse`).
    8. Handling errors gracefully and providing informative output.
    
    The 'analyse_hu' workflow is specifically designed for analyzing data from
    the LHAASO experiment, supporting both WCDA (Water Cherenkov Detector Array)
    and KM2A (KiloMetre Square Array) detector types. It provides more flexible
    data handling options compared to the standard 'analyse' command, including
    the ability to generate datasets on-the-fly from configuration files.
    
    Results of the analysis are saved to the specified output directory, including
    model fitting results, flux points, significance maps, and other analysis products.
    """
    # Note: Validation logic moved inside the function for better context
    try:
        # --- Setup: Logging, Console ---
        # Rich-click config removed
        verbose_level = getattr(
            logging, verbose.upper(), logging.INFO
        )  # Get logging level from string

        # Configure module-level logger with RichHandler for console output
        rich_handler = RichHandler(
            console=console,  # Use shared console
            show_time=True,
            show_level=True,
            show_path=False, # Keep logs concise
            markup=True,
            log_time_format="[%Y-%m-%d %H:%M:%S]",
            keywords=["[red]", "[green]", "[yellow]"], # Highlight keywords
        )
        rich_handler.setFormatter(logging.Formatter(fmt="%(message)s")) # Simple message format for console
        if logger.hasHandlers():
            logger.handlers.clear() # Clear previous handlers if any (e.g., during re-runs)
        logger.addHandler(rich_handler)
        logger.propagate = False # Prevent duplication if root logger is configured

        # --- Determine Input Data Type ---
        is_pickle_input = is_likely_pickle(path_data)  # Check if path_data is a .dat file
        logger.info(
            f"Determined input data type: {'Pickle (.dat)' if is_pickle_input else 'YAML/Dataset Path'}"
        )

        # --- Parameter Validation ---
        # 1. Output directory check and creation
        if outdir.exists():
            if recreate:
                # If --recreate is specified, remove the existing directory
                shutil.rmtree(outdir)
                logger.warning(
                    _(f"Output directory '{outdir}' exists. Recreating due to --recreate.")
                )
            else:
                # If directory exists and --recreate is not used, abort.
                console.print(
                    Panel(
                        _(f"Error: Output directory '{outdir}' already exists.\nUse '--recreate' to overwrite or choose a different directory."),
                        title=_("[bold red]Directory Conflict[/bold red]"),
                        style="red",
                        border_style="bright_red",
                    )
                )
                raise typer.Abort() # Exit gracefully
        # Ensure outdir is created *after* potential deletion
        try:
            outdir.mkdir(parents=True, exist_ok=True) # Create directory, including parents
        except OSError as e:
            logger.error(f"Cannot create output directory '{outdir}': {e}", exc_info=True)
            console.print(
                Panel(
                    _(f"Error: Cannot create output directory '{outdir}'.\n{e}"),
                    title=_("[bold red]Filesystem Error[/bold red]"),
                    style="red",
                )
            )
            raise typer.Abort()

        # 2. File logging setup (after outdir exists)
        log_file_path = outdir / "analysis.log"
        try:
            file_handler = logging.FileHandler(log_file_path)
            file_handler.setFormatter(
                logging.Formatter(
                    fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s", # Detailed format for file
                    datefmt="%Y-%m-%d %H:%M:%S",
                )
            )
            logger.addHandler(file_handler)
            logger.setLevel(verbose_level)  # Set level after all handlers are added
            logger.info(f"Logging to console and file: {log_file_path}")
        except Exception as e:
            # Log error to console if file logging fails, but continue execution
            logger.error(
                f"Failed to set up file logging to '{log_file_path}': {e}", exc_info=True
            )
            console.print(
                Panel(
                    _(f"Warning: Could not set up file logging to '{log_file_path}': {e}"),
                    title=_("[bold yellow]Logging Warning[/bold yellow]"),
                    style="yellow",
                )
            )
            # Ensure console logging still works at the desired level
            logger.setLevel(verbose_level)


        # 3. Dataset source and Mutual Exclusion Check (Moved from callback)
        has_dataset_path = dataset_wcda or dataset_km2a # Check if explicit dataset paths are given

        # Cannot force generation AND provide existing dataset paths
        if force_transform and has_dataset_path:
            console.print(
                Panel(
                    _("Error: The '--force-transform' option is mutually exclusive with '--dataset-wcda'/'--dataset-km2a'.\nPlease specify data either via generation or existing paths, not both."),
                    title=_("[bold red]Parameter Conflict[/bold red]"),
                    style="red",
                    border_style="bright_red",
                )
            )
            raise typer.Abort()

        # Cannot use pickle input AND force generation or provide dataset paths
        if is_pickle_input and (force_transform or has_dataset_path):
             console.print(
                Panel(
                    _("Error: When providing pickled data (.dat) via 'path_data', do not use '--force-transform' or '--dataset-*' options."),
                    title=_("[bold red]Parameter Conflict[/bold red]"),
                    style="red",
                    border_style="bright_red",
                )
            )
             raise typer.Abort()

        # If not using pickle, must specify either generation or dataset paths
        if not is_pickle_input and not force_transform and not has_dataset_path:
            console.print(
                Panel(
                    _("Error: A data source must be provided.\nUse '--force-transform' to generate datasets from the 'path_data' config, or specify existing datasets using '--dataset-wcda'/'--dataset-km2a'."),
                    title=_("[bold red]Missing Parameter[/bold red]"),
                    style="red",
                    border_style="bright_red",
                )
            )
            raise typer.Abort()

        # If using pickle input, task_config is mandatory
        if is_pickle_input and task_config is None:
            console.print(
                Panel(
                    _("Error: The '--task-config' parameter is required when 'path_data' is a pickle file (.dat)."),
                    title=_("[bold red]Missing Parameter[/bold red]"),
                    style="red",
                    border_style="bright_red",
                )
            )
            raise typer.Abort()

        # --- Data Handling ---
        data_wcda: Optional[Any] = None # Initialize data variables
        data_km2a: Optional[Any] = None

        if is_pickle_input:
            # --- Load Data from Pickle ---
            logger.info(f"Loading data from pickle file: {path_data}")
            try:
                with open(path_data, "rb") as f:
                    data = pickle.load(f)
                # Expecting a tuple (data_wcda, data_km2a)
                if isinstance(data, tuple) and len(data) == 2:
                    data_wcda, data_km2a = data
                    logger.info("Loaded data as a tuple (data_wcda, data_km2a).")
                    # Log types if possible and not None
                    if data_wcda is not None:
                         logger.info(f"  - data_wcda type: {type(data_wcda).__name__}")
                    if data_km2a is not None:
                         logger.info(f"  - data_km2a type: {type(data_km2a).__name__}")
                else:
                    logger.error(
                        f"Pickle file {path_data} does not contain a valid 2-element data tuple (data_wcda, data_km2a)."
                    )
                    raise TypeError("Invalid data format in pickle file.") # Raise specific error
            except FileNotFoundError:
                 logger.error(f"Pickle file not found: {path_data}")
                 raise typer.Abort()
            except (pickle.UnpicklingError, EOFError, TypeError, Exception) as e: # Catch various load errors
                logger.error(
                    f"Failed to load data from pickle file {path_data}: {e}",
                    exc_info=True,
                )
                console.print(Panel(_(f"Error loading pickle file {path_data}.\n{e}"), title=_("[bold red]Data Load Error[/bold red]"), style="red"))
                raise typer.Abort()
        else:
            # --- Load or Generate Data ---
            path_wcda_final: Optional[Path] = None
            path_km2a_final: Optional[Path] = None

            if force_transform:
                # --- Dataset Generation Logic ---
                logger.info(f"Generating datasets using --force-transform based on config: {path_data}")
                # Local import to avoid circular dependencies if cmd_convert_dataset uses this module
                from . import cmd_convert_dataset

                # Define paths for generated datasets within the output directory
                path_wcda_generated = outdir / "data_wcda"
                path_km2a_generated = outdir / "data_km2a"
                try:
                    # Load the main data generation config file (specified by path_data)
                    config_data_gen = cmd_convert_dataset.load_yaml_config(
                        str(path_data) # Pass config path as string
                    )
                    # Determine the root directory for relative paths in the config
                    path_root_str = config_data_gen.get("WorkDir", path_data.parent.as_posix()) # Default to parent dir of config
                    path_root = Path(path_root_str)
                    logger.debug(f"Using WorkDir for relative paths: {path_root}")

                    data_config = config_data_gen.get("DataConfig", {})
                    infile_yml_wcda_rel = data_config.get("WCDA") # Relative path to WCDA sub-config
                    infile_yml_km2a_rel = data_config.get("KM2A") # Relative path to KM2A sub-config

                    if not infile_yml_wcda_rel and not infile_yml_km2a_rel:
                        logger.error(
                            f"DataConfig section missing WCDA or KM2A entries in config '{path_data}'."
                        )
                        raise ValueError(
                            f"Missing WCDA/KM2A config paths in '{path_data}' required for --force-transform."
                        )

                    # Generate WCDA dataset if specified in config
                    if infile_yml_wcda_rel:
                        # Construct absolute path to the WCDA sub-config
                        infile_yml_wcda_abs = path_root / infile_yml_wcda_rel
                        if not infile_yml_wcda_abs.exists():
                            raise FileNotFoundError(
                                f"WCDA config file not found: {infile_yml_wcda_abs}"
                            )
                        logger.info(
                            f"Generating WCDA dataset from config: {infile_yml_wcda_abs}"
                        )
                        # Load the specific WCDA generation config
                        temp_wcda_cfg = cmd_convert_dataset.load_yaml_config(
                            str(infile_yml_wcda_abs)
                        )
                        # Call the generation function from cmd_convert_dataset
                        cmd_convert_dataset.create_directory_structure(
                            temp_wcda_cfg,
                            str(path_wcda_generated), # Output path for generated WCDA data
                            verbose=verbose_level,
                        )
                        path_wcda_final = path_wcda_generated # Set final path to the generated one
                        logger.info(f"WCDA dataset generated at: {path_wcda_final}")

                    # Generate KM2A dataset if specified in config
                    if infile_yml_km2a_rel:
                        # Construct absolute path to the KM2A sub-config
                        infile_yml_km2a_abs = path_root / infile_yml_km2a_rel
                        if not infile_yml_km2a_abs.exists():
                            raise FileNotFoundError(
                                f"KM2A config file not found: {infile_yml_km2a_abs}"
                            )
                        logger.info(
                            f"Generating KM2A dataset from config: {infile_yml_km2a_abs}"
                        )
                        # Load the specific KM2A generation config
                        temp_km2a_cfg = cmd_convert_dataset.load_yaml_config(
                            str(infile_yml_km2a_abs)
                        )
                        # Call the generation function from cmd_convert_dataset
                        cmd_convert_dataset.create_directory_structure(
                            temp_km2a_cfg,
                            str(path_km2a_generated), # Output path for generated KM2A data
                            verbose=verbose_level,
                        )
                        path_km2a_final = path_km2a_generated # Set final path to the generated one
                        logger.info(f"KM2A dataset generated at: {path_km2a_final}")

                    # --- Rich success panel for generation ---
                    success_msg = Text("✔ Datasets generated successfully:", style="bold green")
                    # Add links to the generated directories
                    if path_wcda_final:
                        success_msg.append(
                            f"\nWCDA: [link file://{path_wcda_final}]{path_wcda_final}[/]",
                            style="cyan",
                        )
                    if path_km2a_final:
                        success_msg.append(
                            f"\nKM2A: [link file://{path_km2a_final}]{path_km2a_final}[/]",
                            style="cyan",
                        )
                    console.print(
                        Panel(
                            success_msg,
                            title=_("Generation Complete"),
                            style="green",
                            border_style="bright_green",
                        )
                    )

                except (FileNotFoundError, ValueError, Exception) as gen_err:
                    logger.error(
                        f"Failed during dataset generation: {gen_err}", exc_info=True
                    )
                    console.print(
                        Panel(
                            _(f"Error: Dataset generation failed.\n{gen_err}"),
                            title=_("[bold red]Generation Error[/bold red]"),
                            style="red",
                        )
                    )
                    raise typer.Abort()
                # --- End Dataset Generation Logic ---
            else:
                # --- Use Provided Dataset Paths ---
                logger.info("Using provided dataset paths.")
                path_wcda_final = dataset_wcda  # Already Path objects from Typer or None
                path_km2a_final = dataset_km2a
                if path_wcda_final:
                    logger.info(f"Using WCDA dataset: {path_wcda_final}")
                    if not path_wcda_final.exists():
                         logger.error(f"Provided WCDA dataset path does not exist: {path_wcda_final}")
                         raise typer.Abort()
                if path_km2a_final:
                    logger.info(f"Using KM2A dataset: {path_km2a_final}")
                    if not path_km2a_final.exists():
                         logger.error(f"Provided KM2A dataset path does not exist: {path_km2a_final}")
                         raise typer.Abort()


            # --- Load Data Objects from Final Paths ---
            logger.info("Loading data objects from final dataset paths...")
            if path_wcda_final:
                logger.debug(f"Attempting to load WCDA data from: {path_wcda_final}")
                try:
                    # Pass path string to uwr.load
                    data_wcda = uwr.load(str(path_wcda_final))
                    if data_wcda is None:
                        # uwr.load might return None on failure without raising exception
                        raise ValueError(
                            f"uwr.load returned None for WCDA data path: {path_wcda_final}"
                        )
                    logger.info(
                        f"Successfully loaded WCDA data object (type: {type(data_wcda).__name__}) from: {path_wcda_final}"
                    )
                except Exception as load_err:
                    logger.error(
                        f"Failed to load WCDA data from {path_wcda_final}: {load_err}",
                        exc_info=True,
                    )
                    console.print(Panel(f"Error loading WCDA data from {path_wcda_final}.\n{load_err}", title="[bold red]Data Load Error[/bold red]", style="red"))
                    raise typer.Abort() # Abort if required data fails to load
            if path_km2a_final:
                logger.debug(f"Attempting to load KM2A data from: {path_km2a_final}")
                try:
                    # Pass path string to uwr.load
                    data_km2a = uwr.load(str(path_km2a_final))
                    if data_km2a is None:
                        raise ValueError(
                            f"uwr.load returned None for KM2A data path: {path_km2a_final}"
                        )
                    logger.info(
                        f"Successfully loaded KM2A data object (type: {type(data_km2a).__name__}) from: {path_km2a_final}"
                    )
                except Exception as load_err:
                    logger.error(
                        f"Failed to load KM2A data from {path_km2a_final}: {load_err}",
                        exc_info=True,
                    )
                    console.print(Panel(f"Error loading KM2A data from {path_km2a_final}.\n{load_err}", title="[bold red]Data Load Error[/bold red]", style="red"))
                    raise typer.Abort() # Abort if required data fails to load

        # --- Load Model ---
        logger.info(f"Loading model from: {infile_model}")
        # Call the helper function to load/construct the model
        model = _load_model_from_path(str(infile_model)) # Pass path as string
        if model is None:
            # Error message is logged within the helper function
            console.print(
                Panel(
                    _(f"Error: Failed to load model from '{infile_model}'. Check file format and content, and logs for details."),
                    title=_("[bold red]Model Load Failed[/bold red]"),
                    style="red",
                )
            )
            raise typer.Abort()
        # Success message is logged within the helper function
        logger.info(f"Successfully loaded model (type: {type(model).__name__}).")


        # --- Load Task Configuration ---
        # Task config source depends on whether data was pickled or loaded/generated
        task_source_file = task_config if is_pickle_input else path_data
        logger.info(f"Loading task configuration from: {task_source_file}")
        tasks_to_run = {} # Default to empty tasks
        try:
            with open(task_source_file, "r") as f:
                config_data_tasks = yaml.load(f, Loader=yaml.FullLoader)
            tasks_to_run = config_data_tasks.get("Task", {}) # Get the 'Task' dictionary
            if not tasks_to_run:
                logger.warning(
                    f"No 'Task' section found or empty in {task_source_file}. No specific analysis tasks will be run by the 'analyse' function based on this config."
                )
            else:
                logger.info(f"Loaded {len(tasks_to_run)} tasks from configuration.")
                logger.debug(f"Tasks to run: {tasks_to_run}")
        except FileNotFoundError:
             logger.error(f"Task configuration file not found: {task_source_file}")
             raise typer.Abort()
        except (yaml.YAMLError, Exception) as task_load_err:
            logger.error(
                f"Failed to load or parse task configuration from {task_source_file}: {task_load_err}",
                 exc_info=True
            )
            console.print(Panel(_(f"Error loading task config {task_source_file}.\n{task_load_err}"), title=_("[bold red]Config Load Error[/bold red]"), style="red"))

            raise typer.Abort()

        # --- Execute Analysis ---
        logger.info("Starting core analysis workflow...")
        # Call the main analysis function from uwr.routine.analyse
        final_model, results = analyse(
            model=model,
            datas=(data_wcda, data_km2a), # Pass loaded/generated data as a tuple
            tasks_to_run=tasks_to_run,    # Pass the loaded tasks
            outdir=str(outdir),           # Pass output directory path as string
        )
        logger.info("Analysis workflow completed successfully.")
        # Note: Results are typically saved within the analyse function itself.
        # We could potentially process 'results' here if needed.
        logger.debug(f"Analysis returned final model type: {type(final_model).__name__}")
        logger.debug(f"Analysis returned results type: {type(results).__name__}") # Log type of results for info

        console.print(Panel(_(f"✅ Analysis complete. Output saved in: [link file://{outdir}]{outdir}[/]"), title=_("[bold green]Success[/bold green]"), style="green"))


    # Removed click.UsageError handling
    except typer.Abort:
        # Typer.Abort is used for graceful exits on validation errors, log it differently
        logger.warning(_("Execution aborted due to validation errors or user request."))
        # No further action needed, Typer handles the exit.
        # Re-raise if necessary, but typically not needed.
        # raise # Uncomment if you need the Abort to propagate further

    except Exception as e:
        # --- Catch-all for unexpected errors ---
        # Use module-level logger and console for error reporting
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        logger.critical(
            _(f"An unexpected error occurred in cmd_analyse_hu: {e}"), exc_info=True
        )

        # Display a prominent error panel in the console
        error_panel = Panel(
            Text.from_markup(_(f"[bold red]⚠ Analysis terminated unexpectedly:[/] {str(e)}")),
            title=_(f"Error at {timestamp}"),
            subtitle=_("Unexpected Error Details"),
            style="red on black",
            border_style="bright_red",
        )
        console.print(error_panel, soft_wrap=True)

        # Show detailed traceback in the console for debugging
        # (Consider making this conditional on verbose level in production)
        # if verbose_level <= logging.DEBUG:
        if True: # Always show traceback for now
            import traceback

            # from rich.syntax import Syntax # Already imported
            tb = traceback.format_exc() # Get the traceback string
            console.print(
                Panel(
                    Syntax(tb, "python", theme="monokai", line_numbers=True), # Syntax-highlighted traceback
                    title=_("Debug Traceback"),
                    style="yellow",
                    border_style="dim", # Less prominent border for traceback
                ),
                soft_wrap=True,
            )

        # Ensure the program exits with a non-zero code after an unexpected error
        raise typer.Exit(code=1) # Use typer.Exit for cleaner exit code management
