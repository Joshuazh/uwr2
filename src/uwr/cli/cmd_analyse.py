# -*- coding: utf-8 -*-
"""
Command-line interface for running analysis tasks using UWR.

This script defines the 'analyse' command for the UWR CLI, allowing users
to perform various analysis tasks (like fitting, flux point calculation, etc.)
on specified datasets using a given model configuration.

It handles loading models from JSON or YAML files, loading data from Pickle (.dat)
or other supported dataset formats, setting up logging, validating inputs,
and orchestrating the analysis workflow via the `uwr.routine.analyse` module.
"""
import re
import typer
from typing import Optional, List, Any
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.logging import RichHandler
import logging
import yaml
import json
import shutil
import pickle
import math
from uwr.datasets._data_hu import data_hu # Specific import for type checking
from uwr.routine import config_hu
from uwr.routine.analyse import analyse # Core analysis function

import uwr
from uwr import models

# Define logger and console at the module level for consistent use
logger = logging.getLogger(__name__) # Use __name__ for specific logger
console = Console() # Rich console for enhanced terminal output

# Default tasks to run if not specified otherwise in configuration (future enhancement)
DEFAULT_TASKS = {
    "fitting": True,
    "fluxpoint": True,
    "ts_src": True,
    "ts_bin": True,
    "fluxul": True,
}


def _setup_logging(outdir: Path, verbose: str):
    """
    Configures logging with both console (Rich) and file handlers.

    Sets up a Rich handler for formatted console output and a standard
    file handler to log messages to 'analyse.log' within the output directory.
    The verbosity level is determined by the 'verbose' argument.

    Args:
        outdir: The directory where the log file will be created.
        verbose: The desired logging level ('debug', 'info', 'warning', 'error').
    """
    verbose_level = getattr(logging, verbose.upper(), logging.INFO)
    log_file = outdir / "analyse.log"

    # Configure console handler using Rich for better formatting
    rich_handler = RichHandler(
        console=console,
        show_time=True,
        show_level=True,
        show_path=False, # Keep log messages cleaner
        markup=True,
        log_time_format="[%Y-%m-%d %H:%M:%S]",
        keywords=["[red]", "[green]", "[yellow]"], # Highlight keywords
    )
    rich_handler.setFormatter(logging.Formatter(fmt="%(message)s")) # Simple message format for console

    # Configure file handler for persistent logging
    file_handler = None # Initialize to None
    try:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
    except Exception as e:
        # Log error and print warning panel if file logging setup fails
        logger.error(_(f"无法设置文件日志 '{log_file}': {e}"), exc_info=True)
        console.print(
            Panel(
                _(f"警告: 无法设置文件日志 '{log_file}': {e}"),
                title=_("[bold yellow]日志警告[/bold yellow]"),
                style="yellow",
            )
        )
        # file_handler remains None

    # Clear existing handlers (if any) and add the new ones
    # This prevents duplicate logs if the function is called multiple times (e.g., in tests)
    if logger.hasHandlers():
        logger.handlers.clear()
    logger.addHandler(rich_handler)
    if file_handler: # Only add file handler if it was successfully created
        logger.addHandler(file_handler)
    logger.setLevel(verbose_level)
    logger.propagate = False # Prevent logs from propagating to the root logger
    logger.info(
        f"Logging setup complete. Level: {verbose.upper()}. Log file: {log_file}"
    )


def _load_model(infile_model_path: Path) -> Optional[Any]:
    """
    Loads a model object from a JSON model file or a YAML configuration file.

    Attempts to load a model based on the file extension:
    - .json: Assumes a serialized model structure loadable via `uwr.models.create`.
    - .yaml/.yml: Assumes a configuration format processable by `uwr.routine.config_hu`.

    Args:
        infile_model_path: Path to the input model file (.json, .yaml, or .yml).

    Returns:
        The loaded/constructed model object (e.g., from gammapy.modeling.models)
        or None if loading or construction fails.
    """
    logger.info(f"Attempting to load model from: {infile_model_path}")
    model = None
    file_ext = infile_model_path.suffix.lower()

    if not infile_model_path.exists():
        logger.error(f"Model file not found: {infile_model_path}")
        return None

    # --- Attempt 1: JSON Model File ---
    if file_ext == ".json":
        logger.info(f"Attempting to load model from JSON file: {infile_model_path}")
        try:
            with open(infile_model_path, "r") as f:
                model_config = json.load(f)
            # Assumes a factory function exists to create model from dict
            model = models.create(model_config)
            # Assign a default name if the loaded model doesn't have one
            if not hasattr(model, "name") or not model.name:
                model.name = f"model_from_{infile_model_path.stem}" # Use file stem for a meaningful default
            logger.info(
                f"Successfully loaded model from JSON: {infile_model_path} (Type: {type(model).__name__})"
            )
            return model
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON format in {infile_model_path}: {e}")
            return None
        except Exception as e:
            logger.error(
                f"Failed to create model from JSON {infile_model_path}: {e}",
                exc_info=True, # Include traceback for debugging
            )
            return None

    # --- Attempt 2: YAML Configuration File ---
    elif file_ext in (".yml", ".yaml"):
        logger.info(
            f"Attempting to load model from YAML configuration: {infile_model_path}"
        )
        try:
            with open(infile_model_path, "r") as f:
                config_model_yaml = yaml.load(f, Loader=yaml.FullLoader) # Use FullLoader for safety

            # Use the config_hu module to parse the YAML and construct model components
            con_model = config_hu.config_model(config_model_yaml)
            model_diff = con_model.pop_diff() # Extract diffuse component
            model_source = con_model.pop_src() # Extract source component(s)

            # Combine components if both exist, otherwise use the one available
            if model_diff is None and model_source is None:
                logger.error(
                    f"YAML file {infile_model_path} did not define a valid model component (diff or source)."
                )
                return None
            elif model_diff is None:
                model = model_source
                logger.info("Loaded source-only model from YAML.")
            elif model_source is None:
                model = model_diff
                logger.info("Loaded diff-only model from YAML.")
            else:
                # Assumes model components support addition (e.g., gammapy Models)
                model = model_diff + model_source
                logger.info("Loaded combined diff+source model from YAML.")

            if model is not None:
                # Assign a default name if needed, similar to JSON loading
                if not hasattr(model, "name") or not model.name:
                    model.name = f"model_from_{infile_model_path.stem}"
                logger.info(
                    f"Successfully constructed model from YAML: {infile_model_path} (Type: {type(model).__name__})"
                )
                return model
            else:
                # This case might occur if config_hu logic returns None unexpectedly
                logger.error(
                    f"Model construction from YAML {infile_model_path} resulted in None."
                )
                return None

        except Exception as e:
            logger.error(
                f"Failed to load or construct model from YAML {infile_model_path}: {e}",
                exc_info=True,
            )
            return None

    # --- Unsupported Format ---
    else:
        logger.error(
            f"Unsupported file format for infile_model: {infile_model_path}. Please provide a .json, .yaml, or .yml file."
        )
        return None


def _is_pickle(filepath: Path) -> bool:
    """
    Checks if a file has the .dat extension, conventionally used for Pickle files here.

    Args:
        filepath: The path to the file.

    Returns:
        True if the file extension is '.dat' (case-insensitive), False otherwise.
    """
    return filepath.suffix.lower() == ".dat" # Check for .dat extension


def _load_data_object(
    infile_data_path: Path,
    ra_rad: Optional[float],
    dec_rad: Optional[float],
    radius_rad: Optional[float],
) -> Optional[Any]:
    """
    Loads a data object, handling Pickle (.dat) and other dataset types.

    - If the file has a '.dat' extension, it's loaded as a Pickle object.
      RA/Dec/Radius parameters are ignored for Pickle files.
    - Otherwise, it's assumed to be a dataset format loadable by `uwr.load`.
      If RA/Dec/Radius (in radians) are provided, it attempts to apply a
      circular region selection using `data.add_circle_sel`, assuming the
      loaded object is of type `uwr.datasets._data_hu.data_hu`.

    Args:
        infile_data_path: Path to the input data file.
        ra_rad: Right ascension of the center in radians (for non-pickle ROI).
        dec_rad: Declination of the center in radians (for non-pickle ROI).
        radius_rad: Radius of the region in radians (for non-pickle ROI).

    Returns:
        The loaded data object (e.g., a dataset, observation list) or None if loading fails.
    """
    logger.info(f"Attempting to load data from: {infile_data_path}")
    if not infile_data_path.exists():
        logger.error(f"Input data file not found: {infile_data_path}")
        return None

    is_pickle_file = _is_pickle(infile_data_path)

    try:
        if is_pickle_file:
            logger.debug(
                f"Loading data as Pickle (.dat) file: {infile_data_path}"
            )
            # Warn if ROI parameters are given for a pickle file, as they are ignored
            if ra_rad is not None or dec_rad is not None or radius_rad is not None:
                logger.warning(
                    f"RA/Dec/Radius parameters are ignored for Pickle (.dat) input file: {infile_data_path}"
                )
            with open(infile_data_path, "rb") as f:
                data = pickle.load(f)
            logger.info(
                f"Successfully loaded data from Pickle (.dat): {infile_data_path} (Type: {type(data).__name__})"
            )
        else:
            # Handle non-pickle files (assumed loadable by uwr.load)
            logger.debug(f"Loading data as non-Pickle dataset: {infile_data_path}")
            # Assume uwr.load handles various dataset formats (e.g., FITS)
            # Convert Path to string as some loaders might expect strings
            data = uwr.load(str(infile_data_path))
            logger.info(
                f"Successfully loaded dataset: {infile_data_path} (Type: {type(data).__name__})"
            )

            # Apply region selection (ROI) if all parameters are provided (in radians)
            if ra_rad is not None and dec_rad is not None and radius_rad is not None:
                # Log using degrees for user readability, but use radians internally
                ra_deg = math.degrees(ra_rad)
                dec_deg = math.degrees(dec_rad)
                radius_deg = math.degrees(radius_rad)
                logger.info(
                    f"Applying region selection: RA={ra_deg:.4f}, Dec={dec_deg:.4f}, Radius={radius_deg:.4f} (degrees)"
                )
                logger.debug(
                    f"Using ROI in radians: RA={ra_rad}, Dec={dec_rad}, Radius={radius_rad}"
                )

                # Check if the loaded data object is of the expected type for ROI selection
                if isinstance(data, data_hu):
                    try:
                        # Apply circular selection using the specific method for data_hu
                        data.add_circle_sel(ra0=ra_rad, dec0=dec_rad, dr=radius_rad)
                        logger.info(
                            "Region selection added via add_circle_sel for data_hu object."
                        )
                        # Note: Selection might be applied lazily when data is accessed later
                    except Exception as sel_err:
                        logger.error(
                            f"Error during add_circle_sel on data_hu object: {sel_err}",
                            exc_info=True,
                        )
                        return None # Fail loading if selection fails
                else:
                    # Error if ROI is specified but the data type doesn't support it
                    logger.error(
                        f"Region selection (RA/Dec/Radius) was specified, but the loaded dataset from {infile_data_path} is not of the expected type 'data_hu' (it is '{type(data).__name__}'). Cannot apply region selection."
                    )
                    return None

            elif not (ra_rad is None and dec_rad is None and radius_rad is None):
                # Warn if only some ROI parameters are provided (should be caught by validation earlier)
                logger.warning(
                    f"Partial RA/Dec/Radius (radians) provided for non-pickle file {infile_data_path}, but all three are required for selection. Skipping ROI application."
                )

        return data # Return the loaded (and potentially ROI-selected) data object

    except pickle.UnpicklingError as e:
        logger.error(
            f"Invalid Pickle (.dat) format or corrupted file {infile_data_path}: {e}"
        )
        return None
    except ImportError as e:
        # Catch errors if uwr.load requires a module that isn't installed
        logger.error(
            f"Failed to import necessary module for loading {infile_data_path}: {e}"
        )
        return None
    except Exception as e:
        # Catch-all for other loading/processing errors
        logger.error(
            f"Failed to load or process data from file {infile_data_path}: {e}",
            exc_info=True,
        )
        return None


def _parse_iergest_string(s: str) -> Optional[List[int]]:
    """
    Parses a string specifying energy bin indices into a list of integers.

    The string format allows comma-separated integers and hyphenated ranges
    (e.g., '0,1,5-7,10').

    Args:
        s: The input string to parse.

    Returns:
        A sorted list of unique integer indices, or None if parsing fails
        due to invalid format or range.
    """
    if not s: # Handle empty string case
        return []
    result = set() # Use a set to automatically handle duplicates
    parts = s.split(",")
    for part in parts:
        part = part.strip() # Remove leading/trailing whitespace
        if not part:
            continue # Skip empty parts resulting from extra commas

        # Handle ranges (e.g., "5-7")
        if "-" in part:
            # Use regex for robust range parsing (allows spaces around hyphen)
            match = re.fullmatch(r"(\d+)\s*-\s*(\d+)", part)
            if match:
                start, end = map(int, match.groups())
                if start <= end:
                    result.update(range(start, end + 1)) # Add all integers in the range
                else:
                    # Error if start > end in a range
                    logger.error(_(f"无效的 iergest 范围 '{part}': 起始值大于结束值。"))
                    return None # Indicate error
            else:
                # Error if the format doesn't match "number-number"
                logger.error(_(f"无效的 iergest 范围格式 '{part}'。应为 '数字-数字'。"))
                return None # Indicate error
        # Handle single numbers
        else:
            try:
                result.add(int(part))
            except ValueError:
                # Error if the part is not a valid integer
                logger.error(_(f"无效的 iergest 值 '{part}'。应为整数或范围。"))
                return None # Indicate error

    return sorted(list(result)) # Return sorted list of unique indices


# Define the Typer application/command group
app = typer.Typer()


@app.command(name="analyse")
def cmd_analyse(
    infile_model: Path = typer.Argument(
        ..., # Ellipsis indicates a required argument
        exists=True, # File must exist
        file_okay=True, # Must be a file
        dir_okay=False, # Cannot be a directory
        readable=True, # Must have read permissions
        resolve_path=True, # Convert to absolute path
        help=_("Path to the input model file (JSON or YAML format)."),
    ),
    path_data: List[Path] = typer.Argument( # Renamed from infile_data for clarity
        ...,
        help=_("List of paths to input data files. Must all be Pickle (.dat) OR all be other supported dataset formats."),
    ),
    outdir: Path = typer.Argument(
        ...,
        file_okay=False, # Cannot be a file
        dir_okay=True, # Must be a directory (or creatable)
        writable=True, # Must have write permissions (or be creatable)
        resolve_path=True,
        help=_("Path to the output directory."),
    ),
    ra: Optional[float] = typer.Option(
        None, # Default value is None
        "--ra", # Option name
        help=_("Right Ascension (RA) of the analysis region center (degrees). Required only if path_data contains non-Pickle (.dat) datasets."),
    ),
    dec: Optional[float] = typer.Option(
        None,
        "--dec",
        help=_("Declination (Dec) of the analysis region center (degrees). Required only if path_data contains non-Pickle (.dat) datasets."),
    ),
    radius: Optional[float] = typer.Option(
        None,
        "--radius",
        help=_("Radius of the circular analysis region (degrees). Required only if path_data contains non-Pickle (.dat) datasets."),
    ),
    iergest: Optional[List[str]] = typer.Option( # Added iergest option
        None,
        "--iergest",
        help=_("List of energy bin selection strings (e.g., '0,1,5-7') for each non-Pickle (.dat) data file. The number of strings must match the number of non-Pickle files in path_data."),
    ),
    recreate: bool = typer.Option(
        False, # Default is not to recreate
        "--recreate", # Renamed from --force-overwrite for clarity
        help=_("If set, delete and recreate the output directory if it already exists."),
    ),
    verbose: str = typer.Option(
        "info", # Default logging level
        "--verbose",
        help=_("Set the logging verbosity level."),
        case_sensitive=False,
        show_choices=["debug", "info", "warning", "error"], # Use Typer's choice validation
    ),
):
    """
    Run UWR analysis tasks using specified model and data files.

    This command orchestrates the analysis process:
    1. Sets up the output directory and logging.
    2. Validates input file types and parameters (model, data, ROI, iergest).
    3. Loads the spectral/spatial model.
    4. Loads the dataset(s), applying ROI and energy bin selections if specified.
    5. Executes the analysis workflow defined in `uwr.routine.analyse`.

    The analysis can include various tasks such as model fitting, flux point calculation,
    source significance testing, and upper limit determination based on the provided
    model and data. Results are saved to the specified output directory.
    """
    try:
        # --- 1. Setup Output Directory and Logging ---
        # Handle existing output directory based on the 'recreate' flag
        if outdir.exists():
            if recreate:
                logger.warning(
                    _(f"Output directory '{outdir}' exists. Recreating due to --recreate flag.")
                )
                try:
                    shutil.rmtree(outdir) # Remove existing directory
                except OSError as e:
                    logger.error(f"Failed to remove existing output directory '{outdir}': {e}", exc_info=True)
                    console.print(Panel(_(f"错误: 无法删除现有输出目录 '{outdir}'.\n{e}"), title=_("[bold red]文件系统错误[/bold red]"), style="red"))
                    raise typer.Exit(code=1)
            else:
                # Error if directory exists and recreate is False
                console.print(
                    Panel(
                        _(f"错误: 输出目录 '{outdir}' 已存在。\n请使用 '--recreate' 覆盖或选择其他目录。"),
                        title=_("[bold red]目录冲突[/bold red]"),
                        style="red",
                        border_style="bright_red",
                    )
                )
                raise typer.Exit(code=1) # Exit gracefully

        # Create the output directory (and any parent directories)
        try:
            outdir.mkdir(parents=True, exist_ok=True) # exist_ok=True handles race conditions
        except OSError as e:
            logger.error(_(f"无法创建输出目录 '{outdir}': {e}"), exc_info=True)
            console.print(
                Panel(
                    _(f"错误: 无法创建输出目录 '{outdir}'。\n{e}"),
                    title=_("[bold red]文件系统错误[/bold red]"),
                    style="red",
                )
            )
            raise typer.Exit(code=1)

        # Setup logging now that the output directory is confirmed to exist and be writable
        _setup_logging(outdir, verbose)

        # --- 2. Validate Input File Types, ROI parameters, and iergest ---

        # Validate model file type (must be JSON or YAML)
        if infile_model.suffix.lower() not in [".json", ".yaml", ".yml"]:
            logger.error(f"Input model file must be JSON or YAML: {infile_model}")
            console.print(
                Panel(
                    _(f"错误: 输入模型文件 '{infile_model}' 必须是 JSON (.json) 或 YAML (.yaml, .yml) 文件。"),
                    title=_("[bold red]文件类型错误[/bold red]"),
                    style="red",
                )
            )
            raise typer.Exit(code=1)

        # Validate data files: existence and type consistency (all pickle or all non-pickle)
        invalid_data_files = []
        first_file_is_pickle = None
        all_files_are_same_type = True
        has_non_pickle_data = False # Flag to track if ROI/iergest params are needed

        if not path_data: # Check if the list of data paths is empty
            logger.error("At least one input data file must be provided.")
            console.print(
                Panel(
                    _("错误: 必须至少提供一个输入数据文件。"),
                    title=_("[bold red]输入错误[/bold red]"),
                    style="red",
                )
            )
            raise typer.Exit(code=1)

        # Iterate through provided data paths for validation
        for i, data_file in enumerate(path_data):
            if not data_file.exists():
                logger.error(f"Input data file does not exist: {data_file}")
                invalid_data_files.append(f"{data_file} (does not exist)")
                continue # Continue checking other files even if one is missing

            # Check if the current file is a pickle file
            is_pickle = _is_pickle(data_file)

            # Determine the type of the first file and check consistency
            if i == 0:
                first_file_is_pickle = is_pickle
            elif is_pickle != first_file_is_pickle:
                all_files_are_same_type = False
                # No need to check further once a mismatch is found, but continue loop
                # to find all non-existent files if any.

            # Set flag if any non-pickle file is encountered
            if not is_pickle:
                has_non_pickle_data = True

        # Report and exit if any data files were invalid (non-existent)
        if invalid_data_files:
            console.print(
                Panel(
                    _("错误: 以下输入数据文件不存在:\n - ")
                    + "\n - ".join(invalid_data_files),
                    title=_("[bold red]数据文件错误[/bold red]"),
                    style="red",
                )
            )
            raise typer.Exit(code=1) # Exit after checking all files

        # Report and exit if data file types are mixed
        if not all_files_are_same_type:
            logger.error(
                "Input data files have inconsistent types. Must all be Pickle (.dat) files OR all be non-Pickle dataset files."
            )
            console.print(
                Panel(
                    _("错误: 输入数据文件类型不一致。\n必须全部是 Pickle 文件 (.dat) 或全部是非 Pickle 数据集文件。"),
                    title=_("[bold red]文件类型不一致[/bold red]"),
                    style="red",
                )
            )
            raise typer.Exit(code=1)

        # Validate ROI parameters (RA, Dec, Radius) - required only if non-pickle data is present
        ra_rad: Optional[float] = None
        dec_rad: Optional[float] = None
        radius_rad: Optional[float] = None

        if has_non_pickle_data:
            # Check if all required ROI parameters are provided
            if ra is None or dec is None or radius is None:
                logger.error(
                    "RA, Dec, and Radius must be provided when using non-Pickle (.dat) dataset files."
                )
                console.print(
                    Panel(
                        _("错误: 检测到非 Pickle (.dat) 数据集文件。\n当使用非 Pickle 数据集文件时, 必须同时提供 `--ra`, `--dec`, 和 `--radius` 参数。"),
                        title=_("[bold red]缺少区域参数[/bold red]"),
                        style="red",
                    )
                )
                raise typer.Exit(code=1)
            else:
                # Convert degrees to radians for internal use
                logger.info(
                    f"ROI parameters provided (degrees): RA={ra}, Dec={dec}, Radius={radius}"
                )
                ra_rad = math.radians(ra)
                dec_rad = math.radians(dec)
                radius_rad = math.radians(radius)
                logger.debug(
                    f"ROI parameters converted to radians: RA={ra_rad}, Dec={dec_rad}, Radius={radius_rad}"
                )

            # Validate iergest parameter - required for non-pickle data
            if iergest is None:
                logger.error(
                    "The --iergest parameter must be provided when using non-Pickle (.dat) dataset files."
                )
                console.print(
                    Panel(
                        _("错误: 检测到非 Pickle (.dat) 数据集文件。\n当使用非 Pickle 数据集文件时, 必须提供 `--iergest` 参数。"),
                        title=_("[bold red]缺少 iergest 参数[/bold red]"),
                        style="red",
                    )
                )
                raise typer.Exit(code=1)
            # Check if the number of iergest strings matches the number of data files
            elif len(iergest) != len(path_data):
                logger.error(
                    f"Number of --iergest arguments ({len(iergest)}) must match the number of path_data arguments ({len(path_data)})."
                )
                console.print(
                    Panel(
                        _(f"错误: --iergest 参数的数量 ({len(iergest)}) 与 path_data 的数量 ({len(path_data)}) 不匹配。"),
                        title=_("[bold red]参数数量不匹配[/bold red]"),
                        style="red",
                    )
                )
                raise typer.Exit(code=1)

        elif not has_non_pickle_data: # Case: Only pickle files provided
            # Warn if ROI parameters were given but are not needed
            if ra is not None or dec is not None or radius is not None:
                logger.warning(
                    "RA/Dec/Radius parameters were provided but all input files are Pickle (.dat). These parameters will be ignored."
                )
            # Warn if iergest was given but is not needed
            if iergest is not None:
                logger.warning(
                    "The --iergest parameter was provided but all input files are Pickle (.dat). This parameter will be ignored."
                )

        # --- 3. Load Model ---
        logger.info("Loading model...")
        model = _load_model(infile_model)
        if model is None:
            # Error message handled within _load_model, just print panel and exit
            console.print(
                Panel(
                    _(f"错误: 无法从 '{infile_model}' 加载模型。"),
                    title=_("[bold red]模型加载失败[/bold red]"),
                    style="red",
                )
            )
            raise typer.Exit(code=1)
        logger.info(f"Model '{getattr(model, 'name', 'Unnamed')}' loaded successfully.")

        # --- 4. Load Data (and apply selections) ---
        logger.info("Loading data...")
        loaded_data = []
        load_errors = False
        iergest_lists: List[Optional[List[int]]] = [] # Store parsed lists

        # Pre-parse all iergest strings if non-pickle data is used, before loading data
        if has_non_pickle_data and iergest:
            logger.debug("Pre-parsing iergest strings...")
            for i, iergest_str in enumerate(iergest):
                parsed_list = _parse_iergest_string(iergest_str)
                if parsed_list is None:
                    # Error message handled within _parse_iergest_string
                    console.print(
                        Panel(
                            _(f"错误: 解析 --iergest 参数 '{iergest_str}' (用于文件 '{path_data[i]}') 时出错。"),
                            title=_("[bold red]iergest 解析错误[/bold red]"),
                            style="red",
                        )
                    )
                    load_errors = True # Mark error, but continue parsing others
                iergest_lists.append(parsed_list) # Store parsed list (or None if error)
            if load_errors: # Exit now if any iergest string failed parsing
                logger.error("Exiting due to errors in parsing --iergest arguments.")
                raise typer.Exit(code=1)
            logger.debug("Finished pre-parsing iergest strings.")

        # Load each data file
        for i, data_file in enumerate(path_data):
            logger.debug(f"Processing data file {i+1}/{len(path_data)}: {data_file}")
            # Pass ROI parameters (radians) to the loading function.
            # _load_data_object handles applying ROI internally if needed.
            data_obj = _load_data_object(data_file, ra_rad, dec_rad, radius_rad)

            if data_obj is None:
                # Error message handled within _load_data_object
                load_errors = True
                logger.error(f"Failed to load data object from {data_file}")
                continue # Skip further processing for this file

            # Apply iergest selection if this is non-pickle data and parsing was successful
            if has_non_pickle_data and iergest_lists: # Check iergest_lists exists
                # We assume non-pickle data loaded successfully should be data_hu type
                # based on the ROI validation logic.
                if isinstance(data_obj, data_hu):
                    current_iergest_list = iergest_lists[i]
                    if current_iergest_list is not None: # Check if parsing succeeded for this specific string
                        try:
                            # Use the pre-parsed list to set energy bins
                            data_obj.set_iergest(current_iergest_list)
                            logger.info(
                                f"Applied iergest selection {current_iergest_list} to {data_file.name}"
                            )
                        except (ValueError, IndexError) as e: # Catch specific errors from set_iergest
                            logger.error(
                                f"Error setting iergest for file {data_file.name}: {e}"
                            )
                            console.print(
                                Panel(
                                    _(f"错误: 为文件 '{data_file.name}' 设置 iergest 时出错: {e}"),
                                    title=_("[bold red]iergest 设置错误[/bold red]"),
                                    style="red",
                                )
                            )
                            load_errors = True
                            data_obj = None # Invalidate this object if selection fails
                        except Exception as e: # Catch other unexpected errors
                            logger.error(
                                f"Unexpected error setting iergest for file {data_file.name}: {e}",
                                exc_info=True,
                            )
                            load_errors = True
                            data_obj = None # Invalidate this object
                    else:
                        # This case should not happen if pre-parsing exit worked correctly
                        logger.error(f"Internal error: iergest list for {data_file.name} was None despite pre-parsing.")
                        load_errors = True
                        data_obj = None
                # else: # This case should ideally not happen due to prior checks
                #    logger.warning(f"Skipping iergest for {data_file.name} as it's not a data_hu object (Type: {type(data_obj).__name__}). This might indicate an issue.")
                #    pass # Or potentially error if iergest MUST apply

            # Add successfully loaded and processed data object to the list
            if data_obj is not None:
                loaded_data.append(data_obj)
                logger.debug(f"Successfully processed data object from {data_file.name}")
            else:
                load_errors = True # Ensure error is flagged if set_iergest failed

        # Exit if any errors occurred during data loading or processing
        if load_errors:
            console.print(
                Panel(
                    _(f"错误: 加载或处理一个或多个数据文件时出错。请检查日志 '{outdir / 'analyse.log'}' 获取详细信息。"),
                    title=_("[bold red]数据处理失败[/bold red]"),
                    style="red",
                )
            )
            raise typer.Exit(code=1)

        # Exit if no data could be loaded successfully
        if not loaded_data:
            logger.error("Failed to successfully load or process any data files.")
            console.print(
                Panel(
                    _("错误: 未能成功加载或处理任何数据文件。"),
                    title=_("[bold red]数据加载失败[/bold red]"),
                    style="red",
                )
            )
            raise typer.Exit(code=1)

        logger.info(f"Successfully loaded {len(loaded_data)} data object(s).")

        # --- 5. Define Tasks ---
        # Currently using hardcoded default tasks.
        # Future enhancement: Load tasks from a configuration file or CLI options.
        tasks_to_run = DEFAULT_TASKS
        logger.info(f"Tasks to run: {tasks_to_run}")

        # --- 6. Run Analysis ---
        logger.info("Starting analysis workflow...")
        # Call the main analysis function from the imported routine
        # Note: The signature of `analyse` might need adjustment if it expects
        # specific data types or structure (e.g., a tuple vs. a list).
        # Assuming `analyse` can handle a list of loaded data objects.
        final_model, analysis_results = analyse(
            model=model,
            datas=loaded_data, # Pass the list of loaded data objects
            tasks_to_run=tasks_to_run,
            outdir=outdir,
        )
        # `final_model` and `analysis_results` could be used for further steps if needed.
        logger.info("Analysis workflow completed.")

        # --- 7. Completion Message ---
        console.print(
            Panel(
                _(f"[bold green]✔ Analysis complete.[/] Output saved to: [link file://{outdir}]{outdir}[/]"),
                title=_("Success"),
                style="green",
            )
        )

    except typer.Exit:
        # Re-raise Typer's Exit exception to allow Typer to handle exit codes cleanly
        raise
    except Exception as e:
        # Catch any other unexpected exceptions during the command execution
        logger.critical(f"Analysis command terminated unexpectedly: {e}", exc_info=True)
        console.print(
            Panel(
                _(f"[bold red]错误:[/bold red] 分析意外终止: {e}"),
                title=_("[bold red]意外错误[/bold red]"),
                style="red",
            )
        )
        # Optionally print full traceback for easier debugging if needed
        # import traceback
        # tb = traceback.format_exc()
        # from rich.syntax import Syntax
        # console.print(Panel(Syntax(tb, "python", theme="default", line_numbers=True), title="Debug Traceback", style="yellow"))
        raise typer.Exit(code=1) # Exit with a non-zero code


# Standard Python entry point check
# Allows running this script directly (e.g., `python cmd_analyse.py --help`)
# although it's typically imported and used as part of a larger CLI application.
if __name__ == "__main__":
    app()
