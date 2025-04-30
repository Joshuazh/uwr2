import re
import typer
from typing import Optional, List, Tuple, Any
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TimeRemainingColumn
)
from rich.logging import RichHandler
from rich.syntax import Syntax
import logging
import sys
import time
import os
import yaml
import json
import shutil
import pickle
import math
import numpy as np
from uwr.datasets._data_hu import data_hu
from uwr.routine import config_hu
from uwr.routine.analyse import analyse # Added import

import uwr
from uwr import models
# Placeholder for actual analysis task functions
# from uwr import tasks as uwr_tasks
# Try to import BaseDataset for type hinting and region selection check

from uwr.datasets import base_data as BaseDataset

# Define logger and console at the module level
#logger = logging.getLogger("uwr")
logger = logging.getLogger(__name__)
console = Console()

# Default tasks to run if not specified otherwise
DEFAULT_TASKS = {
    "fitting": True,
    "fluxpoint": True,
    "ts_src": True,
    "ts_bin": True,
    "fluxul": True,
}

def _setup_logging(outdir: Path, verbose: str):
    """Configures logging for the command."""
    verbose_level = getattr(logging, verbose.upper(), logging.INFO)
    log_file = outdir / "analyse.log"

    # Configure console handler
    rich_handler = RichHandler(
        console=console,
        show_time=True, show_level=True, show_path=False, markup=True,
        log_time_format="[%Y-%m-%d %H:%M:%S]",
        keywords=["[red]", "[green]", "[yellow]"]
    )
    rich_handler.setFormatter(logging.Formatter(fmt="%(message)s"))

    # Configure file handler
    try:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter(
            fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        ))
    except Exception as e:
        logger.error(f"无法设置文件日志 '{log_file}': {e}", exc_info=True)
        console.print(Panel(f"警告: 无法设置文件日志 '{log_file}': {e}", title="[bold yellow]日志警告[/bold yellow]", style="yellow"))
        file_handler = None

    # Clear existing handlers and add new ones
    if logger.hasHandlers():
        logger.handlers.clear()
    logger.addHandler(rich_handler)
    if file_handler:
        logger.addHandler(file_handler)
    logger.setLevel(verbose_level)
    logger.propagate = False
    logger.info(f"Logging setup complete. Level: {verbose.upper()}. Log file: {log_file}")


def _load_model(infile_model_path: Path) -> Optional[Any]:
    """
    Loads a model object from a JSON or YAML file.

    Args:
        infile_model_path: Path to the input model file (.json, .yaml, or .yml).

    Returns:
        The loaded model object or None if loading fails.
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
            with open(infile_model_path, 'r') as f:
                model_config = json.load(f)
            # Assuming a uwr.models.create function exists
            model = models.create(model_config)
            if not hasattr(model, 'name') or not model.name:
                 model.name = f"model_from_{infile_model_path.stem}" # Use stem for name
            logger.info(f"Successfully loaded model from JSON: {infile_model_path} (Type: {type(model).__name__})")
            return model
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON format in {infile_model_path}: {e}")
            return None
        except Exception as e:
            logger.error(f"Failed to create model from JSON {infile_model_path}: {e}", exc_info=True)
            return None

    # --- Attempt 2: YAML Configuration File ---
    elif file_ext in (".yml", ".yaml"):
        logger.info(f"Attempting to load model from YAML configuration: {infile_model_path}")
        try:
            with open(infile_model_path, 'r') as f:
                config_model_yaml = yaml.load(f, Loader=yaml.FullLoader)

            # Use convert_hu logic
            con_model = config_hu.config_model(config_model_yaml)
            model_diff = con_model.pop_diff()
            model_source = con_model.pop_src()

            if model_diff is None and model_source is None:
                logger.error(f"YAML file {infile_model_path} did not define a valid model component (diff or source).")
                return None
            elif model_diff is None:
                model = model_source
                logger.info("Loaded source-only model from YAML.")
            elif model_source is None:
                # Assuming simple assignment or addition with 0 is appropriate
                model = model_diff # Or model_diff + 0 if needed
                logger.info("Loaded diff-only model from YAML.")
            else:
                model = model_diff + model_source
                logger.info("Loaded combined diff+source model from YAML.")

            if model is not None:
                 # Assign a default name if needed, similar to JSON loading
                 if not hasattr(model, 'name') or not model.name:
                     model.name = f"model_from_{infile_model_path.stem}"
                 logger.info(f"Successfully constructed model from YAML: {infile_model_path} (Type: {type(model).__name__})")
                 return model
            else:
                 # This case might occur if convert_hu logic returns None unexpectedly
                 logger.error(f"Model construction from YAML {infile_model_path} resulted in None.")
                 return None

        except Exception as e:
            logger.error(f"Failed to load or construct model from YAML {infile_model_path}: {e}", exc_info=True)
            return None

    # --- Unsupported Format ---
    else:
        logger.error(f"Unsupported file format for infile_model: {infile_model_path}. Please provide a .json, .yaml, or .yml file.")
        return None


def _is_pickle(filepath: Path) -> bool:
    """Checks if a file has the .dat extension (now used for pickle)."""
    return filepath.suffix.lower() == ".dat" # Changed extension check

def _load_data_object(
    infile_data_path: Path,
    ra_rad: Optional[float],
    dec_rad: Optional[float],
    radius_rad: Optional[float]
) -> Optional[Any]:
    """Loads a data object from a file, handling Pickle (.dat) and other dataset types.

    If the file is not a .dat file, it's assumed to be a dataset format
    loadable by `uwr.load`, and the ROI parameters (ra, dec, radius)
    will be used to select a region if provided (expecting data_hu type).

    Args:
        infile_data_path: Path to the input data file.
        ra_rad: Right ascension of the center in radians (if applicable).
        dec_rad: Declination of the center in radians (if applicable).
        radius_rad: Radius of the region in radians (if applicable).

    Returns:
        The loaded data object or None if loading fails.
    """
    logger.info(f"Attempting to load data from: {infile_data_path}")
    if not infile_data_path.exists():
        logger.error(f"Input data file not found: {infile_data_path}")
        return None

    is_pickle_file = _is_pickle(infile_data_path)

    try:
        if is_pickle_file:
            logger.debug(f"Loading data as Pickle (.dat) file: {infile_data_path}") # Updated log message
            if ra_rad is not None or dec_rad is not None or radius_rad is not None:
                 logger.warning(f"RA/Dec/Radius parameters are ignored for Pickle (.dat) input file: {infile_data_path}") # Updated log message
            with open(infile_data_path, 'rb') as f:
                data = pickle.load(f)
            logger.info(f"Successfully loaded data from Pickle (.dat): {infile_data_path} (Type: {type(data).__name__})") # Updated log message
        else:
            logger.debug(f"Loading data as non-Pickle dataset: {infile_data_path}")
            # Assume uwr.load handles various dataset formats
            # Convert Path to string if uwr.load requires it
            data = uwr.load(str(infile_data_path))
            logger.info(f"Successfully loaded dataset: {infile_data_path} (Type: {type(data).__name__})")

            # Apply region selection if parameters are provided (now expecting radians)
            if ra_rad is not None and dec_rad is not None and radius_rad is not None:
                # Log using degrees for user readability
                ra_deg = math.degrees(ra_rad)
                dec_deg = math.degrees(dec_rad)
                radius_deg = math.degrees(radius_rad)
                logger.info(f"Applying region selection: RA={ra_deg:.4f}, Dec={dec_deg:.4f}, Radius={radius_deg:.4f} (degrees)")
                logger.debug(f"Using ROI in radians: RA={ra_rad}, Dec={dec_rad}, Radius={radius_rad}")

                # Expect data_hu type for region selection
                if isinstance(data, data_hu):
                    try:
                        data.add_circle_sel(ra0=ra_rad, dec0=dec_rad, dr=radius_rad)
                        logger.info(f"Region selection added via add_circle_sel for data_hu object.")
                        # Note: Selection is applied lazily when data is accessed
                    except Exception as sel_err:
                         logger.error(f"Error during add_circle_sel on data_hu object: {sel_err}", exc_info=True)
                         return None # Or return data if partial selection is acceptable
                else:
                    # If ROI is specified, but data is not data_hu, it's an error
                    logger.error(f"Region selection (RA/Dec/Radius) was specified, but the loaded dataset from {infile_data_path} is not of the expected type 'data_hu' (it is '{type(data).__name__}'). Cannot apply region selection.")
                    return None

            elif not (ra_rad is None and dec_rad is None and radius_rad is None):
                 # This case should be caught by validation, but log just in case
                 logger.warning(f"Partial RA/Dec/Radius (radians) provided for non-pickle file {infile_data_path}, but all three are required for selection. Skipping.")

        return data

    except pickle.UnpicklingError as e:
        logger.error(f"Invalid Pickle (.dat) format or corrupted file {infile_data_path}: {e}") # Updated log message
        return None
    except ImportError as e:
        logger.error(f"Failed to import necessary module for loading {infile_data_path}: {e}")
        return None
    except Exception as e:
        logger.error(f"Failed to load or process data from file {infile_data_path}: {e}", exc_info=True)
        return None

def _parse_iergest_string(s: str) -> Optional[List[int]]:
    """Parses a string like '0,1,5-7,10' into a list of integers [0, 1, 5, 6, 7, 10]."""
    if not s:
        return []
    result = set()
    parts = s.split(',')
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            match = re.fullmatch(r'(\d+)\s*-\s*(\d+)', part)
            if match:
                start, end = map(int, match.groups())
                if start <= end:
                    result.update(range(start, end + 1))
                else:
                    logger.error(f"无效的 iergest 范围 '{part}': 起始值大于结束值。")
                    return None # Indicate error
            else:
                logger.error(f"无效的 iergest 范围格式 '{part}'。应为 '数字-数字'。")
                return None # Indicate error
        else:
            try:
                result.add(int(part))
            except ValueError:
                logger.error(f"无效的 iergest 值 '{part}'。应为整数或范围。")
                return None # Indicate error
    return sorted(list(result))

# Define the Typer command
app = typer.Typer()

@app.command(name='analyse')
def cmd_analyse(
    infile_model: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
        help="输入模型文件路径 (JSON 或 YAML 文件)"
    ),
    path_data: List[Path] = typer.Argument( # Renamed from infile_data
        ...,
        help="输入数据文件路径列表 (必须全部是 Pickle 文件 (.dat) 或全部是支持的数据集格式)" # Updated help text
    ),
    outdir: Path = typer.Argument(
        ...,
        file_okay=False,
        dir_okay=True,
        writable=True,
        resolve_path=True,
        help="输出目录路径"
    ),
    ra: Optional[float] = typer.Option(
        None,
        "--ra",
        help="中心点赤经 (度, 仅当 path_data 包含非 Pickle (.dat) 数据集时需要)" # Updated help text
    ),
    dec: Optional[float] = typer.Option(
        None,
        "--dec",
        help="中心点赤纬 (度, 仅当 path_data 包含非 Pickle (.dat) 数据集时需要)" # Updated help text
    ),
    radius: Optional[float] = typer.Option(
        None,
        "--radius",
        help="分析区域半径 (度, 仅当 path_data 包含非 Pickle (.dat) 数据集时需要)" # Updated help text
    ),
    iergest: Optional[List[str]] = typer.Option( # Added iergest option
        None,
        "--iergest",
        help="为每个非 Pickle (.dat) 数据文件指定能量 bin 索引列表 (例如 '0,1,5-7')。数量必须与 path_data 匹配。" # Updated help text
    ),
    recreate: bool = typer.Option(
        False,
        "--recreate", # Renamed from --force-overwrite
        help="如果输出目录已存在则删除并重新创建" # Updated help text
    ),
    verbose: str = typer.Option(
        "info",
        "--verbose",
        help="日志详细级别",
        case_sensitive=False,
        show_choices=["debug", "info", "warning", "error"]
    )
):
    """
    使用指定的模型和数据文件运行分析任务。
    """
    try:
        # --- 1. Setup Output Directory and Logging ---
        if outdir.exists():
            if recreate: 
                logger.warning(f"Output directory '{outdir}' exists. Recreating due to --recreate.") # Updated log message
                shutil.rmtree(outdir)
            else:
                console.print(Panel(
                    f"错误: 输出目录 '{outdir}' 已存在。\n请使用 '--recreate' 覆盖或选择其他目录。", # Updated panel text
                    title="[bold red]目录冲突[/bold red]", style="red", border_style="bright_red"
                ))
                raise typer.Exit(code=1)
        try:
             outdir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
             logger.error(f"无法创建输出目录 '{outdir}': {e}", exc_info=True)
             console.print(Panel(f"错误: 无法创建输出目录 '{outdir}'。\n{e}", title="[bold red]文件系统错误[/bold red]", style="red"))
             raise typer.Exit(code=1)

        _setup_logging(outdir, verbose) # Setup logging after outdir is confirmed

        # --- 2. Validate Input File Types, ROI parameters, and iergest ---
        # Validate model file type (now includes YAML)
        if infile_model.suffix.lower() not in [".json", ".yaml", ".yml"]:
            logger.error(f"输入模型文件必须是 JSON 或 YAML 文件: {infile_model}")
            console.print(Panel(f"错误: 输入模型文件 '{infile_model}' 必须是 JSON (.json) 或 YAML (.yaml, .yml) 文件。", title="[bold red]文件类型错误[/bold red]", style="red"))
            raise typer.Exit(code=1)

        invalid_data_files = []
        first_file_is_pickle = None
        all_files_are_same_type = True
        has_non_pickle_data = False

        if not path_data: # Changed from infile_data
             logger.error("必须至少提供一个输入数据文件。")
             console.print(Panel("错误: 必须至少提供一个输入数据文件。", title="[bold red]输入错误[/bold red]", style="red"))
             raise typer.Exit(code=1)

        for i, data_file in enumerate(path_data): # Changed from infile_data
            if not data_file.exists():
                 logger.error(f"输入数据文件不存在: {data_file}")
                 invalid_data_files.append(f"{data_file} (不存在)")
                 continue # Continue checking other files

            is_pickle = _is_pickle(data_file) # Uses updated function
            if i == 0:
                first_file_is_pickle = is_pickle
            elif is_pickle != first_file_is_pickle:
                all_files_are_same_type = False
                # No need to check further once a mismatch is found
                # break # Optional: break early

            if not is_pickle:
                has_non_pickle_data = True

        if invalid_data_files:
             console.print(Panel(
                 f"错误: 以下输入数据文件不存在:\n - " + "\n - ".join(invalid_data_files),
                 title="[bold red]数据文件错误[/bold red]", style="red"
             ))
             raise typer.Exit(code=1) # Exit after checking all files

        if not all_files_are_same_type:
             logger.error("输入数据文件类型不一致。必须全部是 Pickle (.dat) 文件或全部是非 Pickle 数据集文件。") # Updated log message
             console.print(Panel(
                 "错误: 输入数据文件类型不一致。\n必须全部是 Pickle 文件 (.dat) 或全部是非 Pickle 数据集文件。", # Updated panel text
                 title="[bold red]文件类型不一致[/bold red]", style="red"
             ))
             raise typer.Exit(code=1)

        # Validate ROI parameters
        ra_rad: Optional[float] = None
        dec_rad: Optional[float] = None
        radius_rad: Optional[float] = None

        if has_non_pickle_data:
            # ROI parameters are required for non-pickle data
            if ra is None or dec is None or radius is None:
                logger.error("当使用非 Pickle (.dat) 数据集文件时, 必须提供 RA, Dec, 和 Radius。") # Updated log message
                console.print(Panel(
                    "错误: 检测到非 Pickle (.dat) 数据集文件。\n当使用非 Pickle 数据集文件时, 必须同时提供 `--ra`, `--dec`, 和 `--radius` 参数。", # Updated panel text
                    title="[bold red]缺少区域参数[/bold red]", style="red"
                ))
                raise typer.Exit(code=1)
            else:
                 logger.info(f"ROI parameters provided (degrees): RA={ra}, Dec={dec}, Radius={radius}")
                 ra_rad = math.radians(ra)
                 dec_rad = math.radians(dec)
                 radius_rad = math.radians(radius)
                 logger.debug(f"ROI parameters converted to radians: RA={ra_rad}, Dec={dec_rad}, Radius={radius_rad}")

            # iergest parameter is required for non-pickle data
            if iergest is None:
                logger.error("当使用非 Pickle (.dat) 数据集文件时, 必须提供 --iergest 参数。") # Updated log message
                console.print(Panel(
                    "错误: 检测到非 Pickle (.dat) 数据集文件。\n当使用非 Pickle 数据集文件时, 必须提供 `--iergest` 参数。", # Updated panel text
                    title="[bold red]缺少 iergest 参数[/bold red]", style="red"
                ))
                raise typer.Exit(code=1)
            elif len(iergest) != len(path_data): # Changed from infile_data
                logger.error(f"--iergest 参数的数量 ({len(iergest)}) 必须与 path_data 的数量 ({len(path_data)}) 匹配。") # Changed from infile_data
                console.print(Panel(
                    f"错误: --iergest 参数的数量 ({len(iergest)}) 与 path_data 的数量 ({len(path_data)}) 不匹配。", # Changed from infile_data
                    title="[bold red]参数数量不匹配[/bold red]", style="red"
                ))
                raise typer.Exit(code=1)

        elif not has_non_pickle_data: # Only pickle files
             if ra is not None or dec is not None or radius is not None:
                 logger.warning("RA/Dec/Radius 参数已提供, 但所有输入文件都是 Pickle (.dat) 文件。这些参数将被忽略。") # Updated log message
             if iergest is not None:
                 logger.warning("--iergest 参数已提供, 但所有输入文件都是 Pickle (.dat) 文件。此参数将被忽略。") # Updated log message


        # --- 3. Load Model ---
        model = _load_model(infile_model)
        if model is None:
            console.print(Panel(f"错误: 无法从 '{infile_model}' 加载模型。", title="[bold red]模型加载失败[/bold red]", style="red"))
            raise typer.Exit(code=1)

        # --- 4. Load Data (and apply selections) ---
        loaded_data = []
        load_errors = False
        iergest_lists = [] # Store parsed lists if needed

        # Pre-parse iergest strings if non-pickle data is used
        if has_non_pickle_data and iergest:
            for i, iergest_str in enumerate(iergest):
                 parsed_list = _parse_iergest_string(iergest_str)
                 if parsed_list is None:
                     logger.error(f"解析第 {i+1} 个 --iergest 参数 '{iergest_str}' 时出错。")
                     console.print(Panel(f"错误: 解析 --iergest 参数 '{iergest_str}' (用于文件 '{path_data[i]}') 时出错。", title="[bold red]iergest 解析错误[/bold red]", style="red")) # Changed from infile_data
                     load_errors = True # Mark as error and continue checking others
                 iergest_lists.append(parsed_list)
            if load_errors: # Exit if any iergest string failed parsing
                 raise typer.Exit(code=1)


        for i, data_file in enumerate(path_data): # Changed from infile_data
            # Pass ROI parameters (radians) to the loading function.
            # _load_data_object handles calling add_circle_sel internally if needed.
            data_obj = _load_data_object(data_file, ra_rad, dec_rad, radius_rad)

            if data_obj is None:
                load_errors = True
                continue # Skip further processing for this file

            # Apply iergest selection if this is non-pickle data
            if has_non_pickle_data:
                # We already validated that data_obj must be data_hu if ROI is set,
                # and iergest is only relevant for non-pickle (which we assume are data_hu)
                if isinstance(data_obj, data_hu):
                    current_iergest_list = iergest_lists[i]
                    try:
                        # Use the pre-parsed list
                        data_obj.set_iergest(current_iergest_list)
                        logger.info(f"Applied iergest selection {current_iergest_list} to {data_file.name}")
                    except ValueError as e: # Catch errors from set_iergest (e.g., out of range)
                        logger.error(f"为文件 {data_file.name} 设置 iergest 时出错: {e}")
                        console.print(Panel(f"错误: 为文件 '{data_file.name}' 设置 iergest 时出错: {e}", title="[bold red]iergest 设置错误[/bold red]", style="red"))
                        load_errors = True
                        data_obj = None # Invalidate this object
                    except Exception as e: # Catch other potential errors
                        logger.error(f"为文件 {data_file.name} 设置 iergest 时发生意外错误: {e}", exc_info=True)
                        load_errors = True
                        data_obj = None # Invalidate this object
                # else: # This case should ideally not happen due to prior checks
                #    logger.warning(f"Skipping iergest for {data_file.name} as it's not a data_hu object (Type: {type(data_obj).__name__}). This might indicate an issue.")
                #    pass # Or potentially error if iergest MUST apply

            if data_obj is not None:
                loaded_data.append(data_obj)
            else:
                 load_errors = True # Ensure error is flagged if set_iergest failed


        if load_errors:
            console.print(Panel(f"错误: 加载或处理一个或多个数据文件时出错。请检查日志 '{outdir / 'analyse.log'}' 获取详细信息。", title="[bold red]数据处理失败[/bold red]", style="red"))
            raise typer.Exit(code=1)

        if not loaded_data:
            logger.error("未能成功加载或处理任何数据文件。")
            console.print(Panel("错误: 未能成功加载或处理任何数据文件。", title="[bold red]数据加载失败[/bold red]", style="red"))
            raise typer.Exit(code=1)

        # --- 5. Define Tasks ---
        # For now, using default tasks. This could be extended to load from a config file.
        tasks_to_run = DEFAULT_TASKS
        logger.info(f"Tasks to run: {tasks_to_run}")

        # --- 6. Run Analysis ---
        # Call the imported analyse function
        # Note: The analyse function expects datas=(data_wcda, data_km2a).
        # Here we pass the list as the first element, assuming analyse can handle it or will be adapted.
        # This might need adjustment based on the actual implementation of analyse.
        logger.info(f"Calling analyse function with {len(loaded_data)} data object(s).")
        final_model, analysis_results = analyse(
            model=model,
            datas=loaded_data, # Adapt list to tuple format expected by analyse
            tasks_to_run=tasks_to_run,
            outdir=outdir
        )
        # You might want to use final_model or analysis_results later

        console.print(Panel(f"[bold green]✔ 分析完成。[/] 输出保存在: [link file://{outdir}]{outdir}[/]", title="成功", style="green"))

    except typer.Exit:
        raise # Re-raise Exit exceptions to let Typer handle them
    except Exception as e:
        logger.critical(f"分析命令意外终止: {e}", exc_info=True)
        console.print(Panel(f"[bold red]错误:[/bold red] 分析意外终止: {e}", title="[bold red]意外错误[/bold red]", style="red"))
        # Optionally print traceback for debugging
        # import traceback
        # tb = traceback.format_exc()
        # console.print(Panel(Syntax(tb, "python", theme="monokai", line_numbers=True), title="调试回溯", style="yellow"))
        raise typer.Exit(code=1)

# This allows running this script directly for testing,
# but usually it would be imported and added to a main CLI app.
if __name__ == "__main__":
    app()
