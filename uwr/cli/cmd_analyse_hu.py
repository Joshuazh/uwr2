# Remove click imports, add typer, typing, pathlib
from rich import columns, panel, table, traceback
# import rich_click as click # Removed
import typer # Added
from typing import Optional, List, Tuple, Any # Added Tuple, Any
from pathlib import Path # Added
from rich.console import Console
from rich.panel import Panel
from rich.columns import Columns
from rich.text import Text
from rich import inspect
from datetime import datetime
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TimeRemainingColumn
)
from rich.logging import RichHandler
from rich.syntax import Syntax # Added for exception traceback

import logging

import sys
import time
import os
import yaml
import json
import shutil # Import shutil
import pickle # Added
# import click # Removed

import uwr
from uwr import models # Added
from uwr.routine import config_hu
from uwr.routine.analyse import analyse # Added import

# Define logger and console at the module level
logger = logging.getLogger(__name__)
console = Console()


def _load_model_from_path(infile_model_path_str: str):
    """
    Attempts to load a model object from the given path.
    Supports JSON model files and YAML configuration files.
    Logs messages using the module-level logger.

    Args:
        infile_model_path_str: The string path to the model file.

    Returns:
        The loaded model object or None if loading fails.
    """
    logger.info(f"Attempting to load model from input: {infile_model_path_str}")
    model = None
    file_path = Path(infile_model_path_str) # Work with Path object internally

    if not file_path.exists():
        logger.error(f"Model file not found: {file_path}")
        return None

    file_ext = file_path.suffix.lower()

    # --- Attempt 1: JSON Model File ---
    if file_ext == ".json":
        logger.info(f"Attempting to load model from JSON file: {file_path}")
        try:
            with open(file_path, 'r') as f:
                model_config = json.load(f)
            # Use models.create, similar to draw.py
            model = models.create(model_config)
            if not hasattr(model, 'name') or not model.name:
                model.name = f"model_from_{file_path.name}"
            logger.info(f"Successfully loaded model from JSON: {file_path} (Type: {type(model).__name__})")
            return model
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON format in {file_path}: {e}")
            return None
        except Exception as e:
            logger.error(f"Failed to create model from JSON {file_path}: {e}", exc_info=True)
            return None

    # --- Attempt 2: YAML Configuration File ---
    elif file_ext in (".yml", ".yaml"):
        logger.info(f"Attempting to load model from YAML configuration: {file_path}")
        try:
            with open(file_path, 'r') as f:
                config_model_yaml = yaml.load(f, Loader=yaml.FullLoader)

            con_model = config_hu.config_model(config_model_yaml)
            model_diff = con_model.pop_diff()
            model_source = con_model.pop_src()

            if model_diff is None and model_source is None:
                logger.error(f"YAML file {file_path} did not define a valid model component (diff or source).")
                return None
            elif model_diff is None:
                model = model_source
                logger.info("Loaded source-only model from YAML.")
            elif model_source is None:
                model = model_diff + 0 # Adjust if simple assignment is needed
                logger.info("Loaded diff-only model from YAML.")
            else:
                model = model_diff + model_source
                logger.info("Loaded combined diff+source model from YAML.")

            if model is not None:
                 logger.info(f"Successfully constructed model from YAML: {file_path}")
                 return model

        except Exception as e:
            logger.error(f"Failed to load or construct model from YAML {file_path}: {e}", exc_info=True)
            return None

    # --- Unsupported Format ---
    else:
        logger.error(f"Unsupported file format for infile_model: {file_path}. Please provide a .json or .yaml/.yml file.")
        return None

    # Should not be reached if logic is correct, but as a fallback
    return model



def is_likely_pickle(filepath: Path) -> bool:
    """
    Checks if the given file is likely a pickle file based on its extension (.dat).

    Args:
        filepath: The path to the file.

    Returns:
        True if the file is likely a pickle file (.dat), False otherwise.
    """
    return filepath.suffix.lower() == ".dat" # Changed extension check


# Removed callback function validate_dataset_options

# Removed Click decorators, added Typer annotations
# @click.command(name='analyse')
# @click.argument('infile_model', type=click.Path(exists=True))
# ... rest of click decorators removed ...
def cmd_analyse_hu(
    infile_model: Path = typer.Argument(..., exists=True, help="输入模型文件路径 (JSON or YAML)"), # Updated help text
    path_data: Path = typer.Argument(..., exists=True, help="输入数据文件路径 (YAML config, or pickled data object/tuple as .dat)"), # Updated help text
    outdir: Path = typer.Argument(..., help="输出目录路径"),
    task_config: Optional[Path] = typer.Option(None, "--task-config", exists=True, help="任务配置文件路径 (当 path_data 是 pickled data (.dat) 时必须提供)"), # Updated help text
    dataset_wcda: Optional[Path] = typer.Option(None, "--dataset-wcda", help="WCDA数据集路径（与 --force-transform 及 pickled path_data (.dat) 互斥）"), # Updated help text
    dataset_km2a: Optional[Path] = typer.Option(None, "--dataset-km2a", help="KM2A数据集路径（与 --force-transform 及 pickled path_data (.dat) 互斥）"), # Updated help text
    force_transform: bool = typer.Option(False, "--force-transform", help="根据配置文件生成数据集（与 --dataset-* 及 pickled path_data (.dat) 互斥）"), # Updated help text
    recreate: bool = typer.Option(False, "--recreate", help="如果输出目录已存在则重新创建"), # Renamed from force_overwrite
    verbose: str = typer.Option("info", help="日志详细级别", case_sensitive=False, show_choices=["debug", "info", "warning", "error"])
    ):
    """主分析命令，处理参数、设置、数据加载和模型加载，然后调用核心分析函数。"""
    # Note: Validation logic moved inside the function
    try:
        # --- Setup: Logging, Console ---
        # Rich-click config removed
        verbose_level = getattr(logging, verbose.upper(), logging.INFO) # Added default INFO

        # Configure module-level logger
        rich_handler = RichHandler(
            console=console, # Use shared console
            show_time=True, show_level=True, show_path=False, markup=True,
            log_time_format="[%Y-%m-%d %H:%M:%S]",
            keywords=["[red]", "[green]", "[yellow]"]
        )
        rich_handler.setFormatter(logging.Formatter(fmt="%(message)s"))
        if logger.hasHandlers():
            logger.handlers.clear()
        logger.addHandler(rich_handler)
        logger.propagate = False

        # --- Determine Input Data Type ---
        is_pickle_input = is_likely_pickle(path_data) # Use updated function
        logger.info(f"Determined input data type: {'Pickle (.dat)' if is_pickle_input else 'YAML'}") # Updated log message

        # --- Parameter Validation ---
        # 1. Output directory check
        if outdir.exists():
            if recreate: # Use renamed variable
                shutil.rmtree(outdir)
                logger.warning(f"Output directory '{outdir}' exists. Recreating due to --recreate.") # Updated log message
            else:
                console.print(Panel(
                    f"错误: 输出目录 '{outdir}' 已存在。\n请使用 '--recreate' 重新创建或选择其他目录。", # Updated help text
                    title="[bold red]目录冲突[/bold red]", style="red", border_style="bright_red"
                ))
                raise typer.Abort() # Use typer.Abort
        # Ensure outdir is created *after* potential deletion
        try:
             outdir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
             logger.error(f"无法创建输出目录 '{outdir}': {e}", exc_info=True)
             console.print(Panel(f"错误: 无法创建输出目录 '{outdir}'。\n{e}", title="[bold red]文件系统错误[/bold red]", style="red"))
             raise typer.Abort()


        # 2. File logging setup (after outdir exists)
        try:
            file_handler = logging.FileHandler(outdir / "analysis.log") # Use Path object
            file_handler.setFormatter(logging.Formatter(
                fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S"
            ))
            logger.addHandler(file_handler)
            logger.setLevel(verbose_level) # Set level after all handlers are added
        except Exception as e:
             logger.error(f"无法设置文件日志 '{outdir / 'analysis.log'}': {e}", exc_info=True)
             # Continue without file logging, but log the error to console
             console.print(Panel(f"警告: 无法设置文件日志 '{outdir / 'analysis.log'}': {e}", title="[bold yellow]日志警告[/bold yellow]", style="yellow"))


        # 3. Dataset source and Mutual Exclusion Check (Moved from callback)
        has_dataset_path = dataset_wcda or dataset_km2a

        if force_transform and has_dataset_path:
            console.print(Panel(
                "错误: '--force-transform' 选项与 '--dataset-wcda'/'--dataset-km2a' 选项互斥。\n请只使用其中一种方式指定数据集。",
                title="[bold red]参数冲突[/bold red]", style="red", border_style="bright_red"
            ))
            raise typer.Abort()

        # Check if dataset source is missing when path_data is not pickle
        if not force_transform and not has_dataset_path and not is_pickle_input:
            console.print(Panel(
                "错误: 必须提供数据集来源。\n请使用 '--force-transform' 生成数据集，或通过 '--dataset-wcda'/'--dataset-km2a' 指定现有数据集路径。",
                title="[bold red]缺少参数[/bold red]", style="red", border_style="bright_red"
            ))
            raise typer.Abort()

        # Check if task_config is provided when path_data is pickle
        if is_pickle_input and task_config is None:
             console.print(Panel(
                 "错误: 当输入数据文件 (path_data) 是 Pickle 文件 (.dat) 时, 必须提供 '--task-config' 参数。", # Updated panel text
                 title="[bold red]缺少参数[/bold red]", style="red", border_style="bright_red"
             ))
             raise typer.Abort()


        # --- Data Handling ---
        data_wcda: Optional[Any] = None
        data_km2a: Optional[Any] = None
        if is_pickle_input:
            logger.info("Loading data from pickle (.dat) file...") # Updated log message
            try:
                with open(path_data, 'rb') as f: # Use renamed parameter
                    data = pickle.load(f)
                if isinstance(data, tuple) and len(data) == 2:
                    data_wcda, data_km2a = data
                    logger.info("Loaded data as a tuple of (data_wcda, data_km2a).")
                else:
                    logger.error("Pickle (.dat) file does not contain a valid data tuple (data_wcda, data_km2a).") # Updated log message
                    raise typer.Abort()
            except Exception as e:
                logger.debug(f"Failed to load data from pickle (.dat) file {path_data}: {e}", exc_info=True) # Updated log message
                raise typer.Abort()
        else:
            path_wcda_final = None
            path_km2a_final = None
            if force_transform:
                logger.info("Generating datasets using --force-transform...")
                # --- Dataset Generation Logic ---
                from . import cmd_convert_dataset # Local import
                # Use Path objects for generated paths
                path_wcda_generated = outdir / "data_wcda"
                path_km2a_generated = outdir / "data_km2a"
                try:
                    # Load main config to find sub-configs
                    # Pass Path object to load_yaml_config
                    config_data_gen = cmd_convert_dataset.load_yaml_config(str(path_data)) # Use renamed parameter as config source
                    path_root = config_data_gen.get("WorkDir", ".") # Use get with default
                    data_config = config_data_gen.get("DataConfig", {})
                    infile_yml_wcda_rel = data_config.get("WCDA")
                    infile_yml_km2a_rel = data_config.get("KM2A")

                    if not infile_yml_wcda_rel and not infile_yml_km2a_rel:
                         logger.error(f"DataConfig section missing WCDA or KM2A entries in path_data YAML ({path_data}).") # Use renamed parameter
                         raise ValueError(f"Missing WCDA/KM2A config in path_data ({path_data}) for --force_transform") # Use renamed parameter

                    # Generate WCDA if specified
                    if infile_yml_wcda_rel:
                        # Construct absolute path carefully
                        infile_yml_wcda_abs_str = os.path.normpath(os.path.join(path_root, infile_yml_wcda_rel))
                        if not os.path.exists(infile_yml_wcda_abs_str):
                             raise FileNotFoundError(f"WCDA config file not found: {infile_yml_wcda_abs_str}")
                        logger.info(f"Generating WCDA dataset from: {infile_yml_wcda_abs_str}")
                        temp_wcda_cfg = cmd_convert_dataset.load_yaml_config(infile_yml_wcda_abs_str)
                        # Pass Path object to create_directory_structure
                        cmd_convert_dataset.create_directory_structure(
                            temp_wcda_cfg, str(path_wcda_generated), verbose=verbose_level # Convert Path to str if needed
                        )
                        path_wcda_final = path_wcda_generated # Keep as Path object
                        logger.info(f"WCDA dataset generated at: {path_wcda_final}")

                    # Generate KM2A if specified
                    if infile_yml_km2a_rel:
                        infile_yml_km2a_abs_str = os.path.normpath(os.path.join(path_root, infile_yml_km2a_rel))
                        if not os.path.exists(infile_yml_km2a_abs_str):
                             raise FileNotFoundError(f"KM2A config file not found: {infile_yml_km2a_abs_str}")
                        logger.info(f"Generating KM2A dataset from: {infile_yml_km2a_abs_str}")
                        temp_km2a_cfg = cmd_convert_dataset.load_yaml_config(infile_yml_km2a_abs_str)
                        cmd_convert_dataset.create_directory_structure(
                            temp_km2a_cfg, str(path_km2a_generated), verbose=verbose_level # Convert Path to str if needed
                        )
                        path_km2a_final = path_km2a_generated # Keep as Path object
                        logger.info(f"KM2A dataset generated at: {path_km2a_final}")

                    # ... (Optional: Rich success panel) ...
                    success_msg = Text("✔ 成功生成数据集:", style="bold green")
                    # Use Path objects directly for link generation if supported, else convert to str
                    if path_wcda_final: success_msg.append(f"\nWCDA: [link file://{path_wcda_final}]{path_wcda_final}[/]", style="cyan")
                    if path_km2a_final: success_msg.append(f"\nKM2A: [link file://{path_km2a_final}]{path_km2a_final}[/]", style="cyan")
                    console.print(Panel(success_msg, title="操作成功", style="green", border_style="bright_green"))

                except Exception as gen_err:
                     logger.error(f"Failed during dataset generation: {gen_err}", exc_info=True)
                     console.print(Panel(f"错误: 数据集生成失败。\n{gen_err}", title="[bold red]生成错误[/bold red]", style="red"))
                     raise typer.Abort()
                # --- End Dataset Generation Logic ---
            else:
                # Use provided dataset paths (already Path objects from Typer)
                logger.info("Using provided dataset paths.")
                path_wcda_final = dataset_wcda # Already Path or None
                path_km2a_final = dataset_km2a # Already Path or None
                if path_wcda_final: logger.info(f"Using WCDA dataset: {path_wcda_final}")
                if path_km2a_final: logger.info(f"Using KM2A dataset: {path_km2a_final}")

            # --- Load Data Objects ---
            logger.info("Loading data objects based on final paths...")
            if path_wcda_final:
                try:
                    # Pass Path object to uwr.load if it supports it, else convert to str
                    data_wcda = uwr.load(str(path_wcda_final))
                    if data_wcda is None: raise ValueError(f"uwr.load returned None for WCDA data path: {path_wcda_final}")
                    logger.info(f"Successfully loaded WCDA data object from: {path_wcda_final}")
                except Exception as load_err:
                    logger.error(f"Failed to load WCDA data from {path_wcda_final}: {load_err}", exc_info=True)
                    raise typer.Abort() # Abort if required data fails to load
            if path_km2a_final:
                 try:
                    # Pass Path object to uwr.load if it supports it, else convert to str
                    data_km2a = uwr.load(str(path_km2a_final))
                    if data_km2a is None: raise ValueError(f"uwr.load returned None for KM2A data path: {path_km2a_final}")
                    logger.info(f"Successfully loaded KM2A data object from: {path_km2a_final}")
                 except Exception as load_err:
                    logger.error(f"Failed to load KM2A data from {path_km2a_final}: {load_err}", exc_info=True)
                    raise typer.Abort() # Abort if required data fails to load

        # --- Load Model ---
        # Call the updated _load_model_from_path function
        model = _load_model_from_path(str(infile_model)) # Pass path as string
        if model is None:
             # Error message is logged within the helper function
             console.print(Panel(f"错误: 无法从 '{infile_model}' 加载模型。请检查文件格式和内容。", title="[bold red]模型加载失败[/bold red]", style="red"))
             raise typer.Abort()
        # Success message is logged within the helper function

        # --- Load Task Configuration ---
        try:
            # Use Path object with open
            task_source_file = task_config if is_pickle_input else path_data # Use renamed parameter
            with open(task_source_file, 'r') as f:
                config_data_tasks = yaml.load(f, Loader=yaml.FullLoader)
            tasks_to_run = config_data_tasks.get("Task", {})
            if not tasks_to_run:
                 logger.warning(f"No 'Task' section found in {task_source_file}. No analysis tasks will be run.")
        except Exception as task_load_err:
             logger.error(f"Failed to load task configuration from {task_source_file}: {task_load_err}")
             raise typer.Abort()

        # --- Execute Analysis ---
        logger.info("Starting core analysis workflow...")
        final_model, results = analyse(
            model=model,
            datas=(data_wcda, data_km2a),
            tasks_to_run=tasks_to_run,
            outdir=str(outdir) # Pass outdir as string if analyse func expects it
        )
        logger.info("Analysis workflow completed.")
        # Note: Results are saved within the analyse function.

    # Removed click.UsageError handling
    except Exception as e:
        # Use module-level logger and console for error reporting
        logger.critical(f"An unexpected error occurred in cmd_analyse: {e}", exc_info=True)

        error_panel = Panel(
             Text.from_markup(f"[bold red]⚠ 分析意外终止:[/] {str(e)}"),
             title=f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
             subtitle="错误详情",
             style="red on black",
             border_style="bright_red"
         )
        console.print(error_panel,soft_wrap=True)

        # Show traceback if verbose enough or always for now
        #if verbose_level <= logging.DEBUG:
        if True:
            import traceback
            # from rich.syntax import Syntax # Already imported
            tb = traceback.format_exc()
            console.print(Panel(
                Syntax(tb, "python", theme="monokai", line_numbers=True),
                title="调试回溯",
                style="yellow",
            ),soft_wrap=True)

        raise typer.Abort() # Use typer.Abort
