#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Command-line interface (CLI) script for visualizing astronomical models and data.

This script uses Typer to define a command `draw` that takes model files,
optional data files, and various plotting options to generate visualizations
such as Spectral Energy Distributions (SEDs), spatial maps, model comparisons,
data maps, and residual maps.
"""

import os
import logging
import math
import shutil
import time
import contextvars
from typing import List, Optional, Dict, Any, Union, Callable
from pathlib import Path
from contextlib import contextmanager

from rich.console import Console
from rich.logging import RichHandler
from rich.progress import Progress, TextColumn, BarColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.panel import Panel

from .log_utils import LogContext, log_function_call

# import numpy as np
# import matplotlib.pyplot as plt
import sys
# import importlib
# import inspect
# import autoray
# from autoray import numpy as anp

import matplotlib

# Use Agg backend for non-interactive plotting (saving to files)
matplotlib.use("Agg")

import typer
from typer import BadParameter, Exit

import numpy as np  # Add numpy import for inf

from .. import visualizer
from .. import datasets

from ..routine import io

from gettext import gettext as _

# Setup logger for this module
logger = logging.getLogger(__name__)


# --- Helper Functions ---

def _setup_logging(verbose: str, logfile: Optional[Path]) -> logging.Logger:
    """Configures and returns a logger instance using modern structured logging.
    
    Args:
        verbose: The desired log level as a string (debug, info, warning, error)
        logfile: Optional path to a file for writing logs
        
    Returns:
        A configured logger instance ready for use
    """
    log_level = getattr(logging, verbose.upper(), logging.INFO)
    
    # 创建特定于本模块的logger
    logger_instance = logging.getLogger(__name__)
    logger_instance.setLevel(log_level)
    
    # 清除任何现有的处理器以避免重复
    for handler in logger_instance.handlers[:]:
        logger_instance.removeHandler(handler)
    
    # 阻止日志向上传播到根日志器，避免重复记录
    logger_instance.propagate = False
    
    # 创建控制台
    console = Console()
    
    # 创建结构化Rich格式处理器，支持更现代的日志格式
    rich_handler = RichHandler(
        rich_tracebacks=True,
        console=console,
        show_time=True,
        show_level=True,
        show_path=True,
        enable_link_path=True,
        markup=True,
        log_time_format="[%Y-%m-%d %H:%M:%S]"
    )
    rich_handler.setLevel(log_level)
    logger_instance.addHandler(rich_handler)
    
    # 添加文件处理器（如果提供了logfile）
    if logfile:
        try:
            logfile.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(logfile)
            
            # 使用结构化的JSON格式以便于日志分析
            if log_level <= logging.DEBUG:
                # 详细格式，包含更多上下文信息(用于调试)
                formatter = logging.Formatter(
                    "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(funcName)s - %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S"
                )
            else:
                # 标准格式，用于常规日志记录
                formatter = logging.Formatter(
                    "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S"
                )
            
            file_handler.setFormatter(formatter)
            file_handler.setLevel(log_level)
            logger_instance.addHandler(file_handler)
            logger_instance.info(f"日志已配置为输出到文件: {logfile.resolve()}")
        except Exception as e:
            console.print(f"[bold red]警告[/bold red]: 无法设置日志文件 '{logfile}': {e}", style="red")
    
    return logger_instance

def _prepare_output_directory(outdir: Path, recreate: bool, logger_instance: logging.Logger):
    """Handles the creation or recreation of the output directory."""
    if outdir.exists():
        if recreate:
            logger_instance.debug(
                f"Output directory '{outdir}' exists. Deleting and recreating as --recreate was specified."
            )
            try:
                shutil.rmtree(outdir)
            except OSError as e:
                logger_instance.error(
                    f"Error: Failed to remove existing output directory '{outdir}': {e}", exc_info=True
                )
                raise Exit(code=1)
        else:
            logger_instance.error(
                f"Error: Output directory '{outdir}' already exists. Use --recreate to overwrite."
            )
            raise Exit(code=1)
    try:
        outdir.mkdir(parents=True, exist_ok=False)
        logger_instance.debug(f"Created output directory: {outdir.resolve()}")
    except FileExistsError:
        logger_instance.error(f"Error: Unexpected FileExistsError when trying to create directory '{outdir}'.")
        raise Exit(code=1)
    except OSError as e:
        logger_instance.error(f"Error: Failed to create output directory '{outdir}': {e}", exc_info=True)
        raise Exit(code=1)

def _validate_coordinate_args(
    data_paths: Optional[List[Path]], 
    ra: Optional[float], 
    dec: Optional[float], 
    radius: Optional[float],
    logger_instance: logging.Logger
):
    """Validates if RA, Dec, Radius are required and provided."""
    data_requires_coords = False
    if data_paths:
        for p_data in data_paths:
            data_suffix = p_data.suffix.lower()
            if data_suffix not in [".dat", ".yaml", ".yml"]:
                data_requires_coords = True
                break
    if data_requires_coords:
        if ra is None:
            raise BadParameter(
                _("Parameter '--ra' is required when providing non-.dat/.yaml/.yml data files."),
                param_hint="--ra",
            )
        if dec is None:
            raise BadParameter(
                _("Parameter '--dec' is required when providing non-.dat/.yaml/.yml data files."),
                param_hint="--dec",
            )
        if radius is None:
            raise BadParameter(
                _("Parameter '--radius' is required when providing non-.dat/.yaml/.yml data files."),
                param_hint="--radius",
            )

def _get_cli_coordinates_in_radians(
    ra: Optional[float], dec: Optional[float], radius: Optional[float], logger_instance: logging.Logger
) -> tuple[Optional[float], Optional[float], Optional[float], bool, tuple[Optional[float], ...]]:
    """Converts CLI RA, Dec, Radius to radians and calculates initial bounds if provided."""
    coords_provided = ra is not None and dec is not None and radius is not None
    ra_rad, dec_rad, radius_rad = None, None, None
    ramin_rad, ramax_rad, decmin_rad, decmax_rad = None, None, None, None

    if coords_provided:
        ra_rad = math.radians(ra)
        dec_rad = math.radians(dec)
        radius_rad = math.radians(radius)
        cos_dec = math.cos(dec_rad)
        if abs(cos_dec) < 1e-9:
            logger_instance.warning("Declination is close to a pole. RA range calculation might be inaccurate.")
            delta_ra_deg = radius / 1.0
            ramin_rad = math.radians(ra - delta_ra_deg)
            ramax_rad = math.radians(ra + delta_ra_deg)
        else:
            delta_ra_rad = radius_rad / cos_dec
            ramin_rad = ra_rad - delta_ra_rad
            ramax_rad = ra_rad + delta_ra_rad
        decmin_rad = dec_rad - radius_rad
        decmax_rad = dec_rad + radius_rad
        logger_instance.info(
            f"Using provided coordinates: RA={ra:.4f}, Dec={dec:.4f}, Radius={radius:.4f} (degrees)"
        )
    return ra_rad, dec_rad, radius_rad, coords_provided, (ramin_rad, ramax_rad, decmin_rad, decmax_rad)

def _load_data_objects(
    data_paths: Optional[List[Path]], 
    coords_provided: bool, 
    ra_rad: Optional[float], 
    dec_rad: Optional[float], 
    radius_rad: Optional[float],
    logger_instance: logging.Logger
) -> List[datasets.data_hu]:
    """Loads data objects from paths and applies spatial selection if CLI coordinates are provided."""
    loaded_data_objs = []
    if data_paths:
        logger_instance.info(f"Attempting to load data from {len(data_paths)} path(s).")
        for p_data in data_paths:
            try:
                logger_instance.info(f"Loading data from: {p_data}")
                data_obj = datasets.load(str(p_data))
                if data_obj:
                    if coords_provided and hasattr(data_obj, "add_circle_sel"):
                        try:
                            data_obj.add_circle_sel(ra_rad, dec_rad, radius_rad)
                            logger_instance.info(f"Coordinates provided, selection applied to {p_data.name}.")
                        except Exception as sel_err:
                            logger_instance.warning(f"Failed to apply coordinate selection to {p_data.name}: {sel_err}")
                    elif coords_provided:
                        logger_instance.warning(
                            f"Data object {p_data.name} (type: {type(data_obj).__name__}) lacks 'add_circle_sel' method. Cannot apply coordinate selection."
                        )
                    if not isinstance(data_obj, datasets.data_hu):
                        logger_instance.warning(
                            f"Loaded data from {p_data} is of type {type(data_obj).__name__}, expected datasets.data_hu."
                        )
                    loaded_data_objs.append(data_obj)
                else:
                    logger_instance.warning(
                        _(f"datasets.load returned None for {p_data}. Check dataset path/name and configuration.")
                    )
            except Exception as e:
                logger_instance.error(_(f"Failed to load or process data file {p_data}: {e}"), exc_info=True)
                logger_instance.warning(_(f"Skipping data file {p_data} due to loading error."))
    return loaded_data_objs

def _determine_final_plotting_bounds(
    coords_provided: bool, 
    initial_bounds_rad: tuple[Optional[float], ...], 
    loaded_data_objs: List[datasets.data_hu],
    logger_instance: logging.Logger
) -> tuple[tuple[Optional[float], ...], bool]:
    """Determines final plotting bounds from CLI args or data."""
    final_ramin_rad, final_ramax_rad, final_decmin_rad, final_decmax_rad = initial_bounds_rad
    bounds_determined = coords_provided

    if not coords_provided:
        logger_instance.info(_("Coordinates not provided via CLI. Attempting to determine bounds from loaded data."))
        if loaded_data_objs:
            auto_ramin_rad, auto_ramax_rad = np.inf, -np.inf
            auto_decmin_rad, auto_decmax_rad = np.inf, -np.inf
            found_bounds_from_data = False
            for data_obj in loaded_data_objs:
                try:
                    current_edge_ra = data_obj.edge_ra
                    current_edge_dec = data_obj.edge_dec
                    if hasattr(current_edge_ra, "cpu"): current_edge_ra = current_edge_ra.cpu().numpy()
                    if hasattr(current_edge_dec, "cpu"): current_edge_dec = current_edge_dec.cpu().numpy()

                    if current_edge_ra is not None and len(current_edge_ra) > 0:
                        auto_ramin_rad = min(auto_ramin_rad, np.min(current_edge_ra))
                        auto_ramax_rad = max(auto_ramax_rad, np.max(current_edge_ra))
                        found_bounds_from_data = True
                    if current_edge_dec is not None and len(current_edge_dec) > 0:
                        auto_decmin_rad = min(auto_decmin_rad, np.min(current_edge_dec))
                        auto_decmax_rad = max(auto_decmax_rad, np.max(current_edge_dec))
                        found_bounds_from_data = True
                except AttributeError:
                    logger_instance.warning(
                        _(f"Data object {getattr(data_obj, 'name', 'Unnamed')} (type: {type(data_obj).__name__}) lacks 'edge_ra' or 'edge_dec' attributes. Cannot auto-determine bounds from it.")
                    )
                except Exception as e:
                    logger_instance.warning(f"Error getting bounds from data object {getattr(data_obj, 'name', 'Unnamed')}: {e}")

            if found_bounds_from_data:
                if auto_ramax_rad - auto_ramin_rad > (1.9 * np.pi):
                    logger_instance.warning("Detected RA range close to 360 deg. Using [0, 2*pi].")
                    final_ramin_rad, final_ramax_rad = 0.0, 2 * np.pi
                else:
                    final_ramin_rad, final_ramax_rad = auto_ramin_rad, auto_ramax_rad
                final_decmin_rad, final_decmax_rad = auto_decmin_rad, auto_decmax_rad
                bounds_determined = True
                logger_instance.info(
                    f"Auto-determined bounds (degrees): RA=[{math.degrees(final_ramin_rad):.4f}, {math.degrees(final_ramax_rad):.4f}], Dec=[{math.degrees(final_decmin_rad):.4f}, {math.degrees(final_decmax_rad):.4f}]"
                )
            else:
                logger_instance.warning(_("Could not determine bounds from data. Plots requiring bounds will be skipped."))
                final_ramin_rad, final_ramax_rad, final_decmin_rad, final_decmax_rad = (None, None, None, None)
                bounds_determined = False
        else:
            logger_instance.warning(_("No coords and no data. Cannot determine bounds. Plots requiring bounds will be skipped."))
            final_ramin_rad, final_ramax_rad, final_decmin_rad, final_decmax_rad = (None, None, None, None)
            bounds_determined = False
            
    if bounds_determined and any(b is None for b in [final_ramin_rad, final_ramax_rad, final_decmin_rad, final_decmax_rad]):
        logger_instance.error(_("Internal error: bounds_determined is True but bounds contain None values."))
        bounds_determined = False # Reset
        logger_instance.info(_("Resetting bounds_determined to False. Plots requiring bounds will be skipped."))
    elif bounds_determined:
         logger_instance.info(
            _(f"Final bounds for plotting (degrees): RA=[{math.degrees(final_ramin_rad):.4f}, {math.degrees(final_ramax_rad):.4f}], Dec=[{math.degrees(final_decmin_rad):.4f}, {math.degrees(final_decmax_rad):.4f}]")
        )
    else:
        logger_instance.info(_("Plotting bounds were not determined. Plots requiring bounds will be skipped."))

    return (final_ramin_rad, final_ramax_rad, final_decmin_rad, final_decmax_rad), bounds_determined

def _load_models(model_paths: Optional[List[Path]], logger_instance: logging.Logger) -> list:
    """Loads model objects from paths."""
    mods = []
    if model_paths:
        mods = io.load_models_from_paths(model_paths)
        if not mods:
            logger_instance.warning(_("Model files provided, but failed to load any models."))
        else:
            logger_instance.info(_(f"Successfully loaded {len(mods)} model(s)."))
    else:
        logger_instance.info(_("No model input files provided (--model)."))
    return mods

def _plot_individual_models_visuals(
    mods: list, 
    loaded_data_objs: list, 
    should_draw: callable, 
    bounds_info: tuple, 
    outdir: Path,
    logger_instance: logging.Logger
):
    """Plots SED and spatial distribution for individual models."""
    if not mods:
        logger_instance.debug("No models loaded, skipping individual model plotting.")
        return

    (final_ramin_rad, final_ramax_rad, final_decmin_rad, final_decmax_rad), bounds_determined = bounds_info
    model_plot_dir = None
    logger_instance.debug(f"Processing {len(mods)} model(s).")

    for m in mods:
        try:
            # Create model directory only when needed
            if model_plot_dir is None and (should_draw("model_sed") or (should_draw("model_space") and bounds_determined)):
                model_plot_dir = outdir / "model"
                model_plot_dir.mkdir(exist_ok=True)
            
            model_outpre = str((model_plot_dir or outdir) / m.name)
            logger_instance.debug(f"Processing model: {m.name}")
            
            if should_draw("model_sed"):
                logger_instance.debug(f"Drawing model SED plot: {m.name}")
                visualizer.OutputVisualizer.draw_model_sed(m, datas=loaded_data_objs, outpre=model_outpre)
            
            if should_draw("model_space"):
                if bounds_determined:
                    logger_instance.debug(f"Drawing model spatial distribution plot: {m.name}")
                    visualizer.OutputVisualizer.draw_model_space(
                        m,
                        extent=(final_ramin_rad, final_ramax_rad, final_decmin_rad, final_decmax_rad),
                        outpre=model_outpre,
                    )
                else:
                    logger_instance.debug(f"Skipping model spatial distribution plot: {m.name} (bounds not determined)")
        except Exception as e:
            logger_instance.error(f"Failed to draw base plots for model {m.name}: {e}", exc_info=True)

def _plot_model_comparison_visuals(mods: list, should_draw: callable, outdir: Path, logger_instance: logging.Logger):
    """Plots model comparison if multiple models are loaded."""
    if not mods:
        logger_instance.info("No models loaded, skipping model comparison plotting.")
        return
    if len(mods) > 1:
        if should_draw("model_compare"):
            try:
                logger_instance.info("Drawing model comparison plot.")
                compare_outpre = str(outdir / "model_compare")
                visualizer.OutputVisualizer.draw_model_compare(*mods, outpre=compare_outpre)
                logger_instance.info(f"Model comparison plot saved with prefix: {compare_outpre}")
            except Exception as e:
                logger_instance.error(f"Failed to draw model comparison plot: {e}", exc_info=True)
        else:
            logger_instance.info("Skipping model comparison plot (not requested).")
    elif len(mods) == 1:
        logger_instance.info("Only one model loaded, skipping model comparison plot.")


def _plot_data_visuals_and_residuals(
    loaded_data_objs: list, 
    mods: list, 
    should_draw: callable, 
    bounds_info: tuple, 
    alpha: float, 
    outdir: Path,
    plot_flags: dict, # To check if residual plots were requested when no models
    logger_instance: logging.Logger
):
    """Plots data maps and residuals against each model."""
    if not loaded_data_objs:
        logger_instance.debug("No data loaded, skipping data plotting and residual steps.")
        return

    _bounds_coords, bounds_determined = bounds_info
    data_plot_dir = None
    logger_instance.debug(f"Processing {len(loaded_data_objs)} dataset(s).")

    for data_obj in loaded_data_objs:
        try:
            # Create data directory only when needed for data plots
            if data_plot_dir is None and should_draw("data") and bounds_determined:
                data_plot_dir = outdir / "data"
                data_plot_dir.mkdir(exist_ok=True)
                
            data_outpre = str((data_plot_dir or outdir) / data_obj.name) if data_plot_dir else str(outdir / data_obj.name)
            if should_draw("data"):
                if bounds_determined:
                    logger_instance.debug(f"  Drawing data plot: {data_obj.name}")
                    visualizer.OutputVisualizer.draw_data(data_obj, outpre=data_outpre)
                else:
                    logger_instance.debug(f"  Skipping data plot: {data_obj.name} (bounds not determined)")
            else:
                logger_instance.debug(f"  Skipping data plot: {data_obj.name} (not requested)")

            if mods:
                for m in mods:
                    try:
                        logger_instance.debug(f"  Processing data {data_obj.name} vs model {m.name}")
                        if should_draw("residual_segments"):
                            if bounds_determined:
                                logger_instance.debug(_(f"    Drawing segmented residual plot: Data {data_obj.name} vs Model {m.name}"))
                                res_seg_outpre = str(outdir / f"residual_segment_{data_obj.name}_{m.name}")
                                visualizer.OutputVisualizer.draw_residual_with_segments(
                                    m, data=data_obj, outpre=res_seg_outpre, alpha=alpha
                                )
                            else:
                                logger_instance.debug(_(f"    Skipping segmented residual plot: Data {data_obj.name} vs Model {m.name} (bounds not determined)"))
                        else:
                            logger_instance.debug(_(f"    Skipping segmented residual plot: Data {data_obj.name} vs Model {m.name} (not requested)"))

                        if should_draw("residual_elements"):
                            if bounds_determined:
                                logger_instance.debug(f"    Drawing element residual plot: Data {data_obj.name} vs Model {m.name}")
                                res_elem_outpre = str(outdir / f"residual_elements_{data_obj.name}_{m.name}")
                                visualizer.OutputVisualizer.draw_residual_with_elements(
                                    m, data=data_obj, outpre=res_elem_outpre, alpha=alpha # Assuming no extent needed, add if required
                                )
                            else:
                                logger_instance.debug(f"    Skipping element residual plot: Data {data_obj.name} vs Model {m.name} (bounds not determined)")
                        else:
                            logger_instance.debug(f"    Skipping element residual plot: Data {data_obj.name} vs Model {m.name} (not requested)")
                    except Exception as e:
                        logger_instance.error(_(f"Failed drawing residuals for data {data_obj.name} vs model {m.name}: {e}"), exc_info=True)
            elif any(plot_flags.get(res_plot) for res_plot in ["residual_segments", "residual_elements"]):
                 logger_instance.debug(_(f"No models loaded, skipping residual plots for data {data_obj.name}."))
        except Exception as e:
            logger_instance.error(_(f"Failed processing or drawing for data {data_obj.name}: {e}"), exc_info=True)

@log_function_call()
def _collect_drawing_tasks(
    mods: list, 
    loaded_data_objs: list, 
    should_draw: callable,
    bounds_determined: bool,
    logger_instance: logging.Logger
) -> list:
    """收集即将执行的绘图任务并返回任务列表。

    Args:
        mods: 模型列表
        loaded_data_objs: 数据对象列表
        should_draw: 确定是否应该绘制特定类型图表的函数
        bounds_determined: 是否确定了坐标边界
        logger_instance: 日志记录器实例

    Returns:
        list: 绘图任务描述列表
    """
    tasks = []
    log_context = LogContext(module_name=__name__)
    logger = log_context.configure()

    with log_context.progress_context("Collecting Drawing Tasks", total=len(mods) + len(loaded_data_objs)) as update_progress:
        # 收集模型相关的绘图任务
        if mods:
            for m in mods:
                if should_draw("model_sed"):
                    tasks.append(f"模型SED图: {m.name}")
                if should_draw("model_space"):
                    if bounds_determined:
                        tasks.append(f"模型空间分布图: {m.name}")
                    else:
                        tasks.append(f"模型空间分布图: {m.name} (无法绘制，边界未确定)")
                update_progress(advance=1, description=f"Processed model: {m.name}")

            # 如果有多个模型，检查是否需要绘制模型比较图
            if len(mods) > 1 and should_draw("model_compare"):
                tasks.append("模型参数比较图")

        # 收集数据相关的绘图任务
        if loaded_data_objs:
            for data_obj in loaded_data_objs:
                if should_draw("data"):
                    if bounds_determined:
                        tasks.append(f"数据图: {data_obj.name}")
                    else:
                        tasks.append(f"数据图: {data_obj.name} (无法绘制，边界未确定)")

                # 残差图任务
                if mods:
                    for m in mods:
                        if should_draw("residual_segments"):
                            if bounds_determined:
                                tasks.append(f"分段残差图: 数据 {data_obj.name} vs 模型 {m.name}")
                            else:
                                tasks.append(f"分段残差图: 数据 {data_obj.name} vs 模型 {m.name} (无法绘制，边界未确定)")
                        if should_draw("residual_elements"):
                            if bounds_determined:
                                tasks.append(f"元素残差图: 数据 {data_obj.name} vs 模型 {m.name}")
                            else:
                                tasks.append(f"元素残差图: 数据 {data_obj.name} vs 模型 {m.name} (无法绘制，边界未确定)")
                update_progress(advance=1, description=f"Processed data object: {data_obj.name}")

    return tasks

# --- Command Function ---
def cmd_draw(
    # --- Existing Options ---
    outdir: Path = typer.Option(..., "--outdir", help=_("保存输出图的目录。")),
    model: Optional[List[Path]] = typer.Option(
        None,
        "--model",
        help=_("一个或多个输入 JSON 或 YAML 模型文件的路径 (.json, .yaml, .yml)。"),
    ),
    recreate: bool = typer.Option(
        False, "--recreate", help=_("如果输出目录已存在，则强制删除并重新创建它。")
    ),
    data: Optional[List[Path]] = typer.Option(
        None,
        "--data",
        help=_("可选的一个或多个天空图文件路径 (*.dat, *.yaml, *.yml 或者数据集路径）"),
    ),
    ra: Optional[float] = typer.Option(
        None, "--ra", help=_("源中心的赤经 (度)。当提供非 .dat/.yaml/.yml 数据时需要。")
    ),
    dec: Optional[float] = typer.Option(
        None, "--dec", help=_("源中心的赤纬 (度)。当提供非 .dat/.yaml/.yml 数据时需要。")
    ),
    radius: Optional[float] = typer.Option(
        None,
        "--radius",
        help=_("围绕源中心的数据绘图半径 (度)。当提供非 .dat/.yaml/.yml 数据时需要。"),
    ),
    alpha: float = typer.Option(
        0.003, "--alpha", help=_("用于显著性和残差计算的归一化因子 (alpha, 默认: 0.003)。")
    ),
    verbose: str = typer.Option(
        "info",
        "--verbose",
        help=_("设置控制台输出的日志级别 (默认: info)"),
        case_sensitive=False,
        show_choices=["debug", "info", "warning", "error"],
    ),
    logfile: Optional[Path] = typer.Option(
        None, "--logfile", help=_("可选的日志文件路径，用于保存日志。")
    ),
    # --- New Plotting Control Options ---
    draw_model_sed: bool = typer.Option(
        None, "--draw-model-sed", help=_("绘制单个模型的 SED 图。")
    ),
    draw_model_space: bool = typer.Option(
        None, "--draw-model-space", help=_("绘制单个模型的空间分布图。")
    ),
    draw_model_compare: bool = typer.Option(
        None, "--draw-model-compare", help=_("绘制多个模型的参数比较图。")
    ),
    draw_data: bool = typer.Option(
        None, "--draw-data", help=_("绘制输入数据的空间分布图。")
    ),
    draw_residual_segments: bool = typer.Option(
        None, "--draw-residual-segments", help=_("绘制模型与数据的分段残差图。")
    ),
    draw_residual_elements: bool = typer.Option(
        None, "--draw-residual-elements", help=_("绘制模型与数据的元素残差图。")
    ),
):
    """
    Command-line interface to draw models and optional data.

    By default, if no '--draw-*' flags are specified, all applicable plots
    are generated based on the provided models and data. If any '--draw-*'
    flag is specified, only the specified plots are generated.

    This command generates various types of visualizations for astronomical models and data:
    - Spectral Energy Distribution (SED) plots showing energy-dependent flux
    - Spatial distribution maps showing the model's spatial structure
    - Model comparison plots for comparing parameters across multiple models
    - Data maps showing the spatial distribution of observed data
    - Residual maps showing the difference between model predictions and observations
    
    The command automatically handles coordinate transformations, boundary detection,
    and appropriate plotting scales based on the provided data and models.

    Args:
        outdir: Directory to save the output plots. (Required)
        model: Path(s) to one or more input model files (JSON or YAML).
        recreate: If True, force deletion and recreation of the output directory if it exists.
        data: Optional path(s) to one or more sky map files (*.dat, *.yaml, *.yml) or dataset paths.
        ra: Right Ascension (degrees) of the source center. Required if non-.dat/.yaml/.yml data is provided.
        dec: Declination (degrees) of the source center. Required if non-.dat/.yaml/.yml data is provided.
        radius: Plotting radius (degrees) around the source center for data. Required if non-.dat/.yaml/.yml data is provided.
        alpha: Normalization factor (alpha) for significance and residual calculations (default: 0.003).
        verbose: Set the logging level for console output (default: info). Choices: debug, info, warning, error.
        logfile: Optional path to a file for saving logs.
        draw_model_sed: Explicitly request plotting SED for individual models.
        draw_model_space: Explicitly request plotting spatial distribution for individual models.
        draw_model_compare: Explicitly request plotting parameter comparison for multiple models.
        draw_data: Explicitly request plotting spatial distribution for input data.
        draw_residual_segments: Explicitly request plotting segmented residuals between model(s) and data.
        draw_residual_elements: Explicitly request plotting element-wise residuals between model(s) and data. (Currently commented out)

    Raises:
        BadParameter: If required coordinate parameters (ra, dec, radius) are missing when needed.
        Exit: If the output directory exists and --recreate is not set, or if directory operations fail,
              or if neither model nor data files are provided.
    """

    # --- Determine which plots to generate ---
    plot_flags = {
        "model_sed": draw_model_sed,
        "model_space": draw_model_space,
        "model_compare": draw_model_compare,
        "data": draw_data,
        "residual_segments": draw_residual_segments,
        "residual_elements": draw_residual_elements,
    }

    # Check if any specific plot flag was set by the user (i.e., not None)
    any_plot_flag_set = any(flag is not None for flag in plot_flags.values())

    # Helper function to decide if a specific plot type should be drawn
    def should_draw(plot_name: str) -> bool:
        """Checks if a specific plot should be generated based on user flags."""
        if any_plot_flag_set:
            # If any flag was set, only draw if this specific flag is True
            return plot_flags.get(plot_name, False) is True
        else:
            # If no flags were set, draw by default (subject to data/model availability later)
            return True

    # --- Argument Validation ---
    # Configure logging FIRST
    logger_instance = _setup_logging(verbose, logfile)
    
    _validate_coordinate_args(data, ra, dec, radius, logger_instance)

    # --- Output Directory Handling ---
    _prepare_output_directory(outdir, recreate, logger_instance)
    logger_instance.info(f"Output directory set to: {outdir.resolve()}")
    if logfile:
        logger_instance.info(f"Logging to file: {logfile.resolve()}")

    # --- Coordinate and Bounds Setup ---
    ra_rad, dec_rad, radius_rad, coords_provided, initial_bounds_rad = _get_cli_coordinates_in_radians(ra, dec, radius, logger_instance)

    # --- Load Data ---
    loaded_data_objs = _load_data_objects(data, coords_provided, ra_rad, dec_rad, radius_rad, logger_instance)
    
    # --- Determine Final Coordinate Bounds ---
    final_bounds_rad_tuple, bounds_determined = _determine_final_plotting_bounds(
        coords_provided, initial_bounds_rad, loaded_data_objs, logger_instance
    )

    # --- Load Models ---
    mods = _load_models(model, logger_instance)

    # --- Validate that at least models or data are present ---
    if not mods and not loaded_data_objs:
        logger_instance.error(_("Error: Must provide at least one model file (--model) or one data file (--data)."))
        raise Exit(code=1)

    # --- Collect and Report Drawing Tasks ---
    drawing_tasks = _collect_drawing_tasks(mods, loaded_data_objs, should_draw, bounds_determined, logger_instance)
    if drawing_tasks:
        logger_instance.info(_("即将执行的绘图任务:"))
        for task in drawing_tasks:
            logger_instance.info(f"  - {task}")
    else:
        logger_instance.info(_("没有绘图任务需要执行。"))

    # --- Plotting Orchestration ---
    _plot_individual_models_visuals(
        mods, loaded_data_objs, should_draw, (final_bounds_rad_tuple, bounds_determined), outdir, logger_instance
    )
    _plot_model_comparison_visuals(mods, should_draw, outdir, logger_instance)
    _plot_data_visuals_and_residuals(
        loaded_data_objs, mods, should_draw, (final_bounds_rad_tuple, bounds_determined), alpha, outdir, plot_flags, logger_instance
    )

    logger_instance.info(_("Drawing script finished."))
