#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import copy
import json
import logging
import math
import shutil # Added for directory removal
from typing import List, Optional, Set # Added Set
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler
#import numpy as np
#import matplotlib.pyplot as plt
import sys
# import importlib
# import inspect
# import autoray
# from autoray import numpy as anp

import matplotlib
matplotlib.use('Agg')

import typer
from typer import BadParameter, Exit # Added Exit

import numpy as np # Add numpy import for inf

from .. import models
from .. import visualizer
from .. import datasets
from .. import fitters
from .. import responses
from .. import util

from ..routine import io


logger = logging.getLogger(__name__)


# --- Command Function ---
def cmd_draw(
    # --- Existing Options ---
    outdir: Path = typer.Option(..., "--outdir", help='保存输出图的目录。'),
    model: Optional[List[Path]] = typer.Option(None, "--model", help='一个或多个输入 JSON 或 YAML 模型文件的路径 (.json, .yaml, .yml)。'), # Renamed infile to model
    recreate: bool = typer.Option(False, "--recreate", help='如果输出目录已存在，则强制删除并重新创建它。'),
    data: Optional[List[Path]] = typer.Option(None, "--data", help='可选的一个或多个天空图文件路径 (*.dat, *.yaml, *.yml 或者数据集路径）'),
    ra: Optional[float] = typer.Option(None, "--ra", help='源中心的赤经 (度)。当提供非 .dat/.yaml/.yml 数据时需要。'),
    dec: Optional[float] = typer.Option(None, "--dec", help='源中心的赤纬 (度)。当提供非 .dat/.yaml/.yml 数据时需要。'),
    radius: Optional[float] = typer.Option(None, "--radius", help='围绕源中心的数据绘图半径 (度)。当提供非 .dat/.yaml/.yml 数据时需要。'),
    alpha: float = typer.Option(0.003, "--alpha", help='用于显著性和残差计算的归一化因子 (alpha, 默认: 0.003)。'),
    verbose: str = typer.Option("info", "--verbose", help='设置控制台输出的日志级别 (默认: info)', case_sensitive=False, show_choices=["debug", "info", "warning", "error"]),
    logfile: Optional[Path] = typer.Option(None, "--logfile", help='可选的日志文件路径，用于保存日志。'),

    # --- New Plotting Control Options ---
    draw_model_sed: bool = typer.Option(None, "--draw-model-sed", help="绘制单个模型的 SED 图。"),
    draw_model_space: bool = typer.Option(None, "--draw-model-space", help="绘制单个模型的空间分布图。"),
    draw_model_compare: bool = typer.Option(None, "--draw-model-compare", help="绘制多个模型的参数比较图。"),
    draw_data: bool = typer.Option(None, "--draw-data", help="绘制输入数据的空间分布图。"),
    draw_residual_segments: bool = typer.Option(None, "--draw-residual-segments", help="绘制模型与数据的分段残差图。"),
    draw_residual_elements: bool = typer.Option(None, "--draw-residual-elements", help="绘制模型与数据的元素残差图。"),
    ):
    """命令行界面，用于绘制模型和可选的数据。

    默认情况下，如果未指定任何 '--draw-*' 标志，则会生成所有适用的图。
    如果指定了任何 '--draw-*' 标志，则仅生成指定的图。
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

    # Function to check if a specific plot should be drawn
    def should_draw(plot_name: str) -> bool:
        if any_plot_flag_set:
            # If any flag was set, only draw if this specific flag is True
            return plot_flags.get(plot_name, False) is True
        else:
            # If no flags were set, draw by default (subject to data/model availability later)
            return True

    # --- Argument Validation ---
    data_requires_coords = False
    # Check if data is provided and iterate through the list
    if data: # Renamed variable
        for p_data in data: # Renamed variable, kept loop variable name for clarity
            data_suffix = p_data.suffix.lower()
            if data_suffix not in ['.dat', '.yaml', '.yml']:
                data_requires_coords = True
                break # If one file requires coords, the flag is set

    if data_requires_coords:
        if ra is None:
            raise BadParameter("参数 '--ra' 在提供非 .dat/.yaml/.yml 数据文件时是必需的。", param_hint='--ra')
        if dec is None:
            raise BadParameter("参数 '--dec' 在提供非 .dat/.yaml/.yml 数据文件时是必需的。", param_hint='--dec')
        if radius is None:
            raise BadParameter("参数 '--radius' 在提供非 .dat/.yaml/.yml 数据文件时是必需的。", param_hint='--radius')
    # --- End Argument Validation ---

    # Configure logging FIRST, so directory handling messages are logged properly
    log_level = getattr(logging, verbose.upper(), logging.INFO)
    handlers = [RichHandler(rich_tracebacks=True, console=Console())]

    if logfile:
        try:
            # Ensure logfile directory exists
            logfile.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(logfile)
            file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
            handlers.append(file_handler)
        except Exception as e:
             # Use basic print here as logger might not be fully configured if file logging fails
             print(f"警告: 无法设置文件日志 '{logfile}': {e}", file=sys.stderr)

    # Apply logging configuration
    logging.basicConfig(
        level=log_level,
        format="%(message)s", # Format handled by RichHandler
        datefmt="[%X]",
        handlers=handlers,
        force=True # Overwrite any existing root logger config
    )
    # Re-get logger instance after basicConfig
    logger = logging.getLogger(__name__) # Get logger instance

    # --- Output Directory Handling ---
    if outdir.exists():
        if recreate: # Use the renamed variable/parameter name
            logger.warning(f"输出目录 '{outdir}' 已存在。由于指定了 --recreate，将删除并重新创建。") # Updated log message
            try:
                shutil.rmtree(outdir) # Remove existing directory
            except OSError as e:
                logger.error(f"错误: 无法删除现有输出目录 '{outdir}': {e}", exc_info=True)
                raise Exit(code=1) # Use typer.Exit
        else:
            logger.error(f"错误: 输出目录 '{outdir}' 已存在。使用 --recreate 选项进行覆盖。") # Updated log message
            raise Exit(code=1) # Use typer.Exit

    # Ensure outdir exists (handle potential errors during creation)
    try:
        outdir.mkdir(parents=True, exist_ok=False) # exist_ok=False as we handled the existing case
        logger.info(f"已创建输出目录: {outdir.resolve()}")
    except FileExistsError:
         # This should ideally not happen due to the check above, but handle defensively
         logger.error(f"错误: 尝试创建目录 '{outdir}' 时发生意外的文件已存在错误。")
         raise Exit(code=1)
    except OSError as e:
         logger.error(f"错误: 无法创建输出目录 '{outdir}': {e}", exc_info=True)
         raise Exit(code=1) # Use typer.Exit

    # Log paths after setup
    logger.info(f"Output directory set to: {outdir.resolve()}")
    if logfile:
        logger.info(f"Logging to file: {logfile.resolve()}")

    # Initialize coordinate variables to None
    ra_rad, dec_rad, radius_rad = None, None, None
    ramin_rad, ramax_rad, decmin_rad, decmax_rad = None, None, None, None
    coords_provided = ra is not None and dec is not None and radius is not None
    bounds_determined = False # Flag to track if bounds are successfully set

    if coords_provided:
        # Convert degrees to radians
        ra_rad = math.radians(ra)
        dec_rad = math.radians(dec)
        radius_rad = math.radians(radius)

        # Calculate bounds in radians
        # Handle potential division by zero or large values near poles if needed
        cos_dec = math.cos(dec_rad)
        if abs(cos_dec) < 1e-9: # Avoid division by zero near poles
             logger.warning("赤纬接近极点，RA 范围计算可能不准确。")
             # Decide on fallback behavior, e.g., use a fixed RA range or skip RA bounds
             # Example fallback: Use radius directly in degrees for RA span approximation
             delta_ra_deg = radius / 1.0 # Simple approximation
             ramin_rad = math.radians(ra - delta_ra_deg)
             ramax_rad = math.radians(ra + delta_ra_deg)
        else:
            delta_ra_rad = radius_rad / cos_dec
            ramin_rad = ra_rad - delta_ra_rad
            ramax_rad = ra_rad + delta_ra_rad
        decmin_rad = dec_rad - radius_rad
        decmax_rad = dec_rad + radius_rad
        logger.info(f"使用提供的坐标: RA={ra:.4f}, Dec={dec:.4f}, Radius={radius:.4f} (degrees)")
        bounds_determined = True # Bounds are set from CLI

    # Load data if provided
    loaded_data_objs = [] # Store multiple loaded data objects
    if data: # Renamed variable
        logger.info(f"Attempting to load data from {len(data)} path(s).") # Renamed variable
        for p_data in data: # Renamed variable, kept loop variable name
            try:
                logger.info(f"Loading data from: {p_data}")
                # Pass Path object if datasets.load supports it, else convert to str
                data_obj = datasets.load(str(p_data))

                if data_obj:
                    # Apply selection ONLY if coordinates were provided via CLI
                    if coords_provided:
                        # Ensure data_obj has the method before calling
                        if hasattr(data_obj, 'add_circle_sel'):
                             try:
                                 data_obj.add_circle_sel(ra_rad, dec_rad, radius_rad)
                                 logger.info(f"坐标已提供，数据选择已应用于 {p_data.name}。")
                             except Exception as sel_err:
                                 logger.warning(f"应用坐标选择到 {p_data.name} 失败: {sel_err}")
                        else:
                             logger.warning(f"数据对象 {p_data.name} (类型: {type(data_obj).__name__}) 没有 'add_circle_sel' 方法，无法应用坐标选择。")
                    # else: # No selection applied if coords not provided

                    # Basic type check (optional, keep if useful)
                    if not isinstance(data_obj, datasets.data_hu):
                         logger.warning(f"从 {p_data} 加载的数据类型为 {type(data_obj).__name__}，预期为 datasets.data_hu。")
                         # Decide if this is an error or just a warning
                         # raise TypeError("Loaded data is not of type datasets.data_hu。")

                    loaded_data_objs.append(data_obj) # Store the successfully loaded object
                else:
                     logger.warning(f"datasets.load 为 {p_data} 返回 None。请检查数据集路径/名称和配置。")

            except Exception as e:
                logger.error(f"加载或处理数据文件 {p_data} 失败: {e}", exc_info=True)
                # Optionally raise error or exit if data loading is critical, or just continue
                # raise Exit(code=1) # Uncomment to exit on first data load error
                logger.warning(f"跳过数据文件 {p_data} 由于加载错误。") # Log and continue

    # --- Determine Coordinate Bounds if Not Provided ---
    # These variables will hold the bounds, either from CLI or auto-detected
    # Initialize final bounds with potentially None values from CLI section
    final_ramin_rad, final_ramax_rad, final_decmin_rad, final_decmax_rad = ramin_rad, ramax_rad, decmin_rad, decmax_rad

    if not coords_provided:
        logger.info("未提供坐标。尝试从加载的数据中确定边界。")
        if loaded_data_objs:
            auto_ramin_rad, auto_ramax_rad = np.inf, -np.inf
            auto_decmin_rad, auto_decmax_rad = np.inf, -np.inf
            found_bounds_from_data = False # Renamed for clarity

            for data_obj in loaded_data_objs:
                try:
                    # Access edge properties (assuming they load data if needed)
                    # Use .cpu().numpy() if they return tensors/arrays on other devices
                    current_edge_ra = data_obj.edge_ra
                    current_edge_dec = data_obj.edge_dec

                    # Convert to numpy if needed (adjust based on actual return type)
                    if hasattr(current_edge_ra, 'cpu'):
                        current_edge_ra = current_edge_ra.cpu().numpy()
                    if hasattr(current_edge_dec, 'cpu'):
                        current_edge_dec = current_edge_dec.cpu().numpy()

                    if current_edge_ra is not None and len(current_edge_ra) > 0:
                        auto_ramin_rad = min(auto_ramin_rad, np.min(current_edge_ra))
                        auto_ramax_rad = max(auto_ramax_rad, np.max(current_edge_ra))
                        found_bounds_from_data = True
                    if current_edge_dec is not None and len(current_edge_dec) > 0:
                        auto_decmin_rad = min(auto_decmin_rad, np.min(current_edge_dec))
                        auto_decmax_rad = max(auto_decmax_rad, np.max(current_edge_dec))
                        found_bounds_from_data = True

                except AttributeError:
                    logger.warning(f"数据对象 {getattr(data_obj, 'name', 'Unnamed')} (类型: {type(data_obj).__name__}) 缺少 'edge_ra' 或 'edge_dec' 属性，无法自动确定边界。")
                except Exception as e:
                    logger.warning(f"从数据对象 {getattr(data_obj, 'name', 'Unnamed')} 获取边界时出错: {e}")

            if found_bounds_from_data:
                 # Check for RA wrap-around (simple check)
                 if auto_ramax_rad - auto_ramin_rad > (1.9 * np.pi): # Check if range is close to 2*pi
                     logger.warning("检测到的 RA 范围接近或超过 360 度。绘图时可能需要特殊处理。当前使用 [0, 2*pi]。")
                     # Override to full range if wrap-around detected or range is huge
                     final_ramin_rad = 0.0
                     final_ramax_rad = 2 * np.pi
                 else:
                     final_ramin_rad = auto_ramin_rad
                     final_ramax_rad = auto_ramax_rad

                 final_decmin_rad = auto_decmin_rad
                 final_decmax_rad = auto_decmax_rad
                 bounds_determined = True # Bounds determined from data
                 logger.info(f"从数据中自动确定的边界 (radians): RA=[{final_ramin_rad:.4f}, {final_ramax_rad:.4f}], Dec=[{final_decmin_rad:.4f}, {final_decmax_rad:.4f}]")
                 logger.info(f"从数据中自动确定的边界 (degrees): RA=[{math.degrees(final_ramin_rad):.4f}, {math.degrees(final_ramax_rad):.4f}], Dec=[{math.degrees(final_decmin_rad):.4f}, {math.degrees(final_decmax_rad):.4f}]")
            else:
                 logger.warning("无法从任何加载的数据对象中确定坐标边界。需要边界的绘图将被跳过。")
                 # Ensure bounds remain None and flag is False
                 final_ramin_rad, final_ramax_rad, final_decmin_rad, final_decmax_rad = None, None, None, None
                 bounds_determined = False

        else:
            logger.warning("未提供坐标且未加载数据。无法确定绘图边界。需要边界的绘图将被跳过。")
            # Ensure bounds remain None and flag is False
            final_ramin_rad, final_ramax_rad, final_decmin_rad, final_decmax_rad = None, None, None, None
            bounds_determined = False
    # else: # coords_provided is True, bounds_determined is already True

    # --- Load Models ---
    mods = [] # Initialize as empty list
    if model: # Renamed infile to model
        # Use the dedicated function to load all models from the input paths
        mods = io.load_models_from_paths(model) # Renamed infile to model
        # Check if any models were loaded successfully if model was provided
        if not mods:
            logger.warning("提供了模型文件，但未能从任何提供的文件中加载模型。")
            # Decide if this should be a fatal error or just a warning
            # raise Exit(code=1)
        else:
            logger.info(f"成功加载 {len(mods)} 个模型。")
    else:
        logger.info("未提供模型输入文件 (--model)。") # Updated help text reference

    # --- Validate that at least models or data are present ---
    if not mods and not loaded_data_objs:
        logger.error("错误：必须提供至少一个模型文件 (--model) 或一个数据文件 (--data)。") # Updated help text reference
        raise Exit(code=1)

    # --- Log Final Bounds Used for Plotting ---
    if bounds_determined:
        # Check if any bound is still None (should not happen if bounds_determined is True, but defensive check)
        if any(b is None for b in [final_ramin_rad, final_ramax_rad, final_decmin_rad, final_decmax_rad]):
             logger.error("内部错误：bounds_determined 为 True 但边界包含 None 值。")
             # Handle this unexpected state, maybe exit or force bounds_determined to False
             bounds_determined = False
             logger.info("由于内部错误，将 bounds_determined 重置为 False。需要边界的绘图将被跳过。")
        else:
             logger.info(f"用于绘图的最终边界 (degrees): RA=[{math.degrees(final_ramin_rad):.4f}, {math.degrees(final_ramax_rad):.4f}], Dec=[{math.degrees(final_decmin_rad):.4f}, {math.degrees(final_decmax_rad):.4f}]")
    else:
        logger.info("绘图边界未确定。需要边界的绘图将被跳过。")


    # --- Plot Individual Models (Base Plot) ---
    if mods:
        os.mkdir(str(outdir / "model")) # Create model directory
        logger.info(f"开始处理 {len(mods)} 个模型。")
        for model in mods:
            try:
                model_outpre = str(outdir / f"model/{model.name}")
                logger.info(f"处理模型: {model.name}")

                # Plot SED if requested (Does not require bounds)
                if should_draw("model_sed"):
                    logger.info(f"  绘制模型 SED 图: {model.name}")
                    visualizer.output.draw_model_sed(model, datas=loaded_data_objs, outpre=model_outpre)
                else:
                    logger.debug(f"  跳过模型 SED 图绘制: {model.name}")

                # Plot Space if requested AND bounds are determined
                if should_draw("model_space"):
                    if bounds_determined:
                        logger.info(f"  绘制模型空间分布图: {model.name}")
                        visualizer.output.draw_model_space(model, extent=(final_ramin_rad, final_ramax_rad, final_decmin_rad, final_decmax_rad), outpre=model_outpre)
                    else:
                        logger.warning(f"  跳过模型空间分布图绘制: {model.name} (边界未确定)")
                else:
                    logger.debug(f"  跳过模型空间分布图绘制: {model.name} (未请求)")

            except Exception as e:
                logger.error(f"绘制基础模型图失败 {model.name}: {e}", exc_info=True)
                # Continue to the next model even if one fails to plot
    else:
        logger.info("未加载模型，跳过单个模型绘图。")

    # --- Plot Model Comparison (if multiple models loaded) ---
    # (This plot likely doesn't need spatial bounds, no changes needed here unless proven otherwise)
    if mods and len(mods) > 1:
        if should_draw("model_compare"):
            try:
                logger.info("绘制模型比较图。")
                visualizer.output.draw_model_compare(*mods, outpre=str(outdir / "model_compare"))
                logger.info(f"模型比较图已保存，前缀为: {outdir / 'model_compare'}")
            except Exception as e:
                logger.error(f"绘制模型比较图失败: {e}", exc_info=True)
        else:
            logger.info("跳过模型比较图绘制（未请求或模型不足）。")
    elif mods and len(mods) == 1:
         logger.info("只加载了一个模型，跳过模型比较图。")
    elif not mods:
         logger.info("未加载模型，跳过模型比较绘图。")


    # --- Plot Data and Residuals against Each Model (if data available) ---
    if loaded_data_objs:
        os.mkdir(str(outdir / "data")) # Create data directory
        logger.info(f"开始处理 {len(loaded_data_objs)} 个数据集。")
        for data_obj in loaded_data_objs: # Iterate through loaded data objects
            try:
                data_outpre = str(outdir / f"data/{data_obj.name}")

                # Plot Data if requested AND bounds are determined
                if should_draw("data"):
                    if bounds_determined:
                        logger.info(f"  绘制数据图: {data_obj.name}")
                        # Assuming draw_data needs extent, add it if necessary based on its signature
                        # If draw_data implicitly uses bounds from the data_obj, this check might be sufficient
                        # Check visualizer.output.draw_data definition if unsure
                        visualizer.output.draw_data(data_obj, outpre=data_outpre) # Added extent tentatively
                    else:
                        logger.warning(f"  跳过数据图绘制: {data_obj.name} (边界未确定)")
                else:
                    logger.debug(f"  跳过数据图绘制: {data_obj.name} (未请求)")

                # Now plot residuals for this data against each model if models exist
                if mods:
                    for model in mods:
                        try:
                            logger.info(f"  处理数据 {data_obj.name} 对比模型 {model.name}")

                            # Plot Residual Segments if requested AND bounds are determined
                            if should_draw("residual_segments"):
                                if bounds_determined:
                                    logger.info(f"    绘制分段残差图: 数据 {data_obj.name} vs 模型 {model.name}")
                                    res_seg_outpre = str(outdir / f"residual_segment_{data_obj.name}_{model.name}")
                                    # Assuming draw_residual_with_segments needs extent
                                    visualizer.output.draw_residual_with_segments(model, data=data_obj, outpre=res_seg_outpre, alpha=alpha) # Added extent tentatively
                                else:
                                    logger.warning(f"    跳过分段残差图绘制: 数据 {data_obj.name} vs 模型 {model.name} (边界未确定)")
                            else:
                                logger.debug(f"    跳过分段残差图绘制: 数据 {data_obj.name} vs 模型 {model.name} (未请求)")

                            # Plot Residual Elements if requested AND bounds are determined
                            # if should_draw("residual_elements"):
                            #     if bounds_determined:
                            #         logger.info(f"    绘制元素残差图: 数据 {data_obj.name} vs 模型 {model.name}")
                            #         res_elem_outpre = str(outdir / f"residual_elements_{data_obj.name}_{model.name}")
                            #         # Assuming draw_residual_with_elements needs extent
                            #         # visualizer.output.draw_residual_with_elements(model, data=data_obj, outpre=res_elem_outpre, alpha=alpha) # Added extent tentatively
                            #     else:
                            #         logger.warning(f"    跳过元素残差图绘制: 数据 {data_obj.name} vs 模型 {model.name} (边界未确定)")
                            # else:
                            #     logger.debug(f"    跳过元素残差图绘制: 数据 {data_obj.name} vs 模型 {model.name} (未请求)")

                        except Exception as e:
                             logger.error(f"绘制数据 {data_obj.name} 对比模型 {model.name} 的残差失败: {e}", exc_info=True)
                             # Continue to next model
                elif any(plot_flags.get(res_plot) for res_plot in ["residual_segments", "residual_elements"]):
                    # Only log this if residual plots were requested but no models are available
                    logger.info(f"未加载模型，跳过数据 {data_obj.name} 的残差绘图。")

            except Exception as e:
                 logger.error(f"处理或绘制数据 {data_obj.name} 失败: {e}", exc_info=True)
                 # Continue to next data object
    else:
         logger.info("未加载或提供数据，跳过数据绘图和残差步骤。")

    logger.info("绘图脚本完成。")

