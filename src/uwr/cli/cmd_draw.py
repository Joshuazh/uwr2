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
from typing import List, Optional
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler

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


# Setup logger for this module
logger = logging.getLogger(__name__)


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
    data_requires_coords = False
    # Check if data is provided and if any data file requires explicit coordinates
    if data:
        for p_data in data:
            data_suffix = p_data.suffix.lower()
            # Files other than standard .dat/.yaml/.yml need RA/Dec/Radius specified
            if data_suffix not in [".dat", ".yaml", ".yml"]:
                data_requires_coords = True
                break  # If one file requires coords, the flag is set

    # Raise error if coordinates are required but not provided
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
    # --- End Argument Validation ---

    # Configure logging FIRST, so directory handling messages are logged properly
    log_level = getattr(logging, verbose.upper(), logging.INFO)
    # Setup console handler with rich formatting
    handlers = [RichHandler(rich_tracebacks=True, console=Console())]

    # Setup file handler if logfile path is provided
    if logfile:
        try:
            # Ensure logfile directory exists
            logfile.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(logfile)
            file_handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
                )
            )
            handlers.append(file_handler)
        except Exception as e:
            # Use basic print as logger might not be fully configured if file logging fails
            print(_(f"Warning: Could not set up file logging to '{logfile}': {e}"), file=sys.stderr)

    # Apply logging configuration (overwrite any existing config)
    logging.basicConfig(
        level=log_level,
        format="%(message)s",  # Format handled by RichHandler
        datefmt="[%X]",
        handlers=handlers,
        force=True,
    )
    # Re-get logger instance after basicConfig to ensure it uses the new config
    logger = logging.getLogger(__name__)

    # --- Output Directory Handling ---
    if outdir.exists():
        if recreate:
            logger.warning(
                _(f"Output directory '{outdir}' exists. Deleting and recreating as --recreate was specified.")
            )
            try:
                shutil.rmtree(outdir)  # Remove existing directory recursively
            except OSError as e:
                logger.error(
                    _(f"Error: Failed to remove existing output directory '{outdir}': {e}"), exc_info=True
                )
                raise Exit(code=1)
        else:
            # Error out if directory exists and recreate is not forced
            logger.error(
                _(f"Error: Output directory '{outdir}' already exists. Use --recreate to overwrite.")
            )
            raise Exit(code=1)

    # Create the output directory
    try:
        # parents=True creates parent dirs if needed; exist_ok=False ensures it errors if it exists (handled above)
        outdir.mkdir(parents=True, exist_ok=False)
        logger.info(_(f"Created output directory: {outdir.resolve()}"))
    except FileExistsError:
        # This should ideally not happen due to the check above, but handle defensively
        logger.error(f"Error: Unexpected FileExistsError when trying to create directory '{outdir}'.")
        raise Exit(code=1)
    except OSError as e:
        logger.error(f"Error: Failed to create output directory '{outdir}': {e}", exc_info=True)
        raise Exit(code=1)

    # Log final paths after setup
    logger.info(f"Output directory set to: {outdir.resolve()}")
    if logfile:
        logger.info(f"Logging to file: {logfile.resolve()}")

    # --- Coordinate and Bounds Setup ---
    # Initialize coordinate variables to None
    ra_rad, dec_rad, radius_rad = None, None, None
    ramin_rad, ramax_rad, decmin_rad, decmax_rad = None, None, None, None
    # Flag indicating if coordinates were provided via CLI options
    coords_provided = ra is not None and dec is not None and radius is not None
    # Flag to track if plotting bounds are successfully determined (either from CLI or data)
    bounds_determined = False

    # Calculate bounds if coordinates were provided via CLI
    if coords_provided:
        # Convert degrees to radians for calculations
        ra_rad = math.radians(ra)
        dec_rad = math.radians(dec)
        radius_rad = math.radians(radius)

        # Calculate RA/Dec bounds in radians
        cos_dec = math.cos(dec_rad)
        if abs(cos_dec) < 1e-9:  # Avoid division by zero near celestial poles
            logger.warning("Declination is close to a pole. RA range calculation might be inaccurate.")
            # Fallback: Use radius directly in degrees for RA span approximation
            delta_ra_deg = radius / 1.0 # Simple approximation, adjust if needed
            ramin_rad = math.radians(ra - delta_ra_deg)
            ramax_rad = math.radians(ra + delta_ra_deg)
        else:
            # Calculate RA span based on radius and declination
            delta_ra_rad = radius_rad / cos_dec
            ramin_rad = ra_rad - delta_ra_rad
            ramax_rad = ra_rad + delta_ra_rad
        # Calculate Dec span
        decmin_rad = dec_rad - radius_rad
        decmax_rad = dec_rad + radius_rad

        logger.info(
            f"Using provided coordinates: RA={ra:.4f}, Dec={dec:.4f}, Radius={radius:.4f} (degrees)"
        )
        bounds_determined = True # Bounds are set from CLI

    # --- Load Data ---
    loaded_data_objs = [] # Store multiple loaded data objects (e.g., from different files/datasets)
    if data:
        logger.info(
            f"Attempting to load data from {len(data)} path(s)."
        )
        for p_data in data:
            try:
                logger.info(f"Loading data from: {p_data}")
                # Load data using the datasets module
                data_obj = datasets.load(str(p_data)) # Pass path as string

                if data_obj:
                    # Apply spatial selection ONLY if coordinates were provided via CLI
                    if coords_provided:
                        # Check if the loaded data object supports spatial selection
                        if hasattr(data_obj, "add_circle_sel"):
                            try:
                                # Apply circular selection based on CLI coordinates
                                data_obj.add_circle_sel(ra_rad, dec_rad, radius_rad)
                                logger.info(
                                    f"Coordinates provided, selection applied to {p_data.name}."
                                )
                            except Exception as sel_err:
                                logger.warning(
                                    f"Failed to apply coordinate selection to {p_data.name}: {sel_err}"
                                )
                        else:
                            logger.warning(
                                f"Data object {p_data.name} (type: {type(data_obj).__name__}) lacks 'add_circle_sel' method. Cannot apply coordinate selection."
                            )
                    # else: No selection applied if coords not provided via CLI

                    # Optional: Basic type check if specific data type is expected
                    if not isinstance(data_obj, datasets.data_hu):
                        logger.warning(
                            f"Loaded data from {p_data} is of type {type(data_obj).__name__}, expected datasets.data_hu."
                        )
                        # Decide if this is an error or just a warning
                        # raise TypeError("Loaded data is not of type datasets.data_hu.")

                    loaded_data_objs.append(data_obj) # Store the successfully loaded object
                else:
                    logger.warning(
                        _(f"datasets.load returned None for {p_data}. Check dataset path/name and configuration.")
                    )

            except Exception as e:
                logger.error(_(f"Failed to load or process data file {p_data}: {e}"), exc_info=True)
                # Optionally raise error or exit, or just log and continue
                # raise Exit(code=1) # Uncomment to exit on first data load error
                logger.warning(_(f"Skipping data file {p_data} due to loading error."))

    # --- Determine Coordinate Bounds if Not Provided via CLI ---
    # These variables will hold the final bounds used for plotting
    final_ramin_rad, final_ramax_rad, final_decmin_rad, final_decmax_rad = (
        ramin_rad, # Initialize with values from CLI (might be None)
        ramax_rad,
        decmin_rad,
        decmax_rad,
    )

    # If coordinates were not given on the command line, try to derive bounds from loaded data
    if not coords_provided:
        logger.info(_("Coordinates not provided via CLI. Attempting to determine bounds from loaded data."))
        if loaded_data_objs:
            # Initialize bounds to cover the maximum possible range initially
            auto_ramin_rad, auto_ramax_rad = np.inf, -np.inf
            auto_decmin_rad, auto_decmax_rad = np.inf, -np.inf
            found_bounds_from_data = False # Flag if bounds were successfully found

            # Iterate through all loaded data objects to find overall min/max RA/Dec
            for data_obj in loaded_data_objs:
                try:
                    # Access edge properties (assuming these define the data boundaries)
                    # Use .cpu().numpy() if they return tensors/arrays on other devices
                    current_edge_ra = data_obj.edge_ra
                    current_edge_dec = data_obj.edge_dec

                    # Convert to numpy if necessary (adjust based on actual return type)
                    if hasattr(current_edge_ra, "cpu"):
                        current_edge_ra = current_edge_ra.cpu().numpy()
                    if hasattr(current_edge_dec, "cpu"):
                        current_edge_dec = current_edge_dec.cpu().numpy()

                    # Update overall min/max RA if valid data exists
                    if current_edge_ra is not None and len(current_edge_ra) > 0:
                        auto_ramin_rad = min(auto_ramin_rad, np.min(current_edge_ra))
                        auto_ramax_rad = max(auto_ramax_rad, np.max(current_edge_ra))
                        found_bounds_from_data = True
                    # Update overall min/max Dec if valid data exists
                    if current_edge_dec is not None and len(current_edge_dec) > 0:
                        auto_decmin_rad = min(auto_decmin_rad, np.min(current_edge_dec))
                        auto_decmax_rad = max(auto_decmax_rad, np.max(current_edge_dec))
                        found_bounds_from_data = True

                except AttributeError:
                    logger.warning(
                        _(f"Data object {getattr(data_obj, 'name', 'Unnamed')} (type: {type(data_obj).__name__}) lacks 'edge_ra' or 'edge_dec' attributes. Cannot auto-determine bounds from it.")
                    )
                except Exception as e:
                    logger.warning(
                        f"Error getting bounds from data object {getattr(data_obj, 'name', 'Unnamed')}: {e}"
                    )

            # If bounds were found from any data object
            if found_bounds_from_data:
                # Simple check for RA wrap-around (e.g., data spans across 0h/360deg)
                if auto_ramax_rad - auto_ramin_rad > (1.9 * np.pi): # Check if range is close to 2*pi
                    logger.warning(
                        "Detected RA range is close to or exceeds 360 degrees. Plotting might require special handling. Using [0, 2*pi] for now."
                    )
                    # Override to full range if wrap-around detected or range is huge
                    final_ramin_rad = 0.0
                    final_ramax_rad = 2 * np.pi
                else:
                    final_ramin_rad = auto_ramin_rad
                    final_ramax_rad = auto_ramax_rad

                final_decmin_rad = auto_decmin_rad
                final_decmax_rad = auto_decmax_rad
                bounds_determined = True # Bounds successfully determined from data
                logger.info(
                    f"Auto-determined bounds from data (radians): RA=[{final_ramin_rad:.4f}, {final_ramax_rad:.4f}], Dec=[{final_decmin_rad:.4f}, {final_decmax_rad:.4f}]"
                )
                logger.info(
                    f"Auto-determined bounds from data (degrees): RA=[{math.degrees(final_ramin_rad):.4f}, {math.degrees(final_ramax_rad):.4f}], Dec=[{math.degrees(final_decmin_rad):.4f}, {math.degrees(final_decmax_rad):.4f}]"
                )
            else:
                # If no data object provided usable bounds
                logger.warning(
                    _("Could not determine coordinate bounds from any loaded data object. Plots requiring bounds will be skipped.")
                )
                # Ensure bounds remain None and flag is False
                final_ramin_rad, final_ramax_rad, final_decmin_rad, final_decmax_rad = (None, None, None, None)
                bounds_determined = False

        else:
            # No coordinates provided and no data loaded
            logger.warning(
                _("Coordinates not provided and no data loaded. Cannot determine plotting bounds. Plots requiring bounds will be skipped.")
            )
            # Ensure bounds remain None and flag is False
            final_ramin_rad, final_ramax_rad, final_decmin_rad, final_decmax_rad = (None, None, None, None)
            bounds_determined = False
    # else: coords_provided is True, bounds_determined is already True

    # --- Load Models ---
    mods = [] # Initialize list to store loaded model objects
    if model: # If model file paths were provided
        # Use the dedicated function from io module to load all models
        mods = io.load_models_from_paths(model)
        # Check if loading was successful
        if not mods:
            logger.warning(_("Model files were provided, but failed to load any models from them."))
            # Decide if this should be a fatal error or just a warning
            # raise Exit(code=1)
        else:
            logger.info(_(f"Successfully loaded {len(mods)} model(s)."))
    else:
        logger.info(_("No model input files provided (--model)."))

    # --- Validate that at least models or data are present ---
    if not mods and not loaded_data_objs:
        logger.error(_("Error: Must provide at least one model file (--model) or one data file (--data)."))
        raise Exit(code=1)

    # --- Log Final Bounds Used for Plotting ---
    if bounds_determined:
        # Defensive check: ensure no bound is None if bounds_determined is True
        if any(b is None for b in [final_ramin_rad, final_ramax_rad, final_decmin_rad, final_decmax_rad]):
            logger.error(_("Internal error: bounds_determined is True but bounds contain None values."))
            # Handle this unexpected state, maybe exit or force bounds_determined to False
            bounds_determined = False
            logger.info(_("Resetting bounds_determined to False due to internal error. Plots requiring bounds will be skipped."))
        else:
            # Log the final bounds that will be used for spatial plots
            logger.info(
                _(f"Final bounds used for plotting (degrees): RA=[{math.degrees(final_ramin_rad):.4f}, {math.degrees(final_ramax_rad):.4f}], Dec=[{math.degrees(final_decmin_rad):.4f}, {math.degrees(final_decmax_rad):.4f}]")
            )
    else:
        logger.info(_("Plotting bounds were not determined. Plots requiring bounds will be skipped."))

    # --- Plot Individual Models (SED and Space) ---
    if mods:
        # Create a subdirectory for individual model plots
        model_plot_dir = outdir / "model"
        model_plot_dir.mkdir(exist_ok=True) # exist_ok=True in case it was already created (e.g., retrying)
        logger.info(_(f"Starting processing for {len(mods)} model(s)."))
        for m in mods: # Iterate through each loaded model
            try:
                # Define the output file prefix for this model's plots
                model_outpre = str(model_plot_dir / m.name)
                logger.info(_(f"Processing model: {m.name}"))

                # Plot SED if requested (Does not require spatial bounds)
                if should_draw("model_sed"):
                    logger.info(_(f"  Drawing model SED plot: {m.name}"))
                    visualizer.output.draw_model_sed(
                        m, datas=loaded_data_objs, outpre=model_outpre
                    )
                else:
                    logger.debug(f"  Skipping model SED plot: {m.name} (not requested)")

                # Plot Spatial Distribution if requested AND bounds are determined
                if should_draw("model_space"):
                    if bounds_determined:
                        logger.info(f"  Drawing model spatial distribution plot: {m.name}")
                        visualizer.output.draw_model_space(
                            m,
                            extent=( # Pass the determined bounds
                                final_ramin_rad,
                                final_ramax_rad,
                                final_decmin_rad,
                                final_decmax_rad,
                            ),
                            outpre=model_outpre,
                        )
                    else:
                        logger.warning(
                            f"  Skipping model spatial distribution plot: {m.name} (bounds not determined)"
                        )
                else:
                    logger.debug(f"  Skipping model spatial distribution plot: {m.name} (not requested)")

            except Exception as e:
                logger.error(f"Failed to draw base plots for model {m.name}: {e}", exc_info=True)
                # Continue to the next model even if one fails to plot

    else: # No models loaded
        logger.info("No models loaded, skipping individual model plotting.")

    # --- Plot Model Comparison (if multiple models loaded) ---
    # This plot compares parameters and likely doesn't need spatial bounds.
    if mods and len(mods) > 1: # Only makes sense if more than one model is loaded
        if should_draw("model_compare"):
            try:
                logger.info("Drawing model comparison plot.")
                # Define output prefix for the comparison plot
                compare_outpre = str(outdir / "model_compare")
                visualizer.output.draw_model_compare(*mods, outpre=compare_outpre)
                logger.info(f"Model comparison plot saved with prefix: {compare_outpre}")
            except Exception as e:
                logger.error(f"Failed to draw model comparison plot: {e}", exc_info=True)
        else:
            logger.info("Skipping model comparison plot (not requested).")
    elif mods and len(mods) == 1:
        logger.info("Only one model loaded, skipping model comparison plot.")
    elif not mods:
        logger.info("No models loaded, skipping model comparison plotting.")

    # --- Plot Data and Residuals against Each Model (if data available) ---
    if loaded_data_objs:
        # Create a subdirectory for data-related plots
        data_plot_dir = outdir / "data"
        data_plot_dir.mkdir(exist_ok=True)
        logger.info(f"Starting processing for {len(loaded_data_objs)} dataset(s).")
        for data_obj in loaded_data_objs: # Iterate through each loaded data object
            try:
                # Define the output file prefix for this data object's plots
                data_outpre = str(data_plot_dir / data_obj.name)

                # Plot Data spatial map if requested AND bounds are determined
                if should_draw("data"):
                    if bounds_determined:
                        logger.info(f"  Drawing data plot: {data_obj.name}")
                        # Assuming draw_data uses the bounds inherent in the data_obj or doesn't need explicit extent.
                        # If it requires extent, pass it like draw_model_space. Check visualizer.output.draw_data definition.
                        visualizer.output.draw_data(data_obj, outpre=data_outpre)
                    else:
                        logger.warning(
                            f"  Skipping data plot: {data_obj.name} (bounds not determined)"
                        )
                else:
                    logger.debug(f"  Skipping data plot: {data_obj.name} (not requested)")

                # Plot residuals for this data against each loaded model
                if mods:
                    for m in mods: # Iterate through models to compare against this data
                        try:
                            logger.info(
                                f"  Processing data {data_obj.name} vs model {m.name}"
                            )

                            # Plot Residual Segments if requested AND bounds are determined
                            if should_draw("residual_segments"):
                                if bounds_determined:
                                    logger.info(
                                        _(f"    Drawing segmented residual plot: Data {data_obj.name} vs Model {m.name}")
                                    )
                                    # Define output prefix for this specific residual plot
                                    res_seg_outpre = str(
                                        outdir / f"residual_segment_{data_obj.name}_{m.name}"
                                    )
                                    # Assuming draw_residual_with_segments uses bounds inherent in data/model or doesn't need explicit extent.
                                    # Pass extent if required by the function signature.
                                    visualizer.output.draw_residual_with_segments(
                                        m,
                                        data=data_obj,
                                        outpre=res_seg_outpre,
                                        alpha=alpha, # Pass the alpha value
                                    )
                                else:
                                    logger.warning(
                                        _(f"    Skipping segmented residual plot: Data {data_obj.name} vs Model {m.name} (bounds not determined)")
                                    )
                            else:
                                logger.debug(
                                    _(f"    Skipping segmented residual plot: Data {data_obj.name} vs Model {m.name} (not requested)")
                                )

                            # Plot Residual Elements if requested AND bounds are determined (Currently commented out in original code)
                            # if should_draw("residual_elements"):
                            #     if bounds_determined:
                            #         logger.info(f"    Drawing element residual plot: Data {data_obj.name} vs Model {m.name}")
                            #         res_elem_outpre = str(outdir / f"residual_elements_{data_obj.name}_{m.name}")
                            #         # Assuming draw_residual_with_elements needs extent/bounds
                            #         # visualizer.output.draw_residual_with_elements(m, data=data_obj, outpre=res_elem_outpre, alpha=alpha)
                            #     else:
                            #         logger.warning(f"    Skipping element residual plot: Data {data_obj.name} vs Model {m.name} (bounds not determined)")
                            # else:
                            #     logger.debug(f"    Skipping element residual plot: Data {data_obj.name} vs Model {m.name} (not requested)")

                        except Exception as e:
                            logger.error(
                                _(f"Failed drawing residuals for data {data_obj.name} vs model {m.name}: {e}"),
                                exc_info=True,
                            )
                            # Continue to next model even if residuals fail for one

                # Log if residual plots were requested but no models were available to compare against
                elif any(plot_flags.get(res_plot) for res_plot in ["residual_segments", "residual_elements"]):
                    logger.info(_(f"No models loaded, skipping residual plots for data {data_obj.name}."))

            except Exception as e:
                logger.error(_(f"Failed processing or drawing for data {data_obj.name}: {e}"), exc_info=True)
                # Continue to next data object

    else: # No data loaded
        logger.info(_("No data loaded or provided, skipping data plotting and residual steps."))

    logger.info(_("Drawing script finished."))
