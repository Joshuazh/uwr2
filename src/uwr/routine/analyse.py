"""
Analysis routines for processing astronomical data models.

This module provides core analysis functions for fitting models to observational data,
calculating flux points, test statistics, and upper limits. It handles both WCDA and KM2A
detector data formats and provides progress tracking via rich progress bars.

Key Features:
- Model fitting with configurable tasks
- Flux point calculation
- Test statistics (TS) calculation for sources and bins
- Flux upper limit calculation
- Progress tracking and logging
- Result serialization to JSON
"""

import os
import json
import logging
from rich.console import Console
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TimeRemainingColumn
)
from . import config_hu  # Module containing analysis task implementations
from ..util import setup_logger

# Initialize module-level logger and console
logger = setup_logger(__name__)
console = Console()

def analyse(model, datas, tasks_to_run, outdir):
    """
    Perform core analysis tasks on astronomical data models.

    Coordinates multiple analysis tasks including fitting, flux point calculation,
    test statistics, and upper limits. Handles both WCDA and KM2A detector data.

    Args:
        model: The astronomical model object to analyze
        datas: Tuple of (data_wcda, data_km2a) observation data. Either can be None.
        tasks_to_run: Dict specifying which tasks to execute. Format:
            {
                "fitting": bool,    # Perform model fitting
                "fluxpoint": bool,  # Calculate flux points
                "ts_src": bool,     # Calculate test statistics for sources
                "ts_bin": bool,     # Calculate test statistics for bins
                "fluxul": bool      # Calculate flux upper limits
            }
        outdir: Path to directory where results will be saved

    Returns:
        tuple: (updated_model, results_dict) where:
            - updated_model: The model after fitting (if performed)
            - results_dict: Dictionary containing all analysis results

    Raises:
        Various exceptions from underlying analysis tasks which are caught and logged
    """
    data_wcda, data_km2a = datas
    result = {}
    logger.info(f"Starting analysis in directory: {outdir}")
    logger.debug(f"Tasks to run: {tasks_to_run}")

    # Model saving for debugging (commented out)
    # import uwr
    # uwr.save("./model_temp.json", model)

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(),
        TimeRemainingColumn(),
        expand=True,
        console=console # Use the shared console
    ) as progress:

        # Extract element names from model if available
        # Used for labeling results in output files
        names = [item.name for item in model._elements] if model and hasattr(model, '_elements') else []
        n_elements = len(names)

        # Process each requested analysis task
        for task_name, should_run in tasks_to_run.items():
            if not should_run:
                logger.debug(f"Skipping task: {task_name}")
                continue

            logger.info(f"Starting task: {task_name}")
            # Use total=None for indeterminate tasks or total=100 for percentage
            main_task = progress.add_task(f"Running {task_name}", total=100)

            try:
                # --- Task Execution Logic ---
                # Each task type has its own processing block below
                # Progress is tracked and updated throughout
                # Model fitting task - adjusts model parameters to match observed data
                if task_name == "fitting":
                    if (data_wcda is not None) and (data_km2a is not None):
                        model, _ = config_hu.tasks.fit((model, data_wcda), (model, data_km2a), outpre=os.path.join(outdir, "fitting"))
                    elif data_wcda is not None:
                        model, = config_hu.tasks.fit((model, data_wcda), outpre=os.path.join(outdir, "fitting_wcda"))
                    elif data_km2a is not None:
                        model, = config_hu.tasks.fit((model, data_km2a), outpre=os.path.join(outdir, "fitting_km2a"))
                    else:
                        logger.warning("Fitting task requested but no data loaded.")
                    progress.update(main_task, completed=100) # Mark as complete

                # Flux point calculation - computes flux values for each model component
                elif task_name == "fluxpoint":
                    result["fluxpoint"] = {}
                    # Calculate number of active datasets (WCDA and/or KM2A)
                    n_datasets = (1 if data_wcda else 0) + (1 if data_km2a else 0)
                    # Total steps = elements × datasets (minimum 1 to avoid division by zero)
                    total_steps = n_elements * n_datasets if n_datasets > 0 else 1
                    steps_done = 0

                    if data_wcda is not None:
                        temp = {}
                        wcda_outpre = os.path.join(outdir, "fluxpoint_wcda")
                        # Process WCDA data: calculate flux for each model component
                        for i, flux in enumerate(config_hu.tasks.fit_flux(model, data_wcda, outpre=wcda_outpre)):
                            temp[names[i]] = flux # Assuming serializable
                            steps_done += 1
                            progress.update(main_task, completed=(steps_done / total_steps) * 100)
                        result["fluxpoint"]["wcda"] = temp

                    if data_km2a is not None:
                        temp = {}
                        km2a_outpre = os.path.join(outdir, "fluxpoint_km2a")
                        # Process KM2A data: calculate flux for each model component
                        for i, flux in enumerate(config_hu.tasks.fit_flux(model, data_km2a, outpre=km2a_outpre)):
                            temp[names[i]] = flux # Assuming serializable
                            steps_done += 1
                            progress.update(main_task, completed=(steps_done / total_steps) * 100)
                        result["fluxpoint"]["km2a"] = temp

                    if not result["fluxpoint"]: logger.warning("Fluxpoint task requested but no data loaded.")
                    progress.update(main_task, completed=100) # Ensure completion

                # Test statistic calculation for sources - measures significance of each source
                elif task_name == "ts_src":
                    result["ts_src"] = {}
                    n_datasets = (1 if data_wcda else 0) + (1 if data_km2a else 0)
                    total_steps = n_elements * n_datasets if n_datasets > 0 else 1
                    steps_done = 0

                    if data_wcda is not None:
                        temp = {}
                        wcda_outpre = os.path.join(outdir, "ts_src_wcda")
                        # Calculate test statistics for sources in WCDA data
                        for i, ts_val in enumerate(config_hu.tasks.ts_src(model, data_wcda, outpre=wcda_outpre)):
                            temp[names[i]] = ts_val # Assuming serializable
                            steps_done += 1
                            progress.update(main_task, completed=(steps_done / total_steps) * 100)
                        result["ts_src"]["wcda"] = temp

                    if data_km2a is not None:
                        temp = {}
                        km2a_outpre = os.path.join(outdir, "ts_src_km2a")
                        # Calculate test statistics for sources in KM2A data
                        for i, ts_val in enumerate(config_hu.tasks.ts_src(model, data_km2a, outpre=km2a_outpre)):
                            temp[names[i]] = ts_val # Assuming serializable
                            steps_done += 1
                            progress.update(main_task, completed=(steps_done / total_steps) * 100)
                        result["ts_src"]["km2a"] = temp

                    if not result["ts_src"]: logger.warning("ts_src task requested but no data loaded.")
                    progress.update(main_task, completed=100) # Ensure completion

                # Test statistic calculation for bins - measures significance in energy bins
                elif task_name == "ts_bin":
                    result["ts_bin"] = {}
                    n_datasets = (1 if data_wcda else 0) + (1 if data_km2a else 0)
                    total_steps = n_elements * n_datasets if n_datasets > 0 else 1
                    steps_done = 0

                    if data_wcda is not None:
                        temp = {}
                        wcda_outpre = os.path.join(outdir, "ts_bin_wcda")
                        # Calculate test statistics for energy bins in WCDA data
                        for i, flux in enumerate(config_hu.tasks.ts_bin(model, data_wcda, outpre=wcda_outpre)):
                            temp[names[i]] = flux
                            steps_done += 1
                            progress.update(main_task, completed=(steps_done / total_steps) * 100)
                        result["ts_bin"]["wcda"] = temp

                    if data_km2a is not None:
                        temp = {}
                        km2a_outpre = os.path.join(outdir, "ts_bin_km2a")
                        # Calculate test statistics for energy bins in KM2A data
                        for i, flux in enumerate(config_hu.tasks.ts_bin(model, data_km2a, outpre=km2a_outpre)):
                            temp[names[i]] = flux
                            steps_done += 1
                            progress.update(main_task, completed=(steps_done / total_steps) * 100)
                        result["ts_bin"]["km2a"] = temp

                    if not result["ts_bin"]: logger.warning("ts_bin task requested but no data loaded.")
                    progress.update(main_task, completed=100) # Ensure completion

                # Flux upper limit calculation - computes upper bounds for undetected sources
                elif task_name == "fluxul":
                    result["fluxul"] = {}
                    n_datasets = (1 if data_wcda else 0) + (1 if data_km2a else 0)
                    total_steps = n_elements * n_datasets if n_datasets > 0 else 1
                    steps_done = 0

                    if data_wcda is not None:
                        temp = {}
                        wcda_outpre = os.path.join(outdir, "fluxul_wcda")
                        for i, flux in enumerate(config_hu.tasks.fluxul(model, data_wcda, outpre=wcda_outpre)):
                            temp[names[i]] = flux
                            steps_done += 1
                            progress.update(main_task, completed=(steps_done / total_steps) * 100)
                        result["fluxul"]["wcda"] = temp

                    if data_km2a is not None:
                        temp = {}
                        km2a_outpre = os.path.join(outdir, "fluxul_km2a")
                        for i, flux in enumerate(config_hu.tasks.fluxul(model, data_km2a, outpre=km2a_outpre)):
                            temp[names[i]] = flux
                            steps_done += 1
                            progress.update(main_task, completed=(steps_done / total_steps) * 100)
                        result["fluxul"]["km2a"] = temp

                    if not result["fluxul"]: logger.warning("fluxul task requested but no data loaded.")
                    progress.update(main_task, completed=100) # Ensure completion

                else:
                    logger.warning(f"Unknown task '{task_name}'. Skipping.")
                    progress.update(main_task, completed=100) # Mark unknown task as 'done'
                    continue # Skip to next task

                logger.info(f"Finished task: {task_name}")

            except Exception as task_err:
                logger.error(f"Error during task '{task_name}': {task_err}", exc_info=True)
                progress.update(main_task, description=f"[bold red]Error in {task_name}", completed=100)
                # Continue with other tasks, error is logged

    # --- Save Results to JSON File ---
    # Serializes all analysis results to disk
    # Uses default=str to handle non-serializable objects
    result_file = os.path.join(outdir, "result.json")
    try:
        with open(result_file, "w") as f:
            # Use default=str as a fallback for non-serializable objects
            json.dump(result, f, indent=4, default=str)
        logger.info(f"Analysis results saved to: {result_file}")
    except Exception as e:
        logger.error(f"Failed to save results to {result_file}: {e}", exc_info=True)
        # Don't abort here, analysis is done, just saving failed.

    # Return the final model state (potentially modified by fitting) and results
    return model, result
