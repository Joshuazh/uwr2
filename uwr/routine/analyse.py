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
from . import config_hu # Assuming convert_hu is in the same directory or package

# Assuming logger and console are configured elsewhere or need basic setup here
logger = logging.getLogger(__name__)
console = Console()
# Basic configuration if not done elsewhere
# logging.basicConfig(level=logging.INFO)

def analyse(model, datas, tasks_to_run, outdir):
    """
    Performs the core analysis tasks (fitting, fluxpoint, etc.) based on the provided inputs.

    Parameters:
        model: The loaded model object.
        datas: A tuple containing (data_wcda, data_km2a). Can be None.
        tasks_to_run: A dictionary specifying which tasks to run (e.g., {"fitting": True, "fluxpoint": False}).
        outdir: The path to the output directory.
    """
    data_wcda, data_km2a = datas
    result = {}
    logger.info(f"Starting analysis in directory: {outdir}")
    logger.debug(f"Tasks to run: {tasks_to_run}")

    # import uwr 
    # uwr.save("./model_temp.json",model)

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(),
        TimeRemainingColumn(),
        expand=True,
        console=console # Use the shared console
    ) as progress:

        # Get names once if model exists
        names = [item.name for item in model._elements] if model and hasattr(model, '_elements') else []
        n_elements = len(names)

        for task_name, should_run in tasks_to_run.items():
            if not should_run:
                logger.debug(f"Skipping task: {task_name}")
                continue

            logger.info(f"Starting task: {task_name}")
            # Use total=None for indeterminate tasks or total=100 for percentage
            main_task = progress.add_task(f"Running {task_name}", total=100)

            try:
                # --- Task Execution Logic ---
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

                elif task_name == "fluxpoint":
                    result["fluxpoint"] = {}
                    n_datasets = (1 if data_wcda else 0) + (1 if data_km2a else 0)
                    total_steps = n_elements * n_datasets if n_datasets > 0 else 1
                    steps_done = 0

                    if data_wcda is not None:
                        temp = {}
                        wcda_outpre = os.path.join(outdir, "fluxpoint_wcda")
                        for i, flux in enumerate(config_hu.tasks.fit_flux(model, data_wcda, outpre=wcda_outpre)):
                            temp[names[i]] = flux # Assuming serializable
                            steps_done += 1
                            progress.update(main_task, completed=(steps_done / total_steps) * 100)
                        result["fluxpoint"]["wcda"] = temp

                    if data_km2a is not None:
                        temp = {}
                        km2a_outpre = os.path.join(outdir, "fluxpoint_km2a")
                        for i, flux in enumerate(config_hu.tasks.fit_flux(model, data_km2a, outpre=km2a_outpre)):
                            temp[names[i]] = flux # Assuming serializable
                            steps_done += 1
                            progress.update(main_task, completed=(steps_done / total_steps) * 100)
                        result["fluxpoint"]["km2a"] = temp

                    if not result["fluxpoint"]: logger.warning("Fluxpoint task requested but no data loaded.")
                    progress.update(main_task, completed=100) # Ensure completion

                elif task_name == "ts_src":
                    result["ts_src"] = {}
                    n_datasets = (1 if data_wcda else 0) + (1 if data_km2a else 0)
                    total_steps = n_elements * n_datasets if n_datasets > 0 else 1
                    steps_done = 0

                    if data_wcda is not None:
                        temp = {}
                        wcda_outpre = os.path.join(outdir, "ts_src_wcda")
                        for i, ts_val in enumerate(config_hu.tasks.ts_src(model, data_wcda, outpre=wcda_outpre)):
                            temp[names[i]] = ts_val # Assuming serializable
                            steps_done += 1
                            progress.update(main_task, completed=(steps_done / total_steps) * 100)
                        result["ts_src"]["wcda"] = temp

                    if data_km2a is not None:
                        temp = {}
                        km2a_outpre = os.path.join(outdir, "ts_src_km2a")
                        for i, ts_val in enumerate(config_hu.tasks.ts_src(model, data_km2a, outpre=km2a_outpre)):
                            temp[names[i]] = ts_val # Assuming serializable
                            steps_done += 1
                            progress.update(main_task, completed=(steps_done / total_steps) * 100)
                        result["ts_src"]["km2a"] = temp

                    if not result["ts_src"]: logger.warning("ts_src task requested but no data loaded.")
                    progress.update(main_task, completed=100) # Ensure completion

                elif task_name == "ts_bin":
                    result["ts_bin"] = {}
                    n_datasets = (1 if data_wcda else 0) + (1 if data_km2a else 0)
                    total_steps = n_elements * n_datasets if n_datasets > 0 else 1
                    steps_done = 0

                    if data_wcda is not None:
                        temp = {}
                        wcda_outpre = os.path.join(outdir, "ts_bin_wcda")
                        for i, flux in enumerate(config_hu.tasks.ts_bin(model, data_wcda, outpre=wcda_outpre)):
                            temp[names[i]] = flux
                            steps_done += 1
                            progress.update(main_task, completed=(steps_done / total_steps) * 100)
                        result["ts_bin"]["wcda"] = temp

                    if data_km2a is not None:
                        temp = {}
                        km2a_outpre = os.path.join(outdir, "ts_bin_km2a")
                        for i, flux in enumerate(config_hu.tasks.ts_bin(model, data_km2a, outpre=km2a_outpre)):
                            temp[names[i]] = flux
                            steps_done += 1
                            progress.update(main_task, completed=(steps_done / total_steps) * 100)
                        result["ts_bin"]["km2a"] = temp

                    if not result["ts_bin"]: logger.warning("ts_bin task requested but no data loaded.")
                    progress.update(main_task, completed=100) # Ensure completion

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

    # --- Save Results ---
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
