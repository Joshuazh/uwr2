#!/usr/bin/env python
# -*- coding: utf-8 -*-


import os
import copy 
import json
import logging
import math 

from rich.logging import RichHandler # Import RichHandler
import numpy as np
import matplotlib.pyplot as plt
import sys # For exit
import importlib # For dynamic loading - Keep for potential future use? Or remove? Let's keep for now.
import inspect   # For dynamic loading - Keep for potential future use? Or remove? Let's keep for now.
# import scipy.ndimage # Removed as smoothing is not implemented yet
import autoray
from autoray import numpy as anp

# Ensure matplotlib uses Agg backend for non-interactive plotting
import matplotlib
matplotlib.use('Agg')

from .. import models
from .. import visuals
from .. import datasets
from .. import fitters
from .. import responses # Import responses module
from .. import util


# Configure logging using RichHandler
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s", # Keep format simple for RichHandler
    datefmt="[%X]",       # Add timestamp format
    handlers=[RichHandler(rich_tracebacks=True)] # Use RichHandler
)
logger = logging.getLogger(__name__)


# --- Main Plotting Logic ---

import click

@click.command(name="draw")
@click.option('--infile', type=str, multiple=True, required=True,
              help='Path to one or more input JSON model files.')
@click.option('--outdir', type=str, required=True,
              help='Directory to save the output plots.')
@click.option('--data', type=str, default=None,
              help='Optional path to sky map data file (e.g., ROOT file for dataset_hu).')
@click.option('--ra', type=float, required=True,
              help='Right Ascension of source center in degrees')
@click.option('--dec', type=float, required=True,
              help='Declination of source center in degrees')
@click.option('--radius', type=float, required=True,
              help='Radius in degrees around the source center for data plots.')
@click.option('--alpha', type=float, default=0.003,
              help='Normalization factor (alpha) for significance and residual calculation (default: 0.003).')
@click.option('--verbose', type=click.Choice(['debug', 'info', 'warning', 'error']), default='info',
              help='Set the logging level for console output (default: info).')
@click.option('--logfile', type=str, default=None,
              help='Optional path to log file for saving logs.')
# def plot_cmd(infile, outdir, data, ra, dec, radius, alpha):
#     """Command line interface for plotting models."""
#     main(infile=infile, outdir=outdir, path_data=data,
#          ra_str=ra, dec_str=dec, radius=radius, alpha=alpha) # Pass ra/dec as strings


def draw_cmd(infile, outdir, data=None, ra=None, dec=None, radius=2.0, alpha=0.003, verbose='info', logfile=None):
    # Create output directory

    ra=ra/180*math.pi 
    dec=dec/180*math.pi
    radius=radius/180*math.pi
    
    ramin=ra-radius/math.cos(dec)
    ramax=ra+radius/math.cos(dec)
    decmin=dec-radius
    decmax=dec+radius

    if outdir[:-1]=="/":
        outdir=outdir[:-1]

    # Configure logging
    log_level = getattr(logging, verbose.upper())
    handlers = [RichHandler(rich_tracebacks=True)]
    
    if logfile:
        os.makedirs(os.path.dirname(logfile) or '.', exist_ok=True)
        file_handler = logging.FileHandler(logfile)
        file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
        handlers.append(file_handler)
    
    logging.basicConfig(
        level=log_level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=handlers
    )
    logger = logging.getLogger(__name__)

    os.makedirs(outdir, exist_ok=True)
    logger.info(f"Output directory: {os.path.abspath(outdir)}")
    if logfile:
        logger.info(f"Logging to file: {os.path.abspath(logfile)}")

    path_data=data

    # Load data if provided
    data = None
    if path_data: # Check if function was imported
        try:
            logger.info(f"Loading data from: {path_data}")
            # Use the imported 'load' function
            data=datasets.load(path_data)
            data.add_circle_sel(ra, dec, radius)    

            if data:
                logger.info("Data loaded successfully.")
            else:
                 logger.warning(f"load_dataset_func returned None for {path_data}. Check dataset path/name and config.")
                 data = None # Ensure it's None if loading failed

            # Check for necessary attributes/methods based on _data_hu.py
            # Removed speculative check for get_hnd_on etc. as we use properties now
            
            assert isinstance(data,datasets.data_hu), "Loaded data is not of type datasets.data_hu. Check dataset path/name and config."

        except Exception as e:
            logger.error(f"Failed to load data file {path_data}: {e}", exc_info=True)
            data = None # Ensure data plotting is skipped

    # Process each model file
    for model_file in infile:
        logger.info(f"Processing model file: {model_file}")

        with open(model_file, 'r') as f:
            model_config = json.load(f)

        # --- Use models.create to load model ---
        try:
            model = models.create(model_config)
            if not hasattr(model, 'name') or not model.name:
                    model.name = f"model_from_{os.path.basename(model_file)}"
            logger.info(f"Loaded model: {model.name} ({model.__class__.__name__})")
        except Exception as e:
                logger.error(f"Failed to create model using 'create' function from {model_file}: {e}", exc_info=True)
                continue
        # --- End Model Loading ---

        
        # --- Plot Model ---
        
        # Pass necessary info for saving plots of sum model elements
        # Pass data object to draw_model for SED plots if available
        plot_kwargs = {"outpre": outdir+"/model", "data": data}
        plot_kwargs["ramax"] = ramax
        plot_kwargs["ramin"] = ramin    
        plot_kwargs["decmax"] = decmax
        plot_kwargs["decmin"] = decmin
        
        # Use visuals.vis.draw_model which handles sum/sed_space internally
        logger.info(f"Plotting model: {model.name}")
        visuals.draw_model(model, **plot_kwargs)

        # --- Plot Data (if available) ---
        if data is not None:
            plot_kwargs={"outpre": outdir+"/"+data.name,"model":model,"alpha":alpha}##
            
            visuals.draw_data(data, **plot_kwargs)

                

    logger.info("Plotting script finished.")

# Ensure this block is at the top level (no indentation)
if __name__ == "__main__":
    # Use the click command entry point instead of calling main directly
    draw_cmd()
