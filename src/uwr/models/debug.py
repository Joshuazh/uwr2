# -*- coding: utf-8 -*-
"""
Debugging and demonstration script for the UWR framework.

This script showcases a basic workflow using the UWR library,
including loading data, defining a physical model, setting up
a cost function, and performing optimization using iminuit.
It serves as a quick start guide or a debugging example for
analyzing gamma-ray astrophysics data with LHAASO.
"""

# %% [markdown]
# # For Beginners

# %% [markdown]
# ## About UWR
#
# UWR (Universal Wiser, or Universe Wiser) is a powerful software framework designed for gamma-ray astrophysics using LHAASO-WCDA and LHAASO-KM2A data. With UWR, you can easily and flexibly define, load, and save your physical models. The framework allows you to mask data freely, accelerate the analysis process through GPU support, and integrate seamlessly with other Python packages.

# %% [markdown]
# ## Installation
#
# In IHEP cluster:
#
# ```bash
#     $ source ~lasimu/env/uwr2
# ```
# Note: it may conflict with other environments ( environment envf.sh, for example) in some occasions.

# %% [markdown]
# ## Quick Start

# %% [markdown]
# *** Tips: some visualization only be valid after you run the scripts in jupyter notebook.***

# %% [markdown]
# import the required libraries

# %%

# Import necessary libraries
import uwr          # The main UWR framework library
import numpy as np  # For numerical operations
import IPython      # For display capabilities in interactive environments

# Get the display function from IPython for better output formatting
display = IPython.display.display

# %% [markdown]
# load WCDA data

# %%
# Load a predefined WCDA dataset from the UWR library
# The string identifier likely corresponds to a specific observation period or data cut.
data_wcda = uwr.load("wcda_mk_20210305_20220930")

# Assign a name to the dataset for easier identification in plots and logs
data_wcda.name = "wcda"

# Define a circular region of interest (ROI) for data selection
# Parameters: [RA (rad), Dec (rad), Radius (rad)]
circle = [np.deg2rad(83.63), np.deg2rad(22.02), np.deg2rad(4)]

# Apply the circular selection to the dataset
data_wcda.add_circle_sel(*circle)

# Apply an additional selection based on 'nhit' (number of hits) or energy range
# Get the available energy/nhit bins configuration
config_nergest = data_wcda.config_nergest
# Select all bins except the first one (index 0)
iergest_sel = np.arange(config_nergest)[1:]
# Apply the selection
data_wcda.set_iergest(iergest_sel)

# Display the dataset object, showing its properties and selected data
display(data_wcda)


# %% [markdown]
# model definition

# %%

# Define the physical model for the source (e.g., Crab Nebula)
# Combine a spectral model (LogParabola) with a spatial model (Ellipse)
# Alternative spatial model: uwr.gaus()
# model_crab=uwr.logparabola()*uwr.gaus()
model_crab = uwr.logparabola() * uwr.ellipse()

# Assign a name to the model
model_crab.name = "crab"

# Print the model's flux unit and pivot energy for reference
print("unit:", model_crab.unit, "1/(TeV cm^2 s)")
print("epiv:", model_crab.epiv, "TeV")

# Display the model object, showing its parameters and structure
display(model_crab)

# %% [markdown]
# generate cost function

# %%
# Create a likelihood cost function for fitting the model to the data
# Parameters: model, dataset, enable_psf (Point Spread Function convolution)
c = uwr.cost_likelihood(model_crab, data_wcda, enable_psf=False)


# %% [markdown]
# optimize with iminuit

# %%
# Generate an iminuit Minuit object from the cost function
# This prepares the optimization process
m = uwr.fitter.get_minuit(c)

# Display the Minuit object, showing parameters and their current states
display(m)


# %%
# Set initial values for the model parameters before optimization
# Good initial guesses are crucial for successful convergence.
m.values["f0"] = 82      # Normalization flux
m.values["alpha"] = 1.5  # Spectral index parameter
m.values["beta"] = 0.07   # Spectral curvature parameter
m.values["ra0"] = 85.6    # Right Ascension of the source center (degrees)
m.values["dec0"] = 23.18  # Declination of the source center (degrees)
# m.values["sigma"]=0.2  # Spatial parameter (e.g., Gaussian width), commented out

# Run the MIGRAD minimization algorithm from iminuit
# ncall specifies the maximum number of function calls
m.migrad(ncall=10000)

# %%
