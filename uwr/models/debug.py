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
import sys 

sys.path.append("/home/normal/code/uwr2") # not needed if you use uwr in ihep cluster

import uwr
import numpy as np 
import IPython
import matplotlib.pyplot as plt
import IPython
display=IPython.display.display

# %% [markdown]
# load WCDA data

# %%
# load dataset provided by uwr
data_wcda=uwr.load("wcda_mk_20210305_20220930")
# set a name, which is useful for print and plot
data_wcda.name="wcda"

# load data with a circle selection
circle=[np.deg2rad(83.63),np.deg2rad(22.02),np.deg2rad(4)]
data_wcda.add_circle_sel(*circle)

# an extra nhit selection
iergest_sel=np.arange(data_wcda.config_nergest)[1:]
data_wcda.set_iergest(iergest_sel)

data_wcda


# %% [markdown]
# model definition

# %%

#model_crab=uwr.logparabola()*uwr.gaus()
model_crab=uwr.logparabola()*uwr.ellipse()
model_crab.name="crab"

print("unit:",model_crab.unit,"1/(TeV cm^2 s)")
print("epiv:",model_crab.epiv,"TeV")
model_crab

# %% [markdown]
# generate cost function

# %%
c=uwr.cost_likelihood(model_crab,data_wcda,enable_psf=False)


# %% [markdown]
# optimize with iminuit

# %%
# generate a minuit object  from cost function
m=uwr.fitter.get_minuit(c)
m  


# %%
# initial value is important
m.values["f0"]=82
m.values["alpha"]=1.5
m.values["beta"]=0.07
m.values["ra0"]=85.6
m.values["dec0"]=23.18
#m.values["sigma"]=0.2

# optimize the cost function
m.migrad(ncall=10000)

# %%



