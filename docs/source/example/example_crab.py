# %% [markdown]
# # Crab Region Analysis

# %%
import sys 


sys.path.append("/home/normal/code/uwr2")

import copy
import os 
 
import uwr
import numpy as np 
from autoray import numpy as anp 

import IPython
import matplotlib.pyplot as plt
import logging 
from IPython import display

# %% [markdown]
# ## data

# %% [markdown]
# #### load WCDA data

# %%
uwr.list_datasets()

# %%
# load dataset provided by uwr
#data_wcda=uwr.load("wcda_cod_20210305_20230731")
data_wcda=uwr.load("wcda_mk_20210305_20220930")
# set a name, which is useful for print and plot
data_wcda.name="wcda"

# load data with a circle selection
data_wcda.add_circle_sel(np.deg2rad(83.63),np.deg2rad(22.02),np.deg2rad(4))
data_wcda.set_iergest(np.arange(data_wcda.config_nergest)[1:])
data_wcda.device="cpu"
data_wcda.backend="torch"


# %%

edge_ra=data_wcda.edge_ra.cpu()
edge_dec=data_wcda.edge_dec.cpu()

h3d_on=data_wcda.hnd_on.cpu()
h3d_bk=data_wcda.hnd_bk.cpu()
print(h3d_on.shape)
print(h3d_bk.shape)

plt.figure()
uwr.vis.plot_space(anp.sum(h3d_on,axis=0),edge_ra[0],edge_ra[-1],edge_dec[0],edge_dec[-1])
print("this ")

plt.figure()
uwr.vis.plot_space(anp.sum(h3d_bk,axis=0),edge_ra[0],edge_ra[-1],edge_dec[0],edge_dec[-1])

# %% [markdown]
# #### the same for km2a data

# %%
data_km2a=uwr.load("km2a_20210720_20220930")
data_km2a.name="km2a"

data_km2a.add_circle_sel(np.deg2rad(83.63),np.deg2rad(22.02),np.deg2rad(4))
data_km2a.set_iergest(np.arange(data_km2a.config_nergest)[4:-2])
data_km2a.device="cpu"
data_km2a.backend="torch"


# %% [markdown]
# ## model definition

# %%
# crab sed
m_sed=uwr.logparabola(f0=uwr.variable("f0_crab",8.38,None,0),alpha=uwr.variable("alpha_crab",2.9),beta=uwr.variable("beta_crab",0.07,None,-1,1))

# crab morphologo
m_space=uwr.gaus(ra0=uwr.variable("ra0_crab",83.63,None,80,86),dec0=uwr.variable("dec0_crab",22.02,None,20,24),sigma=uwr.variable("sigma_crab",0.1))

model_crab=m_sed*m_space

model_crab.name="crab"

# halo source around crab
model_halo=uwr.powerecut()*uwr.gaus()
model_halo.name="halo"


# total model
model=model_crab+model_halo

model.epiv=10

#print(model.unit,"1/(TeV cm^2 s)")
uwr.display(model)

# %% [markdown]
# ## generate cost function

# %%

c1=uwr.cost_likelihood(model,data_wcda)
c2=uwr.cost_likelihood(model,data_km2a)
c=c1+c2
c



# %% [markdown]
# ## optimize with iminuit

# %%
# generate a minuit object  from cost function
m=uwr.fitter.get_minuit(c)
# initial value is important
m.values["f0"]=2.8
m.values["alpha"]=1.5
m.values["ra0"]=85.6
m.values["dec0"]=23.18
m.values["sigma"]=1

m.values["sigma_crab"]=0.1
m

# %%
# optimize the cost function
m.migrad()
from IPython.display import display 
display(m)

# %% [markdown]
# ## save

# %%
#set parameters with minuit object
uwr.vas_transfer(m,model)
#uwr.fitter.optimizer2model(m,model.vas)

model.save("result/crab.json")

# %%
model=uwr.load("result/crab.json")
