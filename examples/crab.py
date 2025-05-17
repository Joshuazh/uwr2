# %% [markdown]
# # Crab Region Analysis

# %%
import sys 


import copy
import os 
 
import uwr
import numpy as np 
from autoray import numpy as anp 

import IPython
import matplotlib.pyplot as plt
import logging 
from IPython import display

outdir=os.path.dirname(__file__)+"/result/"+os.path.basename(__file__)[:-3]
if not os.path.exists(outdir):
    os.makedirs(outdir)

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
data_wcda


# %%

edge_ra=data_wcda.edge_ra.cpu()
edge_dec=data_wcda.edge_dec.cpu()

h3d_on=data_wcda.hnd_on.cpu()
h3d_bk=data_wcda.hnd_bk.cpu()
print(h3d_on.shape)
print(h3d_bk.shape)

extent=edge_ra[0],edge_ra[-1],edge_dec[0],edge_dec[-1]
plt.figure()
uwr.visualizer.vis.plot_space(anp.sum(h3d_on,axis=0),extent=extent)
plt.savefig(outdir+"/wcda_on.png")
plt.clf()

plt.figure()
uwr.visualizer.vis.plot_space(anp.sum(h3d_bk,axis=0),extent=extent)
plt.savefig(outdir+"/wcda_bk.png")
plt.clf()

# %% [markdown]
# #### the same for km2a data

# %%
data_km2a=uwr.load("km2a_20210720_20220930")
data_km2a.name="km2a"

data_km2a.add_circle_sel(np.deg2rad(83.63),np.deg2rad(22.02),np.deg2rad(4))
data_km2a.set_iergest(np.arange(data_km2a.config_nergest)[4:-2])
data_km2a


# %% [markdown]
# ## model definition

# %%
# crab sed
m_sed=uwr.logparabola(f0=uwr.variable("f0_crab",8.38,None,0),alpha=uwr.variable("alpha_crab",2.9),beta=uwr.variable("beta_crab",0.07,None,-1,1))

# crab morphologo
m_space=uwr.gaus(ra0=uwr.variable("ra0_crab",83.63,None,80,86),dec0=uwr.variable("dec0_crab",22.02,None,20,24),sigma=uwr.variable("sigma_crab",0.1))

model_crab=m_sed*m_space

model_crab.name="crab"
model_crab.epiv=10 

# halo source around crab
model_halo=uwr.powerecut()*uwr.gaus()
model_halo.name="halo"
model_halo.epiv=10 

# total model
model=model_crab+model_halo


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
with open(outdir+"/iminuit.html","w") as f:
    f.write(m._repr_html_())

# %% [markdown]
# ## save

# %%
#set parameters with minuit object
uwr.vas_transfer(m,model)
uwr.vas_transfer(model,model_crab)
uwr.vas_transfer(model,model_halo)

uwr.save(outdir+"/crab_region.json",model)
uwr.save(outdir+"/crab.json",model_crab)
uwr.save(outdir+"/halo.json",model_halo)
del model,model_crab,model_halo




# %%
model=uwr.load(outdir+"/crab_region.json")
model_crab=uwr.load(outdir+"/crab.json")
model_halo=uwr.load(outdir+"/halo.json")


# %%
tool=uwr.routine.fit_routine.point_calculator(model_crab,data_wcda,name_f0="f0_crab",model_other=model_halo)
tevs,fs,fserr=tool()
ps_crab_wcda=uwr.visualizer.points("wcda",tevs,fs,fserr)

tool=uwr.routine.fit_routine.point_calculator(model_crab,data_km2a,name_f0="f0_crab",model_other=model_halo)
tevs,fs,fserr=tool()
ps_crab_km2a=uwr.visualizer.points("km2a",tevs,fs,fserr)



# %% [markdown]
# ## visual 
# 

# %%
sed_crab=uwr.visualizer.vis.get_sed(model_crab)
sed_crab.name="this work"

tev_min=1
tev_max=1000
tev_power=2



sed_crab.plot(tev_min=tev_min,tev_max=tev_max,tev_power=tev_power)
sed_crab.plot_band(tev_min=tev_min,tev_max=tev_max,tev_power=tev_power)



sed_science=uwr.visualizer.log10parabola("science paper",values={"epiv":10,"f0":8.2e-14,"alpha":2.9,"beta":0.19},errors={"f0":0.2e-14,"alpha":0.01,"beta":0.02})
sed_science.plot(tev_min=tev_min,tev_max=tev_max,tev_power=tev_power)
sed_science.plot_band(tev_min=tev_min,tev_max=tev_max,tev_power=tev_power)



ps_crab_wcda.plot(tev_power=tev_power)
ps_crab_km2a.plot(tev_power=tev_power)

plt.legend()
plt.savefig(outdir+"/sed_crab.png")


plt.figure()

# (sed_science/sed_crab).plot(tev_min=tev_min,tev_max=tev_max,tev_power=0)
# (sed_science/sed_crab).plot_band(tev_min=tev_min,tev_max=tev_max,tev_power=0)

(sed_crab/sed_science-1).plot(tev_min=tev_min,tev_max=tev_max,tev_power=0)
(sed_crab/sed_science-1).plot_band(tev_min=tev_min,tev_max=tev_max,tev_power=0)
plt.legend()

plt.semilogx()
plt.yscale("linear")
plt.grid(which="both",axis="both",ls="--")

plt.ylabel("relative difference")
plt.xlabel(r"$E$ [TeV]")
plt.savefig(outdir+"/sed_crab_diff.png")

# %%



