# %% [markdown]
# # source definition

# %%
import sys 

sys.path.append("/home/normal/codes/gamma_source/uwr_2.1")

import copy
import os 
 
import uwr
import numpy as np 
import IPython
import matplotlib.pyplot as plt
import logging 
import IPython 

display=IPython.display.display

import uwr 


# %%
class gaus_custom(uwr.models.space.base):
    def flux(self,ras,decs,**kw):

        ra0,dec0,sigma=self.parameters

        ra0,dec0,sigma=map(np.deg2rad,[ra0,dec0,sigma])
        
        drs=uwr.util.umath.distance(ras,decs,ra0,dec0)
        factor_normal=1/(2*math.pi*sigma**2) #
        return np.exp(-drs**2/(2*sigma**2))*factor_normal
    
class powerlaw_custom(uwr.models.sed.base):
    def flux(self,tevs,**kw):
        f0,alpha=self.parameters

        epiv=self.epiv 
        unit=self.unit

        return (f0*unit)*(tevs/epiv)**(-alpha)
    


ra0=uwr.variable("ra0",83,)
dec0=uwr.variable("dec0",22)
sigma1=uwr.variable("sigma1",0.5)
sigma2=uwr.variable("sigma2",1)
ratio=uwr.variable("ratio",1)

class variable_custom(uwr.models.variable_expr):
    def __call__(self):
        return np.asanyarray([1-self._elements[0]()])

ratio2=variable_custom(ratio)

model_space=ratio*gaus_custom(ra0,dec0,sigma1)+ratio2*gaus_custom(ra0,dec0,sigma2)


f0=uwr.variable("f0",10)
alpha=uwr.variable("alpha",2)

model_sed=powerlaw_custom(f0,alpha)

model=model_space*model_sed 

print(model.parameters)

# %%
print(model.flux(tevs=1,ras=2,decs=3))
print(model)







# load dataset provided by uwr
data_wcda=uwr.load("wcda_mk_20210305_20220930")
# set a name, which is useful for print and plot
data_wcda.name="wcda"

# load data with a circle selection
data_wcda.load([np.deg2rad(83.63),np.deg2rad(22.02),np.deg2rad(4)])
# an extra nhit selection
select=data_wcda.selector(iergest_sel=np.arange(len(data_wcda.config_edge_ergest)-1)[1:])

data_wcda=data_wcda.copy(select)
data_wcda

c=uwr.cost_likelihood(model,data_wcda)
m=uwr.fitter.get_minuit(c)

print(m)


m.migrad()

display(m)