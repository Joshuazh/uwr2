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

display=IPython.display

import uwr 


# %%
class gaus_custom(uwr.models.space.base):
    def flux(self,ras,decs,**kw):
        ra0,dec0,sigma=self._vas.get_values()

        ra0,dec0,sigma=map(np.deg2rad,[ra0,dec0,sigma])
        drs=uwr.util.umath.distance(ras,decs,ra0,dec0)
        factor_normal=1/(2*math.pi*sigma**2) #
        return np.exp(-drs**2/(2*sigma**2))*factor_normal
    
class powerlaw_custom(uwr.models.sed.base):
    def flux(self,tevs,**kw):
        f0,alpha=self._vas.get_values()

        epiv=self.epiv 
        unit=self.unit

        return (f0*unit)*(tevs/epiv)**(-alpha)
    


ra0=uwr.variable("ra0",1.5,1,2,1)
dec0=uwr.variable("dec0")
sigma1=uwr.variable("sigma1")
sigma2=uwr.variable("sigma2")
ratio=uwr.variable("ratio")

class variable_custom(uwr.models.variable_expr):
    def __call__(self):
        return 1-self.elements[0]()

ratio2=variable_custom(ratio)

model_space=ratio*gaus_custom(ra0,dec0,sigma1)+ratio2*gaus_custom(ra0,dec0,sigma2)


f0=uwr.variable("f0")
alpha=uwr.variable("alpha")

model_sed=powerlaw_custom(f0,alpha)

model=model_space*model_sed 




# %%
print(model.flux(tevs=1,ras=2,decs=3))
print(model)

print(uwr.datasets.get_datasets())

