from . import util 

from . import datasets 
from . import models 
from . import fitters
from . import responses
from . import visuals
from . import experimental
from . import test

from .models import variable,variable_expr,variable_func

v=variable

from .models import point,gaus,ellipse,disk,template,dust
from .models import powerlaw,logparabola,powerecut

from .fitters import fitter,cost_likelihood,cost_chi2 

from .visuals import vis 


import logging 
logger=logging.getLogger(__name__)
import os 

import json 

def list_datasets():
    return datasets.list_datasets()



def load(infile,**kw):
    '''
    read infile and return the object
    obj may be dataset, or model
    '''
    out=datasets.load(infile,**kw)
    if out is not None:
        return out
    
    if not os.path.exists(infile):
        return None
    
    if not os.path.isfile(infile):
        return None 
    

    with open(infile,"r") as f:
        config=json.load(f)
    
    out=models.create(config,**kw)
    if out is not None:
        return out 
    

    out=visuals.create(config,**kw)
    if out is not None:
        return out 

    if out is None:
        logger.error(f"can not load {infile} with {kw}")

    return out 
    

def save(outfile,obj,**kw):
    '''
    save obj to outfile,only model supported
    '''
    return obj.save(outfile,**kw)


try:
    from iminuit import Minuit 
except:
    pass 

def vas_transfer(obj1,obj2):
    
    if isinstance(obj1,models._core_model.base_model) and isinstance(obj2,models._core_model.base_model):
        return models._core_model.vas_transfer(obj1,obj2)
    
    
    elif isinstance(obj1,Minuit) and isinstance(obj2,models._core_model.base_model):
        return fitters.vas_transfer(obj1,obj2)
        #return fitters._fitter.fitter.optimizer2model(obj1,obj2)
    elif isinstance(obj2,Minuit) and isinstance(obj1,models._core_model.base_model):
        return fitters.vas_transfer(obj2,obj1)
        #return fitters._fitter.fitter.optimizer2model(obj2,obj1)
    
    logger.error("input is wrong")



def display(obj):
    '''
    display obj in the notebook
    '''
    from IPython.display import display as idisplay 
    if isinstance(obj,models._core_model.base_model):
        from .visuals.ipython import create_widget_from_model
        #from visuals.ipython import create_widget_from_model
        return idisplay(visuals.ipython.create_widget_from_model(obj))
    # elif isinstance(obj,datasets.dataset_grb):
    #     return idisplay(obj)
    else:
        return idisplay(obj)
        

#dataset_hu=dataset.dataset_hu
#__all__ = ["dateset","dataset_hu"]
#import dateset.dataset_hu as dataset_hu

__all__=["load","save","get_datasets","variable","point","gaus","ellipse","disk","powerlaw","logparabola","powerecut","fitter","fitter_f0","cost_likelihood","cost_chi2","datasets","models","fitters","visuals","util","responses"]

# #__all__.extend(datasets.__all__)
# __all__.extend(models.__all__)
# __all__.extend(fitters.__all__)
# __all__.extend(["datasets","models","fitters","visuals","util","responses"])

__doc__='''
a package for fitting and visualizing data
'''