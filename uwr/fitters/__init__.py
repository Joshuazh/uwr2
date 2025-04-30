
from ._fitter import cost


from ._fitter import cost_chi2 
from ._fitter import cost_likelihood 
#from ._fitter import cost_empty

from ._fitter import fitter
#from ._fitter import point_calculator 
#from ._fitter import point_calculator
#from ._fitter import fit_f0
from .. import models
from iminuit import Minuit

import logging

logger=logging.getLogger(__name__)

  

def get_minuit(cost):
    return fitter.get_minuit(cost)

def get_minuits(model,data,c_class=None,epivs=None,**kw):
    return point_calculator.get_minuits(model,data,c_class=c_class,epivs=epivs,**kw)

def get_flux(model,data,name,c_class=None,**kw):
    return point_calculator.get_flux(model,data,name,c_class=c_class,**kw)


def vas_transfer(obj1,obj2):    
    if isinstance(obj1,Minuit) and isinstance(obj2,models._core_model.base_model):
        return fitter.optimizer2model(obj1,obj2)
    elif isinstance(obj2,Minuit) and isinstance(obj1,models._core_model.base_model):
        return fitter.optimizer2model(obj2,obj1)
    
    else:
        logger.error(f"input is wrong, {obj1} -> {obj2}")




__all__=['fitter',"cost","cost_chi2","fit_f0","cost_likelihood","vas_transfer","get_minuit"]    
