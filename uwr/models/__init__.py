
#from uwr.models.base_model import load, model_expr

from . import _core_model
from . import sed 
from . import space
from . import grb


from .base_variable import variable,variable_expr,variable_func
from .space import point,gaus,ellipse,disk,dust,template
from .sed import powerlaw,logparabola,powerecut

from ._core_model import load,base_model,model_expr,create

#create=base_model.create
def save(outfile,obj,**kw):
    obj.save(outfile,**kw)
