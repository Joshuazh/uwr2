from .. import util 
from . import _core_model
import inspect


predefined_models=util.py.all_subclasses(_core_model.base_model)

predefined_models=list(filter(lambda x: not x.__name__.startswith('_'), predefined_models))

predefined_models=list(filter(lambda x: not x.__name__.endswith('base'), predefined_models))


predefined_models=list(filter(lambda x: not x.__name__.startswith('base'), predefined_models))

predefined_models = list(filter(lambda x: not inspect.isabstract(x), predefined_models))
