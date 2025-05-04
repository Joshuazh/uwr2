import os 

import json  

# 基础层：纯工具函数（无业务依赖）
from .util import constants, py

# 数据层：数据相关基础模块
from . import datasets
from . import interface
# 模型层：核心模型定义
from .models import (
    variable as v,
    variable_expr,
    variable_func,
    point,
    gaus,
    ellipse,
    disk,
    powerlaw,
    logparabola,
    powerecut
)

# 服务层：高级功能模块
from . import fitters
from . import responses
from . import visualizer


# 工具层：地理相关工具（最后导入）
#from .util import geo
from . import util 

# 模型子模块导入
from .models import (
    variable as v,
    variable_expr,
    variable_func,
    point,
    gaus,
    ellipse,
    disk,
    powerlaw,
    logparabola,
    powerecut
)

# 拟合器子模块导入
from .fitters import (
    fitter,
    cost_likelihood,
    cost_chi2
)

# 可视化子模块导入
#from .visualizer import vis


# 日志配置
import logging
logger = logging.getLogger(__name__)

# 初始化配置
def configure_logging(level=logging.INFO):
    """配置包级日志记录"""
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(level)

def list_datasets():
    return datasets.list_datasets()



def load(infile,**kw):
    '''
    read infile and return the object
    obj may be dataset, or model
    '''
    out=None 

    out=datasets.load(infile,**kw)
    if out is not None:
        return out
    

    if not os.path.exists(infile):
        return None
    
    if not os.path.isfile(infile):
        return None 
    
    if infile.endswith(".json"):
        with open(infile,"r") as f:
            config=json.load(f)
        
        out=models.create(config,**kw)
        if out is not None:
            return out 
    
        out=visualizer.create(config,**kw)
        if out is not None:
            return out 

    else:
        import pickle
        with open(infile,"rb") as f:
            try:
                out=pickle.load(f)
            except Exception as e:
                logger.error(f"load {infile} failed: {e}")
                return None
            
    return out 
    

def save(outfile,obj,**kw):
    '''
    save obj to outfile,only model supported
    '''
    if hasattr(obj,"save"):
        return obj.save(outfile,**kw)
    else:
        import pickle
        with open(outfile,"wb") as f:
            pickle.dump(obj,f)
        return outfile
    

# 依赖检查
try:
    from iminuit import Minuit
except ImportError as e:
    logger.error(f"Optional dependency missing: {e}. Some fitting features may be unavailable.")
    Minuit = None  # 显式设置为None便于后续检查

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
        from .visualizer.ipython import create_widget_from_model
        #from visuals.ipython import create_widget_from_model
        return idisplay(visualizer.ipython.create_widget_from_model(obj))
    # elif isinstance(obj,datasets.dataset_grb):
    #     return idisplay(obj)
    else:
        return idisplay(obj)
        
def plot(obj):
    from .visualizer import plot 
    plot(obj)


__all__ = [
    # 核心功能
    "load", "save", "get_datasets",
    
    # 模型
    "v", "variable_expr", "variable_func",
    "point", "gaus", "ellipse", "disk",
    "powerlaw", "logparabola", "powerecut",
    
    # 拟合
    "fitter", "cost_likelihood", "cost_chi2",
    
    # 可视化
    "visualizer",
    
    # 主要模块
    "datasets", "models", "fitters", 
    "visualizer", "util", "responses",
    "tests"
]

# #__all__.extend(datasets.__all__)
# __all__.extend(models.__all__)
# __all__.extend(fitters.__all__)
# __all__.extend(["datasets","models","fitters","visuals","util","responses"])

__doc__='''
a package for fitting and visualizing data
'''
