

import numpy as np 
import scipy  


cp=None 
cscipy=None 

jax=None 
jnp=None
jscipy=None

class _xp(object):


    @staticmethod
    def get_array_module(arr):
        return np 

    @staticmethod
    def get_array_scipy_module(arr):
        return scipy 
    
    @staticmethod
    def asnumpy(arr):
        return arr 

    @staticmethod
    def asanynumpy(arr):
        return arr 


    @staticmethod
    def ascupy(arr):
        raise ImportError("Cupy is not installed")

    @staticmethod
    def asanycupy(arr):
        raise ImportError("Cupy is not installed")

    @staticmethod
    def asjnp(arr):
        raise ImportError("Jax is not installed")

    @staticmethod
    def is_contain_cp(*arr):
        return False



class _xp_cp(object):
    '''
    in this case, cp is not None
    '''
    @staticmethod
    def get_array_module(arr):
        if isinstance(arr,cp.ndarray):
            return cp
        else:
            return np 
        
    @staticmethod
    def get_array_scipy_module(arr):
        if isinstance(arr,cp.ndarray):
            return cscipy
        else:
            return scipy
        
    @staticmethod
    def asnumpy(arr):
        if isinstance(arr,cp.ndarray):
            return cp.asnumpy(arr)
        else:
            return arr

    @staticmethod
    def asanynumpy(arr):
        if isinstance(arr,list):
            return list(map(_xp_cp.asanynumpy,arr))
        else:
            return _xp_cp.asnumpy(arr)
        

    @staticmethod
    def ascupy(arr):
        if not isinstance(arr,cp.ndarray):
        #if isinstance(arr,np.ndarray):
            return cp.asarray(arr)
        else:
            return arr 
    
    @staticmethod
    def asanycupy(arr):
        if isinstance(arr,list):
            return list(map(_xp_cp.asanycupy,arr))
        else:
            return _xp_cp.ascupy(arr)
        
        
    @staticmethod
    def asjnp(arr):
        raise ImportError("Jax is not installed")

    @staticmethod
    def is_contain_cp(*arr):
        return any([isinstance(a,cp.ndarray) for a in arr])


_is_jax_install=False
try:       
    import os 
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"
    import jax 
    import jax.numpy as jnp 
    import jax.scipy as jscipy

    _is_jax_install=True
except:
    pass 



_is_cp_install=False 
try:
    import cupy as cp 
    import cupyx.scipy as cscipy 

    _is_cp_install=True

except:
    pass 


if _is_cp_install:
    _tool=_xp_cp
else:
    _tool=_xp

get_array_module=_tool.get_array_module
get_array_scipy_module=_tool.get_array_scipy_module
asnumpy=_tool.asnumpy
ascupy=_tool.ascupy
asjnp=_tool.asjnp
is_contain_cp=_tool.is_contain_cp

