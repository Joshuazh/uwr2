
from abc import ABC,abstractmethod
import functools

import inspect
 
from typing import Any 

import functools
import copy
import numpy as np

import math
import json



from .. import util 

import logging 
logger=logging.getLogger(__name__)


def _describe_impl_inspect(callable):
    try:
        signature = inspect.signature(callable)
    except ValueError:  # raised when used on built-in function
        return []

    r = []
    for name, par in signature.parameters.items():
        # stop when variable number of arguments is encountered
        if par.kind is inspect.Parameter.VAR_POSITIONAL:
            break
        # stop when keyword argument is encountered
        if par.kind is inspect.Parameter.VAR_KEYWORD:
            break

        r.append(name)
        #r[name] = _get_limit(par.annotation)
    return r


class variable_base(object):


    # @staticmethod
    # def check_type(fun):
    #     def wrapper(self,other):
    #         if hasattr(other,"__float__"):
    #             other=variable_const(other)

    #         if not isinstance(other,variable_base):
    #             return  NotImplemented
            
    #         return fun(self,other)
    #     return wrapper
    

    def __add__(self,other):
        return variable_sum(self,other)
        #return variable_exp("add",self,other)


    def __radd__(self,other):
        return variable_sum(self,other)
        #return variable_exp("add",self,other)
    

    def __sub__(self,other):
        return variable_sub(self,other)
        #return variable_exp("sub",self,other)
    

    def __mul__(self,other):
        return variable_mul(self,other)
        #return variable_exp("mul",self,other)
    

    def __rmul__(self,other):
        return self.__mul__(other) 
    

    def __truediv__(self,other):
        return variable_truediv(self,other)
        #return variable_exp("truediv",self,other)
    

    def __pow__(self,other):
        return variable_pow(self,other)
        
    def __repr__(self) -> str:
        return self._name

    
    @property
    def name(self):
        return self._name 

    @name.setter
    def name(self,value):
        self._name=value
    

        
    @property
    def low(self):
        return self._low 
    @low.setter
    def low(self,value):
        self._low=value 
    @property
    def up(self):
        return self._up
    @up.setter
    def up(self,value):
        self._up=value 

    @property
    def error(self):
        return self._error
    @error.setter
    def error(self,value):
        self._error=value


    
    def __call__(self):
        return NotImplemented
    

class variable(variable_base):
    
    def __init__(self,name,value=1,error=None,low=-np.inf,up=np.inf,**kw) -> None:
        self.name=name 

        # if value is None:
        #     value=0
        # self._value=float(value)
        self._value=value 
        self._error=error

        if low is None:
            low=-np.inf 
        if up is None :
            up=np.inf 

        self._low=low 
        self._up=up 
        
        self.kw={
            "fixed":False,
        }
        self.kw.update(**kw)
        
        # for key,value in kw.items():
        #     setattr(self,key,value)
        #self.fixed=False 

    # def __float__(self):
    #     return self.__call__()
    
    @property
    def value(self):
        return self._value
    
    @value.setter
    def value(self,value):
        self._value=value
  
    def get_json(self):
        re={
            "__class__.__name__":self.__class__.__name__,
            "name":self.name,
            "value":self.value,
            "error":self.error,
            "low":self.low,
            "up":self.up,
            "kw":self.kw
            
        }
        return re

    @classmethod
    def create_from_json(cls,kw):
        name=kw.pop("name")
        value=kw.pop("value")
        error=kw.pop("error")
        low=kw.pop("low")
        up=kw.pop("up")
        kw_other=kw.pop("kw")
        return cls(name,value,error,low,up,**kw_other)
    
    def __call__(self):
        return self.value 
    



class variable_expr(variable_base):
    @staticmethod
    def _get_unique(va):#variable
        '''
        useful for variable_expr
        '''
        def flatten(va):
            if isinstance(va,variable):
                return [va] 
            elif isinstance(va,variable_expr):
                re=[]
                for item in va._elements:
                    re.extend(flatten(item))
                return re 
            else:
                return []
                #raise Exception(f"parse variables  failed {va}")
        
        
        elements_temp=sum([flatten(item) for item in va],start=[])
        out=[]
        names=[]
        for item in elements_temp:
            if item.name in names:
                continue

            names.append(item.name)
            out.append(item)

        #below will make a copy, so it's not right
        #set_temp={item.name:item for item in elements_temp}
        #out=list(set_temp.values())
        return out 


    def __init__(self,*vas,**kw) -> None:
        vas=copy.deepcopy(vas)

        self._elements_output=vas 
        self._elements=self._get_unique(vas)
        #self._input=[item.value for item in self._elements]
        #self._output=None 
        kw=kw.copy()
        self._keys=kw.keys()
        for key,value in kw.items():
            setattr(self,key,value)


        self._map={item.name:item for item in self._elements}

    def get_names(self):
        return [item.name for item in self._elements]
        
    def set_names(self,values):
        for i in range(len(self._elements)):
            self._elements[i].name=values[i]

        self._map={item.name:item for item in self._elements}
        

    def get_input(self):
        return [item.value for item in self._elements]
        #return self._input 
    
    def get_input_error(self):
        return [item.error for item in self._elements]
    

    def set_input(self,values):
        for i,item in enumerate(self._elements):
            item.value=values[i]

        #self._input=np.asanyarray(values )

    def get_output(self):
        return self.__call__()

    def get_output_error(self):
        input=self.get_input()
        error=self.get_input_error()
        error=list(0 if item is None else item for item in error)
        out_err=[]
        vas_tmp=copy.deepcopy(self)
        for i in range(len(input)):

            temp=input.copy()
            temp[i]+=error[i]
            vas_tmp.set_input(temp)
            out1=vas_tmp.get_output()

            temp=input.copy()
            temp[i]-=error[i]
            vas_tmp.set_input(temp)
            out2=vas_tmp.get_output()
 
            # out1=list(0 if item is None else item for item in out1)
            # out2=list(0 if item is None else item for item in out2)
            out_err.append((np.array(out1)-np.array(out2))/2)

            # self.set_input(temp)
            # out1=self.get_output()

            # temp=input.copy()
            # temp[i]-=error[i]
            # self.set_input(temp)
            # out2=self.get_output()

            # out_err.append(np.abs(out1-out2)/2)
        out_err=np.stack(out_err,axis=-1)
        
        out_err=np.sqrt(np.sum(out_err**2,axis=-1))
        return [item for item in out_err]
         
    def __getitem__(self,key):
        return self._map[key]
    
    def __call__(self):
        
        output=[]
        for item in self._elements_output:
            if isinstance(item,variable_arithmetic):
                output.append(item())
            elif isinstance(item,variable_expr):
                output.extend(item())
            else:
                output.append(item())
        

        #output=np.asanyarray(output)

        return output

    def __deepcopy__(self,memo):
        kw={key:getattr(self,key) for key in self._keys}
        return self.__class__(*self._elements_output,**kw)
        
    
    def __or__(self,other):
        return variable_expr(self,other)
    
    def __ior__(self,other):
        return variable_expr(self,other)
    
    def get_json(self):
        re={
            "__class__.__name__":self.__class__.__name__,
            "elements":[],
            }
        for ele in self._elements_output:
            if isinstance(ele,variable_base):
                re["elements"].append(ele.get_json())
            else:
                re["elements"].append(ele)
            #re["elements"].append(ele.get_json())
        
        return re
    
    @classmethod
    def create_from_json(cls,info):
        elements=info["elements"]
        models=[]
        for info in elements:
            classname=info.pop("__class__.__name__")
            for item in util.py.all_subclasses(variable_base):
                if item.__name__==classname:
                    models.append(item.create_from_json(info))
                    #models.append(item(**info))
                    break;

        return cls(*models)
    

    def __repr__(self):
        return "<"+self.__class__.__name__[9:]+"("+",".join([item.name for item in self._elements])+")>"
    
    @property
    def name(self):
        return repr(self)


class variable_func(variable_expr):
    # @staticmethod
    # def create_va(*vas):
    #     def decorate(func):
    #         @functools.wraps(func)
    #         def wraper():
    #             if len(vas)==0:
    #                 if any([not isinstance(item,variable_base) for item in vas]):
    #                     raise NotImplementedError(f"only variable_base is supported, input is {vas}")
    #             else:
    #                 names=_describe_impl_inspect(func)
    #                 vas=[variable(name) for name in names]

    #             return variable_func(*vas,func=func)
    #         return wraper()
    #     return decorate            
            

    def __init__(self,*vas,func) -> None:
        super().__init__(*vas,func=func)
                
    def __call__(self):
        return np.asanyarray(self.func(*[item() for item in self._elements])).reshape(-1)
    
    @property
    def name(self):
        #return self.func.__name__+"_".join(item.name for item in self._elements)
        return "<"+self.func.name+"("+",".join([item.name for item in self._elements])+")>"
    

class variable_arithmetic(variable_expr):
    r'''
    return single value
    '''
    # def __init__(self,*vas,**kw):
    #     super().__init__(*vas,**kw)

        # temp=self._elements
        # self._elements_const=list(filter(lambda x:not isinstance(x,variable_base),temp))
        # self._elements=list(filter(lambda x:isinstance(x,variable_base),temp))
        

# class variable_const(variable_arithmetic):
#     def __init__(self,const) -> None:
#         self.const=float(const)
#         self._name=str(self.const)
#     def __call__(self):
#         return self.const
    
#     def get_json(self):
#         return {"const":self.const}
    
#     @classmethod
#     def create_from_json(cls,info):
#         return cls(**info)
    

class variable_sum(variable_arithmetic):
    
    def __call__(self):
        return sum(item() if isinstance(item,variable_base) else item for item in self._elements_output)
        #return sum(temp)
        #return sum(item() for item in self._elements_output)+sum(self._elements_const)

    
class variable_sub(variable_arithmetic):

    def __call__(self):
        op1=self._elements_output[0]() if isinstance(self._elements_output[0],variable_base) else self._elements_output[0]
        op2=self._elements_output[1]() if isinstance(self._elements_output[1],variable_base) else self._elements_output[1]
        return op1-op2
        #return self._elements_output[0]()-self._elements_output[1]()
    
class  variable_mul(variable_arithmetic):
    def __call__(self):
        return math.prod(item() if isinstance(item,variable_base) else item for item in self._elements_output)
        
class variable_truediv(variable_arithmetic):
    def __call__(self):
        op1=self._elements_output[0]() if isinstance(self._elements[0],variable_base) else self._elements_output[0]
        op2=self._elements_output[1]() if isinstance(self._elements[1],variable_base) else self._elements_output[1]
        return op1/op2
        #return self._elements[0]()/self._elements[1]()
    
class variable_pow(variable_arithmetic):
        
        
    def __call__(self):
        op1=self._elements_output[0]() if isinstance(self._elements[0],variable_base) else self._elements_output[0]
        op2=self._elements_output[1]() if isinstance(self._elements[1],variable_base) else self._elements_output[1]
        return op1**op2
        #return self._elements[0]()**(self._elements[1]())
    


__doc__='''
base, independent to data
'''


# __all__=["variable","variable_expr"]
# #__all__.extend["model_and","base_model"]


# __all__.extend(["load"])