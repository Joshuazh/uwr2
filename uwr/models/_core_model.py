
from abc import ABC,abstractmethod

from typing import Any 

import functools
import copy
import numpy as np

import os


import math
import json


#from ..config import myconfig
from .. import util 
from . import base_variable

import logging 
logger=logging.getLogger(__name__)



class _base_model(json.JSONDecodeError):
    '''
    base class for  models
    '''

    def __init__(self) -> None:
        
        self._flux=None
        self._flux_inte=None 

        #self._parameters=None 


    def get_center(self):
        return None,None
    
    @property
    def vas(self):
        return copy.deepcopy(self._vas)
    @vas.setter
    def vas(self,value):
        self._vas=copy.deepcopy(value)
    
    @property
    def parameters(self):
        '''alias of vas set and get'''
        return self._vas.get_input()
    
    @parameters.setter
    def parameters(self,values):
        return self._vas.set_input(values)
    
    
    @property
    def _cache_parameters(self):
        r'''another implement of parameters, cache the parameters and result
        used for speedup in no-grad backend
        note: torch is a grad-provided backend'''
        return self._vas.get_input()
    
    @_cache_parameters.setter
    def _cache_parameters(self,values):
        r'''value: ndarray'''
        temp=self._vas.get_input()
        if all(item1==item2 for item1,item2 in zip(temp,values)):
            # for sppedup, cosidering the migrad algorithm
            return  
        else:
            self._vas.set_input(values)
            #self._parameters=values 
            self._cachedv_flux=None 
            
            # make sure elements refreshed cache
            for i in range(len(self._elements)):
                self._elements[i].parameters=self._elements[i]._vas.get_input()


    @abstractmethod
    def flux(self,*args,**kw):
        '''
        tevs: flux of every energy bin, unit: 1/TeV/cm^2/s
        '''
        paras=self.paramters
        logger.error("flux not implemented  {self}")
        raise NotImplementedError
        return NotImplemented
        

    def _cache_flux(self,**kw):
        '''return not copy'''
        if self._cachedv_flux is None:
            self._cachedv_flux=self._cache_flux(**kw)
        
        return self._cachedv_flux
        
           
    def __repr__(self) -> str:
        
        return f"<{self.name} ({repr(self._vas)})>"
        
    



class base_model(_base_model):

    def __init__(self,*variables,**kw) -> None:
        ''' variables is position sensitive'''

        # _config={"_parameters_input":None}.update(kw) #only manage keyword in shared_kw
        # self._config=_config
        # print(self._config)

        super().__init__()

        
        #only top model has below 2 attributes
        self._name=None
        self._vas=base_variable.variable_expr(*variables)
        
        for key,value in kw.items():
            setattr(self,key,value)

        self._keys=list(kw.keys()) # used for visualization
        

    def __deepcopy__(self,memo):
        kw={key:getattr(self,key) for key in self._keys}
        obj=self.__class__(*self._vas._elements_output,**kw)
        obj._name=self._name 
        return obj 
    

    @classmethod
    def create(cls):
        return NotImplemented
    
    # @property
    # def parameters(self):
    #     return self._vas.get_input()
    
    # @parameters.setter
    # def parameters(self,values):
    #     self._vas.set_input(values)
    #     self._vas.get_output()

    
    @property
    def name(self):
        if self._name is not None:
            return self._name 
        else:
            return self.__class__.__name__
        
    @name.setter
    def name(self,value):
        self._name=value

    def __radd__(self,other):
        return self.__add__(other)
        
    def __add__(self,other):
        if other ==0:
            return model_sum(self)
            
        if not isinstance(other,base_model):
            return  NotImplemented

        return model_sum(self,other)

    def __sub__(self,other):
        if not isinstance(other,base_model):
            return  NotImplemented
        return model_sum(self,model_scale(other,scale=-1))

        
    def __mul__(self,other):
        if hasattr(other,"__float__"):
            other=base_variable.variable_const(other)

        if isinstance(other,base_model):
            out=sed_space.create(self,other)
            if out is None:
                out=model_mul(self,other)
            return out 

        elif isinstance(other,base_variable.variable_base):
            return model_scale(self,other)

        else:
            return NotImplemented

    def __rmul__(self,other):
        return self.__mul__(other)
    
    
    def get_json(self):
        '''model to json'''
        re={
            "__class__.__name__":self.__class__.__name__,
            
            "name":self._name,
            "vas":self._vas.get_json(),
            "_kw":{key:getattr(self,key) for key in self._keys}
        }
        return re


    
    @classmethod
    def create_from_json(cls,info):
        ''' json to model'''
        vas=base_variable.variable_expr.create_from_json(info["vas"])
        variables=vas._elements
        kw=info["_kw"]
        obj=cls(*variables,**kw)
        obj.name=info["name"]
        return obj 
    
    def save(self,outfile):
        ''' save model to disk'''
        outfile=os.path.abspath(outfile)
        outdir=os.path.dirname(outfile)
        if not os.path.exists(outdir):
            os.makedirs(outdir)
            
        info=self.get_json()
        info_disk={
            "header":"model",
            "info":info
                   }
        with open(outfile,"w") as f:
            json.dump(info_disk,f,indent=4)


# _sources_registered=[]
# def register(cls):
#     _sources_registered.append({"name":cls.__name__,"__class__":cls})

def create(content,*args,**kw):
    ''' read model from disk'''

    if content["header"]!="model":
        return None
    
    info_model=content["info"]
    classname=info_model["__class__.__name__"]
    models=util.py.all_subclasses(base_model)
    for item in models:
        if item.__name__==classname:
            return item.create_from_json(info_model)
        
    return None


def load(infile,*args,**kw):
    with open(infile) as f:
        content=json.load(f)
    return create(content,*args,**kw)




def vas_transfer(model1,model2):
    v1=model1._vas#view
    v2=model2._vas#view
    names1=v1.get_names()
    names2=v2.get_names()

    names1=set(v1.get_names())
    names2=set(v2.get_names())
    if names1!=names2:
        logger.debug(f"variable not the same: {names1} vs {names2}")
    
    names=names1 & names2

    for name in names:
        v2[name].value=v1[name].value
        v2[name].up=v1[name].up
        v2[name].low=v1[name].low 
        v2[name].error=v1[name].error 



# class model_const(base_model):
#     def __init__(self,const=None,**kw) -> None:
#         if const is None:
#             const=variable("const",1)
#         super().__init__(const,**kw)
    
#     def flux(self,**kw):
#         c,=self._vas.get_output()
#         return c


class model_expr(base_model):
    
    def __setattr__(self,__name:str,__value:Any)->None:

        def set_v_through_k(eles,key,value):
            for ele in eles:
                if isinstance(ele,base_model):
                    object.__setattr__(ele,key,value)
                    #setattr(ele,key,value)
                elif isinstance(ele,model_expr):
                    set_v_through_k(object.__getattribute__(self,"_elements"),key,value)
                else:
                    raise Exception(f"inner error, only model and model_expr are allowed, meet {ele}")

        if hasattr(self,"_keys"):
            if __name in object.__getattribute__(self,"_keys"):
                return set_v_through_k(object.__getattribute__(self,"_elements"),__name,__value)
            
        return object.__setattr__(self,__name,__value)
        
        # try:
        #     object.__getattribute__(self,"_keys")
        # except AttributeError:
        #     object.__setattr__(self,__name,__value)
            
        # if __name in object.__getattribute__(self,"_keys"):
        #     return set_v_through_k(object.__getattribute__(self,"_elements"),__name,__value)
        # else:
        #     return object.__setattr__(self,__name,__value)
        
                
        # if hasattr(self,"_elements"):
        #     for ele in object.__getattribute__(self,"_elements"):
        #         if __name in ele._keys:
        #             setattr(ele,__name,__value)

        # return object.__setattr__(self,__name,__value)
    
    def __getattribute__(self,__name:str)->Any:# usual attribute access
        
        def get_v_from_k(eles,key):
            vs={}
            for ele in eles:
                v=None
                if isinstance(ele,base_model):
                    try:
                        v=object.__getattribute__(ele,key) 
                    except AttributeError:
                        v=None
                    #vs.append(object.__getattribute__(ele,key))
                elif isinstance(ele,model_expr):
                    v=get_v_from_k(object.__getattribute__(ele,"_elements"),key)
                    #v=(get_v_from_k(ele._elements,key))    
                else:
                    raise Exception(f"inner error, only model and model_expr are allowed, meet {ele}")
                vs[object.__getattribute__(ele,"_name")]=v
                #vs[ele.name]=v 
            return vs
        
        try:
            object.__getattribute__(self,"_keys")
        except AttributeError:
            return object.__getattribute__(self,__name)
        
        if __name in object.__getattribute__(self,"_keys"):
            return get_v_from_k(object.__getattribute__(self,"_elements"),__name)
        else:
            return object.__getattribute__(self,__name)
        
    

    @property
    def vas(self):
        return copy.deepcopy(self._vas)
    @vas.setter
    def vas(self,value):
        self._vas=copy.deepcopy(value)

        def fresh_element(model):
            for i in range(len(model._elements)):
                model._elements[i]._vas=model._vas._elements_output[i]
                if isinstance(model._elements[i],model_expr):
                    fresh_element(model._elements[i])

        fresh_element(self)
        
    @property
    def elements(self):
        return [copy.deepcopy(item) for item in self._elements]
    
    def __init__(self,*models,**kw):
        _base_model.__init__(self)

        self._name=None 
        #super().__init__(**kw)

        models=list(copy.deepcopy(models))
        self._elements=models
        vas=base_variable.variable_expr(*[item._vas for item in models])
        self.vas=vas 
        self._keys=list(kw.keys())
        #self._keys=sum([item._keys for item in self._elements],[])
        
    @property
    def elements(self):
        return copy.deepcopy(self._elements)

    @property
    def parameters(self):
        '''alias of vas set and get'''
        return self._vas.get_input()
    
    @parameters.setter
    def parameters(self,values):
        return self._vas.set_input(values)
        
        
    @property
    def _cache_parameters(self):
        r'''another implement of parameters, cache the parameters and result
        used for speedup in no-grad backend
        note: torch is a grad-provided backend'''
        return self._vas.get_input()
    
    @_cache_parameters.setter
    def _cache_parameters(self,values):
        r'''value: ndarray'''
        #values=np.asarray(values)
        temp=self._vas.get_input()
        if all(item1==item2 for item1,item2 in zip(temp,values)):
            # for sppedup, cosidering the migrad algorithm
            return  
        else:
            self._vas.set_input(values)
            #self._parameters=values 
            self._flux=None 
            self._flux_inte=None 

            for i in range(len(self._elements)):
                self._elements[i].parameters=self._elements[i]._vas.get_input()
                


    def __deepcopy__(self,memo):
        kw={key:getattr(self,key) for key in self._keys}
        obj=self.__class__(*self._elements,**kw)
        obj._name=getattr(self,"_name",None)    
        
        return obj 
        

    #disk input and output
    def get_json(self):
        re={
            "__class__.__name__":self.__class__.__name__,            
            }
        if self._name is not None:
            re["name"]=self._name

        re["elements"]=[item.get_json() for item in self._elements]
        
        return re

    @classmethod
    def create_from_json(cls, info):
        name=info.pop("name",None)
        elements=info["elements"]
        models_sum=[]
        for info in elements:
            classname=info.pop("__class__.__name__")
            for item in util.py.all_subclasses(base_model):
                if item.__name__==classname:
                    models_sum.append(item.create_from_json(info))
                    break;
        
        obj=cls(*models_sum)
        obj.name=name
        return obj 
        


class energy_density(base_model):
    @abstractmethod
    def flux_energy_density(self,tevs):
        pass 



class model_sum(model_expr):
    
    def __init__(self,*models):
        ms=[]
        for m in models:
            if isinstance(m,model_sum):
                ms.extend(m._elements)
            elif isinstance(m,base_model):
                ms.append(m)

        super().__init__(*ms)

    def __setattr__(self, __name, __value):
        if __name =="epiv":
            logger.warning(f"epiv is not bypass to its elements, carefully!")
        return super().__setattr__(__name, __value)
    
    def flux(self,**kw):
        re=self._elements[0].flux(**kw)
        # logger.debug(f"nan  {np.isnan(re).any()} {self._elements[0]} ")
        # logger.debug(f"inf  {np.isinf(re).any()} {self._elements[0]} ")
        for ele in self._elements[1:]:
            re=re+ele.flux(**kw)
            # logger.debug(f"nan  {np.isnan(re).any()}  {ele}")
            # logger.debug(f"inf  {np.isinf(re).any()}  {ele}")
            
        return re 

class model_scale(model_expr):
    def __init__(self, model,scale):
        super().__init__(model,scale=scale)

        self._vas=self._vas |base_variable.variable_expr(scale)

    def flux(self,**kw):
        return self.scale()*self._elements[0].flux(**kw)
    
    
class model_mul(model_expr):
            
    def flux(self,**kw):
        return math.prod([ele.flux(**kw) for ele in self._elements[1:]],start=self._elements[0].flux(**kw))



# class metaclass_sed(type):
#     def __instancecheck__(self, other):
        
#         if super().__instancecheck__(other):
#             return True 
#         elif isinstance(other,model_scale):
#             return super().__instancecheck__(other.elements[0])

#         elif isinstance(other,model_sum):
#             #print([ele for ele in other.elements])
#             #print([super(metaclass,self).__instancecheck__(ele) for ele in other.elements])
#             return all([super(metaclass_sed,self).__instancecheck__(ele) for ele in other._elements])
        
#         return False    


class base_sed(energy_density):
    
    dim=1 

    def __init__(self, *args,**kw) -> None:
        '''
        kw: unit, epiv 
        #unit: unit 1/TeV/cm^2/s
        '''
    
        kw.setdefault("unit",1e-14)
        kw.setdefault("epiv",10)

        super().__init__(*args,**kw)

    
    def flux(self,tevs,**kw):
        pass 

    def flux_energy_density(self, tevs):
        return self.flux(tevs)
    
    def flux_inte(self,edge_tevs,**kw):
        tool=util.integrate_sed.quad(self)
        tool.set_ps(edge_tevs=edge_tevs)
        return tool.eval()

    def flux_error(self,tevs,**kw):
        
        paras_backup=list(self._vas.get_input())
        paras_err_backup=list(self._vas.get_input_error())

        #paras=np.array(paras_backup)
        paras_err=[0 if ele is None else ele for ele in paras_err_backup]
        #paras_err=np.array(paras_err)
        
        diff=np.empty_like(tevs,shape=(len(paras_err),len(tevs)))
                           
        for i in range(len(paras_backup)):
            if paras_err[i]==0:
                diff[i]=np.zeros_like(tevs)
            else: 
                paras=paras_backup.copy()
                paras[i]=paras_backup[i]+paras_err[i]
                self.parameters=paras
                flux_up=self.flux(tevs=tevs)

                paras[i]=paras_backup[i]-paras_err[i]
                self.parameters=paras
                flux_down=self.flux(tevs=tevs)
                
                diff[i]=(flux_up-flux_down)/2 

        self.parameters=paras_backup
        #self._vas.set_input(paras_backup)
        return np.sqrt(np.sum(diff*diff,axis=0))


    
    
# class metaclass_space(type):
#     def __instancecheck__(self, other):
        
#         if super().__instancecheck__(other):
#             return True 
#         # elif isinstance(other,_base_model.model_scale):
#         #     return super().__instancecheck__(other.elements[0])

#         elif isinstance(other,model_sum):
#             #print([ele for ele in other.elements])
#             #print([super(metaclass,self).__instancecheck__(ele) for ele in other.elements])
#             return all([super(metaclass_space,self).__instancecheck__(ele) for ele in other.elements])
        
#         return False
        

class base_space(base_model):

    def flux_inte(self,**kw):
        '''
        integrate only for energy, so no influence of space
        '''
        return self.flux(**kw)
    
    def get_center(self):
        '''rad rad'''
        return None,None 
    
    def is_source_region(self,ras,decs):
        '''
        return np.ndarray or bool 
        '''
        return True 
    

    @abstractmethod
    def flux(self,*,ras,decs):
        '''
        density of the every space bin
        must be normalized to 1
        '''
        pass 
    

class sed_space(model_mul):
    @classmethod
    def create(cls,*models):
        if len(models)==2:
            if (isinstance(models[0],base_sed) and isinstance(models[1],base_space)) or (isinstance(models[1],base_sed) and isinstance(models[0],base_space)):
                return sed_space(*models)
        else:
            return None


    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)

        if isinstance(self._elements[0],base_sed):
            self.m_sed=self._elements[0]
            self.m_space=self._elements[1]
        else:
            self.m_sed=self._elements[1]
            self.m_space=self._elements[0]
            

    @property
    def unit(self):
        return self.m_sed.unit 
    @unit.setter
    def unit(self,value):
        self.m_sed.unit=value 
    
    @property
    def epiv(self):
        return self.m_sed.epiv 
    @epiv.setter
    def epiv(self,value):
        self.m_sed.epiv=value 


    def get_center(self):
        return self.m_space.get_center()



__doc__='''
base, independent to data
'''


# __all__=["variable","variable_expr"]
# #__all__.extend["model_and","base_model"]


# __all__.extend(["load"])