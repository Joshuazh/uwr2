from abc import ABC,abstractmethod

#import uproot 
#import numpy as np

#import sys 
import os 
import json 
import torch 


import copy 

from autoray import numpy as anp 
from .. import util

import logging
logger=logging.getLogger(__name__)

class base_data(object):
    pass 
    
class base_data_binned(base_data):
    def __init__(self) -> None:
        self._name="base_data"

        self._hnd_on=None 
        self._hnd_bk=None 
        self._hnd_valid=... 
        self._hnd_bk_err2=None

        # list of ibin for each axis
        self._ibins=None 

        # self._backend="torch"
        # self._device="cuda" if torch.cuda.is_available() else "cpu"
        #self._device="cuda" # cpu, cuda
        
        try:
            import torch
            self._backend="torch"
            self._device="cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            self._backend="numpy"
            self._device="cpu"
        

        
        # self.ibins=None  # list  
        # self.config_edge=None # list
        # self._selects=[]# saved for MC
        # optional: cpu, cuda

    @property
    def name(self):
        return self._name
    @name.setter
    def name(self,name):
        self._name=name

    @property
    def hnd_on(self):
        return self._hnd_on
    @property
    def hnd_bk(self):
        return self._hnd_bk
    @property
    def hnd_valid(self):
        return self._hnd_valid
    
    @hnd_valid.setter
    def hnd_valid(self,value):
        self._hnd_valid=value
        self._compress()

    @property
    def hnd_bk_err2(self):
        return self._hnd_bk_err2
    
    @property
    def device(self):
        return self._device
    
    @device.setter
    def device(self,device):
        r'''
        change device inplace
        device: cpu, cuda
        '''

        if device=="cpu" and self._backend=="cupy":
            backend="numpy"
        elif device=="cuda" and self._backend=="numpy":
            backend="cupy"
        else:
            backend=self._backend

        self._to_backend_and_device(backend,device)

        
    @property
    def backend(self):
        return self._backend
    
    @backend.setter
    def backend(self,backend):
        if backend=="numpy" and self._device=="cuda":
            device="cpu"
        elif backend=="cupy" and self._device=="cpu":
            device="cuda"
        else:
            device=self._device
        self._to_backend_and_device(backend,device)
    
    def _to_backend_and_device(self,backend,device):
        r'''
        change backend inplace
        backend: numpy, cupy, torch
        behavior depends on device
        '''

        if backend==self._backend and device==self._device:
            return self
        
        # if backend=="numpy":
        #     device="cpu"
        # elif backend=="cupy":
        #     device="cuda"
            
        if device not in ["cpu","cuda"]:
            raise ValueError(f"only supported cpu and cuda, input device: {device}")
        

        keys=["_hnd_on","_hnd_bk","_hnd_bk_err2","_hnd_valid"]

        for key in keys:
            v=getattr(self,key)
            if v is not None and v is not ...:
                #setattr(self,key,anp.array(v,like=backend))
                setattr(self,key,anp.asarray(v,like=backend))
        
        if self._ibins is not None:
            for i in range(len(self._ibins)):
                self._ibins[i]=anp.asarray(self._ibins[i],like=backend)
 

        self._backend=backend
        self._device=device

        return self 


    def _compress(self):
        r'''
        compress the data inplace, without changing the content, 
        used ._hnd_valid, not .hnd_valid
        '''

        if self._hnd_valid is ...:
            return self 
        
        if not self._hnd_valid.any():
            logger.error("no valid data")
            return self
        
        slice_sel=[]
        ndim=len(self._ibins)
        for i in range(ndim):
            axis=tuple(j for j in range(ndim) if j!=i)
            h1d_valid=anp.sum(self._hnd_valid,axis=axis)
            if self._backend=="torch":
                temp=anp.nonzero(h1d_valid,as_tuple=True)[0]
            else:
                temp=anp.nonzero(h1d_valid)[0]
            index_0,index_1=temp[0].item(),temp[-1].item()

            slice_sel.append(slice(index_0,index_1+1))
        slice_sel=tuple(slice_sel)
        ibins=[]
        for i in range(len(self._ibins)):
            temp=copy.deepcopy(self._ibins[i][slice_sel[i]])
            ibins.append(temp)

        self._ibins=ibins 

        for key in ["_hnd_on","_hnd_bk","_hnd_bk_err2","_hnd_valid"]:
            hnd=getattr(self,key)
            if hnd is not None:
                temp=copy.deepcopy(hnd[slice_sel])
                setattr(self,key,temp)

        if self._hnd_valid.all():
            self._hnd_valid = ...

        return self
        
    def __getitem__(self,indexes):
        r'''
        indexes behave like numpy.ndarray.__getitem__
        '''
        # only for base_data_binned
        obj=base_data_binned()
        obj._name=self.name
        obj._hnd_on=self.hnd_on[indexes]
        obj._hnd_bk=self.hnd_bk[indexes]
        if self._hnd_bk_err2 is not None:
            obj._hnd_bk_err2=self.hnd_bk_err2[indexes]
        if self._hnd_valid is not ...:
            obj._hnd_valid=self.hnd_valid[indexes]
        obj._ibins=[item[indexes] for item in self._ibins]
        obj._backend=self._backend
        return obj
    
        # if not isinstance(indexes,tuple):
        #     indexes=[indexes]
        # else:
        #     indexes=list(indexes)
        
        # for i in range(len(indexes)):
        #     item=indexes[i]
        #     if isinstance(item,slice):
        #         indexes[i]=np.arange(item.start,item.stop,item.step)
        
        # select=self.selector(*indexes)
        # return self.copy(select)

    # def copy(self):
    #     obj=self.__class__()
    #     obj._name=self.name
    #     obj._hnd_on=self.hnd_on.copy()
    #     obj._hnd_bk=self.hnd_bk.copy()
    #     if self._hnd_bk_err2 is not None:
    #         obj._hnd_bk_err2=self.hnd_bk_err2.copy()
    #     if self._hnd_valid is not ...:
    #         obj._hnd_valid=self.hnd_valid.copy()
    #     obj._ibins=[item.copy() for item in self.ibins]
    #     obj._backend=self._backend
    #     return obj
    
    def __repr__(self):
        return f"<{self.__class__.__name__} {self.name}>"
    
    # def __str__(self):
    #     return f"<{self.__class__.__name__} {self.name}>"



    # def select(self,select):
    #     r''' 
    #     inplace select
    #     '''
    #     self._selects.append(select)

    #     r'''
    #     if select is None, ndarray is not copied, just refer to the same ndarray
    #     '''
    #     if isinstance(select,int):
    #         select=self.selector(np.array([select]))
    #     elif isinstance(select,tuple):
    #         ibins_sel=[np.array([item]) for item in select]
    #         select=self.selector(*ibins_sel)

    #     if select is None:
    #         return self

    #     indexes=np.meshgrid(*self.ibins,indexing="ij")
    #     indexes=[item.reshape(-1) for item in indexes]
    #     sel=select.where(*indexes)
    
        
    #     if self.hnd_valid is ... and sel is ...:
    #         self.hnd_valid=...
    #     elif self.hnd_valid==...:
    #         self.hnd_valid=sel.reshape(self.hnd_on.shape)
    #     elif sel.all():
    #         self.hnd_valid=self.hnd_valid 
    #     else:
    #         self.hnd_valid=(sel.reshape(self.hnd_on.shape) & self.hnd_valid)

    #     self._compress()





# class base_selector(object):
#     pass     
              
# class base_selector_binned(object):
#     def __init__(self,*ibins):
#         self.ibins=list(ibins) # like [np.array([1,2,3]),None,np.array([1,2,3])]
#         self._fun_sel=None 


#     def set_fun_sel(self,fun_sel):
#         r''' 
#         def fun(*indexes):
#             pass
#         '''
#         self._fun_sel=fun_sel
    
#     @staticmethod
#     def _where_sub(sel,sel_sub):
#         if sel is ... and sel_sub is ...:
#             return ... 
#         elif sel is ...:
#             return sel_sub 
#         elif sel_sub is ...:
#             return sel 
#         else:
#             index_inverse=np.nonzero(sel)[0][~sel_sub]
#             sel[index_inverse]=False
#             return sel 
        

#     def where(self,*indexes):
#         r'''
#         index don't need to be int
#         '''

#         sel=...
#         for i in range(len(self.ibins)):
#             if self.ibins[i] is not None:
#                 if sel is ...:
#                     sel= np.isin(indexes[i],self.ibins[i])
#                 else:
#                     sel=(sel & (np.isin(indexes[i],self.ibins[i])))
        
    

#         if self._fun_sel is not None:
#             indexes=[item[sel] for item in indexes]
#             sel_sub=self._fun_sel(*indexes)
#         else:
#             sel_sub=... 

#         sel=self._where_sub(sel,sel_sub)
        
#         return sel
        
