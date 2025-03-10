from abc import ABC,abstractmethod

import numpy as np
import scipy 
import math 

from .. import util

from . import _core_model

import logging 
logger=logging.getLogger(__name__)


class base_sed_time(_core_model.base_model):
    def __init__(self, *args,**kw) -> None:
        '''
        kw: unit, epiv 
        #unit: unit 1/TeV/cm^2/s
        '''
        
        super().__init__(*args,**kw)

        self._config.setdefault("unit",1e-14)
        self._config.setdefault("epiv",10)

        
    
    @abstractmethod
    def flux(self,*,tevs=None,edge_tevs=None):
        '''
        tevs: flux of every energy bin, unit: 1/TeV/cm^2/s
        edge_tevs: integrate flux of every energy bin, unit: 1/cm^2/s
        edge_tevs.shape: (N,2)
        '''
        pass