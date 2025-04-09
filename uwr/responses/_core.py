from abc import ABC,abstractmethod

import logging 
logger=logging.getLogger(__name__)
import copy 

from .. import util 
#from .. import datasets

from .. import models


class base(object):
    @staticmethod
    def is_feasible(model,data):
        return False 
    
    def __init__(self,model,data,**kw) -> None:

        model=copy.deepcopy(model)

        self.model=model
        self.data=data   

        self._cache={}
        
        for key,value in kw.items():
            setattr(self,key,value)



    @abstractmethod
    def resp(self):
        '''
        return hnd
        '''
        pass 

    #@abstractmethod
    def resp_with_err2(self):
        '''
        return hnd,hnd_err2
        '''
        return self.resp(),0   

   
