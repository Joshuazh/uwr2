
"""
Cost functions and fitters for model optimization in the UWR package.
This module implements various cost functions for model fitting and provides
interfaces to optimization algorithms. It's designed to work with model and
data objects from the UWR package.
Classes
-------
cost_base
    Base abstract class for all cost functions.
cost
    Main cost function class that uses response classes to evaluate model-data fit.
    Supports automatic differentiation with PyTorch when available.
cost_sum
    Combines multiple cost functions into a single cost by summation.
    Preserves gradient information when using PyTorch.
cost_empty
    A null cost function that always returns 0.
cost_chi2
    Cost function implementing chi-squared statistics for model fitting.
    Accounts for background, signal and their uncertainties.
cost_likelihood
    Cost function implementing likelihood statistics for model fitting.
    Suitable for Poisson-distributed data.
fitter_base
    Base abstract class for fitting implementations.
fitter
    Main fitter class that interfaces with the iminuit Minuit optimizer.
    Provides methods to transfer variable states between models and optimizers.
Dependencies
-----------
- iminuit: For Minuit optimization
- numpy/autoray: For numerical operations
- torch: Optional, for automatic differentiation
- scipy: For special functions in likelihood calculations
Notes
-----
The module supports both NumPy and PyTorch backends through the autoray package.
When using PyTorch, automatic gradient calculation is enabled for optimization.
"""


import math 
import numpy as np 

from iminuit import Minuit 

import scipy 

import logging 

import copy
from autoray import numpy as anp 


from .. import responses
from .. import models

logger=logging.getLogger(__name__)



class cost_base(object):
    @property
    def vas(self):
        pass 

    def __call__(self,paras):
        pass 


class cost(cost_base):
    def __init__(self,model,data,r_class=None,model_bk=None,**kw):

        model=copy.deepcopy(model)

        #self.data=data
        #self.model=model
        self.r=None 

        self.model_bk=copy.deepcopy(model_bk )

        self._kw=kw 

        
        if r_class is None:
            r_class=responses.get_response(model,data)
                
        assert r_class is not None,f"No response class is found for the pair: {model} {data} "
    
        logger.debug(f"response_class: {r_class}")
        self.r_class=r_class 

        self.r=r_class(model,data,**kw)

        if model_bk is not None:
            r_class_bk=responses.get_response(model_bk,data)        
            assert r_class_bk is not None,f"No response class is found for the pair: {model} {data} "
            r=r_class_bk(model_bk,data,**kw)
            self.hnd_bk_from_model=r.resp()
        else:
            self.hnd_bk_from_model=0

        
        self._parameters_name=self.r.model._vas.get_names()

        if self.r.data._backend=="torch":
            def grad(paras):
                import torch 
                _paras=torch.tensor(paras,requires_grad=True,device=self.r.data.device)
                self.r.model.parameters=_paras
                chi2=self.chi2()
                _fit_grad=torch.autograd.grad(chi2,_paras,retain_graph=False,create_graph=False)[0]
                _fit_grad=_fit_grad.detach()
                logger.debug(f"grad: {_fit_grad}")
                return _fit_grad

                # _paras=torch.tensor(paras,requires_grad=False,device=self.r.data.device)
                # if not (_paras==self._fit_paras).all():
                #     self(paras)                

                # _fit_grad=torch.autograd.grad(self._fit_chi2,self._fit_paras,retain_graph=False,create_graph=False)[0]
                # _fit_grad=_fit_grad.detach()
                # logger.debug(f"grad: {_fit_grad}")

                # self._fit_paras=None
                # self._fit_chi2=None
                # return _fit_grad
            
            self.grad=grad
            
    @property
    def vas(self):
        return self.r.model.vas 
    
    @vas.setter
    def vas(self,value):
        self.r.model.vas=copy.deepcopy(value)

    def __deepcopy__(self,memo):
        model=self.r.model 
        data=self.r.data 
        r_class=self.r.__class__
        model_bk=self.model_bk
        kw=self._kw
        return self.__class__(model,data,r_class,model_bk,**kw)
    

    def __add__(self,other):
        return cost_sum(self,other)
    
    def __radd__(self,other):
        return self.__add__(other)

    def __call__(self,paras):
        logger.debug(f"set parameters: {paras}")

        if self.r.data._backend=="torch":
            import torch 

            paras=torch.tensor(paras,requires_grad=False,device=self.r.data.device)
            self.r.model.parameters=paras

            chi2=self.chi2()
            
        else:
            paras=np.asanyarray(paras)
            self.r.model.parameters=paras 
            chi2=self.chi2()

        logger.debug(f"chi2: {chi2}")

        return chi2
    
    # def __call__(self,paras):
    #     logger.debug(f"set parameters: {paras}")

    #     self._fit_paras=None 
    #     self._fit_chi2=None

    #     if self.r.data._backend=="torch":
    #         import torch 

    #         paras=torch.tensor(paras,requires_grad=True,device=self.r.data.device)

    #         self._fit_paras=paras
    #         self.r.model.parameters=paras
    #         chi2=self.chi2()
            
    #         self._fit_chi2=chi2

    #         chi2=chi2.item()
    #     else:
    #         paras=np.asanyarray(paras)
    #         self.r.model.parameters=paras 
    #         chi2=self.chi2()    

    #     logger.debug(f"chi2: {chi2}")

    #     return chi2


class cost_sum(cost_base):
    def __init__(self,*cs):
        cs=list(copy.deepcopy(cs))
        cs=list(filter(lambda item:not isinstance(item,cost_empty),cs))
        cs=list(filter(lambda item:item!=0,cs))
        self.cs =cs 
        
        if all([hasattr(c,"ndata") for c in self.cs]):
            self.ndata=sum([c.ndata for c in self.cs])

        self.vas=models.variable_expr(*[c.vas for c in cs])

        names=self._vas.get_names()
        index_parameters=[]
        for c in self.cs:
            index_parameters.append([names.index(n) for n in c.vas.get_names()])

        self.index_parameters=np.asanyarray(index_parameters)
        self._parameters_name=names
        

        if self.cs[0].r.data._backend=="torch":
            def grad(paras):
                import torch 
                paras=torch.tensor(paras,requires_grad=True,device=self.cs[0].r.data.device)
                chi2s=[]
                for i,c in enumerate(self.cs):
                    item_paras=paras[self.index_parameters[i]]
                    c.r.model.parameters=item_paras
                    chi2s.append(c.chi2())
                    
                chi2=sum(chi2s,start=0)
                _fit_grad=torch.autograd.grad(chi2,paras,retain_graph=False,create_graph=False)[0]
                _fit_grad=_fit_grad.detach()
                logger.debug(f"grad: {_fit_grad}")

                return _fit_grad
            
            self.grad=grad
        
    @property
    def vas(self):
        return copy.deepcopy(self._vas )
    
    @vas.setter
    def vas(self,value):
        self._vas=copy.deepcopy(value)
        for i in range(len(self.cs)):
            self.cs[i].vas=self._vas._elements_output[i]    


    def __deepcopy__(self,memo):
        cs=self.cs 
        return cost_sum(*cs)
        
    def __add__(self,other):
        if isinstance(other,cost_sum):
            return cost_sum(*self.cs,*other.cs)
        else:
            return cost_sum(*self.cs,other)
        
    def __call__(self,paras):

        info={key:value for key,value in zip(self._parameters_name,paras)}
        logger.debug(f"set parameters {info}")
        
        if self.cs[0].r.data._backend=="torch":
            import torch 
            paras=torch.tensor(paras,requires_grad=False,device=self.cs[0].r.data.device)

            chi2s=[]
            for i,c in enumerate(self.cs):
                item_paras=paras[self.index_parameters[i]]
                c.r.model.parameters=item_paras
                chi2s.append(c.chi2())
                
            chi2=sum(chi2s,start=0)
            logger.debug(f"chi2: {chi2}")

            chi2=chi2.item()
            return chi2 
        else:
            paras=np.asanyarray(paras)
            chi2s=[]
            for i,c in enumerate(self.cs):
                item_paras=paras[self.index_parameters[i]]
                c.r.model.parameters=item_paras
                chi2s.append(c.chi2())
                
            chi2=sum(chi2s,start=0)
            logger.debug(f"chi2: {chi2}")

            return chi2



class cost_empty(cost):
    def __init__(self):
        pass 
    def __chi2__(self): 
        return 0 
    def __deepcopy__(self, memo):
        return cost_empty()
    
class cost_chi2(cost):
    '''
    cosider  on,bk,mc   ;bias, sometime serious
    '''
    def __init__(self,*args,**kw):
        '''
        model,data,response=None,kw passed to response
        '''
        super().__init__(*args,**kw)
        
        self.hnd_valid=self.r.data.hnd_valid
        self.ons=self.r.data.hnd_on[self.hnd_valid]

        if (self.ons<10).any():
            logger.info(f"cautions: ons<10, this would cause bias")

        self.bks=(self.r.data.hnd_bk+self.hnd_bk_from_model)[self.hnd_valid]

        #self.bks_err2=self.r.data.hnd_bk[self.hnd_valid]*self.r.data.alpha_bk
        self.bks_err2=self.r.data.hnd_bk_err2[self.hnd_valid]
        
        if self.hnd_valid is ...:
            self.ndata=math.prod(self.ons.shape)
        else:
            self.ndata=self.hnd_valid.sum()
            

    def chi2(self):
        s,s_err2=self.r.resp_with_err2()
        s=s[self.hnd_valid]
        
        if not isinstance(s_err2,(int,float)):
            s_err2=s_err2[self.hnd_valid]

        exps=s+self.bks 
        exps_err2=s_err2+self.bks_err2 
        err2=self.ons+exps_err2

        chi2=anp.nansum((self.ons-exps)**2/err2)

        return chi2


class cost_likelihood(cost):
    def __init__(self,*args,**kw):
        '''
        model,data,response=None,kw passed to response
        '''
        super().__init__(*args,**kw)


        self.hnd_valid=self.r.data.hnd_valid
        self.ons=self.r.data.hnd_on 
        self.bks=self.r.data.hnd_bk 

        self.ons=self.ons[self.hnd_valid]
        self.bks=(self.bks+self.hnd_bk_from_model)[self.hnd_valid]  

        #self.ndata=len(self.ons)
        #self.offset=0
        #self.offset=+2*(self.ons*anp.log(self.bks)).sum()
        if self.r.data._backend=="torch":
            import torch 
            self.offset=-(torch.xlogy(self.ons,self.ons)-self.ons).sum()
        else:
            self.offset=-(scipy.special.xlogy(self.ons,self.ons)-self.ons).sum()
        
        
        if self.hnd_valid is ...:
            self.ndata=math.prod(self.ons.shape)
        else:
            self.ndata=self.hnd_valid.sum()

        #self.offset=-(scipy.special.loggamma(self.ons+1)).sum()

        #self.offset=-np.sum(scipy.special.loggamma(self.ons+1))
        #self.offset=np.sum(scipy.special.xlogy(self.ons,self.bks)-self.bks)
        

    def chi2(self):
        
        exps=self.r.resp()[self.hnd_valid]+self.bks
        
        #exps=self.r.resp()+self.r.data.hnd_bk 
        if self.r.data._backend=="torch":
            import torch 
            logl=(torch.xlogy(self.ons,exps)-exps).sum()+self.offset
        else:
            logl=(scipy.special.xlogy(self.ons,exps)-exps).sum()+self.offset
        # if np.isnan(logl):
        #     logl=-np.inf

        return -2*logl

    # def __call__(self,paras):
    #     info={key:value for key,value in zip(self._parameters_name,paras)}
    #     logger.debug(f"set parameters {info}")
    
    #     #logger.debug(f"set parameters: {paras}")
    #     self.r.model.parameters=paras 
    #     chi2=self.chi2()    
    #     logger.debug(f"-ts: {chi2}")
    #     return chi2

    
class fitter_base(object):
    pass 
    
class fitter(fitter_base):
    '''
    from cost function to Minuit object of package iminuit
    
    '''
    @staticmethod
    def get_minuit(c):
        '''
        c: cost function
        '''
        
        c=copy.deepcopy(c)
        c._parameters={v.name:(v.low,v.up) for v in c.vas._elements}
        
        #m=Minuit(c,anp.array(c.vas.get_input()))
        value_init=c.vas.get_input()
        value_init=list(map(lambda item:item.item() if not isinstance(item,(int,float)) else item,value_init))
        m=Minuit(c,value_init)

        vas=c.vas
        names=vas.get_names()
        #m.errors=c.vas.get_input_error()

        for name in names:
            if vas[name].error is not None:
                m.errors[name]=vas[name].error

        for name in names:
            fixed=vas[name].kw.get("fixed",False)
            m.fixed[name]=fixed

        if logger.isEnabledFor(logging.DEBUG):
            m.throw_nan = True
        m.throw_nan=True ###++++++++++++==
        return m
    
    @staticmethod
    def vas_transfer(obj1,obj2):
        if isinstance(obj1,models._core_model.base_model) and isinstance(obj2,Minuit):
            return fitter.model2optimizer(obj1,obj2)
        elif isinstance(obj1,Minuit) and isinstance(obj2,models._core_model.base_model):
            return fitter.optimizer2model(obj1,obj2)

    @staticmethod
    def model2optimizer(model,opt):
        if isinstance(opt,Minuit):
            vas=model._vas
            m=opt

            names1=set(list(m.parameters))
            names2=set(vas.get_names())
            if names1!=names2:
                logger.debug(f"variable not the same: {names1} vs {names2}")
            
            names=names1 & names2

            for name in names:
                m.values[name]=vas[name].value
                m.errors[name]=vas[name].error
                m.limits[name]=(vas[name].low,vas[name].up)
                #m.fixed[name]=vas[name].fixed
            return True
        else:
            return NotImplemented
        
    @staticmethod
    def optimizer2model(opt,model):
        if isinstance(opt,Minuit):
            vas=model.vas
            m=opt

            names1=set(list(m.parameters))
            names2=set(vas.get_names())

            if names1!=names2:
                logger.debug(f"variable not the same: {names1} vs {names2}")
            
            names=names1 & names2

            for name in names:
                vas[name].value=m.values[name]
                vas[name].error=m.errors[name]
                vas[name].low,vas[name].up=m.limits[name]
            
            model.vas=vas 
                #vas[name].fixed=m.fixed[name]
            return True
        else:
            return NotImplemented
        
