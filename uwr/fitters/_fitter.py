


import math 
import numpy as np 

from iminuit import Minuit 
import matplotlib.pyplot as plt

import scipy 


#import pandas as pd 
#import uproot 
#import gc
# import os 
# import sys
#import torch

import logging 

import copy
from autoray import numpy as anp 


from IPython.display import display 

from .. import datasets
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

        self.model_bk=model_bk 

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

        self.vas=models.base_variable.variable_expr(*[c.vas for c in cs])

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



# class cost_chi2(cost):
#     '''
#     consider on,bk,    bias, sometime serious
#     '''
#     def __init__(self,*args,**kw):
#         super().__init__(*args,**kw)
#         self.ndata=self.data.h2d_on.size

#         logger.info("bias, sometime serious")

#     def chi2(self):
#         #s,s_err2=self.r.resp_with_err2()
#         s=self.r.resp()
#         b,b_err2=self.r.data.hnd_bk,self.r.data.hnd_bk_err2
#         exps=s+b 
#         exps_err2=b_err2 
#         chi2=np.sum((self.r.data.hnd_on-exps)**2/(self.r.data.hnd_on+exps_err2))
#         return chi2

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

        #b,b_err2=self.r.data.hnd_bk,self.r.data.hnd_bk_err2
        exps=s+self.bks 
        exps_err2=s_err2+self.bks_err2 
        err2=self.ons+exps_err2

        # logger.debug(f"nan {np.isnan(exps).any()}")
        # logger.debug(f"inf {np.isinf(exps).any()}  ")
        # with np.errstate(divide='ignore', invalid='ignore'):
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
        


# class fitter(fitter_base):
#     def __init__(self,*args):
#         '''
#         c
#         model,data
#         '''
        
#         if len(args)==1:
#             self.c=args[0]
#         elif len(args)==2:
#             self.c=cost_likelihood(args[0],args[1])
#         else:
#             raise Exception(''' input model and data or cost object''')
        
            
#         self.m=Minuit(self.c,np.array(self.c.vas.get_values()))
#         #self.m.print_level=1
#         self._vas2m()


#     def fit(self,**kw):
#         self.m.migrad(**kw)
#         self.m2vas()

#         return self.m

#     def m2vas(self):
#         for para in self.c._parameters:

#             self.c.vas[para].value=self.m.values[para]
#             self.c.vas[para].error=self.m.errors[para]
#             self.c.vas[para].fixed=self.m.fixed[para]

#         return self.c.vas 

#     def vas2m(self):
#         for para in self.c._parameters:
#             self.m.values[para]=self.c.vas[para].value
            
#             error=self.c.vas[para].error
#             if error is not None:
#                 self.m.errors[para]=error
            
#             self.m.fixed[para]=self.c.vas[para].fixed

#         return self.m


class fitter_f0(object):
    @staticmethod
    def get_minuits(model,data,c_class=None,epivs=None,**kw):
        '''
        fit model with other parameters fixed, except for name

        data: data_hu
        c_class: cost_likelihood or cost_chi2
        epivs: if None, not reset epiv for model
        kw: passed to cost
        '''
        if c_class is None:
            c_class=cost_likelihood

        
        r_class=kw.pop("r_class",None)
        if r_class is None:
            r_class=responses.get_response(model,data)


        ms=[]
        nergest=data.hnd_on.shape[0]
        for i in range(nergest):
            data_item=data[i]
            model_item=copy.deepcopy(model)
            model_item.epiv=epivs[i]
            c=c_class(model_item,data_item,r_class=r_class,**kw)
        
            m=fitter.get_minuit(c)
            ms.append(m)

        return ms 

    @staticmethod
    def get_flux(model,data,name,c_class=None,**kw):
        '''
        fit model with other parameters fixed, except for name

        dta: data_hu
        name: parameter name which represent flux
        c: cost_likelihood or cost_chi2
        kw: passed to cost
        '''
        
        if c_class is None:
            c_class=cost_likelihood
        
        r_class=kw.pop("r_class",None)
        if r_class is None:
            r_class=responses.get_response(model,data)

        r=r_class(model,data,**kw)
        epivs=r.tev_percent(0.5)

        ms=fitter_f0.get_minuits(model,data,c_class,r_class=r_class,epivs=epivs,**kw)
        vs=[]
        errs=[]
        for m in ms:
            for key in m.parameters:
                m.fixed[key]=True
            m.fixed[name]=False
            m.migrad()
            vs.append(m.values[name])
            errs.append(m.errors[name])
        
        epivs=np.array(epivs)
        vs=np.array(vs)
        errs=np.array(errs)
        return epivs,vs,errs

            





class __fitter_f0(fitter_base):
    def __init__(self,c):
        '''
        c:cost function
        '''
        self.c=c 
        # self.model=self.c.r.model
        # self.data=self.c.r.data

        # if len(args)==1:
        #     c=args[0]
        #     self.model=c.r.model
        #     self.data=c.r.data 
        # elif len(args)==2:
        #     self.model=args[0]
        #     self.data=args[1]
        # else:
        #     raise Exception(''' input model and data or cost object''')


def fit_f0_sed(model,data,model_bk=None,name_f0=None,**kw):
    # if not (isinstance(model,models.sed.base) and isinstance(data,datasets.dataset_sed)):
    #     logger.error(f"{model} or {data} is not correct")
    #     return None,None,None
    
    tevs=responses.sed.sed(model,data).tev_percent(0.5)

    vs=np.empty_like(tevs)
    verrs=np.empty_like(tevs)

    for i,ibin in enumerate(data.unique_iergest):
        select=data.selector(iergest_sel=np.array([ibin]))
        data_iter=data.copy(select)
        c_iter=cost_likelihood(model,data_iter,model_bk=model_bk)

        m=fitter.get_minuit(c_iter)
        
        m.fixed=True 
        m.fixed[name_f0]=False
        m.migrad() 
        if not m.valid:
            logger.error(f"fit not valid {data_iter}  {i}")

        logger.debug(str(m))

        v,verr=m.values[name_f0],m.errors[name_f0]
        ratio=(model.flux(tevs=tevs[i:i+2])/model.flux(tevs=np.array([model.epiv])))[0]
        v=v*ratio*model.unit
        verr=verr*ratio*model.unit

        vs[i]=v 
        verrs[i]=verr 
        
    return tevs,vs,verrs


def fit_f0_grb(model,data,model_bk=None,name_f0=None,**kw):
    if not (isinstance(data,datasets._dataset_energy_time.dataset_grb_pse),isinstance(model,models._core_model.model_sum)):
        logger.error(f"{model} or {data} is not correct")
        return None,None,None
    
    tevs=responses.grb.grb(model,data).tev_percent(0.5)
    #tevs=self.tev_percent(0.5)
    
    vs=np.empty_like(tevs)
    verrs=np.empty_like(tevs)
    for i,tev in enumerate(tevs):

        data_iter=copy.deepcopy(data)
        data_iter.edge_ergest=data.edge_ergest[i:i+2,...]
        
        c_iter=cost_likelihood(model,data_iter,responses.grb.grb,data_bk=model_bk)
        #c_iter=self.c.__class__(model,data_iter,self.c.r.__class__)

        m=fitter.get_minuit(c_iter)

        m.fixed=True 
        m.fixed[name_f0]=False
        m.migrad(**kw) 
        #f.fit(**kw)        
        if not m.valid:
            logger.error(f"fit not valid {data_iter}  {i}  {tev}")

        logger.debug(str(m))
        
        v,verr=m.values[name_f0],m.errors[name_f0]

        ratio=(model.flux(tevs=np.array([tev]))/model.flux(tevs=np.array([model.epiv])))[0]

        v=v*ratio*model.unit
        verr=verr*ratio*model.unit

        vs[i]=v
        verrs[i]=verr
    
    return tevs,vs,verrs


def fit_f0(model,data,model_bk=0,name_f0=None,**kw):
    '''
    kw -> migrad
    free name_f0, fix other parameters, sum result over all dimention
    '''
    assert isinstance(data,datasets.base_dataset.energy_selectable),f"{data} not supported"
    assert isinstance(model,models._core_model.energy_density),f"{model} not supported"
    
    tevs=[]
    vs=[]
    verrs=[]

    ibins=data.get_isegment_energy()
    for i,ibin in enumerate(ibins):
        datai=data.get_segment_energy(ibin)
        logger.info(f"fit data {data} with bin {ibin} @ {tev:.3f} TeV")
        c=cost_likelihood(model,datai,model_bk=model_bk,name_f0=name_f0,**kw)
        tev=c.tev_percent(0.5)
        m=fitter.get_minuit(c)
        m.fixed=True 
        m.fixed[name_f0]=False
        m.migrad(**kw) 
        if not m.valid:
            logger.error(f"fit not valid {datai} ")
            
        logger.debug(str(m))

        v,verr=m.values[name_f0],m.errors[name_f0]
        ratio=model.flux_energy_density(tevs=np.array([tev]))/model.flux_energy_density(tevs=np.array([model.epiv])).reshape(-1)
        assert len(ratio)==1
        ratio=ratio[0]
        v=v*ratio*model.unit
        verr=verr*ratio*model.unit

        vs[i]=v
        verrs[i]=verr
    
    return tevs,vs,verrs

    
    # c=cost_likelihood(model,data,model_bk=model_bk,name_f0=name_f0,**kw)
    #     m=fitter.get_minuit(c)
    #     m.fixed=True 
    #     m.fixed[name_f0]=False
    #     m.migrad(**kw) 
    #     if not m.valid:
    #         logger.error(f"fit not valid {data} ")
    #     return m
    
    # if isinstance(data,datasets.dataset_hu):

    #     c=cost_likelihood(model,data,model_bk=model_bk,name_f0=name_f0,**kw)


    #     if isinstance(model,models.sed.base):
    #         return fit_f0_sed(model,data,model_bk=model_bk,name_f0=name_f0,**kw)
    #     elif isinstance(model,models.sed_space.base):
    #         return fit_f0_grb(model,data,model_bk=model_bk,name_f0=name_f0,**kw)
    #     else:
    #         logger.error(f"{model} {data} not supported")
    #         return None 
        
    # elif isinstance(data,datasets.dataset_grb):
    #     if isinstance(model,models.sed.base):
    #         return NotImplemented
        

    # elif isinstance(data,datasets._dataset_pse.dataset_pse) and isinstance(model,models.base_model.model_sum):
    #     return fit_f0_grb(model,data,model_bk=model_bk,name_f0=name_f0,**kw)
    # else:
    #     logger.warning("not tested")
    #     logger.debug("only integrated over selected space region")

    #     tevs=responses.m3d.m3d(model,data,enable_psf=True).tev_percent(0.5)
    #     #tevs=self.tev_percent(0.5)
        
    #     vs=np.empty_like(tevs)
    #     verrs=np.empty_like(tevs)

    #     ibins=data.unique_iergest
    #     #ibins=np.unique(data.iergest)
        
    #     for i,(tev,ibin) in enumerate(zip(tevs,ibins)):    
    #         logger.info(f"fit data {data} with bin {ibin} @ {tev:.3f} TeV")
    #         #for i,tev in enumerate(tevs):
    #         select=data.selector(iergest_sel=np.array([ibin]))
    #         data_iter=data.copy(select)
            
    #         model.parameters=vas_backup.parameters 

    #         c_iter=cost_likelihood(model,data_iter,responses.m3d.m3d,enable_psf=True)

    #         #c_iter=self.c.__class__(model,data_iter,self.c.r.__class__)

    #         m=fitter.get_minuit(c_iter)
    #         m.fixed=True 
    #         m.fixed[name_f0]=False
    #         m.migrad(**kw) 
    #         #f.fit(**kw)
            
    #         if not m.valid:
    #             logger.error(f"fit not valid, bin {data_iter} {ibin} @ {tev:.3f} TeV")

    #         logger.debug(str(m))

    #         v,verr=m.values[name_f0],m.errors[name_f0]
    #         ps=c_iter.r.get_ps()
    #         del ps["edge_tevs"]
    #         ps["tevs"]=np.array(tev)
    #         fs=np.sum(model.flux(**ps)*c_iter.r.areas_s)
    #         ps["tevs"]=np.array(model.epiv)
    #         fs_piv=np.sum(model.flux(**ps)*c_iter.r.areas_s)
    #         ratio=(fs/fs_piv)

    #         v=v*ratio*model.unit
    #         verr=verr*ratio*model.unit

    #         vs[i]=v 
    #         verrs[i]=verr

    #         # del data_iter
    #         # del c_iter
    #         # gc.collect()
    #         # print(i)
        
    #     return tevs,vs,verrs
    


# class fitter_f0_old(fitter):
#     def tev_percent(self,percent):
#         if hasattr(self.c.r,"tev_percent"):
#             return self.c.r.tev_percent(percent)
        
        
#         tevs=[]

#         #if isinstance(self.c.r.data,datasets._dataset_energy_time.dataset_grb_pse):
#         if isinstance(self.c.r.data_mc,(responses.mc.mc_grb_from_crab,responses.mc.mc_grb_from_fullsky)):
#             data=self.c.r.data 
#             model=self.c.r.model 
#             data_mc=self.c.r.data_mc 

#             ws=model.flux(tevs=data_mc.events["mc_tev"],secs=data_mc.events["mc_sec"])*data_mc.events["mc_weight"]
#             edge_ergest=data.edge_ergest 

#             for i in range(len(edge_ergest)-1):
#                 sel=(data_mc.events["ergest"]>=edge_ergest[i])&(data_mc.events["ergest"]<edge_ergest[i+1])
#                 tevs_iter=data_mc.events["mc_tev"][sel]
#                 ws_iter=ws[sel]

#                 h1d,edge=np.histogram(tevs_iter,weights=ws_iter,bins=1001)
#                 dist=scipy.stats.rv_histogram((h1d,edge))

#                 tev=dist.ppf(percent)

#                 tevs.append(tev)

        
#         elif isinstance(self.c.r.data_mc,responses.mc_eff.mc_theta_from_eff):
#             #data=self.c.r.data 
#             model=self.c.r.model 
#             data_mc=self.c.r.data_mc 

#             ws=model.flux(edge_tevs=data_mc.events["mc_edge_tev"])*data_mc.events["mc_weight"]
#             iergest=np.unique(data_mc.events["iergest"])
#             #edge_ergest=data.config_edge_ergest 
#             for ibin in iergest:
#             #for i in range(len(edge_ergest)-1):
#                 sel=(ibin==data_mc.events["iergest"])

#                 #sel=(data_mc.events["ergest"]>=edge_ergest[i])&(data_mc.events["ergest"]<edge_ergest[i+1])
#                 tevs_iter=np.power(10,np.mean(np.log10(data_mc.events["mc_edge_tev"][sel,:]),axis=-1))
#                 ws_iter=ws[sel]

#                 h1d,edge=np.histogram(tevs_iter,weights=ws_iter,bins=1001)
#                 dist=scipy.stats.rv_histogram((h1d,edge))

#                 tev=dist.ppf(percent)

#                 tevs.append(tev)    
        

#         return np.array(tevs)
      
    
#     def get_m(self,name_f0,i):

#         if isinstance(self.c.r.data,datasets._dataset_energy_time.dataset_grb_pse):
#             data=self.c.r.data
            
#             model=self.c.r.model
            
#             data_iter=copy.deepcopy(data)
#             data_iter.edge_ergest=data.edge_ergest[i:i+2]
            
#             c_iter=self.c.__class__(model,data_iter,self.c.r.__class__)

#             f=fitter(c_iter)
#             m=f.m
#             m.fixed=True 
#             m.fixed[name_f0]=False 

#             return m
            

#         else:
#             data=self.c.r.data
#             model=self.c.r.model
#             vas_backup=copy.deepcopy(model.vas)

#             select=data.selector(iergest_sel=np.array([i]))
#             data_iter=data.copy(select)
#             data_iter.to_cpu()
            
#             model.vas.set_values(vas_backup.get_values())
#             model.vas.set_errors(vas_backup.get_errors())

#             c_iter=self.c.__class__(model,data_iter,self.c.r.__class__)

#             f=fitter(c_iter)
#             m=f.m
#             m.fixed=True 
#             m.fixed[name_f0]=False
#             return m
        
#     def fit_f0(self,name_f0,**kw):
#         '''
#         kw -> migrad
#         free name_f0, fix other parameters, sum result over all dimention
#         '''

#         if isinstance(self.c.r.data,datasets._dataset_energy_time.dataset_grb_pse):
#             data=self.c.r.data
#             # if data.h2d_on.shape[-1]!=1:
#             #     logger.error("data.h2d_on.shape[-1]!=1")
#             #     return None 
            
#             model=self.c.r.model
#             vas_backup=copy.deepcopy(model.vas)

#             tevs=self.tev_percent(0.5)
            
#             vs=[]
#             verrs=[]
#             for i,tev in enumerate(tevs):

#                 data_iter=copy.deepcopy(data)
#                 data_iter.edge_ergest=data.edge_ergest[i:i+2,...]
                
#                 model.vas.set_values(vas_backup.get_values())

#                 c_iter=self.c.__class__(model,data_iter,self.c.r.__class__)

#                 f=fitter(c_iter)
#                 m=f.m
#                 m.fixed=True 
#                 m.fixed[name_f0]=False
#                 m.migrad(**kw) 
#                 #f.fit(**kw)
                
#                 if not m.valid:
#                     logger.error(f"fit not valid {data_iter}  {i}  {tev}")


#                 logger.debug(str(m))
                
#                 v,verr=m.values[name_f0],m.errors[name_f0]

#                 ratio=(model.flux(tevs=np.array([tev]))/model.flux(tevs=np.array([model.epiv])))[0]

#                 v=v*ratio*model.unit
#                 verr=verr*ratio*model.unit

#                 vs.append(v)
#                 verrs.append(verr)
            
#             return tevs,np.array(vs),np.array(verrs)


#         #if isinstance(self.c.r.data,datasets._dataset_hu.dataset_hu):
#         else:
            
#             if self.c.r.data.device=="cpu":
#                 data=self.c.r.data
#             else:
#                 data=copy.deepcopy(self.c.r.data)
#                 data.to_cpu()

#             model=self.c.r.model
#             vas_backup=copy.deepcopy(model.vas)

#             tevs=self.tev_percent(0.5)
            
#             vs=[]
#             verrs=[]
#             ibins=data.unique_iergest
#             #ibins=np.unique(data.iergest)
            
#             for tev,ibin in zip(tevs,ibins):    
#                 logger.info(f"fit data {data} with bin {ibin} @ {tev:.3f} TeV")
#                 #for i,tev in enumerate(tevs):
#                 select=data.selector(iergest_sel=np.array([ibin]))
#                 data_iter=data.copy(select)
                
#                 model.vas.set_values(vas_backup.get_values())

#                 c_iter=self.c.__class__(model,data_iter,self.c.r.__class__)

#                 f=fitter(c_iter)
#                 m=f.m
#                 m.fixed=True 
#                 m.fixed[name_f0]=False
#                 m.migrad(**kw) 
#                 #f.fit(**kw)
                
#                 if not m.valid:
#                     logger.error(f"fit not valid, bin {data_iter} {ibin} @ {tev:.3f} TeV")

#                 logger.debug(str(m))

#                 v,verr=m.values[name_f0],m.errors[name_f0]
#                 ps=c_iter.r.get_ps()
#                 ps["tevs"]=np.array([tev])[:,None,None]
#                 del ps["edge_tevs"]
#                 fs=np.sum(model.flux(**ps))
#                 ps["tevs"]=np.array([model.epiv])[:,None,None]
#                 fs_piv=np.sum(model.flux(**ps))
#                 ratio=(fs/fs_piv)
            
#                 #/model.flux(tevs=np.array([model.epiv])))[0]

#                 #ratio=(model.flux(tevs=np.array([tev]))/model.flux(tevs=np.array([model.epiv])))[0]

#                 v=v*ratio*model.unit
#                 verr=verr*ratio*model.unit

#                 vs.append(v)
#                 verrs.append(verr)

#                 # del data_iter
#                 # del c_iter
#                 # gc.collect()
#                 # print(i)
            
#             return tevs,np.array(vs),np.array(verrs)




