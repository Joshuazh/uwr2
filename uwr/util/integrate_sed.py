import logging 
logger=logging.getLogger(__name__)

import scipy 
import numpy as np 
import numexpr as ne 
import warnings 

import copy 
import scipy.integrate 


from .. import util

class quad(object):
    def __init__(self,model):
        '''
        model.flux(tevs)
        '''
        self.model=model
        
        # flux=util.xp.jax.jit(self.model.flux)
        # def func_wrap(x0,x1):
        #     return scipy.integrate.quad(flux,x0,x1)[0]
        
        def func_wrap(x0,x1):
            return scipy.integrate.quad(self.model.flux,x0,x1)[0]
        
        self.v_func_wrap=np.vectorize(func_wrap)

    def set_ps(self,edge_tevs,**kw):
        
        xp=util.xptool.get_array_module(edge_tevs)
        if xp is util.xptool.cp:
            edge_tevs=util.xptool.jnp.array(edge_tevs.get())

        self.xp=xp 
        
        self.edge_tevs=edge_tevs
        self.edge_tevs_min=self.edge_tevs[:-1]
        self.edge_tevs_max=self.edge_tevs[1:]
    
    
    def eval(self):
        vs=self.v_func_wrap(self.edge_tevs_min,self.edge_tevs_max)
        if self.xp is util.xptool.cp:
            vs=util.xptool.ascupy(vs)
            
        return vs



class powerlaw_diff(object):
    '''
    edge_tevs:  shape=(...,n)
    out: shape=(...,n-1)
    '''
    def __init__(self,model):
        self.model=model
        self.ps=None
        

    def set_ps(self,axis=-1,**kw):
        ps=copy.copy(kw)
        edge_tevs=ps["edge_tevs"]
        del ps["edge_tevs"]


        sel_min=[slice(None,None)]*edge_tevs.ndim
        sel_min[axis]=slice(None,-1)
        sel_min=tuple(sel_min)
        emins=edge_tevs[sel_min]    

        sel_max=[slice(None,None)]*edge_tevs.ndim
        sel_max[axis]=slice(1,None)
        sel_max=tuple(sel_max)
        emaxs=edge_tevs[sel_max]

    
        # emins=edge_tevs[...,:-1]
        # emaxs=edge_tevs[...,1:]

        alphas_factor=-1/np.log(emaxs/emins)
        
        self.sel_min=sel_min 
        self.sel_max=sel_max
        self.ps=ps 
        self.emins_factor=1/emins
        self.alphas_factor=alphas_factor
        
        self.epiv=emins 
        self.emax_relative=emaxs/emins

        ps["tevs"]=edge_tevs
        
        self.ps=ps 
        #self.emin_relative=1


    def eval(self):
        ys=self.model.flux(**self.ps)

        with np.errstate(divide='ignore', invalid='ignore'):
            alphas=np.log(ys[self.sel_max]/ys[self.sel_min])*self.alphas_factor

        np.nan_to_num(alphas,copy=False,nan=np.inf)
        alphas_with1=1-alphas
        f0s=ys[self.sel_min]
        #f0s=ys[...,:-1]
        
        return (self.emax_relative**(alphas_with1)-1)*(f0s/alphas_with1)*(self.epiv)
        

    
class trapz(object):
    def __init__(self,model,num_energy_sample=2**4):
        self.model=model
        self.ps=None
        self.num_energy_sample=num_energy_sample
        
        
    def set_ps(self,**kw):
        ps=copy.copy(kw)
        edge_tevs=ps["edge_tevs"]
        tevs=np.logspace(np.log10(edge_tevs[...,0]),np.log10(edge_tevs[...,1]),num=self.num_energy_sample,axis=-1,endpoint=True)
        
        del ps["edge_tevs"]

        for key in ps.keys():
            #ps[key]=np.repeat(ps[key][:,None],self.num,axis=-1).flatten()
            ps[key]=ps[key][...,None]
        #tevs=np.geomspace(edge_tevs[:,0],edge_tevs[:,1],num=self.num,endpoint=True,axis=-1)# cupy not supporting

        width=np.diff(tevs,axis=-1)
        ws_sum=(width[...,1:]+width[...,:-1])/2
        ws_sum=np.concatenate([width[...,:1]/2,ws_sum,width[...,-1:]/2],axis=-1)
        self.ws_sum=ws_sum 

        ps["tevs"]=tevs 

        self.ps=ps 

    def eval(self):
        
        ys=self.model.flux(**self.ps)

        return np.sum(ys*self.ws_sum,axis=-1)
        

        #ys[1:-1]++++++
        #return np.trapz(y=ys,x=self.ps["tevs"],axis=-1)
        #ys=ys.reshape((-1,self.num))
        #return np.trapz(y=ys,x=self.ps["tevs"].reshape((-1,self.num)),axis=-1)




        
class powerlaw(object):
    '''
    edge_tevs:  shape=(...,2)
    out: shape=(...)
    '''
    def __init__(self,model,num_energy_sample=2):
        self.model=model
        self.ps=None
        self.num_energy_sample=num_energy_sample

    def set_ps(self,**kw):
        ps=copy.copy(kw)
        edge_tevs=ps["edge_tevs"]
        tevs=np.logspace(np.log10(edge_tevs[...,0]),np.log10(edge_tevs[...,1]),num=self.num_energy_sample,axis=-1,endpoint=True)
        
        del ps["edge_tevs"]

        for key in ps.keys():
            #ps[key]=np.repeat(ps[key][:,None],self.num,axis=-1).flatten()
            ps[key]=ps[key][...,None]
        
        ps["tevs"]=tevs 

        emins=tevs[...,:-1]
        emaxs=tevs[...,1:]
        alphas_factor=-1/np.log(emaxs/emins)
        

        self.ps=ps 
        self.emins_factor=1/emins
        self.alphas_factor=alphas_factor

        self.emax_relative=emaxs/emins
        #self.emin_relative=1


    def eval(self):
        ys=self.model.flux(**self.ps)

        #tevs=self.ps["tevs"]
    
        alphas=np.log(ys[...,1:]/ys[...,:-1])*self.alphas_factor
        f0s=ys[...,:-1]
        
        if self.num_energy_sample==2:
            return ((self.emax_relative**(1-alphas)-1)*(1/(1-alphas)*f0s))[...,0]
        else:
            return np.sum((self.emax_relative**(1-alphas)-1)*(1/(1-alphas)*f0s),axis=-1)
    
