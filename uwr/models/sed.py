from abc import ABC,abstractmethod

import numpy as np
from autoray import numpy as anp 
import scipy 
import math
import matplotlib.pyplot as plt 
import functools
import scipy.special 

#from .. import util
from ..util import xptool 

from .  import _core_model as _core_model
from . import base_variable 

import logging 
logger=logging.getLogger(__name__)

base=_core_model.base_sed


class const_sed(base):
    def __init__(self,f0=None,**kw):
        if f0 is None:
            f0=base_variable.variable("f0",1,None,0,np.inf)
        
        super().__init__(f0,**kw)
        self._name="cost_sed"

    # def flux_inte(self, edge_tevs=None, **kw):
    #     f0,=self._vas.get_output()
    #     return f0*self.unit*np.diff(edge_tevs,axis=-1)[...,0]

    def flux(self,tevs,**kw):
        f0,=self._vas.get_output()
        return xptool.get_array_module(tevs).full_like(tevs,fill_value=self.unit*f0)
        

class powerlaw(base):
    def __init__(self, f0=None,alpha=None,**kw) -> None:
        if f0 is None:
            f0=base_variable.variable("f0",100,None,0,np.inf)
        if alpha is None:
            alpha=base_variable.variable("alpha",2.5,None,0,5)
        
        super().__init__(f0,alpha,**kw)
        self._name="powerlaw"

    # def flux(self,*,edge_tevs=None,tevs=None,**kw):
    #     if edge_tevs is not None:
    #         return self._flux_inte(edge_tevs=edge_tevs)
    #     elif tevs is not None:
    #         return self._flux(tevs=tevs)

    #     raise ValueError("edge_tevs or tevs must be given")



    def flux(self,tevs,**kw):
        f0,alpha=self._vas.get_output()
        return self.eval(tevs,f0,alpha)
        
        
    #@functools.partial(xptool.jax.jit,static_argnums=(0,))
    def eval(self,tevs,*args):
        f0,alpha=args     
        f0=self.unit*f0
        return f0*(tevs/self.epiv)**(-alpha)
    


    def flux_inte(self,edge_tevs,**kw):
        '''
        edge_tevs.shape==(N,2)
        '''
        f0,alpha=self._vas.get_output()
        f0=self.unit*f0
        edge_r=edge_tevs/self.epiv
        
        xp=xptool.get_array_module(edge_tevs)
        vs=xp.diff(edge_r**(1-alpha),axis=-1)
        #vs=np.diff(edge_r**(1-alpha))
        vs=vs*(self.epiv/(1-alpha)*f0)
        return vs 
    
    

class logparabola(base):
    def __init__(self, f0=None,alpha=None,beta=None,**kw) -> None:
        if f0 is None:
            f0=base_variable.variable("f0",100,None,0,np.inf)
        if alpha is None:
            alpha=base_variable.variable("alpha",2.5,None,0,5)
        if beta is None:
            beta=base_variable.variable("beta",0.1,None,0,1)
        
        super().__init__(f0,alpha,beta,**kw)
        self._name="logparabola"

    # def flux(self,*,tevs=None,edge_tevs=None ,**kw):
    #     if edge_tevs is not None:
    #         return self._flux_inte(edge_tevs=edge_tevs)
    #     elif tevs is not None:
    #         return self._flux(tevs=tevs)
        
    #     raise ValueError("edge_tevs or tevs must be given")

    def flux(self,tevs,**kw):
        f0,alpha,beta=self._vas.get_output()
        return self.eval(tevs,f0,alpha,beta)
    
        # f0=self.unit*f0

        # tevs_normal=tevs/self.epiv 
        # return f0*(tevs_normal)**(-alpha-beta*np.log(tevs_normal))
    
    
    def eval(self,tevs,*args):
        f0,alpha,beta=args
        f0=self.unit*f0
        tevs_normal=tevs/self.epiv 
        return f0*(tevs_normal)**(-alpha-beta*anp.log(tevs_normal))
    

    def flux_inte(self,edge_tevs,**kw):
        f0,alpha,beta=self._vas.get_output()
        

        f0_scale=self.unit*f0
        edge_tev_temp=edge_tevs/self.epiv 
        #edge_tev_temp=self.data_set.edge_tev/self.epiv_tev
        
        #method 0
        #  almost perfect
        if beta>0:
                temp1=-f0_scale*edge_tevs*np.sqrt(math.pi)*(edge_tev_temp)**(-alpha-beta*np.log(edge_tev_temp))/(2*np.sqrt(beta))
                temp2=scipy.special.erfcx((-1+alpha+2*beta*np.log(edge_tev_temp))/(2*np.sqrt(beta)))
                temp=temp1*temp2
        elif beta<0:
                temp1=-f0_scale*edge_tevs*(edge_tev_temp)**(-alpha-beta*np.log(edge_tev_temp))/(math.sqrt(-beta))

                xp=xptool.get_array_module(edge_tevs)
                if xp is np:
                    temp2=scipy.special.dawsn((-1+alpha+2*beta*np.log(edge_tev_temp))/(2*math.sqrt(-beta)))
                else:
                    temp2=xp.array(scipy.special.dawsn((-1+alpha+2*beta*np.log(edge_tev_temp.get()))/(2*math.sqrt(-beta))))

                temp=temp1*temp2
        else:
            temp=edge_tevs*(edge_tev_temp)**(-alpha)/(1-alpha)*f0_scale
                
        excess=np.diff(temp,axis=-1)

        '''
        #method 1  useful, fast, less precise
        n_sample=10000
        temp=cp.linspace(cp.log10(self.data_set.edge_tev[0]),cp.log10(self.data_set.edge_tev[-1]),(n_sample)*(len(self.data_set.edge_tev)-1)+1)
        width_sample=cp.diff(cp.power(10,temp))
        center_sample=cp.power(10,cp.diff(temp)/2+temp[:-1])
        values_integral=f0*(center_sample/self.epiv_tev)**(-alpha-beta*cp.log(center_sample/self.epiv_tev))*width_sample
        excess,_=cp.histogram(center_sample,weights=values_integral,bins=self.data_set.edge_tev)
        '''

        
        '''
        #method 2
        if True:
            temp1=(alpha-1)**2/(4*beta)
            temp2=cp.log(f0*self.epiv_tev*cp.sqrt(cp.pi)/(2*cp.sqrt(beta)))+temp1
            temp2=cp.exp(temp2)
            temp3=-cupyx.scipy.special.erfc((-1+alpha+2*beta*cp.log(self.data_set.edge_tev/self.epiv_tev))/(2*cp.sqrt(beta)))
            temp4=temp2*temp3
            excess=(temp4[1:]-temp4[:-1])
        '''

        '''
        #method 3,  too slow to finish job!!!!!
        
        temp4=[]
        temp=sympy.sympify("f0*exp((alpha+1)**2/(4*beta))*epiv*sqrt(pi)/(2*sqrt(beta))*(-erfc((-1+alpha+2*beta*log(e/epiv))/(2*sqrt(beta))))",locals={"beta":sympy.symbols("beta")})
        for i in range(len(self.data_set.edge_tev)):
            e=float(self.data_set.edge_tev[i].get())
            temp4.append(temp.evalf(subs={"f0":f0,"alpha":alpha,"beta":beta,"epiv":3,"e":e},n=30))

        excess=cp.empty(shape=(len(self.data_set.edge_tev)-1,))
        for i in range(len(excess)):
            excess[i]=float(sympy.re(temp4[i+1]-temp4[i]))
        '''

        '''
        #method 4   useful
        f1=ROOT.TF1("f1","[f0]*(x/[epiv])**(-[alpha]-[beta]*log(x/[epiv]))")
        f1.SetParameter("f0",f0)
        f1.SetParameter("alpha",alpha)
        f1.SetParameter("beta",beta)
        f1.SetParameter("epiv",self.epiv_tev)
        excess=cp.empty(shape=(len(self.data_set.edge_tev)-1,))
        for i in range(len(self.data_set.edge_tev)-1):
            excess[i]=f1.Integral(self.data_set.edge_tev[i],self.data_set.edge_tev[i+1])
        '''
    
        #np.nan_to_num(excess,copy=False,nan=np.inf,posinf=None,neginf=None)

        # self.f0_last=f0 
        # self.alpha_last=alpha 
        # self.beta_last=beta 
        # self.excess_energy_last=excess 
        
        return excess 


class powerecut(base):
    '''
    f0,alpha,beta
    '''
    def __init__(self, f0=None,alpha=None,ecut=None, **kw) -> None:
        if f0 is None:
            f0=base_variable.variable("f0",100,None,0)
        if alpha is None:
            alpha=base_variable.variable("alpha",2.6,None,1,5)
        if ecut is None:
            ecut=base_variable.variable("ecut",50,None,1/10)

        super().__init__(f0,alpha,ecut, **kw)

        self._name="powerecut"
        self.tevs=None 
        self.is_in_fit=False

    

    def flux(self,tevs,**kw):
        f0,alpha,ecut=self._vas.get_output()
        f0=self.unit*f0
        xp=xptool.get_array_module(tevs)
        return f0*((tevs/self.epiv)**(-alpha)*anp.exp(-(tevs/ecut)))


    
    # def flux(self,*,tevs=None,edge_tevs=None,**kw):
    #     f0,alpha,ecut=self._vas.get_output()
    #     f0=self.unit*f0

    #     if tevs is not None:
    #         return f0*((tevs/self.epiv)**(-alpha)*np.exp(-(tevs/ecut)))
    #     elif edge_tevs is not None:
    #         num=2**5+1
    #         if self.is_in_fit:
    #             if self.tevs is None:
    #                 self.tevs=np.geomspace(edge_tevs[:,0],edge_tevs[:,1],num=num,endpoint=True,axis=-1)

    #             xs=self.tevs
    #         else:
    #             xs=np.geomspace(edge_tevs[:,0],edge_tevs[:,1],num=num,endpoint=True,axis=-1)
    #         ys=f0*((xs/self.epiv)**(-alpha)*np.exp(-(xs/ecut)))
    #         return np.trapz(y=ys,x=xs,axis=-1)
        
    #     else:
    #         raise ValueError("edge_tevs or tevs must be given")
        


__all__=["powerlaw","logparabola","powerecut"]