from abc import ABC,abstractmethod

import numpy as np
#import scipy 
import math 

import autoray 
from autoray import numpy as anp 
import uproot 

import copy 
import os 
import autoray
import torch 

from .. import util 

from .  import _core_model as _core_model
from . import base_variable
import logging 
logger=logging.getLogger(__name__)


base=_core_model.base_space

class const_space(base):
    def flux(self,ras,decs,**kw):
        shape=np.broadcast_shapes(np.shape(ras),np.shape(decs))
        return anp.ones(shape,like=ras)
        
    

class base_special(base):
    pass 



class point(base_special):
    is_instanced=False 
    def __init__(self,ra0=None,dec0=None, *args, **kw) -> None:
        '''
        ra0,dec0,sigma, unit: deg
        sigma: only consider abs(sigma)
        '''
        if ra0 is None:
            ra0=base_variable.variable("ra0",0,None,-180,180)
        if dec0 is None:
            dec0=base_variable.variable("dec0",0,None,-90,90)

        super().__init__(ra0,dec0,*args, **kw)

        self._name="point"

        if not point.is_instanced:
            logger.info("point souce is represented by a flat distribution in a space bin")
        point.is_instanced=True

        # if not self.enable_psf:
        #     logger.warning("point source without psf is permited, auto set enable_psf=True")
        #     self.enable_psf=True 

    def get_center(self):
        ra0,dec0=self._vas.get_output()
        if not isinstance(ra0,(int,float)):
            ra0=ra0.item()
            dec0=dec0.item()
        ra0=ra0/180*math.pi
        dec0=dec0/180*math.pi
        #ra0,dec0=map(np.deg2rad,[ra0,dec0])       
        return ra0,dec0 
    
    def flux(self,*,ras,decs,**kw):
        r'''
        a flat distribution along a space bin
        '''
        ra0,dec0=self._vas.get_output()
        ra0=ra0/180*math.pi
        dec0=dec0/180*math.pi       
        #ra0,dec0=map(np.deg2rad,[ra0,dec0])
        
        volume=math.cos(dec0)*(np.deg2rad(0.1).item())**2
        v=1/volume
        shape=np.broadcast_shapes(np.shape(ras),np.shape(decs))
        out=anp.zeros(shape=shape,like=ras)
        sel=(anp.abs(ras-ra0)<np.deg2rad(0.05))&(anp.abs(decs-dec0)<np.deg2rad(0.05))
        out[sel]=v 
        return out


        # out=xp.zeros_like(ras)
        # sel=(ras==ra0)&(decs==dec0)
        # out[sel]=np.inf
        # return out 
    
        # #sigma=np.abs(psf)
            
        # drs=util.math.distance(ras,decs,ra0,dec0)

        # value_int=util.math.integrate_gaus(sigma)

        # return np.exp(-0.5*drs**2/sigma**2)/value_int




class gaus(base_special):
    def __init__(self,ra0=None,dec0=None,sigma=None,*args, **kw) -> None:
        '''
        ra0,dec0,sigma, unit: deg
        sigma: only consider abs(sigma)
        '''
        if ra0 is None:
            ra0=base_variable.variable("ra0",83.63,None,-180,360)
        if dec0 is None:
            dec0=base_variable.variable("dec0",22.02,None,-40,90)
        if sigma is None:
            sigma=base_variable.variable("sigma",1,None,-10,10)


        super().__init__(ra0,dec0,sigma,*args, **kw)

        self._name="gaus"
    

    def get_center(self):
        ra0,dec0,sigma=self._vas.get_output()
        if not isinstance(ra0,(int,float)):
            ra0=ra0.item()
            dec0=dec0.item()
        
        ra0,dec0=map(np.deg2rad,[ra0,dec0])    
        return ra0,dec0 
    
        
    # def is_source_region(self,ras,decs):
    #     '''
    #     return NDArray or bool 
    #     '''
    #     ra0,dec0,sigma=self._vas.get_output() 
    #     ra0,dec0,sigma=map(np.deg2rad,[ra0,dec0,sigma])
    #     sigma=np.abs(sigma)

    #     drs=util.math.distance(ras,decs,ra0,dec0)
    #     return drs<3*sigma 
    

    def flux(self,ras,decs,**kw):
        ra0,dec0,sigma=self._vas.get_output() 
        
        ra0=ra0/180*math.pi
        dec0=dec0/180*math.pi
        sigma=sigma/180*math.pi

        #ra0,dec0,sigma=map(np.deg2rad,[ra0,dec0,sigma])
        sigma2=sigma*sigma

        #sigma=np.sqrt(sigma**2+psf**2)

        drs=util.umath.distance(ras,decs,ra0,dec0)
        vs=anp.exp(-0.5*drs**2/sigma2)
        value_int=util.umath.integrate_gaus(sigma)

        # import torch 
        # temp=torch.linspace(-5,5,101,device=ras.device)
        # temp=(temp[:-1]+temp[1:])/2
        # temp=temp/180*math.pi
        # ratemp=temp+ra0 
        # dectemp=temp+dec0
        # drstemp=util.umath.distance(ratemp[:,None],dectemp[None,:],ra0,dec0)
        # value_int_numeric=(anp.exp(-0.5*drstemp**2/sigma2)*anp.cos(temp[None,:])).sum()*(0.1/180*math.pi)**2
        # print(f"value_int, sigma, formula, numeric: {sigma.item()/math.pi*180:.3f} {value_int}  {value_int_numeric}  {value_int_numeric/value_int-1}")

        return  vs/value_int
        #cause serious wrong in some cases
        
        #vs=np.exp(-0.5*drs**2/sigma**2)/value_int
        #logger.info(f"sum {np.sum(vs)*np.cos(dec0)*np.deg2rad(0.1)**2}")
        # if sigma!=0:
            
        #     vs=np.exp(-0.5/sigma/sigma*drs*drs)
        #     value_int=util.math.integrate_gaus(sigma)
        #     #values_int=np.sum(vs)
        #     if np.isinf(value_int) or value_int==0:
        #         vs=np.zeros_like(drs)
        #         index=np.argmin(drs)
        #         vs.reshape(-1)[index]=1
        #     else:
        #         vs=vs/value_int

        #         # values_int_formula=util.math.integrate_gaus(sigma)
        #         # if values_int<values_int_formula*0.9:
        #         #     vs=vs/values_int_formula
        #         # else:
                    
        #         #index=index[0]# assumping only one
        #         #if drs.reshape(-1)[index]<np.deg2rad(0.1):
        #         # vs=np.zeros_like(drs)
        #         # vs.reshape(-1)[np.argmin(drs)]=1
                
        #     #elif values_int!=0:
        #     #    vs=vs/values_int
            
        # else:
        #     vs=np.zeros_like(drs)
        #     index=np.argmin(drs)
        #     #index=index[0]# assumping only one
        #     if drs.reshape(-1)[index]<np.deg2rad(0.1):
        #         vs.reshape(-1)[index]=1

        # return vs

class ellipse(base_special):

    def __init__(self,ra0=None,dec0=None,sigmax=None,sigmay=None,theta=None,*args, **kw) -> None:
        '''
        ra0,dec0,sigma, unit: deg
        sigma: only consider abs(sigma)
        '''
        if ra0 is None:
            ra0=base_variable.variable("ra0",83.63,None,-180,360)
        if dec0 is None:
            dec0=base_variable.variable("dec0",22.02,None,-40,90)

        if sigmax is None:
            sigmax=base_variable.variable("sigmax",0.2)
        if sigmay is None:
            sigmay=base_variable.variable("sigmay",0.2)
        if theta is None:
            theta=base_variable.variable("theta",0,None,-180,360)


        super().__init__(ra0,dec0,sigmax,sigmay,theta,*args, **kw)

        self._name="ellipse"
    

    def get_center(self):
        ra0,dec0,_,_,_=self._vas.get_output()
        if not isinstance(ra0,(int,float)):
            ra0=ra0.item()
            dec0=dec0.item()
  
        ra0,dec0=map(np.deg2rad,[ra0,dec0])    
        return ra0,dec0 
    
    def flux(self,ras,decs,**kw):
        ra0,dec0,sigma1,sigma2,theta=self._vas.get_output()
        ra0,dec0,sigma1,sigma2,theta=map(lambda item:item/180*math.pi,[ra0,dec0,sigma1,sigma2,theta])
        #ra0,dec0,sigma1,sigma2,theta=map(np.deg2rad,[ra0,dec0,sigma1,sigma2,theta])

        theta=-theta # after this, theta is the clock-wise angle from the x-axis to the major axis of the ellipse

        sigmax2=sigma1**2 
        sigmay2=sigma2**2

        factor=1/(2*math.pi*anp.sqrt(sigmax2*sigmay2))
        
        dra=ras-ra0 
        ddec=decs-dec0 

        dra2=dra**2 
        ddec2=ddec**2
        draddec=dra*ddec 

        #(simgax^2 Cos[theta]^2 + sigmay^2 Sin[theta]^2) xx^2
        #(simgay^2 Cos[theta]^2 + sigmax^2 Sin[theta]^2) yy^2
        fxx=1/sigmax2*anp.cos(theta)**2+1/sigmay2*anp.sin(theta)**2
        fyy=1/sigmay2*anp.cos(theta)**2+1/sigmax2*anp.sin(theta)**2
        fxy=anp.sin(2*theta)*(1/sigmay2-1/sigmax2)
        
        q2=fxx*dra2+fyy*ddec2+fxy*draddec
        vs=anp.exp(-0.5*q2)*(factor)
        
        return vs 



        # sigma1_square=sigma1*sigma1
        # sigma2_square=sigma2*sigma2

        # #rotate map
        # ras_old=ras
        # decs_old=decs

        # v2=-anp.cos(decs_old)*anp.sin(ra0-ras_old)
        # v3=-anp.cos(decs_old)*anp.cos(ra0-ras_old)*anp.sin(dec0)+anp.cos(dec0)*anp.sin(decs_old)
        # #v2=cp.cos(-dec_rad)*cp.cos(decs_old)*cp.cos(ras_old)*cp.sin(-ra_rad)-cp.sin(-dec_rad)*cp.sin(decs_old)*cp.sin(-ra_rad)+cp.cos(decs_old)*cp.cos(-ra_rad)*cp.sin(ras_old)
        # #v3=cp.cos(decs_old)*cp.cos(ras_old)*cp.sin(-dec_rad)+cp.cos(-dec_rad)*cp.sin(decs_old)
        # decs_rad_new=anp.arcsin(v3)
        # ras_rad_new=anp.arcsin(v2/anp.cos(decs_rad_new))

        # xs=ras_rad_new*anp.cos(theta)+anp.sin(theta)*decs_rad_new
        # ys=ras_rad_new*anp.sin(-theta)+anp.cos(theta)*decs_rad_new 
        # factor=1/(2*math.pi*anp.sqrt(sigma1*sigma2))
        # vs=factor*anp.exp(-0.5/sigma1_square*xs*xs-0.5/sigma2_square*ys*ys)   
        # return vs 
        

class disk(base_special):
    def __init__(self, ra0=None,dec0=None,dr=None,*args, **kw) -> None:
        '''
        ra0,dec0,sigma, unit: deg
        dr: only consider abs(dr)
        '''
        if ra0 is None:
            ra0=base_variable.variable("ra0",83.63,None,-180,360)
        if dec0 is None:
            dec0=base_variable.variable("dec0",22.02,None,-40,90)
        if dr is None:
            dr=base_variable.variable("dr",0.5,None,-10,10)


        super().__init__(ra0,dec0,dr,*args, **kw)

        self._name="disk",
    
    def get_center(self):
        ra0,dec0,dr=self._vas.get_output()  
        if not isinstance(ra0,(int,float)):
            ra0=ra0.item()
            dec0=dec0.item()

        ra0,dec0=map(np.deg2rad,[ra0,dec0])   
        return ra0,dec0

        
    def is_source_region(self,ras,decs):
        '''
        return NDArray or bool 
        '''
        ra0,dec0,dr=self._vas.get_output() 
        ra0=ra0/180*math.pi 
        dec0=dec0/180*math.pi 
        dr=dr/180*math.pi 

        #ra0,dec0,dr=map(np.deg2rad,[ra0,dec0,dr])
        dr=np.abs(dr)


        drs=util.umath.distance(ras,decs,ra0,dec0)
        return drs<dr
    
    def flux(self,ras=None,decs=None,**kw):
        ra0,dec0,dr=self._vas.get_output()    
        ra0=ra0/180*math.pi 
        dec0=dec0/180*math.pi 
        dr=dr/180*math.pi     

        #ra0,dec0,dr=map(np.deg2rad,[ra0,dec0,dr])
        dr=anp.abs(dr)

        drs=util.umath.distance(ras,decs,ra0,dec0)
        
        
        if autoray.infer_backend(ras)=="torch":
            import torch 
            result=torch.empty_like(ras)
        else:
            result=anp.empty_like(ras)
        sel=drs<dr 
        result[sel]=torch.tensor(1/(math.pi*dr**2))
        return result


        
        # result=anp.empty_like(ras)
        # rout=dr+np.deg2rad(0.05)
        # rin=dr-np.deg2rad(0.05)

        # rout=dr+np.deg2rad(0.1)
        # rin=dr-np.deg2rad(0.1)

        # sel_in=drs<rin
        # sel_out=drs>rout
        # sel_mid=~(sel_in | sel_out)

        # h=1/(1/3*math.pi*(rout**2-rin**2))
        # k=h/(rout-rin)
        # result[sel_in]=h
        # result[sel_out]=0
        # result[sel_mid]=(drs[sel_mid]-rin)*k

        # # ddr=min(np.deg2rad(0.03),dr/6)
        # # threshold=autoray.infer_backend(ras).array([dr-ddr,dr,np.sqrt(2*dr**2-(dr-ddr)**2)])

        # # result=(drs[:,None]<threshold[None,:]).astype(np.float64).mean(axis=-1)*(1/(math.pi*dr**2))

        # return result 

class template(base, ABC):
    @abstractmethod
    def flux(self,ras,decs):    
        backend=autoray.infer_backend(ras)
        if backend!=self.backend:
            if self.backend=="torch":
                import torch 
                ras=torch.asarray(ras,device=self.device)
                decs=torch.asarray(decs,device=self.device)
            else:
                return NotImplemented
        
        vs=self._fun(ras,decs)

        if backend!=self.backend:
            if backend=="numpy":
                vs=autoray.to_numpy(vs)
            else:
                return NotImplemented
        return vs



class template_customize(base):
    def __init__(self, hist,**kw):
        h2d_density,edge_ra,edge_dec=hist
            
        self._fun=util.fun.fun_hnd(h2d_density,[edge_ra,edge_dec])

        super().__init__(**kw)


    def __repr__(self):
        return "<template>"


class template_special(template):
    def __init__(self,**kw) -> None:
        r'''
        test.root:hTemp_ana  
        '''
        
        kw.setdefault("infile",None)
        kw.setdefault("backend","torch")
        kw.setdefault("device","cuda" if torch.cuda.is_available() else "cpu")
        
        super().__init__(**kw) 

    def _load_hist(self):

        
        obj=uproot.open(self.infile)
        h2d=obj.values()
        edge_ra=obj.axis(0).edges()
        edge_dec=obj.axis(1).edges()
        edge_ra=np.deg2rad(edge_ra)
        edge_dec=np.deg2rad(edge_dec)

        slice_ra,slice_dec=util.umath.nonzero_slice(h2d)
        h2d=copy.deepcopy(h2d[slice_ra,slice_dec])
        i0_ra,i1_ra=slice_ra.start,slice_ra.stop
        i0_dec,i1_dec=slice_dec.start,slice_dec.stop
        edge_ra=copy.deepcopy(edge_ra[i0_ra:i1_ra+1])
        edge_dec=copy.deepcopy(edge_dec[i0_dec:i1_dec+1])

        width_ra=anp.diff(edge_ra)
        width_dec=anp.diff(edge_dec)
        decs=(edge_dec[:-1]+edge_dec[1:])/2
        
        h2d_density=h2d 

        value_int=(h2d_density*(width_ra[:,None]*(width_dec[None,:]*anp.cos(decs[None,:])))).sum()
        h2d_density=h2d_density/value_int


        # value_int=h2d.sum()
        # #value_int=(h2d*width_ra[:,None]*width_dec[None,:]*anp.cos(decs[None,:])).sum()
        # h2d=h2d/value_int
        if self.backend=="torch":
            import torch
            h2d_density=torch.asarray(h2d_density,device=self.device)
            edge_ra=torch.asarray(edge_ra,device=self.device)
            edge_dec=torch.asarray(edge_dec,device=self.device)

        return h2d_density,edge_ra,edge_dec
            

        
    def _load(self):
        if hasattr(self,"_fun") and self._fun is not None:
            return 
        h2d_density,edge_ra,edge_dec=self._load_hist()
        self._fun=util.fun.fun_hnd(h2d_density,[edge_ra,edge_dec])


    def flux(self,ras,decs):
        self._load()
        return super().flux(ras,decs)


class dust(template_special):
    def __init__(self,**kw) -> None:
        infile=os.path.join(os.path.dirname(__file__), "template_lib/gll_dust_process_Eqm.root:hTemp_ana")
        #assert "infile" not in kw, f"input {infile} is hard coded, please use dust_local_hu instead"
        kw["infile"]=infile
        #kw.setdefault("infile",infile)
        super().__init__(**kw)

    def __repr__(self):
        return f"{self.__class__.__name__}({self.infile})"
        
class dust_local(dust):
    def __init__(self,*,ra0,dec0,radius,**kw) -> None:
        
        super().__init__(ra0=ra0,dec0=dec0,radius=radius,**kw)
        
    def _load(self):
        if hasattr(self,"_fun") and self._fun is not None:
            return 
        
        h2d_density,edge_ra,edge_dec=self._load_hist()
        
        ras=(edge_ra[:-1]+edge_ra[1:])/2
        decs=(edge_dec[:-1]+edge_dec[1:])/2
        drs=util.umath.distance(ras[:,None],decs[None,:],self.ra0,self.dec0)
        sel=drs<self.radius
        h2d_density[sel]=0

        slice_ra,slice_dec=util.umath.nonzero_slice(h2d_density)

        h2d_density=copy.deepcopy(h2d_density[slice_ra,slice_dec])
        edge_ra=copy.deepcopy(edge_ra[slice_ra.start:slice_ra.stop+1])
        edge_dec=copy.deepcopy(edge_dec[slice_dec.start:slice_dec.stop+1])

        #ras=(edge_ra[:-1]+edge_ra[1:])/2
        width_ra=anp.diff(edge_ra)
        width_dec=anp.diff(edge_dec)
        decs=width_dec/2+edge_dec[:-1]
        value_int=(h2d_density*(width_ra[:,None]*width_dec[None,:]*anp.cos(decs[None,:]))).sum()
        h2d_density/=value_int 

        self._fun=util.fun.fun_hnd(h2d_density,[edge_ra,edge_dec])
        

class dust_local_hu(dust):
    def __init__(self,*,ra0,dec0,radius,**kw):
        
        kw["ra0"]=ra0
        kw["dec0"]=dec0
        kw["radius"]=radius
        kw.setdefault("_comment","unit: 1/(TeV cm^2 s sr)")
        super().__init__(**kw)
        

    def _load(self):
        h2d_density,edge_ra,edge_dec=self._load_hist()
        
        ras=(edge_ra[:-1]+edge_ra[1:])/2
        decs=(edge_dec[:-1]+edge_dec[1:])/2
        drs=util.umath.distance(ras[:,None],decs[None,:],self.ra0,self.dec0)
        sel=drs>self.radius
        h2d_density[sel]=0

        slice_ra,slice_dec=util.umath.nonzero_slice(h2d_density)

        h2d_density=copy.deepcopy(h2d_density[slice_ra,slice_dec])
        edge_ra=copy.deepcopy(edge_ra[slice_ra.start:slice_ra.stop+1])
        edge_dec=copy.deepcopy(edge_dec[slice_dec.start:slice_dec.stop+1])

        #ras=(edge_ra[:-1]+edge_ra[1:])/2
        width_ra=anp.diff(edge_ra)
        width_dec=anp.diff(edge_dec)
        decs=width_dec/2+edge_dec[:-1]
        value_int=(h2d_density*(width_ra[:,None]*width_dec[None,:]*anp.cos(decs[None,:]))).sum()
        h2d_density/=value_int 

        logger.debug(f"Normalization check: Integral of density * dOmega = {value_int:.4f}") # value_int should be 1 after normalization


        solid_angle = 2 * math.pi * (1 - anp.cos(self.radius))
        logger.debug(f"Region radius: {self.radius/math.pi*180:.2f} deg, Solid angle: {solid_angle:.4f} sr")

        h2d_density*=solid_angle # make f0 means flux/dOmega


        self._fun=util.fun.fun_hnd(h2d_density,[edge_ra,edge_dec])
        

    def flux(self,ras,decs):        
        return super().flux(ras,decs)


# class symmety(base_special):
#     def get_center(self):
#         raise NotImplemented
    
#     def flux(self,ras,decs):
#         ra0,dec0=self.get_center()
#         if not isinstance(ra0,(int,float)):
#             ra0=ra0.item()
#             dec0=dec0.item()
            
#         drs=util.umath.distance(ras,decs,ra0,dec0)
#         return self.flux_dr(self,drs)
    
#     def flux_dr(self,drs):
#         return NotImplemented
    


__all__=["point","gaus","ellipse","disk","template"]


