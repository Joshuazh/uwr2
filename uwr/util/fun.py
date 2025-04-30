#import numpy as np
from autoray import numpy as anp
import autoray
import math 
import copy 
import numpy as np 

from . import umath

class fun_hnd(object):
    def __init__(self,hnd,edges,discrete=None):
        '''
        hnd: 
        edges: list of NDArray
        discrete=[False,False,...]
        backend: 'numpy' or 'cupy' 
        '''

        assert len(hnd.shape)==len(edges),"shape of hnd must be equal to len(edges)"
        
        if discrete is None:
            discrete=[False]*len(edges)

        self._discrete=discrete

        _edges=[]
        _hnd=hnd
        for i,edge_ in enumerate(edges):
            backend=autoray.infer_backend(edge_)

            if self._discrete[i]:
                assert anp.unique(edge_).shape[0]==edge_.shape[0],"discrete values must be unique"
                index_max=anp.max(edge_).item()
                if backend=="torch":
                    import torch 
                    ibin=torch.full(size=(index_max+1,),fill_value=-10000,dtype=int,device=edge_.device)
                    ibin[edge_]=anp.arange(len(edge_),like=edge_,device=edge_.device)
                else:
                    ibin=anp.full(shape=(index_max+1,),fill_value=-10000,dtype=int,like=edge_)
                    ibin[edge_]=anp.arange(len(edge_),like=edge_)
                _edges.append(ibin)
            else:
                shape_temp=list(_hnd.shape)
                shape_temp[i]=1    
                temp=anp.zeros(shape=shape_temp,like=hnd)
                _hnd=anp.concatenate([temp,_hnd,temp],axis=i)                

                if backend=="torch":
                    edge=anp.concatenate([anp.array([-math.inf],device=edge_.device,like=edge_),edge_,anp.array([math.inf],device=edge_.device,like=edge_)])
                else:
                    edge=anp.concatenate([anp.array([-math.inf],like=edge_),edge_,anp.array([math.inf],like=edge_)])
                _edges.append(edge)

        self._edges=_edges
        self._hnd=_hnd
        self._dim=len(self._edges)

    def __call__(self,*xs):
        
        index=[]
        for i in range(self._dim):
            if self._discrete[i]:
                index.append(self._edges[i][xs[i]])
            else:
                index.append(anp.searchsorted(self._edges[i],xs[i])-1)
        index=tuple(index)
        #index=tuple(anp.searchsorted(self._edges[i],xs[i])-1 for i in range(self._dim))
        return self._hnd[index]



class fun_psf_wcda(object):
    def __init__(self,sigmas,zs,volume):
        r'''
        sigmaxs: NDArray, shape: (nergest,2), ->
        and must be: (nergest, (sigmamax, sigmamin))
        zs: NDArray, shape: (nergest)
        volume: dra * ddec
        output: \frac{d N}{d dra d ddec cos(ddec) } * ( d ra * d dec * cos(dec) )
        so: N= \int output d dra d ddec = \int output d ra_s d dec_s
        
        '''
        
        if zs.shape != sigmas.shape:
            zs=anp.stack([zs,1-zs],axis=-1)
        assert (zs>=0).all() and (zs<=1).all(),f"zs must be in range (0, 1), {zs}"

        self._volume=volume
        self._zs=zs 
        self._sigmas=sigmas


        self._sigmas2=sigmas**2        
        self._factor=1/(2*math.pi*self._sigmas2)*self._zs*self._volume
        

    def get_sigma_max(self,iergests,dec0):
        return self._sigmas[iergests,:].max().item()


    def __call__(self,ras,decs,dras,ddecs,iergest):
        '''
        x: NDArray
        z: NDArray
        output: NDArray, 

        # function:
        # input: ras,decs,dras,ddecs,inhit;
       

        '''
        if not isinstance(iergest,int):
            iergest=iergest.item()
        
        decs_s=decs-ddecs 
        
        temp1=anp.sin(ddecs/2)**2
        temp2=anp.sin(dras/2)**2
        drs=2*anp.arcsin(anp.sqrt(temp1+anp.cos(decs)*anp.cos(decs_s)*temp2))

        vs=self._factor[iergest,0]*anp.exp(-drs**2/(2*self._sigmas2[iergest,0]))
        vs+=self._factor[iergest,1]*anp.exp(-drs**2/(2*self._sigmas2[iergest,1]))

        vs*=(anp.cos(decs))
        return vs 
        


class fun_psf_km2a(object):        
    def __init__(self,sigmas,iergest,edge_dec,volume):
        r'''
        sigmaxs: NDArray, shape: (nergest,ndec)
        volume: dra * ddec
        output: \frac{d N}{d dra d ddec cos(ddec) } * (dra * ddec * cos(dec) )
        so: N= \int output d dra d ddec = \int output d ra_s d dec_s
        '''

        sigmas2=sigmas**2
        factor=1/(2*math.pi*sigmas2)*volume

        self._sigmas=sigmas
        self._iergest=iergest
        self._edge_dec=edge_dec
        self._volume=volume

        self._sigmas2=sigmas2

        self._fun_sigma2=fun_hnd(sigmas2,edges=[iergest,edge_dec],discrete=[True,False])
        self._fun_factor=fun_hnd(factor,edges=[iergest,edge_dec],discrete=[True,False])

    
    def get_sigma_max(self,iergests,dec0):
        decs=anp.full_like(iergests,fill_value=dec0,like=iergests)
        sigma2=self._fun_sigma2(iergests,decs)
        return anp.sqrt(anp.max(sigma2)).item()
    
    def __call__(self,ras,decs,dras,ddecs,iergest):
        
        if not isinstance(iergest,int):
            #assert iergest.size==1,"iergest must be a scalar"
            iergest=iergest.item()
        

        sigma2=self._fun_sigma2(iergest,decs)
        factor=self._fun_factor(iergest,decs)

        decs_s=decs-ddecs 
        drs=2*anp.arcsin(anp.sqrt(anp.sin(ddecs/2)**2+anp.cos(decs)*anp.cos(decs_s)*anp.sin(dras/2)**2))

        vs=factor*anp.exp(-drs**2/(2*sigma2))
        vs*=(anp.cos(decs))
        
        return vs
    
    

class space_convolution(object):
    def __init__(self,fun_psf):
        self._fun_psf=copy.deepcopy(fun_psf)


        if isinstance(self._fun_psf,fun_psf_wcda):
            self._detector="wcda"

            self._sigmas2=self._fun_psf._sigmas2
            self._zs=self._fun_psf._zs
            self._volume=self._fun_psf._volume
            
        elif isinstance(self._fun_psf,fun_psf_km2a):
            self._detector="km2a"

            self._sigmas2=self._fun_psf._sigmas2
            self._volume=self._fun_psf._volume
            self._edge_dec=self._fun_psf._edge_dec

        else:
            raise ValueError(f"fun_psf must be fun_psf_wcda or fun_psf_km2a, but got {type(fun_psf)}")
        
    def convolve_point(self,ras,decs,iergest,ra0,dec0):
        if not isinstance(iergest,int):
            iergest=iergest.item()
        
        if self._detector=="wcda":
            sigmas2=self._sigmas2[iergest,:]
            zs=self._zs[iergest,:]
            volume=self._volume
            factor=1/(2*math.pi*sigmas2)*zs*volume

            drs=umath.distance(ras,decs,ra0,dec0)
            # dra=ras-ra0 
            # ddec=decs-dec0 
            # drs=2*anp.arcsin(anp.sqrt(anp.sin(ddec/2)**2+anp.cos(decs)*anp.cos(dec0)*anp.sin(dra/2)**2))
            drs2=drs**2
            
            vs=factor[0]*anp.exp(-drs2/(2*sigmas2[0]))
            vs+=factor[1]*anp.exp(-drs2/(2*sigmas2[1]))
            vs*=(anp.cos(decs))
            return vs 
        elif self._detector=="km2a":
            sigmas2=self._fun_psf._fun_sigma2(iergest,decs)
            volume=self._volume
            factor=1/(2*math.pi*sigmas2)*volume
            
            drs=umath.distance(ras,decs,ra0,dec0)
            # dras=ras-ra0 
            # ddecs=decs-dec0 
            # drs=2*anp.arcsin(anp.sqrt(anp.sin(ddecs/2)**2+anp.cos(ddecs)*anp.cos(dec0)*anp.sin(dras/2)**2))
            drs2=drs**2
            
            vs=factor*anp.exp(-drs2/(2*sigmas2))
            vs*=(anp.cos(decs))
            return vs
    

    def convolve_gaus(self,ras,decs,iergest,ra0,dec0,sigma):
        if not isinstance(iergest,int):
            iergest=iergest.item()

        if self._detector=="wcda":
            sigmas2=self._sigmas2[iergest,:]+sigma**2
            zs=self._zs[iergest,:]
            volume=self._volume
            factor=1/(2*math.pi*sigmas2)*zs*volume
            
            drs=umath.distance(ras,decs,ra0,dec0)

            # dra=ras-ra0 
            # ddec=decs-dec0 
            # drs=2*anp.arcsin(anp.sqrt(anp.sin(ddec/2)**2+anp.cos(decs)*anp.cos(dec0)*anp.sin(dra/2)**2))
            drs2=drs**2
            
            vs=factor[0]*anp.exp(-drs2/(2*sigmas2[0]))
            vs+=factor[1]*anp.exp(-drs2/(2*sigmas2[1]))
            vs*=(anp.cos(decs))
            return vs 
        elif self._detector=="km2a":
            sigmas2=self._fun_psf._fun_sigma2(iergest,decs)+sigma**2
            volume=self._volume
            factor=1/(2*math.pi*sigmas2)*volume
            
            drs=umath.distance(ras,decs,ra0,dec0)
            
            # dras=ras-ra0 
            # ddecs=decs-dec0 
            # drs=2*anp.arcsin(anp.sqrt(anp.sin(ddecs/2)**2+anp.cos(ddecs)*anp.cos(dec0)*anp.sin(dras/2)**2))
            drs2=drs**2
            
            vs=factor*anp.exp(-drs2/(2*sigmas2))
            vs*=(anp.cos(decs))
            return vs
        

    def convolve_ellipse(self,ras,decs,iergest,ra0,dec0,sigmax,sigmay,theta):
        theta=-theta 
        if not isinstance(iergest,int):
            iergest=iergest.item()


        if self._detector=="wcda":
            sigmas2=self._sigmas2[iergest,:]
            zs=self._zs[iergest,:]
            volume=self._volume

            
            ndim_space=len(np.broadcast_shapes(ras.shape,decs.shape))
            #ndim_sigma=len(sigmas2.shape)
            sigmas2=sigmas2[(...,)+(None,)*ndim_space]
            zs=zs[(...,)+(None,)*ndim_space]
            ras=ras[(None,)+(...,)]
            decs=decs[(None,)+(...,)]

            sigmax2=sigmas2+sigmax**2 
            sigmay2=sigmas2+sigmay**2 

            factor=1/(2*math.pi*anp.sqrt(sigmax2*sigmay2))*zs*volume
            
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
            vs=anp.exp(-0.5*q2)*factor
            vs=anp.sum(vs,axis=0)*anp.cos(decs[0,...])
            return vs 

        elif self._detector=="km2a":
            sigmas2=self._fun_psf._fun_sigma2(iergest,decs)
            volume=self._volume
            #factor=1/(2*math.pi*sigmas2)*volume
            
            #sigmas2=self._sigmas2[iergest,:]
            #zs=self._zs[iergest,:]
            #volume=self._volume

            
            sigmax2=sigmas2+sigmax**2 
            sigmay2=sigmas2+sigmay**2 

            factor=1/(2*math.pi*anp.sqrt(sigmax2*sigmay2))*volume
            #factor=1/(2*math.pi*anp.sqrt(sigmax2*sigmay2))*zs*volume
            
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
            vs=anp.exp(-0.5*q2)*(factor*anp.cos(decs))
            
            return vs
