#import numpy as np
from autoray import numpy as anp
import autoray
import math 


class fun_hnd(object):
    def __init__(self,hnd,edges,discrete=None):
        '''
        hnd: 
        edges: list of np.ndarray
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
        sigmaxs: np.ndarray, shape: (nergest,2), ->
        and must be: (nergest, (sigmamax, sigmamin))
        zs: np.ndarray, shape: (nergest)
        volume: dra * ddec
        output: \frac{d N}{d dra d ddec cos(ddec) } * ( dra * ddec * cos(dec) )
        so: N= \int output d dra d ddec = \int output d ra_s d dec_s
        
        '''
        
        zs=anp.stack([zs,1-zs],axis=-1)
        assert (zs>=0).all() and (zs<=1).all(),f"zs must be in range (0, 1), {zs}"

        self._volume=volume

        self._zs=zs 
        self._sigmas=sigmas
        self._sigmas2=sigmas**2

        self._factor2=1/(2*math.pi*self._sigmas2)*self._zs*self._volume
        
    
    def get_sigma_max(self,iergests,dec0):
        return self._sigmas[iergests,:].max().item()


    
    def __call__(self,ras,decs,dras,ddecs,iergest):
        '''
        x: np.ndarray
        z: np.ndarray
        output: np.ndarray, 

        # function:
        # input: ras,decs,dras,ddecs,inhit;
       

        '''
        if not isinstance(iergest,int):
            #assert iergest.size==1,"iergest must be a scalar"
            iergest=iergest.item()
        
        decs_s=decs-ddecs 
        # drs=2*anp.sqrt(anp.arcsin(anp.sin(ddecs/2)**2+anp.cos(ddecs))*anp.cos(decs_s)*anp.sin(dras/2)**2)
        temp1=anp.sin(ddecs/2)**2
        temp2=anp.sin(dras/2)**2
        drs=2*anp.arcsin(anp.sqrt(temp1+anp.cos(decs)*anp.cos(decs_s)*temp2))
        #drs=2*anp.arcsin(anp.sqrt(anp.sin(ddecs/2)**2+anp.cos(decs)*anp.cos(decs_s)*anp.sin(dras/2)**2))
        #print("shape",drs.shape)
        #print("0 element",temp1.flatten()[0],temp2.flatten()[0],drs.flatten()[0])
        
        # from . import umath
        # temp=umath.distance(ras,decs,ras-dras,decs-ddecs)
        # print("max",(temp-drs).abs().max())

        vs=self._factor2[iergest,0]*anp.exp(-drs**2/(2*self._sigmas2[iergest,0]))
        vs+=self._factor2[iergest,1]*anp.exp(-drs**2/(2*self._sigmas2[iergest,1]))

        vs*=(anp.cos(decs))
        return vs 
        

class fun_psf_km2a(object):        
    def __init__(self,sigmas,iergest,edge_dec,volume):
        '''
        sigmaxs: np.ndarray, shape: (nergest,ndec)
        volume: dra * ddec
        output: \frac{d N}{d dra d ddec cos(ddec) } * (dra * ddec * cos(dec) )
        so: N= \int output d dra d ddec = \int output d ra_s d dec_s
        '''

        sigmas2=sigmas**2
        factor=1/(2*math.pi*sigmas2)*volume

        self._sigmas=sigmas
        self._volume=volume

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
        drs=2*anp.sqrt(anp.arcsin(anp.sin(ddecs/2)**2+anp.cos(decs)*anp.cos(decs_s)*anp.sin(dras/2)**2))

        vs=factor*anp.exp(-drs**2/(2*sigma2))
        vs*=(anp.cos(decs))
        
        return vs
    
    

