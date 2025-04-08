import logging

import scipy.sparse 

logger=logging.getLogger(__name__)

from abc import ABC,abstractmethod
import os 
import numpy as np 
import scipy 
#import numexpr as ne 
#import gc

import ROOT 
import uproot 
import math 

import functools

from autoray import numpy as anp

from .. import datasets
from .. import models
from .. import util 

from . import _core
import torch




class base(_core.base):
        
    @staticmethod
    def is_feasible(model,data):
        if isinstance(data,datasets.data_hu) and isinstance(model,models.base_model):
            return True


        return False


class sed_space(base):
    def __init__(self, model, data, **kw) -> None:
        kw.setdefault("enable_psf",True)
        kw.setdefault("kspace",1)# make the integrarte through space more precise, but more expensive, float or int
        kw.setdefault("ksed",1)# make the integrarte through energy more precise, but more expensive, float or int
        
        kw.setdefault("force_numeric",False)

        super().__init__(model, data, **kw)


    
    def _resp_energy(self,inhits,log10tevs):
        return self._response_energy(inhits,log10tevs)
    
    def _flux_log10tev(self,log10tevs,ras_s,decs_s):
        '''
        function: \frac{d N}{d log10tev d area d t},
        unit: 1/(cm^2 s)
        '''
        tevs=10**log10tevs
        return self.model.flux(tevs=tevs,ras=ras_s,decs=decs_s)
        
        #return self.model.flux(tevs=tevs,ras=ras_s,decs=decs_s)*anp.power(10,log10tevs)*math.log(10)

    def _resp_psf(self,ras,decs,dras,ddecs,inhit):
        return self._response_psf(ras,decs,dras,ddecs,inhit)
    

    # integrate along log10tev
    def _fun_integrate_along_log10tev(self,fun_flux_sed,iergest,log10tev):
        tevs=10**log10tev
        return fun_flux_sed(tevs=tevs)*self._response_energy(iergest,log10tev)
        #return self.model.m_sed.flux(tevs)*self._response_energy(iergest,log10tev)

    # integrate along dras, ddecs    
    def _fun_integrate_along_space(self,fun_flux_space,iergest,ras,decs,dras,ddecs):
        ras_s=ras+dras
        decs_s=decs+ddecs
        return fun_flux_space(ras=ras_s,decs=decs_s)*anp.cos(decs_s)*self._response_psf(ras,decs,dras,ddecs,iergest)
        #return self.model.m_space.flux(ras_s,decs_s)*anp.cos(decs_s)*self._response_psf(ras,decs,dras,ddecs,iergest)
    
    def resp(self):
        self._ini_fit()

        iergests=self._resp_iergests
        ras=self._resp_ras 
        decs=self._resp_decs
        #edges_log10tev=self._resp_edges_log10tev
        
        #ksed=self._resp_ksed
        
        if isinstance(self.model,models._core_model.model_sum):
            ms=self.model._elements
        else:
            ms=[self.model]

        if self.data._backend=="torch":
            import torch 
            result=torch.zeros(size=self._resp_result_shape,device=self.data._device)
        else:
            result=anp.zeros(shape=self._resp_result_shape,like=ras)
        
        for m in ms:
            if self.data._backend=="torch":
                import torch 
                result_sed=torch.empty(size=self._resp_result_iergest_shape,device=self.data._device)
                result_space=torch.empty(size=self._resp_result_space_shape,device=self.data._device)
            else:
                result_sed=anp.empty(shape=self._resp_result_iergest_shape,like=self.data._backend)
                result_space=anp.empty(shape=self._resp_result_space_shape,like=self.data._backend)

            # energy
            for i in range(len(iergests)):
                fun_integrate=functools.partial(self._fun_integrate_along_log10tev,m.m_sed.flux,iergests[i:i+1,...])                    
                edges_log10tev=self._resp_list_edges_log10tev[i]
                ksed=self._resp_list_ksed[i]
                result_sed[i]=util.integrate.integrator.integrate(fun_integrate,edges_log10tev,ks=[ksed])[0,...] 


            # psf 
            if not self.enable_psf: 
                result_space=m.m_space.flux(ras,decs)
            else:
                if self.force_numeric:
                    special_space=tuple()
                else:
                    special_space=(models.space.ellipse,models.space.gaus,models.space.point)
                if not isinstance(m.m_space,special_space):
                    name=f"_cachedv_result_space_{i}"
                    if hasattr(self,name):
                        logger.debug(f"use cached result {name} for {m.m_space}")
                        result_space=getattr(self,name)
                    else:
                        for i in range(len(iergests)):
                            paras=[iergests[i:i+1,...],ras,decs]
                            shape_para=[item.shape+(1,1) for item in paras]
                            paras=[item.reshape(shape) for item,shape in zip(paras,shape_para)]

                            edges_dra=self._resp_list_edges_dra[i]
                            edges_ddec=self._resp_list_edges_ddec[i]
                            kra=self._resp_list_kra[i]
                            kdec=self._resp_list_kdec[i]

                            fun_integrate=functools.partial(self._fun_integrate_along_space,m.m_space.flux,*paras)
                            result_space[i]=util.integrate.integrator.integrate(fun_integrate,edges_dra,edges_ddec,ks=[kra,kdec])[0,...]

                    if isinstance(m.m_space,models.space.template):
                        setattr(self,name,result_space)
                        
                elif isinstance(m.m_space,models.space.point):
                    conlv=util.fun.space_convolution(self._response_psf)
                    ra0,dec0=m.m_space._vas.get_output()
                    ra0 = ra0 / 180 * math.pi
                    dec0=dec0/180*math.pi 
                    for i in range(len(iergests)):
                        result_space[i]=conlv.convolve_point(ras,decs,iergests[i],ra0,dec0)

                elif isinstance(m.m_space,models.space.gaus):
                    conlv=util.fun.space_convolution(self._response_psf)
                    ra0, dec0, sigma = m.m_space._vas.get_output()
                    ra0 = ra0 / 180 * math.pi
                    dec0 = dec0 / 180 * math.pi
                    sigma = sigma / 180 * math.pi
                    for i in range(len(iergests)):
                        result_space[i]=conlv.convolve_gaus(ras,decs,iergests[i],ra0,dec0,sigma)
                elif isinstance(m.m_space,models.space.ellipse):
                    conlv=util.fun.space_convolution(self._response_psf)
                    ra0,dec0,sigmax,sigmay,theta= m.m_space._vas.get_output()
                    ra0 = ra0 / 180 * math.pi
                    dec0 = dec0 / 180 * math.pi
                    sigmax = sigmax / 180 * math.pi
                    sigmay = sigmay / 180 * math.pi
                    theta = theta / 180 * math.pi
                    for i in range(len(iergests)):
                        result_space[i]=conlv.convolve_ellipse(ras,decs,iergests[i],ra0,dec0,sigmax,sigmay,theta)

                    
                # elif isinstance(m.m_space,models.space.point):
                #     ra0,dec0=m.m_space._vas.get_output()
                #     ra0 = ra0 / 180 * math.pi
                #     dec0=dec0/180*math.pi 

                #     dra=ras-ra0
                #     ddec=decs-dec0

                #     # Point source, no need to integrate over space
                #     for i in range(len(iergests)):                        
                #         result_space[i]=self._response_psf(ra0,dec0,dra,ddec,iergests[i])
 
                # elif isinstance(m.m_space, models.space.gaus):
                #     # Analytical computation for Gaussian spatial model
                #     ra0, dec0, sigma = m.m_space._vas.get_output()
                #     ra0 = ra0 / 180 * math.pi
                #     dec0 = dec0 / 180 * math.pi
                #     sigma = sigma / 180 * math.pi

                #     dra=ras - ra0
                #     ddec=decs - dec0

                #     if isinstance(self._response_psf,util.fun.fun_psf_wcda):
                #         temp_sigmas=self._response_psf._sigmas 
                #         temp_zs=self._response_psf._zs 
                #         temp_volumn=self._response_psf._volume
                #         temp_sigmas=(temp_sigmas**2+sigma**2)**0.5

                #         fun=util.fun.fun_psf_wcda(sigmas=temp_sigmas,zs=temp_zs,volume=temp_volumn)

                #         for i in range(len(iergests)):
                #             result_space[i]=fun(ra0,dec0,dra,ddec,iergests[i])

                #     elif isinstance(self._response_psf,util.fun.fun_psf_km2a):
                #         temp_sigmas=self._response_psf._sigmas 
                #         temp_iergest=self._response_psf._iergest
                #         temp_edge_dec=self._response_psf._edge_dec
                #         temp_valume=self._response_psf._volume

                #         temp_sigmas=(temp_sigmas**2+sigma**2)**0.5

                #         fun=util.fun.fun_psf_km2a(sigmas=temp_sigmas,iergest=temp_iergest,edge_dec=temp_edge_dec,volume=temp_valume)

                #         for i in range(len(iergests)):
                #             result_space[i]=fun(ra0,dec0,dra,ddec,iergests[i])

                # elif isinstance(m.m_space,models.space.ellipse):
                #     pass 

                else:
                    raise ValueError(f"analytical space convolution for model {m.m_space} is unimplemented yet")


            result_item=result_sed*result_space
            result+=result_item
        
        return result 
    
    def tev_percent_not_finish(self):
        self._ini_fit()

        iergests=self._resp_iergests[...,None]
        ras=self._resp_ras[...,None]
        decs=self._resp_decs[...,None]

        if self.data._detector=="wcda":
            edge_log10tev=anp.linspace(-2,3,int(50*self.ksed)+1,like=ras)
        elif self.data._detector=="km2a":
            edge_log10tev=anp.linspace(0,4,int(40*self.ksed)+1,like=ras)
        else:
            raise ValueError(f"only wcda and km2a supported, detector {self.data._detector} not support")
        
        if self.data._backend=="torch":
            edge_log10tev=edge_log10tev.to(self.data._device)

        log10tevs=((edge_log10tev[:-1]+edge_log10tev[1:])/2)[None,None,None,:]


        
        #edges_log10tev=self._resp_edges_log10tev
        
        #ksed=self._resp_ksed
        
        if isinstance(self.model,models._core_model.model_sum):
            ms=self.model._elements
        else:
            ms=[self.model]

        shape_energy=np.broadcast(iergests.shape,log10tevs.shape)
        if self.data._backend=="torch":
            import torch 
            result_sed=torch.zeros(size=shape_energy,device=self.data._device)
            result_space=torch.zeros(size=self._resp_result_space_shape,device=self.data._device)
        else:
            result_sed=anp.zeros(shape=shape_energy,like=ras)
            result=anp.zeros(shape=self._resp_result_shape,like=ras)
        
        for m in ms:
            if self.data._backend=="torch":
                import torch 
                result_sed=torch.empty(size=self._resp_result_iergest_shape,device=self.data._device)
                result_space=torch.empty(size=self._resp_result_space_shape,device=self.data._device)
            else:
                result_sed=anp.empty(shape=self._resp_result_iergest_shape,like=self.data._backend)
                result_space=anp.empty(shape=self._resp_result_space_shape,like=self.data._backend)

            for i in range(len(iergests)):

                fun_integrate=functools.partial(self._fun_integrate_along_log10tev,m.m_sed.flux,iergests[i:i+1,...])                    
                edges_log10tev=self._resp_list_edges_log10tev[i]
                ksed=self._resp_list_ksed[i]
                result_sed[i]=util.integrate.integrator.integrate(fun_integrate,edges_log10tev,ks=[ksed])[0,...]   
                

            if self.enable_psf:
                # edges_dra=self._resp_edges_dra
                # edges_ddec=self._resp_edges_ddec
                # kra=self._resp_kra
                # kdec=self._resp_kdec
                for i in range(len(iergests)):
                    paras=[iergests[i:i+1,...],ras,decs]
                    shape_para=[item.shape+(1,1) for item in paras]
                    paras=[item.reshape(shape) for item,shape in zip(paras,shape_para)]

                    edges_dra=self._resp_list_edges_dra[i]
                    edges_ddec=self._resp_list_edges_ddec[i]
                    kra=self._resp_list_kra[i]
                    kdec=self._resp_list_kdec[i]

                    fun_integrate=functools.partial(self._fun_integrate_along_space,m.m_space.flux,*paras)
                    result_space[i]=util.integrate.integrator.integrate(fun_integrate,edges_dra,edges_ddec,ks=[kra,kdec])[0,...]
    
            else:
                result_space=m.m_space.flux(ras,decs)

            result_item=result_sed*result_space
            result+=result_item
        
        return result 
    

    def tev_percent_not_use(self,percent):# same like m3d
        '''
        return shape: (nergest,)+percent.shape
        '''
        self._ini_fit()


        iergests=self._resp_iergests[...,None]
        ras=self._resp_ras[...,None]
        decs=self._resp_decs[...,None]

        if self.data._detector=="wcda":
            edge_log10tev=anp.linspace(-2,3,int(50*self.ksed)+1,like=ras)
        elif self.data._detector=="km2a":
            edge_log10tev=anp.linspace(0,4,int(40*self.ksed)+1,like=ras)
        else:
            raise ValueError(f"only wcda and km2a supported, detector {self.data._detector} not support")
        
        if self.data._backend=="torch":
            edge_log10tev=edge_log10tev.to(self.data._device)

        log10tevs=((edge_log10tev[:-1]+edge_log10tev[1:])/2)[None,None,None,:]




        shape_obs=np.broadcast_shapes(iergests.shape,ras.shape,decs.shape,log10tevs.shape)
        result=anp.zeros(shape=shape_obs,like=ras)#(nergest,nra,ndec,nlog10tev)

        if self.enable_psf:

            for i in range(len(iergests)):
                paras=[iergests[i:i+1,...],ras,decs,log10tevs]
                shape_para=[item.shape+(1,1,1) for item in paras]
                paras=[item.reshape(shape) for item,shape in zip(paras,shape_para)]
            

                fun_integrate=functools.partial(self._fun_integrate_along_space,*paras)
                edges_dra=self._resp_list_edges_dra[i]
                edges_ddec=self._resp_list_edges_ddec[i]
                kra=self._resp_list_kra[i]
                kdec=self._resp_list_kdec[i]            
                result[i]=util.integrate.integrator.integrate(fun_integrate,edges_dra,edges_ddec,ks=[kra,kdec])[0,...]

        else:
            for i in range(len(iergests)):
                paras=[iergests[i:i+1,...],ras,decs,log10tevs]
                shape_para=[item.shape+(1,1,1) for item in paras]
                paras=[item.reshape(shape) for item,shape in zip(paras,shape_para)]

                vs=self._resp_total_without_psf(*paras)
                result[i]=vs[0,...]

  

        h2d_iergest_log10tev=anp.sum(result,axis=(1,2))
        
        if isinstance(percent,(float,int)):
            vs=anp.empty(shape=(h2d_iergest_log10tev.shape[0],),like=ras)
        else:
            vs=anp.empty(shape=(h2d_iergest_log10tev.shape[0],)+percent.shape,like=ras)
        
        for i in range(len(h2d_iergest_log10tev)):
            dist=scipy.stats.rv_histogram((h2d_iergest_log10tev[i],edge_log10tev),density=False)
            vs[i]=(dist.ppf(percent))

        vs=anp.power(10,vs)# log10tev -> tev
        return vs 
    
    
    def _ini_fit(self):        
        if hasattr(self,"_is_ini_fit") and self._is_ini_fit:
            return self._is_ini_fit
    
        # function: 
        # input: inhits,log10tevs; 
        # output: \frac{d N}{d log10tev}, in every iergest bin
        # out: N=\int output d log10tev
        # output: N_{obs} / (flux * ( TeV * sec * cm^2))


        self._response_energy=self._load_sed()

        # for resp() use
        iergests=self.data.iergests
        ras=self.data.center_ra
        decs=self.data.center_dec

        iergests=iergests[:,None,None]
        ras=ras[None,:,None]
        decs=decs[None,None,:]

        shape_obs=np.broadcast_shapes(iergests.shape,ras.shape,decs.shape)
        dim_obs=len(shape_obs)
        shape_temp=(1,)*dim_obs+(2,)



        if self.data._backend=="torch":
            edges_log10tev=anp.linspace(-2,4,71,like=ras,device=self.data._device)
        else:
            edges_log10tev=anp.linspace(-2,4,71,like=ras)

        log10tevs=(edges_log10tev[:-1]+edges_log10tev[1:])/2
        list_edges_log10tev=[]
        list_ksed=[]
        for ierg in iergests.flatten():      
            iergs=anp.full_like(log10tevs,fill_value=ierg,dtype=int)
            h1d=self._response_energy(iergs,log10tevs)
            if self.data._backend=="torch":
                temp=anp.nonzero(h1d,as_tuple=True)[0]# torch is different
            else:
                temp=anp.nonzero(h1d)[0]
            index0,index1=temp[0],temp[-1]+1
            v=anp.array([edges_log10tev[index0],edges_log10tev[index1]],like=ras)
            v=v.reshape(shape_temp)
            list_edges_log10tev.append(v)
            list_ksed.append(int((index1-index0)*self.ksed))


        if self.data._backend=="torch":
            list_edges_log10tev=[item.to(self.data._device) for item in list_edges_log10tev]


        self._resp_iergests=iergests
        self._resp_ras=ras
        self._resp_decs=decs

        self._resp_list_edges_log10tev=list_edges_log10tev
        self._resp_list_ksed=list_ksed
        #self._resp_edges_log10tev=edges_log10tev
        
        self._resp_result_shape=shape_obs
        self._resp_result_iergest_shape=iergests.shape
        self._resp_result_space_shape=np.broadcast_shapes(iergests.shape,ras.shape,decs.shape)
        
        # if self.data._backend=="torch":
        #     import torch 
        #     self._resp_result_sed=torch.zeros(size=shape_sed,device=self.data._device)
        #     self._resp_result_space=torch.zeros(size=shape_space,device=self.data._device)

        #     #self._resp_result=torch.zeros(size=shape_obs,device=self.data._device)
        # else:
        #     self._resp_result_sed=anp.zeros(shape=shape_sed,like=ras)
        #     self._resp_result_space=anp.zeros(shape=shape_space,like=ras)
        #     #self._resp_result=anp.zeros(shape=shape_obs,like=ras)

        if isinstance(self.model,models._core_model.model_sum):
            self._ms=self.model._elements
        else:
            self._ms=[self.model]

        if self.enable_psf:
            r'''
            # function:
            # input: ras,decs,dras,ddecs,inhit;
            # output: \frac{d N}{d dras d decs cos(decs) * ( d dra d ddec) } * ( d dras d decs cos(decs) ) , in every iergest bin, every ras,decs bin (already considered bin volume w.r.t. ras_obs,dec_obs)

            output: \frac{d N}{d dra d ddec cos(ddec) d ra d dec cos(dec)} * (dra * ddec * cos(dec))
            so: N= \int output (d dra d ddec)
            '''
            self._response_psf=self._load_space()
                    

            _,dec0=self.model.get_center()
            if dec0 is None:
                _,dec0=self.data.get_center()



            # sigmamax=self._response_psf.get_sigma_max(iergests,dec0)

            # if self.data._detector=="km2a":
            #     if dec0<np.deg2rad(-15) or dec0>np.deg2rad(75):
            #         logger.warning(f"sigma max {np.rad2deg(sigmamax):.2f}, dec: {np.rad2deg(dec0):.2f} (dec<-15 deg or dec>75 deg) may not correct for km2a data")
            #         #logger.debug(f"sigma max {sigmamax}, notes: this may not correct for dec<-15 or dec>75 for km2a data")

            # k_sigma=3

            # if self.data._backend=="torch":
            #     import torch 
            #     edges_dra=torch.linspace(-k_sigma*sigmamax/np.cos(dec0).item(),k_sigma*sigmamax/np.cos(dec0).item(),2,device=self.data._device).reshape(shape_temp)
            #     edges_ddec=torch.linspace(-k_sigma*sigmamax,k_sigma*sigmamax,2,device=self.data._device).reshape(shape_temp)
            # else:
            #     edges_dra=(anp.linspace(-k_sigma*sigmamax/np.cos(dec0).item(),k_sigma*sigmamax/np.cos(dec0).item(),2,like=ras)).reshape(shape_temp)
            #     edges_ddec=(anp.linspace(-k_sigma*sigmamax,k_sigma*sigmamax,2,like=ras)).reshape(shape_temp)

            # self._resp_edges_dra=edges_dra
            # self._resp_edges_ddec=edges_ddec
            
            # # a kspace will always be even by integrate function, so dra, ddec = (0,0) is calculated, this make point source work in some way
            # self._resp_kra=int(2*k_sigma*sigmamax/(np.deg2rad(0.1)*np.cos(dec0)).item()*self.kspace)
            # self._resp_kdec=int(2*k_sigma*sigmamax/(np.deg2rad(0.1)).item()*self.kspace)
            
            if self.data._detector=="wcda":
                sigmas=self._response_psf._sigmas[iergests.reshape(-1),:].max(axis=-1)
                if self.data._backend=="torch":# for torch, max() return tuple( v, index )
                    sigmas=sigmas[0]
                    
            else:
                dec0_temp=anp.full_like(iergests,fill_value=dec0)
                temp=self._response_psf._fun_sigma2(iergests.reshape(-1),dec0_temp.reshape(-1))
                sigmas=anp.sqrt(temp)

                if dec0<np.deg2rad(-15) or dec0>np.deg2rad(75):
                    logger.warning(f"sigma max {np.rad2deg(sigmas):.2f}, dec: {np.rad2deg(dec0):.2f} (dec<-15 deg or dec>75 deg) may not correct for km2a data")

                                                                         
            k_sigma=3

            list_edges_dra=[]
            list_edges_ddec=[]
            list_kra=[]
            list_kdec=[]
            for i in range(len(iergests.reshape(-1))):
            #for ierg in iergests.flatten():
                dra_max=(sigmas[i]*k_sigma).item()
                ddec_max=(dra_max/np.cos(dec0)).item()
                if self.data._backend=="torch":
                    edges_dra=torch.linspace(-dra_max,dra_max,2,device=self.data._device).reshape(shape_temp)
                    edges_ddec=torch.linspace(-ddec_max,ddec_max,2,device=self.data._device).reshape(shape_temp)
                else:
                    edges_dra=(anp.linspace(-dra_max,dra_max,2,like=ras)).reshape(shape_temp)
                    edges_ddec=(anp.linspace(-ddec_max,ddec_max,2,like=ras)).reshape(shape_temp)

                list_edges_dra.append(edges_dra)
                list_edges_ddec.append(edges_ddec)
                list_kra.append(int(2*dra_max/(np.deg2rad(0.1)*np.cos(dec0)).item()*self.kspace))
                list_kdec.append(int(2*ddec_max/(np.deg2rad(0.1)).item()*self.kspace))

            self._resp_list_edges_dra=list_edges_dra
            self._resp_list_edges_ddec=list_edges_ddec
            self._resp_list_kra=list_kra
            self._resp_list_kdec=list_kdec
        

        self._is_ini_fit=True  
        return self._is_ini_fit



          

    def _load_sed(self):
        if os.path.exists(self.data._path+"/response_high_dec.root"):
            ra0,dec0=self.data.get_center()
            if dec0>np.deg2rad(28):
                infile_mc=os.path.join(self.data._path,"response_high_dec.root")    
            else:
                infile_mc=os.path.join(self.data._path,"response_low_dec.root")    
        else:
            infile_mc=os.path.join(self.data._path,"response.root")

        iergests=self.data.iergests

        with uproot.open(infile_mc) as fin:
            edge_log10energy=(fin["Resp_0/hresp_0"].axis(0).edges())

            if self.data._detector=="km2a":
            #if edge_log10energy.max()<4.5:#km2a
                edge_log10tevs=edge_log10energy
            elif self.data._detector=="wcda":
                edge_log10tevs=edge_log10energy-3 #only for wcda

            edge_theta=np.deg2rad(fin["Resp_0/hresp_0"].axis(1).edges())

            width_theta=np.diff(edge_theta)
            center_theta=width_theta/2+edge_theta[:-1] 
        

            edge_theta=edge_theta
            edge_tev=np.power(10,edge_log10tevs)

            # ratio of events in each bin,
            # events observed / events total in mc
            # events observed / (flux * d E * d t * (area * cos(theta))
            h3d=np.empty((len(iergests),len(edge_tev)-1,len(center_theta)))
                         
            for i,ibin in enumerate(iergests):
                h2d_eff=fin[f"Resp_{ibin}/hresp_{ibin}"].values()
                h2d_eff=np.clip(h2d_eff,a_min=0,a_max=None)
                #logger.warning("ask hu for eff>0")
                h3d[i,...]=h2d_eff
        
  
        # compress h3d 
        h1d_tev=np.sum(h3d,axis=(0,2))
        indexes,=np.nonzero(h1d_tev)
        index_tev_1,index_tev_2=indexes[0],indexes[-1]

        h1d_theta=np.sum(h3d,axis=(0,1))
        indexes,=np.nonzero(h1d_theta)
        index_theta_1,index_theta_2=indexes[0],indexes[-1]

        h3d=h3d[:,index_tev_1:index_tev_2+1,index_theta_1:index_theta_2+1]
        edge_theta=edge_theta[index_theta_1:index_theta_2+2]
        edge_tev=edge_tev[index_tev_1:index_tev_2+2]


        center_theta=np.diff(edge_theta)/2+edge_theta[:-1]
        area=self.data._config["simu"]["area"]
        # events observed / (flux * d E * d t *cm^2)
        h3d=h3d*(area*np.cos(center_theta[None,None,:]))
        
        # cut
        theta_max=np.deg2rad(self.data._config["theta_deg_max"])
        theta_s_max=theta_max+np.deg2rad(5)
        indexes,=np.nonzero(center_theta<theta_s_max)
        edge_theta=edge_theta[indexes[0]:indexes[-1]+2]
        h3d=h3d[:,:,indexes[0]:indexes[-1]+1]
        
        if self.data._detector=="wcda":    
            ra0,dec0=self.model.get_center()
            if ra0 is None:
                ra0,dec0=self.data.get_center()
            
            # observing seconds in each ra bin
            h1d_ra_lhaaso=self.data._detector_h1d_ra_lhaaso
            edge_ra_lhaaso=self.data._detector_edge_ra_lhaaso 
            center_ra_lhaaso=np.diff(edge_ra_lhaaso)/2+edge_ra_lhaaso[:-1]
            thetas=util.umath.distance(center_ra_lhaaso,util.constants.lat_lhaaso,ra0,dec0)
        
            logger.debug("notice: region cannot be too large")

            # observing seconds in each theta bin
            dt,_=np.histogram(thetas,weights=h1d_ra_lhaaso,bins=edge_theta)
            # events observed / (flux * d E * (sec * cm^2) )
            h3d=h3d*dt[...,:]
            
        elif self.data._detector=="km2a":# for km2a 
            
            ra0,dec0=self.model.get_center()
            if ra0 is None:
                ra0,dec0=self.data.get_center()

            tooltrans=util.theta2mjd.theta_mjd(60000)
            
            mjds=anp.linspace(60000,60000+0.9973,int(86400*0.9973),endpoint=False,like=h3d)
            thetas=tooltrans.mjd2theta(mjds,ra0,dec0)
            
            dt,_=np.histogram(thetas,bins=edge_theta)
            # observing seconds in each theta bin
            dt=dt*self.data._detector_transit
            
            # events observed / (flux * d E * (sec * cm^2))
            h3d=h3d*dt[...,:]
        else:
            raise ValueError(f"only wcda and km2a supported, detector {self.data._detector} not support")
        
        # events observed / (flux * d E * (sec * cm^2))
        h2d_eff_iergest_tev=anp.sum(h3d,axis=-1)

        r'''
        k=log10(e/TeV)
        e=10^k TeV
        d e = 10^t log(10) TeV d k
        f0 g(e/epiv) d e = f0 g(e/epiv) 10^k log(10) TeV d k

        as integrating with respect to k
        h2d_eff_iergest_tev is :  events observed / (f0 g(e/epiv) d e)
        change it to : events observed / (f0 g(e/epiv) TeV)

        response changes, 
        from:   (events observed / (f0 g(e/epiv) d e) ) * (f0 g(e/epiv) d e)
        to:     (events observed / (f0 g(e/epiv) d e) ) * (f0 g(e/epiv) 10^k log(10) TeV d k)
        and to: (events observed / (f0 g(e/epiv) d e) * 10^k log(10) ) * (f0 g(e/epiv) TeV d k)

        h2d_eff_iergest_energy changes, 
        from: (events observed / (f0 g(e/epiv) d e) )
        to:   (events observed / (f0 g(e/epiv) d e) * 10^k log(10) )
        works like: ( output ) * (f0 g(e/epiv) TeV)  d k
        
        here k is log10tev and f0 must have unit of TeV^-1 cm^-2 s^-1
        '''
        

        edge_log10tev=anp.log10(edge_tev)
        log10tev=(edge_log10tev[:-1]+edge_log10tev[1:])/2
        h2d_eff_iergest_log10tev=h2d_eff_iergest_tev*(10**log10tev[None,:]*math.log(10))
        #h2d_eff_iergest_log10tev=h2d_eff_iergest_tev*(tevs[None,:]*math.log(10))

        # width_tev=anp.diff(edge_tev)
        # # events observed / (flux * ( TeV * sec * cm^2))
        # h2d_eff_iergest_log10tev=h2d_eff_iergest_tev*width_tev[None,:]

        # edge_log10tev=anp.log10(edge_tev)


        # center_log10tev=(edge_log10tev[1:]+edge_log10tev[:-1])/2

        # h2d_eff_iergest_log10tev=h2d_eff_iergest_tev*width_tev[None,:]/(10**center_log10tev[None,:]*math.log(10))        
        
        # h2d_eff_iergest_log10tev=h2d_eff_iergest_tev/(anp.diff(edge_log10tev)[None,:])

        if self.data._backend=="torch":
            import torch 
            edge_log10tev=torch.as_tensor(edge_log10tev,device=self.data._device)
            h2d_eff_iergest_log10tev=torch.as_tensor(h2d_eff_iergest_log10tev,device=self.data._device)
            iergests=torch.as_tensor(iergests,device=self.data._device)
        else:
            edge_log10tev=anp.asanyarray(edge_log10tev,like=self.data._backend)
            iergests=anp.asanyarray(iergests,like=self.data._backend)
            h2d_eff_iergest_log10tev=anp.asanyarray(h2d_eff_iergest_log10tev,like=self.data._backend)

        return util.fun.fun_hnd(h2d_eff_iergest_log10tev,[iergests,edge_log10tev],discrete=[True,False])
        


    def _load_space(self):
        if not self.enable_psf:
            return 

        if os.path.exists(self.data._path+"/response_high_dec.root"):
            ra0,dec0=self.data.get_center()
            if dec0>np.deg2rad(28):
                infile_mc=os.path.join(self.data._path,"response_high_dec.root")    
            else:
                infile_mc=os.path.join(self.data._path,"response_low_dec.root")    
        else:
            infile_mc=os.path.join(self.data._path,"response.root")
        
        # for km2a 
        if self.data._detector=="km2a":
            # #"km2a [0]/(2*3.141592654)/[1]/[1]*exp(-x*x/2/[1]/[1])"
            with uproot.open(infile_mc) as fin:
                h2d_phi68_ergest_dec=np.deg2rad(fin["hPSF2D"].values())
                edge_dec=np.deg2rad(fin["hPSF2D"].axis(1).edges())

            # iergest,dec
            #h2d_phi68_ergest_dec=anp.asanyarray(h2d_phi68_ergest_dec,like=self.data._backend)

            #  0.68 -> 1 sigma
            h2d_sigma_ergest_dec=h2d_phi68_ergest_dec/(math.sqrt(2*math.log(25/8)))
            #   more 0.1 deg
            h2d_sigma_ergest_dec=np.sqrt(h2d_sigma_ergest_dec**2+np.deg2rad(0.1)**2)

            iergest=np.arange(h2d_sigma_ergest_dec.shape[0])
            nbin_ra=self.data._config_nbin_ra
            nbin_dec=self.data._config_nbin_dec
            volume=math.pi*2*math.pi/(nbin_ra*nbin_dec)

            if self.data._backend=="torch":
                import torch 
                h2d_sigma_ergest_dec=torch.as_tensor(h2d_sigma_ergest_dec,device=self.data._device)
                iergest=torch.as_tensor(iergest,device=self.data._device)
                edge_dec=torch.as_tensor(edge_dec,device=self.data._device)
            else:
                h2d_sigma_ergest_dec=anp.asanyarray(h2d_sigma_ergest_dec,like=self.data._backend)
                iergest=anp.asanyarray(iergest,like=self.data._backend)
                edge_dec=anp.asanyarray(edge_dec,like=self.data._backend)
            return util.fun.fun_psf_km2a(h2d_sigma_ergest_dec,iergest,edge_dec,volume=volume)
            #self.edge_dec=edge_dec


        elif self.data._detector=="wcda":#for wcda
            fin=ROOT.TFile.Open(infile_mc)
            n=self.data._config_nergest
            #n=len(self.data.config["config"]["edge_ergest"])-1

            "[0]*([1]/(2*3.141592654)/[2]/[2]*exp(-x*x/2/[2]/[2])+(1-[1])/(2*3.141592654)/[3]/[3]*exp(-x*x/2/[3]/[3]))"

            sigmas_large=np.empty(shape=(n,))
            sigmas_small=np.empty(shape=(n,))
            zs_large=np.empty(shape=(n,))
            
            for i in range(n):
                logger.debug(f"read response {i}")
                f1=fin.Get(f"Resp_{i}/hPSF_{i}_0").GetFunction("fgaus")

                z=f1.GetParameter(1)
                sigma1=np.deg2rad(f1.GetParameter(2))
                sigma2=np.deg2rad(f1.GetParameter(3))
                
                if sigma1>sigma2:
                    sigmas_large[i]=sigma1 
                    sigmas_small[i]=sigma2 
                    zs_large[i]=z
                else:
                    sigmas_large[i]=sigma2
                    sigmas_small[i]=sigma1 
                    zs_large[i]=1-z

            fin.Close()

            sigmas=np.stack([sigmas_large,sigmas_small],axis=-1)
            zs=zs_large
            volume=math.pi*2*math.pi/(self.data._config_nbin_ra*self.data._config_nbin_dec)

            if self.data._backend=="torch":
                import torch 
                sigmas=torch.as_tensor(sigmas,device=self.data.device)
                zs=torch.as_tensor(zs,device=self.data.device)
            else:
                sigmas=anp.asanyarray(sigmas,like=self.data._backend)
                zs=anp.asanyarray(zs,like=self.data._backend)
            return util.fun.fun_psf_wcda(sigmas,zs,volume=volume)

        else:
            raise ValueError(f"only wcda and km2a supported, detector {self.data._detector} not support")


#responses=[response_3d]
__doc__="not finish"