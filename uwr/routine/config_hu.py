
import numpy as np 
import yaml 
import uproot          
import os 
import matplotlib.pyplot as plt 
import logging
import copy 
import click
import scipy 
import autoray
from autoray import numpy as anp


logger=logging.getLogger(__name__)


import ROOT
ROOT.gROOT.SetBatch(True);

#import uwr 
from .. import models
from .. import fitters
from .. import datasets


from . import fit_routine 

logger=logging.getLogger(__name__)


class config_data(object):
    def __init__(self, config,path_wcda,path_km2a):
        self.config = config

        self.workdir=self.config.pop("WorkDir")

        config_temp=config.pop("DataConfig")

        data_wcda, data_km2a = self._pop_data(config_temp,self.workdir,path_wcda,path_km2a)

        assert self.config.pop("CorOpt")==0, "only CorOpt=0 supported yet"

        config_temp=self.config.pop("DataUsed") 
        data_wcda,data_km2a=self._pop_segment_select(config_temp,data_wcda,data_km2a)

        config_temp=self.config.pop("ROI")
        data_wcda,data_km2a=self._pop_roi_select(config_temp,data_wcda,data_km2a)

        self.data_wcda=data_wcda
        self.data_km2a=data_km2a

        config_temp=self.config.pop("Fit")
        task=self._pop_task(config_temp)
        self.task=task 


        self.config.pop("TSmap")
        logger.info("TSmap is ignored")
        self.config.pop("Output")
        logger.info("Output is ignored")
        assert config=={},f"{config}"


    @staticmethod
    def _pop_segment_select(config,data_wcda,data_km2a):
        config.pop("SmoothBkg")
        logger.info("SmoothBkg is ignored")

        config_wcda=config.pop("WCDA")
        if data_wcda is not None:    
            if config_wcda.pop("Active", 0) == 0:
                data_wcda=None 
            else:
                imin,imax=config_wcda.pop("NbinUsed")
                iergests=np.arange(imin,imax+1)
                data_wcda.set_iergest(iergests)

                assert config_wcda["ReBin"]["Active"] == 0, "only Active=0 supported yet"
                config_wcda.pop("ReBin")
                assert config_wcda=={},f"{config_wcda}"

        config_km2a=config.pop("KM2A")
        if data_km2a is not None:
            if config_km2a.pop("Active", 0) == 0:
                data_km2a=None 
            else:
                imin,imax=config_km2a.pop("NbinUsed")
                nbin=int(round(imax-imin)/0.2)
                ergests=np.linspace(imin,imax,nbin+1)
                ergests=np.diff(ergests)/2+ergests[:-1]

                config_n=int(round((3.4-0.6)/0.2))
                config_edge_ergest=np.linspace(0.6,3.4,config_n+1)
                iergests=np.searchsorted(config_edge_ergest,ergests)-1

                data_km2a.set_iergest(iergests)

                #assert config_km2a["ReBin"]["Active"] == 0, "only Active=0 supported yet"
                #config_km2a.pop("ReBin")
                assert config_km2a=={},f"{config_km2a}"
            
        assert config=={},f"{config}"
        return data_wcda,data_km2a
        

        
    @staticmethod
    def _pop_data(config,workdir,path_wcda,path_km2a):
        if path_wcda is None:
            path_wcda=config.pop("WCDA")
            path_wcda=workdir +"/"+ path_wcda
        else:
            config.pop("WCDA")

        if path_km2a is None:
            path_km2a=config.pop("KM2A")
            path_km2a=workdir +"/"+ path_km2a
        else:
            config.pop("KM2A")

        if path_wcda is None:
            data_wcda=None 
        else:
            data_wcda=datasets.load(path_wcda)

        if path_km2a is None:
            data_km2a=None
        else:
            data_km2a=datasets.load(path_km2a)
        
        data_wcda.name="wcda"
        data_km2a.name="km2a"

        assert config=={},f"{config}"
        return data_wcda, data_km2a
        
    
    @staticmethod
    def _pop_roi_select(config,data_wcda,data_km2a):
        """Apply selection cuts to data_hu object based on config"""

        assert config.pop("ROIfile") == 'none', "ROIfile is not supported yet"

        include = config.pop("Inlcude", [0]*6)
        
        # Convert degrees to radians
        if include[1] == 0:  # Circle ROI
            ra0, dec0, dr = map(np.deg2rad, include[2:5])
            if data_wcda is not None:
                data_wcda.add_circle_sel(ra0, dec0, dr)
            if data_km2a is not None:
                data_km2a.add_circle_sel(ra0, dec0, dr)
            
        elif include[1] == 1:  # Rectangle ROI
            ramin, ramax, decmin, decmax = map(np.deg2rad, include[2:6])
            ra_center = (ramin + ramax) / 2
            dec_center = (decmin + decmax) / 2
            ra_radius = (ramax - ramin) / 2
            dec_radius = (decmax - decmin) / 2
            if data_wcda is not None:
                data_wcda.add_circle_sel(ra_center, dec_center, ra_radius, dec_radius)
            if data_km2a is not None:
                data_km2a.add_circle_sel(ra_center, dec_center, ra_radius, dec_radius)
            


        # 3. Apply exclusion regions
        exclude = config.pop("Exclude", {})
        if exclude.pop("Active", 0) == 1:
            region = exclude.get("Region", [])
            if region[1] == 0:  # Circular exclusion
                ex_ra, ex_dec, ex_dr = map(np.deg2rad, region[2:5])
                if data_wcda is not None:
                    data_wcda.add_circle_del(ex_ra, ex_dec, ex_dr)
                if data_km2a is not None:
                    data_km2a.add_circle_del(ex_ra, ex_dec, ex_dr)
                
            elif region[1] == 1:  # Rectangular exclusion
                raise NotImplementedError("Rectangular exclusion is not supported yet")

                ex_ramin, ex_ramax, ex_decmin, ex_decmax = map(np.deg2rad, region[2:6])
                ex_ra_center = (ex_ramin + ex_ramax) / 2
                ex_dec_center = (ex_decmin + ex_decmax) / 2 
                ex_ra_radius = (ex_ramax - ex_ramin) / 2
                ex_dec_radius = (ex_decmax - ex_decmin) / 2

                data.add_rectangle_del(ex_ra_center, ex_dec_center, ex_ra_radius, ex_dec_radius)


        assert config=={},f"{config}"
        return data_wcda,data_km2a

    @staticmethod
    def _pop_task(config):

        task={}
        r''' 
        label, comment
        '''

        task["fitting"]=config.pop("Fitting")==1
            
        task["fluxpoint"]=config.pop("FluxPoint")==1

        #output=config.pop("Output")
        task["ts_src"]=config.pop("TS_Src")==1
        task["ts_bin"]=config.pop("TS_Bin")==1
        task["fluxul"]=config.pop("FluxUL")==1

        assert config=={},f"config not regonized: {config}"
        return task 


    def __repr__(self):
        return f"config_data: {self.config}"



class config_model(object):
    def __init__(self, config):
        self.config = config
        
    def __repr__(self):
        return f"config_model: {self.config}"

    def pop_diff(self):
        config_diff=self.config.pop("DGE")
        m_diff=self._pop_diff(config_diff)
        return m_diff 

    def pop_src(self):
        config_srcs=self.config.pop("SRC")
        ms=self._pop_srcs(config_srcs)
        model=sum(ms)

        assert config_srcs=={}, f"config not regonized: {config_srcs}"

        return model

    @staticmethod
    def _pop_diff(config):
        activte=config.pop("Active")
        if activte==0:
            return None 
        
        assert config.pop("ConvoPSF")==1
        config_template=config.pop("Template0")
        m_diff=config_model._pop_template(config_template)

        assert config=={}, f"config not regonized: {config}"
        return m_diff


    @staticmethod
    def _pop_template(config):
    # 直接使用预定义的dust模板
        temp="/home/lhaaso/hushicong/Standard_prog_lib/Source_Analysis/Space_energy_Joint_fitting/DGE_Template/gll_dust_process_Eqm.root"
        assert config.pop("Tempfile")==temp, f"only Tempfile={temp} is supported"
        config.pop("TempHist", None)

        #m_space = models.space.dust()
        m_space=models.space.dust()
        
        config_sed=config.pop("SEDModel")
        m_sed=config_model._pop_sed(config_sed)
        m_diff=m_sed*m_space

        m_diff.epiv=config.pop("Epiv")
        m_diff.name=config.pop("Name")

        assert config =={},f"config not regonized: {config}"

        return m_diff

    @staticmethod
    def _pop_srcs(config):
        assert config.pop("UseCatalog")==0, "UseCatalog=1 not supported yet"
        
        if config.pop("Active")==0:
            return []


        epiv=config.pop("Epiv")

        temp=config.pop("ParStatus")
        temp_expected={"Position":0,"F0":0,"Index":0,"MorPar":0}
        assert temp==temp_expected,f"ParStatus not supported yet: {temp} vs {temp_expected}"
        #logger.warning(f"ignore ParStatus {temp}")
        
        i=0
        name=f"Src{i}"
        ms=[]
        while name in config: 
            config_s=config.pop(name)
            m_source=config_model._pop_src(config_s)
            if epiv>0:
                m_source.epiv=epiv
            ms.append(m_source)

            i+=1
            name=f"Src{i}"


        assert config =={},f"config not regonized: {config}"
        return ms 


    def _pop_src(config_source):
        epiv=config_source.pop("Epiv")
        name=config_source.pop("Name")

        config_space=config_source.pop("MorModel")
        m_space=config_model._pop_space(config_space)
        m_space.name=name+"_space"

        config_sed=config_source.pop("SEDModel")
        m_sed=config_model._pop_sed(config_sed)
        m_sed.name=name+"_sed"

        m=m_sed*m_space
        m.epiv=epiv
        m.name=name

        names=m._vas.get_names()
        m._vas.set_names([m.name+"_"+name for name in names])

        assert config_source =={},f"config not regonized: {config_source}"
        return m

    @staticmethod
    def _pop_sed(config_sed):

        # 使用models模块的标准SED创建方式
        model_map = {
            "LP": models.sed.logparabola,
            "PL": models.sed.powerlaw,
            "PEC": models.sed.powerecut
        }
            
        model_type = config_sed.pop("type")
        assert model_type in model_map, f"不支持的SED类型: {model_type}，支持的类型: {list(model_map.keys())}"
        
        params = []
        for param_name in list(config_sed.keys()):
            param_values = config_sed.pop(param_name)
            
            if param_name == "F0":
                v, low, up, fixed, unit = param_values
            else:
                v, low, up, fixed = param_values
                
            param = models.variable(
                name=param_name,
                value=v,
                error=None,
                low=low,
                up=up,
                fixed=(fixed==1)
            )  
            
            #param.fixed = fixed == 1
            params.append(param)
            
        model = model_map[model_type](*params)
        if unit:
            model.unit = unit

        assert config_sed=={}, f"config not regonized: {config_sed}"            
        return model
    
    @staticmethod
    def _pop_space(config_space):
            
        model_type = config_space.pop("type")

        # 使用models模块的标准空间模型创建方式
        model_map = {
            "Ext_Gaus": models.space.gaus,
            "Ext_gaus": models.space.gaus,
            "Ext_disk": models.space.disk,
            "Point": models.space.point,
            "Ext_EGaus": models.space.ellipse,
            "Ext_Disk": models.space.disk
        }
        
        assert model_type in model_map, f"不支持的Space类型: {model_type}，支持的类型: {list(model_map.keys())}"
        
        params = []
        for param_name in list(config_space.keys()):
            v, low, up, fixed = config_space.pop(param_name)
            
            param = models.variable(
                name=param_name,
                value=v,
                error=None,
                low=low,
                up=up,
                fixed=(fixed==1)
            )
            
            
            params.append(param)
            
        assert config_space=={}, f"config not regonized: {config_space}"

        return model_map[model_type](*params)




class tasks(object):
    @staticmethod
    def fit(*pairs,outpre=None):
        r'''
        (model,data)*n 
        '''
        mods=[copy.deepcopy(pair[0]) for pair in pairs]
        c=sum(fitters.cost_likelihood(pair[0], pair[1]) for pair in pairs)
        m=fitters.fitter.get_minuit(c)
        m.migrad()
        if not m.valid:
            logger.error(f"failed, fit {pairs}")
        else:
            logger.info(f"success, fit {pairs}")
            
        if outpre is not None:
            with open(outpre+"_fit_result.html","w") as f:
                f.write(m._repr_html_())
                
        
        for mod in mods:
            fitters.vas_transfer(m,mod)
            if outpre is not None:
                models.save(outpre+"_"+mod.name+".json",mod)
    
        return mods

    @staticmethod
    def fit_flux(model,data,outpre=None):
        r'''
        model,data
        '''
        assert isinstance(model,models._core_model.model_sum), f"model must be model_sum, got {type(model)}"
        logger.info("assumping the first parameters of model_sed is flux")

        n=len(model._elements)

        
            
        for i in range(n):
            model_item=model.elements[i]
            name_f0=model_item.m_sed.vas.get_names()[0]

            model_other=sum(model.elements[:i]+model.elements[i+1:])
            
            outpre_item=outpre+"_"+model_item.name  if outpre is not None else None
            tool=fit_routine.point_calculator(model,data,name_f0=name_f0,model_other=model_other)
            f0,f0err,tev=tool(outpre=outpre_item)

            yield {"tev":(tev),"f0":(f0),"f0err":(f0err)}



    @staticmethod
    def ts_src(model,data,outpre=None):
        r'''
        model,data
        '''
        assert isinstance(model,models._core_model.model_sum), f"model must be model_sum, got {type(model)}"

        n=len(model._elements)

        for i in range(n):
            
            #model_item=model._elements[i]
            model_bk=sum(model._elements[:i]+model._elements[i+1:])
            c=fitters.cost_likelihood(model,data,model_bk=model_bk)
            excess=c.r.resp()[c.hnd_valid]
            bks=c.bks
            ons=c.ons

            if c.r.data.backend=="torch":
                ts=-2*(anp.sum(anp.xlogy(ons,bks/(bks+excess))+excess))
            else:
                ts=-2*(scipy.special.xlogy(ons,bks/(bks+excess))+excess).sum()

            ts=autoray.to_numpy(ts).item()
            yield ts

    @staticmethod
    def ts_bin(model,data,outpre=None):
        r'''
        model,data
        '''
        assert isinstance(model,models._core_model.model_sum), f"model must be model_sum, got {type(model)}"

        n=len(model._elements)

        for i in range(n):
            #model_item=model._elements[i]
            model_bk=sum(model._elements[:i]+model._elements[i+1:])
            c=fitters.cost_likelihood(model,data,model_bk=model_bk)

            hnd_excess=c.r.resp()
            hnd_bk=c.r.data.hnd_bk +c.hnd_bk_from_model
            hnd_on=c.r.data.hnd_on 

            if c.r.data.backend=="torch":
                ts=-2*(anp.sum(anp.xlogy(hnd_on,hnd_bk/(hnd_bk+hnd_excess))+hnd_excess,axis=(1,2)))
            else:
                ts=-2*(anp.sum(scipy.special.xlogy(hnd_on,hnd_bk/(hnd_bk+hnd_excess))+hnd_excess,axis=(1,2)))
            
            ts=autoray.to_numpy(ts)
            ts=ts.tolist()
            yield ts



    @staticmethod
    def fluxul(model,data,cl=0.9,outpre=None):
        r'''
        model,data
        '''
        assert isinstance(model,models._core_model.model_sum), f"model must be model_sum, got {type(model)}"
        logger.info("assumping the first parameters of model_sed is flux")

        nmodel=len(model._elements)

        for i in range(nmodel):
            #model_bk=sum(model._elements[:i]+model._elements[i+1:])

            model_item=model.elements[i]
            name_f0=model_item.m_sed.vas.get_names()[0]

            model_other=sum(model.elements[:i]+model.elements[i+1:])

            tool=fit_routine.point_calculator(model,data=data,name_f0=name_f0,model_other=model_other)
            ms=tool.get_minuits()
            
            out_item=[]
            for ibin,m in enumerate(ms):
                ie=data.iergests[ibin]
                m.fixed=True 
                m.fixed[name_f0]=False 
                m.migrad()
                v=float("nan")
                if m.valid:
                    m.minos(cl=cl)
                    if m.valid:
                        logger.info(f"success, minos, {name_f0} with {data.name}, bin {ie.item()}")
                        v=m.values[name_f0]+m.merrors[name_f0].upper                 
                    else:
                        logger.error(f"failed, minos, {name_f0} with {data.name}, bin {ie.item()}")
                else:
                    logger.error(f"failed, migrad, {name_f0} with {data.name}, bin {ie.item()}, skip upper limit calculation")
                

                if outpre is not None:
                    with open(outpre+"_"+name_f0+f"_segment{ie}.html","w") as f:
                        f.write(m._repr_html_())
        
                out_item.append(v)
            yield out_item 

        #     out[model_item.name]=out_item
        
        # return out  

