
import numpy as np 
import yaml 
import uproot          
import os 
import matplotlib.pyplot as plt 
import logging
logger=logging.getLogger(__name__)

from IPython.display import display
import ROOT
ROOT.gROOT.SetBatch(True);

from .. import models 
from .. import fitters
from .. import datasets
from .. import util 
from .. import visuals

logger=logging.getLogger(__name__)


def load_config(config_file):
    with open(config_file, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    return config

def create_selector(config):
    '''
    config will be updated
    '''

    dataused=config.pop("DataUsed")

    #wcda data
    wcda=dataused.pop("WCDA")
    if "SmoothBkg" in wcda:
        logger.info("key: SmoothBkg unsupported yet")
        wcda.pop("SmoothBkg")

    if wcda["Active"]==1:
        ibin_min,ibin_max=wcda["NbinUsed"]
        ibin_max+=1
        iergest=np.arange(ibin_min,ibin_max,1)
        if "Rebin" in wcda:
            logger.info("key: Rebin unsupported yet")
            wcda.pop("Rebin")

        select_wcda=datasets.dataset_hu.selector()
        select_wcda.set_iergest(iergest=iergest)

    km2a=dataused.pop("KM2A")
    if km2a["Active"]==1:
        ibin_min,ibin_max=km2a["NbinUsed"]
        ibin_min=int(round(ibin_min-0.6)/0.2)
        ibin_max=int(round(ibin_max-0.6)/0.2)
        ibin_max+=1
        iergest=np.arange(ibin_min,ibin_max,1)
        
        select_km2a=datasets.dataset_hu.selector()
        select_km2a.set_iergest(iergest=iergest)


    
    # roi 
    roi=config.pop("ROI")
    roifile=roi.pop("ROIfile")
    assert roifile=="none","customize roi unsupported yet"
    include=roi.pop("Inlcude")#++++
    assert include[0]==0,"only support include[0]=0, which means equinoctial coordinate system"
    
    class roi_generator(object):

        def is_customize_region(self):
            return hasattr(self,"fun_roi") or hasattr(self,"fun_mask")
        
        def __call__(self,ras,decs,iergest):
            if hasattr(self,"fun_roi") and hasattr(self,"fun_mask"):
                return self.fun_roi(ras,decs,iergest) & (~self.fun_mask(ras,decs,iergest))
            elif hasattr(self,"fun_roi"):
                return self.fun_roi(ras,decs,iergest)
            elif hasattr(self,"fun_mask"):
                return ~self.fun_mask(ras,decs,iergest)
            else:
                return np.ones_like(ras,dtype=bool)
            

    roi_def=roi_generator()

    if include[1]==0:#circle
        ra0,dec0=include[2],include[3]
        dr=include[4]
        ra0,dec0,dr=map(np.deg2rad,[ra0,dec0,dr])
        roi_def.circle_roi=(ra0,dec0,dr)
        if len(include)==6:
            logger.info("include[5] is ignored, which means radius of model")
    elif include[1]==1:#rectangle
        
        ramin,ramax=include[2],include[3]
        decmin,decmax=include[4],include[5]
        ramin,ramax,decmin,decmax=map(np.deg2rad,[ramin,ramax,decmin,decmax])
        
        racenter=(ramin+ramax)/2
        radr=(ramax-ramin)/2

        deccenter=(decmax+decmin)/2
        decdr=(decmax-decmin)/2
        def fun_sel(ras,decs,iergest):
            sel=((ras-racenter)<=radr) & (decs-deccenter<=decdr)
            return sel
        
        roi_def.fun_sel=fun_sel
        
    #mask
    exclude=roi.pop("Exclude")
    if exclude["Active"]==1:
        region=exclude["Region"]
        if region[1]==0:#circle
            ra0,dec0=region[2],region[3]
            dr=region[4]
            ra0,dec0,dr=map(np.deg2rad,[ra0,dec0,dr])
            roi_def.circle_mask=(ra0,dec0,dr)
            if len(include)==6:
                logger.info("include[5] is ignored, which means radius of model")
        elif region[1]==1:#rectangle   
            ramin,ramax=region[2],region[3]
            decmin,decmax=region[4],region[5]
            ramin,ramax,decmin,decmax=map(np.deg2rad,[ramin,ramax,decmin,decmax])
            
            racenter=(ramin+ramax)/2
            radr=(ramax-ramin)/2

            deccenter=(decmax+decmin)/2
            decdr=(decmax-decmin)/2
            def fun_mask(ras,decs,iergest):
                sel=((ras-racenter)>radr) & (decs-deccenter>decdr)
                return sel
            
            roi_def.fun_mask=fun_mask 
            

            
    if wcda["Active"]:
        if hasattr(roi_def,"circle_roi"):
            select_wcda.add_circle_sel(*roi_def.circle_roi)
        if hasattr(roi_def,"circle_mask"):
            select_wcda.add_circle_del(*roi_def.circle_mask)

        if roi_def.is_customize_region():
            select_wcda.set_fun_sel(roi_def)
    else:
        select_wcda=None

    if km2a["Active"]:
        if hasattr(roi_def,"circle_roi"):
            select_km2a.add_circle_sel(*roi_def.circle_roi)
        if hasattr(roi_def,"circle_mask"):
            select_km2a.add_circle_del(*roi_def.circle_mask)

        if roi_def.is_customize_region():
            select_km2a.set_fun_sel(roi_def)
    else:
        select_km2a=None

    return select_wcda,select_km2a

def create_dataset(config):
    dataconfig=config.pop("DataConfig")
    dataset_transfer={
        "config/Data/WCDA/Mk/Data_20210305_20220930.yaml":util.constants.url_root+"/dataset_lib/wcda_mk_20210305_20220930",

        "config/Data/WCDA/Mk/Data_20210305_20230731.yaml":util.constants.url_root+"/dataset_lib/wcda_mk_20210305_20230731",

        "config/Data/WCDA/Cod/Data_20210305_20240131.yaml":util.constants.url_root+"/dataset_lib/wcda_cod_20210305_20240131",
        
        "config/Data/KM2A/Data_20210720_20220930.yaml":util.constants.url_root+"/dataset_lib/km2a_20210720_20220930",

    }
    wcda=dataconfig.pop("WCDA",None)
    km2a=dataconfig.pop("KM2A",None)
    if wcda is not  None:
        assert wcda in dataset_transfer,f"data {wcda} unsupported, check the spell of data or version of uwr. supported datasets: {list(dataset_transfer.keys())}"
        data_wcda=datasets.load(dataset_transfer[wcda])
        
    else:
        data_wcda=None
    
    if km2a is not None:
        assert km2a in dataset_transfer,f"data {km2a} unsupported, check the spell of data or version of uwr. supported datasets: {list(dataset_transfer.keys())}"
        data_km2a=datasets.load(dataset_transfer[km2a])
    else:
        data_km2a=None
    
        
    return data_wcda,data_km2a
    
def create_task(config):
    fit=config.pop("Fit")
    task={}

    task["fitting"]=fit.pop("Fitting")==1

    if not task["fitting"]:
        logger.warning("key Fitting is 0, ignored and assumed to be 1")
        
    task["fluxpoint"]=fit.pop("FluxPoint")==1

    #output=config.pop("Output")

    keys=["TS_Src","TS_Bin","FluxUL"]
    logger.warning(f"keys ignored, {keys}")
    return task 


    

def create_model(config):
    def create_diff_template(config_source):
        path_transfer={
            "/home/lhaaso/hushicong/Standard_prog_lib/Source_Analysis/Space_energy_Joint_fitting/v0.65_combine_diff/Template/gll_dust_process_Eqm.root":util.constants.url_root+"/models/template_lib/gll_dust_process_Eqm.root",
        }

        infile=config_source.pop("Tempfile")
        infile=path_transfer[infile]

        name_tree=config_source.pop("TempHist")
        assert len(name_tree)==1,f"only support len(name_tree)==1 {name_tree}"
        name_tree=name_tree[0]

        # with uproot.open(infile) as fin:        
        #     h2d=fin[name_tree].values()
        #     edge_ra=fin[name_tree].axis(0).edges()
        #     edge_dec=fin[name_tree].axis(1).edges()
        
        m_space=models.space.template(infile=infile,treename=name_tree)
        
        #m_space.load((h2d,edge_ra,edge_dec))

        config_sed=config_source.pop("SEDModel")
        m_sed=create_sed(config_sed)
        m=m_sed*m_space

        m.epiv=config_source.pop("Epiv")
        m.name=config_source.pop("Name")

        m_sed.name=m.name+"_sed"
        m_space.name=m.name+"_space"

        vas=m.vas 
        names=vas.get_names()
        for i in range(len(names)):
            names[i]=m.name+"_"+names[i]
        vas.set_names(names)
        m.vas=vas

        vas=m_sed.vas 
        names=vas.get_names()
        for i in range(len(names)):
            names[i]=m.name+"_"+names[i]
        vas.set_names(names)
        m_sed.vas=vas

        vas=m_space.vas
        names=vas.get_names()
        for i in range(len(names)):
            names[i]=m.name+"_"+names[i]
        vas.set_names(names)
        m_space.vas=vas

        assert dge=={},f"dge not empty: {dge}"
        return m,m_sed,m_space
    
    
        
    def create_sed(config_sed):
        model_transfer={
            "LP":models.sed.logparabola,
            "PL":models.sed.powerlaw,
            "PEC":models.sed.powerecut,
        }

        clas=config_sed.pop("type")
        assert clas in model_transfer,f" {clas} unsupported yet, supported models: {list(model_transfer.keys())}"

        vs=[]
        for key in list(config_sed.keys()):
            if key=="F0":
                value=config_sed.pop(key)
                v,low,up,fixed,unit=value
                fixed=fixed==1
                va=models.base_variable.variable(key,v,None,low,up)
                va.fixed=fixed
                vs.append(va)
            else:
                value=config_sed.pop(key)
                v,low,up,fixed=value
                fixed=fixed==1
                va=models.base_variable.variable(key,v,None,low,up)
                va.fixed=fixed
                vs.append(va)

        m_sed=(model_transfer[clas])(*vs)
        m_sed.unit=unit 

        assert config_sed=={},f"config_sed not empty {config_sed}"
        return m_sed 

    def create_space(config_space):
        
        model_transfer={
            "Ext_Gaus":models.space.gaus,
            "Ext_gaus":models.space.gaus,
            "Ext_disk":models.space.disk,
            "Point":models.space.point,
            "Ext_EGaus":models.space.ellipse,
            "Ext_Disk":models.space.disk,
        }
        clas=config_space.pop("type")
        assert clas in model_transfer,f" {clas} unsupported yet, supported models: {list(model_transfer.keys())}"

        vs=[]
        for key in list(config_space.keys()):
            value=config_space.pop(key)
            v,low,up,fixed=value
            fixed=fixed==1
            va=models.base_variable.variable(key,v,None,low,up)
            va.fixed=fixed
            vs.append(va)

        m_space=model_transfer[clas](*vs)

        assert config_space=={},f"config_sed not empty: {config_space}"
        return m_space 

    def create_source(config_source):
        config_sed=config_source.pop("SEDModel")
        m_sed=create_sed(config_sed)

        config_space=config_source.pop("MorModel")
        m_space=create_space(config_space)

        m=m_sed*m_space

        m.name=config_source.pop("Name")
        m.epiv=config_source.pop("Epiv")

        m_sed.name=m.name+"_sed"
        m_space.name=m.name+"_space"

        vas=m.vas 
        names=vas.get_names()
        for i in range(len(names)):
            names[i]=m.name+"_"+names[i]
        vas.set_names(names)
        m.vas=vas 

        vas=m_sed.vas 
        names=vas.get_names()
        for i in range(len(names)):
            names[i]=m.name+"_"+names[i]
        vas.set_names(names)
        m_sed.vas=vas 

        vas=m_space.vas 
        names=vas.get_names()
        for i in range(len(names)):
            names[i]=m.name+"_"+names[i]
        vas.set_names(names)
        m_space.vas=vas 

        assert config_source=={},f"config_sed not empty: {config_source}"
        return m,m_sed,m_space

    ms=[]

    src=config.pop("SRC")
    if src.pop("Active")==1:
        assert src.pop("UseCatalog")==0,"only support UseCatalog=0"
        epiv=src.pop("Epiv")
        if epiv<0:
            epiv=None 
        # logger.warning("ParStatus is ignored")
        # src.pop("ParStatus")
        isource=0

        while f"Src{isource}" in src:
            config_source=src.pop(f"Src{isource}")
            m=create_source(config_source)
            ms.append(m)
            isource+=1


    dge=config.pop("DGE")
    if dge.pop("Active")==1:
        logger.warning("keys ignored, ConvoPSF ")
        dge.pop("ConvoPSF")

        isource=0
        while f"Template{isource}" in dge:
            config_source=dge.pop(f"Template{isource}")
            m=create_diff_template(config_source)
            ms.append(m)
            isource+=1
    
    return ms 
    # m=models.base.model_sum(*ms)
    # return m




def analyse(config_model,config_data,outdir=None):

    assert config_data["CorOpt"]==0,"only support CorOpt=0"
    del config_data["CorOpt"]

    if outdir is None:
        outdir=config_data.pop("WorkDir")
    if not os.path.exists(outdir):
        os.makedirs(outdir)

    ms=create_model(config_model)
    model=models._core_model.model_sum(*[item[0] for item in ms])
    
    data_wcda,data_km2a=create_dataset(config_data)
    select_wcda,select_km2a=create_selector(config_data)
    task=create_task(config_data)
    output=config_data.pop("Output")


    if config_model!={}:
        logger.warning(f"keys ignored, {list(config_model.keys())}")
    if config_data!={}:
        logger.warning(f"keys ignored, {list(config_data.keys())}")


    if not os.path.exists(outdir+"/model"):
        os.mkdir(outdir+"/model")

    #if output["DrawOpt"]==1:
    if not os.path.exists(outdir+"/png"):
        os.mkdir(outdir+"/png")

    c=fitters.cost_empty()
    if select_wcda is not None:
        data_wcda.load(select_wcda)
        #if output["DrawOpt"]==1:
        edge_ra,edge_dec=data_wcda.get_edge_space()
        hnd_on=data_wcda.get_h3d_on()
        hnd_on=np.sum(hnd_on,axis=0)
        plt.figure()
        visuals.vis.plot_space(hnd_on,edge_ra[0],edge_ra[-1],edge_dec[0],edge_dec[-1],name="data_wcda")
        plt.savefig(outdir+"/png/data_on_wcda.png")
        plt.clf()

        c+=fitters.cost_likelihood(model,data_wcda)

    
    if select_km2a is not None:
        data_km2a.load(select_km2a)
        #if output["DrawOpt"]==1:
        edge_ra,edge_dec=data_km2a.get_edge_space()
        hnd_on=data_km2a.get_h3d_on()
        hnd_on=np.sum(hnd_on,axis=0)

        plt.figure()
        visuals.vis.plot_space(hnd_on,edge_ra[0],edge_ra[-1],edge_dec[0],edge_dec[-1],name="data_km2a")
        plt.savefig(outdir+"/png/data_on_km2a.png")
        plt.clf()

        c+=fitters.cost_likelihood(model,data_km2a)


    m=fitters.fitter.get_minuit(c)
    names=c.vas.get_names()
    for name in names:
        m.fixed[name]=c.vas[name].fixed

    
    #if task.pop("fitting"):

    # m.migrad()
    # if not m.valid:
    #     logger.error("migrad failed")
        
    # display(m)
    # with open(outdir+"/result.txt","w") as f:
    #     f.write(str(m))

    fitters.fitter.vas_transfer(m,model)
    for i in range(len(ms)):
        for j in range(3):
            fitters.fitter.vas_transfer(m,ms[i][j])
            


    for i in range(len(ms)):
        for j in range(3):
            ms[i][j].save(outdir+f"/model/{ms[i][j].name}.json")
            
    model.save(outdir+f"/model/{model.name}.json")
    

    fitters.fitter.vas_transfer(m,c)    
    outfile_con=output.pop("fConExcess")
    if outfile_con!="none":    
        fout=ROOT.TFile.Open(outdir+"/"+outfile_con,"recreate")

        if select_wcda is not None:
            hnd_excess=c.cs[0].r.resp()
            ibins=data_wcda.unique_iergest
            for ibin,h1d_excess in zip(ibins,hnd_excess):
                h2d,edge_ra,edge_dec=util.geo.histogram2d(data_wcda.center_ras,data_wcda.center_decs,weights=h1d_excess,bins=[data_wcda.nbin_ra,data_wcda.nbin_dec])
                
                fout.cd()
                c1=ROOT.TCanvas()
                visuals.vis.plot_space(h2d,edge_ra[0],edge_ra[-1],edge_dec[0],edge_dec[-1],name=f"excess {ibin}",library="ROOT")
                fout.WriteObject(c1,f"c_excess_wcda_{ibin}")
                #c1.Write(f"c_excess_wcda{ibin_ergest}")

                plt.figure()
                visuals.vis.plot_space(h2d,edge_ra[0],edge_ra[-1],edge_dec[0],edge_dec[-1],name=f"excess {ibin}")
                plt.savefig(outdir+"/png/"+outfile_con[:-4]+f"_wcda{ibin}.png")
                plt.clf()
        
        if select_km2a is not None:
            hnd_excess=c.cs[-1].r.resp()

            ibins=data_km2a.unique_iergest
            #for ibin,h1d_excess in enumerate(hnd_excess):
            for ibin,h1d_excess in zip(ibins,hnd_excess):
                h2d,edge_ra,edge_dec=util.geo.histogram2d(data_km2a.center_ras,data_km2a.center_decs,weights=h1d_excess,bins=[data_km2a.nbin_ra,data_km2a.nbin_dec])
                
                fout.cd()
                c1=ROOT.TCanvas()
                visuals.vis.plot_space(h2d,edge_ra[0],edge_ra[-1],edge_dec[0],edge_dec[-1],name=f"excess {ibin}",library="ROOT")
                fout.WriteObject(c1,f"c_excess_km2a_{ibin}")
                #c1.Write(f"c_excess_km2a{ibin_ergest}")

                plt.figure()
                visuals.vis.plot_space(h2d,edge_ra[0],edge_ra[-1],edge_dec[0],edge_dec[-1],name=f"excess {ibin}")
                plt.savefig(outdir+"/png/"+outfile_con[:-4]+f"_km2a{ibin}.png")
                plt.clf()

        fout.Close()

    
    
    if task.pop("fluxpoint"):
        if select_wcda is not None: 
            ps_wcda=[]
            n=len(ms)
            for i in range(n):
                model_item=ms[i][0]
                name_f0=model_item.vas.get_names()[0]

                model_bk=models._core_model.model_sum(*[item[0] for iter,item in enumerate(ms) if iter!=i])
                from . import routine
                f=routine.fitter_f0(model_item,data_wcda,model_bk)
   
                tevs,fs,fs_err=f.fit_f0(name_f0)
                ps=visuals.points(name_f0,tevs,fs,fs_err)
                ps.save(outdir+f"/model/fluxpoint_{name_f0}_wcda.json")
                ps_wcda.append(ps)
                
        if select_km2a is not None:
            ps_km2a=[]
            n=len(ms)
            for i in range(n):
                model_item=ms[i][0]
                name_f0=model_item.vas.get_names()[0]

                model_bk=models._core_model.model_sum(*[item[0] for iter,item in enumerate(ms) if iter!=i])
                from . import routine
                f=routine.fitter_f0(model_item,data_km2a,model_bk)
   
                tevs,fs,fs_err=f.fit_f0(name_f0)
                
                ps=visuals.points(name_f0,tevs,fs,fs_err)
                ps.save(outdir+f"/model/fluxpoint_{name_f0}_km2a.json")
                ps_km2a.append(ps)
                
        
        for i in range(len(ms)):
            model_item=ms[i][0]
            name_f0=model_item.vas.get_names()[0]
            plt.figure()
            if select_wcda is not None:
                ps_wcda[i].plot()

            if select_km2a is not None:
                ps_km2a[i].plot()

            visuals.vis.get_sed(model_item).plot()


            plt.grid(which="both",axis="both",ls="--")
            plt.semilogx()
            plt.semilogy()
            plt.xlabel(r"$E$ [TeV]")
            plt.ylabel(r"$Flux$ [TeV cm$^{-2}$ s$^{-1}$]")
            plt.legend()

            plt.savefig(outdir+f"/png/fluxpoint_{name_f0}.png")
            plt.clf()
            



