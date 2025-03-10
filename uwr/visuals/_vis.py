
import ROOT
#ROOT.SetBatch(1)
import matplotlib 
import matplotlib.pyplot as plt 
import cartopy.crs as ccrs

import math 

import sympy 

import  numpy as np 
import copy 
import json 

from .. import models
from .. import fitters
from .. import datasets
from .. import util 
from ..util import roottool


import logging

logger=logging.getLogger(__name__)

class vis(object):

    @staticmethod
    def get_sed(model):
        
        if isinstance(model,models._core_model.model_mul):
            for item in model._elements:
                if isinstance(item,models.sed.base):
                    return vis.get_sed(item)
        elif isinstance(model,models.sed.base):
            return curve_sed(model)
        

        # if isinstance(model,models.sed.powerlaw):
        #     f0,alpha=model.vas.get_output()
        #     f0_err,alpha_err=model.vas.get_errors()
        #     return powerlaw(model.name,values=dict(f0=f0*model.unit,alpha=alpha,epiv=model.epiv),errors=dict(f0=f0_err*model.unit,alpha=alpha_err))
                            
        # elif isinstance(model,models.sed.logparabola):
        #     f0,alpha,beta=model.vas.get_output()
        #     f0_err,alpha_err,beta_err=model.vas.get_errors()

        #     return logparabola(model.name,values=dict(f0=f0*model.unit,alpha=alpha,beta=beta,epiv=model.epiv),errors=dict(f0=f0_err*model.unit,alpha=alpha_err,beta=beta_err))
        # # elif isinstance(model,models.sed.log10parabola):
        # #     f0,alpha,beta=model.vas.get_output()
        # #     return log10parabola(model.name,f0=f0*model.unit,alpha=alpha,beta=beta,epiv=model.epiv)
        # elif isinstance(model,models.sed.powerecut):
        #     f0,alpha,ecut=model.vas.get_output()
        #     f0_err,alpha_err,ecut_err=model.vas.get_errors()
        #     #return powerecut(model.name,f0=f0*model.unit,alpha=alpha,ecut=ecut,epiv=model.epiv)
        #     return powerecut(model.name,values=dict(f0=f0*model.unit,alpha=alpha,beta=beta,epiv=model.epiv),errors=dict(f0=f0_err*model.unit,alpha=alpha_err,ecut=ecut_err))
        
        logger.error(f"model is unsupported {model}")
        return None

    @staticmethod
    def get_points(model,data,name_f0):
        tevs,fs,fs_err=fitters.fit_f0(model,data,name_f0=name_f0)
        # c=fitters.cost_likelihood(model,data)
        # f=fitters.fitter_f0(c)
        # tevs,fs,fs_err=.fit_f0(name_f0)
        
        return points(name=model.name+"_"+data.name,tevs=tevs,fs=fs,fs_err=fs_err)
    


    # def get_h2d(ras,decs,width_ra,width_dec,weights=1,extend=0):
    #     '''
    #     extent, unit: rad
    #     '''

    #     #ras=self.ras[iergest]
    #     #decs=self.decs[iergest]
    #     #bk=self.bks[iergest]
        
    #     #ywidth=math.pi/nbin_dec
    #     ywidth=width_dec 
    #     ymin=float(np.min(decs)-ywidth/2)
    #     ymax=float(np.max(decs)+ywidth/2)
    #     ratio=1/min(np.cos(ymin),np.cos(ymax))
    #     yextend=int(np.round(extend/ywidth))*ywidth
    #     ymin-=yextend
    #     ymax+=yextend 

    #     nbiny=int(np.round((ymax-ymin)/ywidth))

    #     #xwidth=2*math.pi/nbin_ra
    #     xwidth=width_ra
    #     xmin=float(np.min(ras))
    #     xmax=float(np.max(ras))

    #     if xmax-xmin>math.pi:
    #         ras[ras>math.pi]=ras[ras>math.pi]-2*math.pi
    #         xmin=float(np.min(ras))
    #         xmax=float(np.max(ras))

    #     xmin-=xwidth/2
    #     xmax+=xwidth/2
    #     # xmin=float(np.min(ras)-xwidth/2)
    #     # xmax=float(np.max(ras)+xwidth/2)

    #     xextend=int(np.round(extend/xwidth))*xwidth
    #     xmin-=xextend*ratio
    #     xmax+=xextend*ratio
    #     nbinx=int(np.round((xmax-xmin)/xwidth))
        
    #     if isinstance(weights,int) and weights==1:
    #     #if weights==1:
    #         h2d,edge_ra,edge_dec=np.histogram2d(ras,decs,bins=[nbinx,nbiny],range=[[xmin,xmax],[ymin,ymax]])
    #     else:
    #         h2d,edge_ra,edge_dec=np.histogram2d(ras,decs,weights=weights,bins=[nbinx,nbiny],range=[[xmin,xmax],[ymin,ymax]])
    #     return h2d,edge_ra,edge_dec
    

    @staticmethod 
    def plot_space(h2d,ramin,ramax,decmin,decmax,library="ccrs",**kw):
        '''
        library: "ccrs"|"ROOT"
        '''
        name=kw.pop("name","")
        ax=kw.pop("ax",None)

        if library not in ["ccrs","ROOT"]:
            logger.error(f"library {library} is unsupported, assumed to be ROOT")
            library="ROOT"


        if library=="ccrs":  
            class tick(matplotlib.ticker.Formatter ):
                def __call__(self,x,pos=None):
                    return rf"${x:.1f} \degree $"
            
            ra0=(ramax+ramin)/2
            dec0=(decmax+decmin)/2

            xmin,xmax,ymin,ymax=ramin,ramax,decmin,decmax 

            if ax is None:        
                plt.clf()
                ax = plt.axes(projection=ccrs.AzimuthalEquidistant(central_longitude=np.rad2deg(ra0),central_latitude=np.rad2deg(dec0)))
            
            if ymin*ymax<0:
                ymin_plot,ymax_plot=ymin,ymax
            else:
                dra=abs(xmax-xmin)

                ymore=(dra/2)*max(math.cos(ymin),math.cos(ymax))*(1/np.sin(dra/2)-1/np.tan(dra/2))+np.deg2rad(0.1)
                if ymin>0:
                    ymin_plot=ymin-ymore
                    ymax_plot=ymax 
                else:
                    ymin_plot=ymin 
                    ymax_plot=ymax+ymore

            ax.set_extent([np.rad2deg(xmin),np.rad2deg(xmax),np.rad2deg(ymin_plot),np.rad2deg(ymax_plot)],crs=ccrs.PlateCarree())
            #ax.set_extent([np.rad2deg(xmin),np.rad2deg(xmax),np.rad2deg(ymin),np.rad2deg(ymax)],crs=ccrs.PlateCarree())
            pic=ax.imshow(h2d.T,extent=[np.rad2deg(xmin),np.rad2deg(xmax),np.rad2deg(ymin),np.rad2deg(ymax)],origin='lower',transform=ccrs.PlateCarree(),cmap='jet')
            f=plt.gcf()
            f.colorbar(pic)

            ax.gridlines(draw_labels=True,xformatter=tick(),yformatter=tick())
            ax.set_title(name)
            return ax 
       
        elif library=="ROOT":
            h2=util.roottool.hist2th2d(h2d,np.linspace(ramin,ramax,h2d.shape[0]+1,endpoint=True),np.linspace(decmin,decmax,h2d.shape[1]+1,endpoint=True))
            h2.SetStats(0)
            h2.SetNameTitle(f"h2_{name}",name)

            #h2=ROOT.TH2D(name,name,h2d.shape[0],ramin,ramax,h2d.shape[1],decmin,decmax)
            
            #h2.SetContent(h2d)
            #h2d=ROOT.TH2D(h2d)
            h2.GetXaxis().SetTitle("ra [deg]")
            h2.GetYaxis().SetTitle("dec [deg]")
            h2.Draw("colz")
            ROOT.gPad.SetGrid(1,1)
            ROOT.gPad.Draw()
            return ROOT.gPad



    @staticmethod
    def plot_model(model,**kw):
        '''
        data
        ramin,ramax,decmin,decmax
        name,
        library="ccrs"|"ROOT"
        '''
        if isinstance(model,models.space.base):
            ramin=kw.pop("ramin",None)
            ramax=kw.pop("ramax",None)
            decmin=kw.pop("decmin",None)
            decmax=kw.pop("decmax",None)

            if any(map(lambda item:item is None,[ramin,ramax,decmin,decmax])):
                if data is not None:
                    ramin=np.min(data.center_ras)
                    ramax=np.max(data.center_ras)
                    decmin=np.min(data.center_decs)
                    decmax=np.max(data.center_decs)
                else:
                    raise ValueError("ramin,ramax,decmin,decmax are None")
                
            ras,decs=np.meshgrid(np.linspace(ramin,ramax,100+1),np.linspace(decmin,decmax,100+1),indexing="ij")
            fs=model.flux(ras,decs)
            vis.plot_space(fs,ramin,ramax,decmin,decmax,**kw)

            # h2=ROOT.TH2D(model.name,model.name,100,np.rad2deg(ramin),np.rad2deg(ramax),100,np.rad2deg(decmin),np.rad2deg(decmax))
            # h2.SetContent(fs)
            # h2.GetXaxis().SetTitle("ra [deg]")
            # h2.GetYaxis().SetTitle("dec [deg]")
            # h2.Draw("colz")
            # ROOT.gPad.Draw()
            # return h2 
        
        elif isinstance(model,models.sed.base):
            s=vis.get_sed(model)
            s.plot(**kw)
            data=kw.pop("data",None)
            if data is not None:
                points=vis.get_points(model,data,model.vas.get_names()[0])
                points.plot(**kw)
            
            else:
                logger.error("data is None")
        
        # elif isinstance(model,models.sed_space.base):
        #     logger.info("create new axes")
        #     fig,axs=plt.subplots(1,2,figsize=(12,6))
        #     axs[0].set_title("sed")
        #     vis.plot_model(model.m_sed,data=data,**kw)
        #     axs[1].set_title("space")
        #     vis.plot_model(model.m_space,data=data,**kw)
        else:
            #return NotImplemented
            raise NotImplementedError("model is unsupported")


            

        
    @staticmethod
    def plot(obj,*args,**kw):
        if isinstance(obj,models._core_model.base_model):
            vis.plot_model(obj,*args,**kw)
        else:
            logger.error("unsupported")
        return None 


        # model_input=copy.deepcopy(model)
        

        # if isinstance(model,models.sed.base):
            
        #     #epiv=model.epiv 

        #     if data is not None:
        #         fit=fitters.fitter((model_input,data))
        #         tev_min=fit.tev_percent(0.1)[0]
        #         tev_max=fit.tev_percent(0.9)[-1]
        #         tevs=fit.tev_percent(0.5)

        #         fit=fitters.fitter_f0((model_input,data))
        #         fs,fs_err=fit.fit()
                
        #         plt.errorbar(tevs,fs*tevs**2,yerr=fs_err*tevs**2,label=model.name+"_"+data.name,marker="o",ls="")


        #     if tev_min is None:
        #         tev_min,tev_max=1/3,30


        #     tevs=np.logspace(np.log10(tev_min),np.log10(tev_max),101)

        #     #model.epiv=epiv
        #     #fit=fitters.fitter((model,data))
        #     #fit.fit()

        #     fs=model.flux(tevs)
        #     plt.plot(tevs,fs*tevs**2,label=model.name)
            
                
        #     plt.xscale("log")
        #     plt.yscale("log")
        #     plt.ylabel(r"$F\ {\rm [\frac{TeV}{cm^2 s}]}$")
        #     plt.xlabel(r"$E\ {\rm [TeV]}$")
        #     plt.legend()
        #     plt.grid(which="both",ls="--")

    
        # return plt.gca()
    

            
            


    # @staticmethod
    # def draw_sed(model,tev_min=1,tev_max=30,tev_power=2):
    #     if isinstance(model,models.sed.base):
    #         tevs=np.logspace(np.log10(tev_min),np.log10(tev_max),100)
    #         fs=model.flux(tevs)
    #         plt.plot(tevs,fs*tevs**tev_power,label=model.name)
    #         plt.xscale("log")
    #         plt.yscale("log")
    #         if tev_power ==2:
    #             plt.ylabel(r"$F\ {\rm [\frac{TeV}{cm^2 s}]}$")
    #         else:
    #             plt.ylabel(r"$F\ {\rm [\frac{TeV^{"+str(tev_power-1)+"}}{cm^2 s}]}$")
    #         plt.xlabel(r"$E\ {\rm [TeV]}$")
    #         plt.legend()
    #         plt.grid(which="both",ls="--")
        
    #     return tevs,fs
        
    
    # @staticmethod
    # def draw_points(model,data,tev_power=2):
    #     model_input=copy.deepcopy(model)
    #     fit=fitters.fitter_f0((model_input,data))
    #     fs,fs_err=fit.fit()
    #     tevs=fit.tev_percent(0.5)
    #     plt.errorbar(tevs,fs*tevs**tev_power,yerr=fs_err*tevs**2,label=model.name+"_"+data.name,marker="o",ls="")

    #     plt.xscale("log")
    #     plt.yscale("log")
    #     if tev_power ==2:
    #         plt.ylabel(r"$F\ {\rm [\frac{TeV}{cm^2 s}]}$")
    #     else:
    #         plt.ylabel(r"$F\ {\rm [\frac{TeV^{"+str(tev_power-1)+"}}{cm^2 s}]}$")
    #     plt.xlabel(r"$E\ {\rm [TeV]}$")
    #     plt.legend()
    #     plt.grid(which="both",ls="--")
    
    #     return tevs,fs,fs_err 
    




class points_hu(object):
    def __init__(self,name,tevs,fs,fs_err,nwcda):
        self.name=name 
        self.tevs=tevs
        self.fs=fs*self.tevs**(-2)
        self.fs_err=fs_err *self.tevs**(-2)
        self.nwcda=nwcda
    
    def plot(self,ax=None,tev_power=2,**kw):
        if ax is None:
            ax=plt.gca()

        tevs=self.tevs[:self.nwcda]
        ax.errorbar(tevs,self.fs[:self.nwcda]*tevs**(tev_power),yerr=self.fs_err[:self.nwcda]*tevs**(tev_power),fmt='o',label=self.name+"_wcda",**kw)

        tevs=self.tevs[self.nwcda:]
        ax.errorbar(tevs,self.fs[self.nwcda:]*tevs**(tev_power),yerr=self.fs_err[self.nwcda:]*tevs**(tev_power),fmt='o',label=self.name+"_km2a",**kw)


class points(object):
    def __init__(self,name,tevs,fs,fs_err):
        self.name=name 
        self.tevs=tevs
        self.fs=fs 
        self.fs_err=fs_err 
        
    
    def plot(self,ax=None,tev_power=2,**kw):
        if ax is None:
            ax=plt.gca()
        
        kw.setdefault("fmt","o")
        ax.errorbar(self.tevs,self.fs*self.tevs**tev_power,yerr=self.fs_err*self.tevs**tev_power,label=self.name,**kw)

    def get_json(self):
        return dict(name=self.name,tevs=self.tevs.tolist(),fs=self.fs.tolist(),fs_err=self.fs_err.tolist())
    
    @classmethod
    def create_from_json(self,config):
        config=copy.deepcopy(config)
        keys=["name","tevs","fs","fs_err"]
        info={key:config.pop(key) for key in keys}
        if config!={}:
            logger.warning(f"keys {config.keys()} are not used")
        return points(**info)
    
    def save(self,outfile):
        out={
            "header":"points",
            "info":self.get_json()
        }
        with open(outfile,"w") as f:
            json.dump(out,f)
    
def create(config):
    config=copy.deepcopy(config)
    header=config.pop("header")
    if header=="points":
        return points.create_from_json(config["info"])
    else:
        logger.debug(f"header {config} is unsupported")
        return None
    
class curve(object):

    def __init__(self,name=None):
        self.name=name 

        self.elements=[]
        self.type="raw"


    def get_ys(self,tevs):
        return None 
    
    def get_ys_err(self,tevs):
        return None
    
    def plot(self,**kw):
        '''
        ax, tev_min, tev_max, tev_power,lable,...
        '''
        kw_option=dict(label=self.name)

        ax=kw.pop("ax",None)
        tev_min=kw.pop("tev_min",None)
        tev_max=kw.pop("tev_max",None)
        tev_power=kw.pop("tev_power",2)
        is_line=kw.pop("line",True)
        is_band=kw.pop("band",True)
        
        is_ax=(ax is not None)
        
        
        if tev_min is None or tev_max is None:
            if is_ax:
                xmin,xmax=ax.get_xlim()
                if tev_min is None:
                    tev_min=xmin
                if tev_max is None:
                    tev_max=xmax 
            else:
                if tev_min is None:
                    tev_min=0.1 
                if tev_max is None:
                    tev_max=2000        
                
            
        if not is_ax:
            ax=plt.gca()
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(ls="--",axis="both",which="both")

            if tev_power ==2:
                ax.set_ylabel(r"$F\ {\rm [\frac{TeV}{cm^2 s}]}$")
            else:
                ax.set_ylabel(r"$F\ {\rm [\frac{TeV^{"+str(tev_power-1)+"}}{cm^2 s}]}$")
                
            ax.set_xlabel(r"$E\ {\rm [TeV]}$")
            

        tevs=np.geomspace(tev_min,tev_max,301)
        fs=self.get_ys(tevs)
        
        kw_option.update(kw)
        
        if is_line and is_band:
            plt_lines=ax.plot(tevs,fs*tevs**tev_power,**kw_option)

            fs_err=self.get_ys_err(tevs)
            kw_option["color"]=plt_lines[0].get_color()
            del kw_option["label"]
            ax.fill_between(tevs,(fs-fs_err)*tevs**(tev_power),(fs+fs_err)*(tevs**tev_power),alpha=0.5,**kw_option)
        
        else:
            if is_line:
                ax.plot(tevs,fs*tevs**tev_power,**kw_option)
            if is_band:
                fs_err=self.get_ys_err(tevs)
                ax.fill_between(tevs,(fs-fs_err)*tevs**(tev_power),(fs+fs_err)*(tevs**tev_power),alpha=0.5,**kw_option)

        if not is_ax:
            ax.legend()


    def plot_line(self,**kw):
        kw["band"]=False
        kw["line"]=True
        self.plot(**kw)


    def plot_band(self,**kw):
        kw["band"]=True 
        kw["line"]=False
        self.plot(**kw)


    def __truediv__(self,other):
        return curve_div(self,other)
    
    def __sub__(self,other):
        return curve_sub(self,other)
        
class curve_div(curve):
    def __init__(self,sed1,sed2):
        self.elements=copy.deepcopy([sed1,sed2])
        self.name=f"{sed1.name}/{sed2.name}"


    def get_ys(self,xs):
        return self.elements[0].get_ys(xs)/self.elements[1].get_ys(xs)


    def get_ys_err(self,xs):
        e1=self.elements[0]
        e2=self.elements[1]

        y1=e1.get_ys(xs)
        y2=e2.get_ys(xs)
        err1=e1.get_ys_err(xs)
        err2=e2.get_ys_err(xs)
        ratio=y1/y2
        
        yerrs=np.sqrt((err1/y1)**2+(err2/y2)**2)*ratio       
        return yerrs 
    


class curve_const(curve):
    def __init__(self,c):
        if isinstance(c,models.base_variable):
            self.c=c()
            self.err=c.error
            self.name=self.c.name
        else:
            self.c=c
            self.err=0
            self.name=f"{self.c}"
        
    def get_ys(self,xs):
        return np.full_like(xs,fill_value=self.c)
    
    def get_ys_err(self,xs):
        return np.full_like(xs,fill_value=self.err)
    

class curve_sub(curve):
    def __init__(self,c1,c2):
        if not isinstance(c1,curve):
            c1=curve_const(c1)
        if not isinstance(c2,curve):
            c2=curve_const(c2)
            
        self.elements=copy.deepcopy([c1,c2])
        self.name=f"{c1.name}-{c2.name}"

    def get_ys(self,xs):
        return self.elements[0].get_ys(xs)-self.elements[1].get_ys(xs)    

    def get_ys_err(self,xs):
        return np.sqrt(self.elements[0].get_ys_err(xs)**2+self.elements[1].get_ys_err(xs)**2)



class curve_sed(curve):
    def __init__(self,model):
        model=copy.deepcopy(model)
        self.model=model
        self.name=model.name
    
    def get_ys(self,tevs):
        return self.model.flux(tevs=tevs)
    
    def get_ys_err(self, tevs):
        return self.model.flux_error(tevs=tevs)
    
    # def plot(self,**kw):
    #     '''
    #     ax, tev_min, tev_max, tev_power,lable,...
    #     '''
    #     kw_option=dict(label=self.name)

    #     ax=kw.pop("ax",None)
    #     tev_min=kw.pop("tev_min",None)
    #     tev_max=kw.pop("tev_max",None)
    #     tev_power=kw.pop("tev_power",2)
        
    #     is_ax=(ax is not None)
        
    #     if tev_min is None or tev_max is None:
    #         if is_ax:
    #             xmin,xmax=ax.get_xlim()
    #             if tev_min is None:
    #                 tev_min=xmin
    #             if tev_max is None:
    #                 tev_max=xmax 
    #         else:
    #             tev_min=0.1
    #             tev_max=2000
            
    #     if not is_ax:
    #         ax=plt.gca()
    #         ax.set_xscale("log")
    #         ax.set_yscale("log")
    #         ax.grid(ls="--",axis="both",which="both")

    #         if tev_power ==2:
    #             ax.set_ylabel(r"$F\ {\rm [\frac{TeV}{cm^2 s}]}$")
    #         else:
    #             ax.set_ylabel(r"$F\ {\rm [\frac{TeV^{"+str(tev_power-1)+"}}{cm^2 s}]}$")
                
    #         ax.set_xlabel(r"$E\ {\rm [TeV]}$")
            

    #     tevs=np.geomspace(tev_min,tev_max,301)
    #     fs=self.get_ys(tevs)
        
    #     kw_option.update(kw)    
    #     ax.plot(tevs,fs*tevs**tev_power,**kw_option)

    #     if not is_ax:
    #         ax.legend()
        
    # def plot_band(self,**kw):
    #     '''
    #     ax, tev_min, tev_max, tev_power,lable,...
    #     '''

    #     kw_option=dict(label=self.name)

    #     ax=kw.pop("ax",None)
    #     tev_min=kw.pop("tev_min",None)
    #     tev_max=kw.pop("tev_max",None)
    #     tev_power=kw.pop("tev_power",2)
        
    #     is_ax=(ax is not None)
    
    #     if tev_min is None or tev_max is None:
    #         if ax is not None:
    #             xmin,xmax=ax.get_xlim()
    #             if tev_min is None:
    #                 tev_min=xmin
    #             if tev_max is None:
    #                 tev_max=xmax 
    #         else:
    #             tev_min=0.1
    #             tev_max=2000
            
    #     if not is_ax:
    #         ax=plt.gca()
    #         ax.set_xscale("log")
    #         ax.set_yscale("log")
    #         ax.grid(ls="--",axis="both",which="both")

    #         if tev_power ==2:
    #             ax.set_ylabel(r"$F\ {\rm [\frac{TeV}{cm^2 s}]}$")
    #         else:
    #             ax.set_ylabel(r"$F\ {\rm [\frac{TeV^{"+str(tev_power-1)+"}}{cm^2 s}]}$")
                
    #         ax.set_xlabel(r"$E\ {\rm [TeV]}$")
             

    #     tevs=np.geomspace(tev_min,tev_max,301)
    #     fs_err=self.get_ys_err(tevs)
    #     fs=self.get_ys(tevs)
        
    #     kw_option.update(kw)
    #     ax.fill_between(tevs,(fs-fs_err)*tevs**(tev_power),(fs+fs_err)*(tevs**tev_power),alpha=0.5,**kw_option)

    #     if not is_ax:
    #         ax.legend()
    

class formula(curve_sed):
    def __init__(self,name=None,formula="f0*(tev/epiv)**(-alpha)",values={},errors={},epiv=None,local_dict={}) -> None:
        self.type="raw"

        self.name=name
        self.formula=formula
        self.values=values.copy()
        self.errors=errors.copy()

        self.epiv=epiv 

        if self.name is None:
            self.name=self.formula

        #epiv
        if "epiv" in values and self.epiv is not None:
            logger.warning('"epiv" in values and epiv is not None, use epiv from values')

        if self.epiv is None:
            if "epiv" not in values:
                logger.warning("epiv is None, use the default value 1")
                self.epiv=1
            else:
                self.epiv=self.values["epiv"]
                del self.values["epiv"]
                
        

        expr=sympy.parse_expr(self.formula,local_dict)
        expr=expr.subs({"epiv":self.epiv})

        names_symbol=[item.name for item in expr.free_symbols]
        names_symbol.remove("tev")
        self.names_symbol=names_symbol

  
        expr_fs=expr.subs(self.values)
        self.func_fs=sympy.lambdify("tev",expr_fs,"numpy")

        
        #symbols=sympy.symbols(" ".join(self.symbols))
        dsymbols=sympy.symbols(" ".join(["d"+item for item in self.names_symbol]))
        expr_err2=sum([(expr.diff(self.names_symbol[i])*dsymbols[i])**2 for i in range(len(self.names_symbol))],start=0)
        expr_err=expr_err2**(1/2)
        
        errors={f"d{key}":value for key,value in self.errors.items()}
        expr_err=expr_err.subs(dict(**errors,**self.values))
        self.func_err=sympy.lambdify("tev",expr_err,"numpy")



    def get_ys(self,tevs):
        return self.func_fs(tevs)
    
    def get_ys_err(self,tevs):
        return self.func_err(tevs)
        


class powerlaw(formula):
    def __init__(self,name,**kw) -> None:
        super().__init__(name=name,formula="f0*(tev/epiv)**(-alpha)",**kw)
        
class logparabola(formula):
    def __init__(self,name,**kw) -> None:
        super().__init__(name=name,formula="f0*(tev/epiv)**(-alpha-beta*log(tev/epiv))",**kw,local_dict={"beta":sympy.symbols("beta")})
        
class log10parabola(formula):
    def __init__(self,name,**kw) -> None:
        super().__init__(name=name,formula="f0*(tev/epiv)**(-alpha-beta*log(tev/epiv)/log(10))",**kw,local_dict={"beta":sympy.symbols("beta")})


class powerecut(formula):
    def __init__(self,name,**kw) -> None:
        super().__init__(name=name,formula="f0*(tev/epiv)**(-alpha)*exp(-tev/ecut)",**kw)
        


# class powerlaw(sed):
#     def __init__(self,name,f0,alpha,epiv,f0_err=None,alpha_err=None) -> None:
        
#         super().__init__(name)
        
#         self.f0=f0 
#         self.alpha=alpha
#         self.epiv=epiv
#         self.f0_err=f0_err 
#         self.alpha_err=alpha_err 


#     def get_ys(self,tevs):
#         return self.f0*(tevs/self.epiv)**(-self.alpha)
    
#     def get_ys_err(self,tevs):
#         expr=sympy.parse_expr("f0*(tevs/epiv)**(-alpha)").subs({"f0":self.f0,"tevs":tevs,"epiv":self.epiv,"alpha":self.alpha})
#         df0,dalpha=sympy.symbols("df0 dalpha")
#         expr_err=((expr.diff("f0")*df0)**2+(expr.diff("alpha")*dalpha)**2)**(1/2)
#         expr_err.

#     def get_fs_band(self,tevs):
#         temp1=(self.f0+self.f0_err)*(tevs/self.epiv)**(-(self.alpha+self.alpha_err))
#         temp2=(self.f0+self.f0_err)*(tevs/self.epiv)**(-(self.alpha-self.alpha_err))
#         temp3=(self.f0-self.f0_err)*(tevs/self.epiv)**(-(self.alpha+self.alpha_err))
#         temp4=(self.f0-self.f0_err)*(tevs/self.epiv)**(-(self.alpha-self.alpha_err))
#         temp=np.stack([temp1,temp2,temp3,temp4],axis=0)
#         lower=np.min(temp,axis=0)
#         upper=np.max(temp,axis=0)
#         return lower,upper




# class logparabola(sed):
#     def __init__(self,name,f0,alpha,beta,epiv) -> None:
#         super().__init__(name)
        
#         self.f0=f0 
#         self.alpha=alpha
#         self.beta=beta 
#         self.epiv=epiv

#     def get_ys(self,tevs):
#         return self.f0*(tevs/self.epiv)**(-self.alpha-self.beta*np.log(tevs/self.epiv))



    
# class log10parabola(sed):
#     def __init__(self,name,f0,alpha,beta,epiv) -> None:
#         super().__init__(name)
        
#         self.f0=f0 
#         self.alpha=alpha
#         self.beta=beta 
#         self.epiv=epiv

#     def get_ys(self,tevs):
#         return self.f0*(tevs/self.epiv)**(-self.alpha-self.beta*np.log10(tevs/self.epiv))


# class powerecut(sed):
#     def __init__(self,name,f0,alpha,ecut,epiv):
#         super().__init__(name)
        
#         self.f0=f0 
#         self.alpha=alpha
#         self.ecut=ecut 
#         self.epiv=epiv
    
#     def get_ys(self,tevs):
#         return self.f0*(tevs/self.epiv)**(-self.alpha)*np.exp(-tevs/self.ecut)




__all__=["vis","points","powerlaw","powerecut","logparabola","log10parabola","points_hu","formula"]