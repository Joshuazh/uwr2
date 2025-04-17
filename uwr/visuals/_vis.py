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
import os

import autoray
from autoray import numpy as anp 

from .. import models
from .. import fitters
from .. import datasets
from .. import util
from ..util import roottool
from ..interface import routine

# Explicitly import model_sum and sed_space from their source file
from uwr.models._core_model import model_sum, sed_space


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
        
        logger.error(f"model is unsupported {model}")
        return None

    @staticmethod
    def get_points(model,data,name_f0):
        tool=routine.fitter_f0(model,data)
        tevs,fs,fs_err=tool.fit_f0(name_f0=name_f0)
        return points(name=model.name+"_"+data.name,tevs=tevs,fs=fs,fs_err=fs_err)
    
    @staticmethod 
    def plot_space(h2d,ramin,ramax,decmin,decmax,h2d_valid=None,library="ccrs",**kw):
        '''
        library: "ccrs"|"ROOT"
        '''
        name=kw.pop("name","")
        ax=kw.pop("ax",None)

        h2d=autoray.to_numpy(h2d).astype(np.float64)
        
        if h2d_valid is not None:
            h2d_valid=autoray.to_numpy(h2d_valid)
            h2d=np.ma.array(h2d,mask=~h2d_valid)

        print("---",h2d.max(),h2d.min(),np.isfinite(h2d).all())

        ramax=autoray.to_numpy(ramax).astype(np.float64)
        ramin=autoray.to_numpy(ramin).astype(np.float64)
        decmax=autoray.to_numpy(decmax).astype(np.float64)
        decmin=autoray.to_numpy(decmin).astype(np.float64)

        
        if library not in ["ccrs","ROOT"]:
            logger.error(f"library {library} is unsupported, assumed to be ROOT")
            library="ROOT"

        if library=="ccrs":  
            class tick(matplotlib.ticker.Formatter ):
                def __call__(self,x,pos=None):
                    return rf"${x:.1f} \degree $"
            
            def format_ra(ra):
                if ra>=np.pi:
                    ra=ra-2*np.pi
                elif ra<=-np.pi:
                    ra=ra+2*np.pi

                return ra 
            
            ra0=(ramax+ramin)/2
            dec0=(decmax+decmin)/2

            xmin,xmax,ymin,ymax=ramin,ramax,decmin,decmax 


            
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


            if ax is None:        
                plt.clf()
                ax = plt.axes(projection=ccrs.AzimuthalEquidistant(central_longitude=np.rad2deg(format_ra(ra0)),central_latitude=np.rad2deg(dec0)))

            ax.set_extent([np.rad2deg(format_ra(xmin)),np.rad2deg(format_ra(xmax)),np.rad2deg(ymin_plot),np.rad2deg(ymax_plot)],crs=ccrs.PlateCarree())
            pic=ax.imshow(h2d.T,extent=[np.rad2deg(format_ra(xmin)),np.rad2deg(format_ra(xmax)),np.rad2deg(ymin),np.rad2deg(ymax)],origin='lower',transform=ccrs.PlateCarree(),cmap='jet')

            f=plt.gcf()
            f.colorbar(pic)

            ax.gridlines(draw_labels=True,xformatter=tick(),yformatter=tick())

            ax.set_title("hah", pad=20)
            return ax



            # ax.set_extent([np.rad2deg(xmin),np.rad2deg(xmax),np.rad2deg(ymin_plot),np.rad2deg(ymax_plot)],crs=ccrs.PlateCarree())
            # pic=ax.imshow(h2d.T,extent=[np.rad2deg(xmin),np.rad2deg(xmax),np.rad2deg(ymin),np.rad2deg(ymax)],origin='lower',transform=ccrs.PlateCarree(),cmap='jet')##+++++++

            # f=plt.gcf()
            # f.colorbar(pic)

            # ax.gridlines(draw_labels=True,xformatter=tick(),yformatter=tick())
            # ax.set_title(name, pad=20)
            # return ax 
       
        elif library=="ROOT":
            h2=util.roottool.hist2th2d(h2d,np.linspace(ramin,ramax,h2d.shape[0]+1,endpoint=True),np.linspace(decmin,decmax,h2d.shape[1]+1,endpoint=True))
            h2.SetStats(0)
            h2.SetNameTitle(f"h2_{name}",name)

            h2.GetXaxis().SetTitle("ra [deg]")
            h2.GetYaxis().SetTitle("dec [deg]")
            h2.Draw("colz")
            ROOT.gPad.SetGrid(1,1)
            ROOT.gPad.Draw()
            return ROOT.gPad

    @staticmethod
    def plot_model_sed(model,**kw):
        s=vis.get_sed(model)
        # 只保留sed绘图需要的参数
        sed_kw = {
            'tev_power': kw.get('tev_power', 2),
            'line': kw.get('line', True),
            'band': kw.get('band', True),
            'ax': kw.get('ax', None),
            'tev_min': kw.get('tev_min', None),
            'tev_max': kw.get('tev_max', None)
        }
        ax = s.plot(**sed_kw)  # 仅传递必要参数
        # data = kw.pop("data", None)
        # if data is not None:
        #     points=vis.get_points(model,data,model.vas.get_names()[0])
        #     points.plot(**kw)        
        # else:
        #     logger.info("no flux ploted as data is None")
        return ax


            
    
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
        self.tevs=autoray.to_numpy(tevs)
        self.fs=autoray.to_numpy(fs )
        self.fs_err=autoray.to_numpy(fs_err )
        
    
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
        # Return the axes object
        return ax

    def plot_line(self,**kw):
        kw["band"]=False
        kw["line"]=True
        # Return the axes object from plot
        return self.plot(**kw)

    def plot_band(self,**kw):
        kw["band"]=True 
        kw["line"]=False
        # Return the axes object from plot
        return self.plot(**kw)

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
        

class output(object):    
    @staticmethod
    def draw_model(model,outpre,library="matplotlib",data=None,ramin=None,ramax=None,decmin=None,decmax=None,**kw):
        '''
        data: region, for space plot
        ramin,ramax,decmin,decmax
        name,
        library="ccrs"|"ROOT"
        '''
        # Get data at the beginning to make it available in all branches
        if library!="matplotlib":
            logger.warning(f"library {library} is unsupported, only matplotlib is supported")
            library="matplotlib"

        if data is not None:
            assert isinstance(data,datasets._core.base_data_binned), f"data must be instance of base_data_binned {data}"

        # Add block to handle model_sum *before* sed.base (corrected name)
        if isinstance(model, model_sum):
            # Try plotting each component
            for i, element in enumerate(model.elements):
                output.draw_model(element, outpre=f"{outpre}_{element.name}", data=data, **kw)
            return None

        elif isinstance(model,models.sed.base):


            return None # Return None as plots are saved internally
        
        # Handle sed_space by plotting SED and Space components separately
        elif isinstance(model, sed_space): # Use the imported sed_space class
            
            logger.info(f"Plotting sed_space model: {model.name}")
            vis.plot_model_sed(model,data=data,**kw)
            points=vis.get_points(model,data,model.vas.get_names()[0])
            points.plot(**kw)       

            plt.savefig(f"{outpre}_sed.png")
            logger.info(f"saved sed plot to: {outpre}_sed.png")
            plt.close() # Close the figure after saving


            #output.draw_model(model.m_sed, outpre=f"{outpre}", data=data, **kw)
            kw_space=kw.copy() 
            kw_space.update({
                "ramin": ramin,
                "ramax": ramax,
                "decmin": decmin,
                "decmax": decmax,
            })
            output.draw_model(model.m_space, outpre=f"{outpre}", data=data, **kw_space)
            
            # Return None as plots are saved internally
            return None


        elif isinstance(model,models.space.base):
            if data is not None:
                ras=autoray.to_numpy(data.center_ra)
                decs=autoray.to_numpy(data.center_dec)
                ras,decs=np.meshgrid(ras,decs,indexing="ij")
                ramin=autoray.to_numpy(data.edge_ra[0])
                ramax=autoray.to_numpy(data.edge_ra[-1])
                decmin=autoray.to_numpy(data.edge_dec[0])
                decmax=autoray.to_numpy(data.edge_dec[-1])
                

            elif all(item is not None for item in [ramax,ramin,decmax,decmin]):
                ras,decs=np.meshgrid(np.linspace(ramin,ramax,100+1),np.linspace(decmin, decmax,100+1),indexing="ij")
            else:
                logger.error("data is None and ramin,ramax,decmin,decmax are None")
                return None


            fs=model.flux(ras,decs)
            if data is not None and data.hnd_valid is not ...:
                h2d_valid=(autoray.to_numpy(data.hnd_valid).sum(axis=0)>0)
            else:
                h2d_valid=None
            # Return the result of plot_space
            vis.plot_space(fs,ramin,ramax,decmin,decmax,h2d_valid=h2d_valid,**kw)
            plt.savefig(f"{outpre}_space.png")
            logger.info(f"Saved space plot to: {outpre}_space.png")
            plt.close() # Close the figure after saving

            return None # Return None as plots are saved internally

        else:
            #return NotImplemented
            raise NotImplementedError(f"model is unsupported {model}")



    @staticmethod
    def draw_data_hu(data,outpre,alpha=0.003,model=None):
        
        
        # Get 3D data maps for the region
        hnd_on = data.hnd_on
        hnd_bk = data.hnd_bk

        if data.hnd_valid is not ...:
            hnd_on *= data.hnd_valid
            hnd_bk *= data.hnd_valid
                
        hnd_on = autoray.to_numpy(hnd_on)
        hnd_bk = autoray.to_numpy(hnd_bk)

        if data.hnd_valid is not ...:
            hnd_valid=autoray.to_numpy(data.hnd_valid)
        else:
            hnd_valid=None
        # hnd_on=np.ma.array(hnd_on, mask=~hnd_valid)
        # hnd_bk=np.ma.array(hnd_bk, mask=~hnd_valid)
        radiuss=[]

        if model is not None:  
            r = fitters.cost_likelihood(model, data).r
            psf_func = r._load_space()
            _, dec0 = data.get_center()
            hnd_excess = r.resp()
            if data.hnd_valid is not ...:
                hnd_excess *= data.hnd_valid

            hnd_excess = autoray.to_numpy(hnd_excess)

            if isinstance(psf_func, util.fun.fun_psf_wcda):
                # For WCDA, use the sigma with larger z value        
                zs=autoray.to_numpy(psf_func._zs)
                sigmas=autoray.to_numpy(psf_func._sigmas)
                radius_all=np.where(zs[:,0]>zs[:,1],sigmas[:,0],sigmas[:,1])
                radius_all*=1.51
                for i,ie in enumerate(data.iergests):
                    radiuss.append(radius_all[ie])
                
            elif isinstance(psf_func, util.fun.fun_psf_km2a):
                # For KM2A, calculate sigma for this energy and dec
                for i,ie in enumerate(data.iergests):
                    sigma2 = psf_func._fun_sigma2(ie, dec0)
                    sigma2=autoray.to_numpy(sigma2)
                    temp = anp.sqrt(sigma2) * 1.51
                    radiuss.append(temp)
                
        else:
            hnd_excess = None
            radiuss=[0 for i in range(len(data.iergests))]
    
        # --- Plotting the 2D maps --
        # Get coordinate grids for the selected region
        ra_grid = data.edge_ra
        dec_grid = data.edge_dec
        ramin, ramax, decmin, decmax = ra_grid[0], ra_grid[-1], dec_grid[0], dec_grid[-1]
        
        for i, ie in enumerate(data.iergests):
            # Determine radius for this energy bin
            radius=radiuss[i]
            if radius > 0:
                logger.info(f"Smoothing energy bin {ie} with radius={np.rad2deg(radius):.3f} deg")
                h2d_on_smooth = util.umath.smooth(hnd_on[i], ramin, ramax, decmin, decmax, radius, mode='uniform')
                h2d_bk_smooth = util.umath.smooth(hnd_bk[i], ramin, ramax, decmin, decmax, radius, mode='uniform')
                h2d_excess_smooth = util.umath.smooth(hnd_excess[i], ramin, ramax, decmin, decmax, radius, mode='uniform') if hnd_excess is not None else None
            else:
                logger.info(f"No smoothing for energy bin {ie}")
                h2d_on_smooth = hnd_on[i]
                h2d_bk_smooth = hnd_bk[i]
                h2d_excess_smooth = hnd_excess[i] if hnd_excess is not None else None


            plot_title_base = f"{outpre}_{ie}"
            base_output_path = f"{outpre}_{ie}"

            # 1. Plot ON map    
            plt.figure(figsize=(10, 8))
            plt.title(f"{plot_title_base} - on Map")

            vis.plot_space(h2d_on_smooth, ramin,ramax,decmin,decmax, h2d_valid=hnd_valid[i],name=f"{plot_title_base} - on Map", cmap='viridis')
            plt.savefig(f"{base_output_path}_on.png")
            plt.close()
            logger.info(f"saved on map plot to: {base_output_path}_on.png")

            # 2. Plot bk map
            plt.figure(figsize=(10, 8))
            plt.title(f"{plot_title_base} - bk Map")
            vis.plot_space(h2d_bk_smooth, ramin,ramax,decmin,decmax, h2d_valid=hnd_valid[i], name=f"{plot_title_base} - bk Map", cmap='viridis')
            plt.savefig(f"{base_output_path}_bk.png")
            plt.close()
            logger.info(f"Saved bk map plot to: {base_output_path}_bk.png")

            # 3. Plot Standard Significance map (Li & Ma)
            sig_map = util.umath.calculate_significance(h2d_on_smooth, h2d_bk_smooth/alpha, alpha=alpha)
            plt.figure(figsize=(10, 8))
            plt.title(f"{plot_title_base} - Significance (Li&Ma, alpha={alpha:.3f})")
            vis.plot_space(sig_map, ramin,ramax,decmin,decmax, h2d_valid=hnd_valid[i], name=f"{plot_title_base} - Significance (Li&Ma, alpha={alpha:.3f})", cmap='coolwarm')
            plt.savefig(f"{base_output_path}_significance.png")
            plt.close()
            logger.info(f"saved significance map plot to: {base_output_path}_significance.png")

            # 4. Plot Significance Histogram
            plt.figure(figsize=(10, 8))
            plt.hist(sig_map.flatten(), bins=50, histtype='step')
            plt.xlabel("Significance")
            plt.ylabel("Pixels")
            plt.title(f"{plot_title_base} - Significance Distribution")
            plt.yscale('log')
            plt.grid(True)
            plt.savefig(f"{base_output_path}_significance_hist.png")
            plt.close()
            logger.info(f"Saved Significance histogram plot to: {base_output_path}_significance_hist.png")


            if hnd_excess is not None:
                # 5. Plot Residual Map (Data - Model - Background)

                h2d_bk_with_model_smooth= h2d_bk_smooth + h2d_excess_smooth
                h2d_residual = h2d_on_smooth - h2d_bk_with_model_smooth
            
                
                plt.figure(figsize=(10, 8))
                plt.title(f"{plot_title_base} - Residual Map (on - alpha*bk - Model)")
                res_lim = np.nanpercentile(np.abs(h2d_residual), 99) if np.any(np.isfinite(h2d_residual)) else 1.0
                res_lim = max(res_lim, 0.1)
                # Use plot_space with grid boundaries
                vis.plot_space(h2d_residual,ramin,ramax,decmin,decmax, h2d_valid=hnd_valid[i], name=f"{plot_title_base} - Residual Map (on - bk - Model)", cmap='coolwarm', vmin=-res_lim, vmax=res_lim)
                plt.savefig(f"{base_output_path}_residual.png")
                plt.close()
                logger.info(f"saved residual map plot to: {base_output_path}_residual.png")

                # 6. Plot Residual Significance Map
                # New background = BK + Model counts
                # Note: Li&Ma bk-source counts should be BK/alpha, so new_bk = (BK + Model)/alpha
                
                resid_sig_map = util.umath.calculate_significance(h2d_on_smooth, h2d_bk_with_model_smooth/alpha, alpha=alpha)
                plt.figure(figsize=(10, 8))
                plt.title(f"{plot_title_base} - Residual Significance")
                # Use plot_space with grid boundaries
                vis.plot_space(resid_sig_map,ramin,ramax,decmin,decmax, h2d_valid=hnd_valid[i], name=f"{plot_title_base} - Residual Significance", cmap='coolwarm')
                plt.savefig(f"{base_output_path}_residual_significance.png")
                plt.close()
                logger.info(f"saved residual significance map plot to: {base_output_path}_residual_significance.png")

                # 7. Plot Residual Significance Histogram
                plt.figure(figsize=(10, 8))
                plt.hist(resid_sig_map.flatten(), bins=50, histtype='step')
                plt.xlabel("Residual Significance")
                plt.ylabel("Pixels")
                plt.title(f"{plot_title_base} - Residual Significance Distribution")
                plt.yscale('log')
                plt.grid(True)
                plt.savefig(f"{base_output_path}_residual_significance_hist.png")
                plt.close()
                logger.info(f"Saved Residual Significance histogram plot to: {base_output_path}_residual_significance_hist.png")





def plot(obj):
    if isinstance(obj,models._core_model.base_model):
        return vis.plot(obj)
    else:
        logger.error(f"obj is unsupported {obj}")
        return NotImplemented

def draw_model(model,**kw):
    output.draw_model(model,**kw)
    
def draw_data(data,**kw):
    output.draw_data_hu(data,**kw)

def draw(obj,**kw):
    if isinstance(obj,models._core_model.base_model):
        output.draw_model(obj,**kw)
    elif isinstance(obj,datasets.data_hu):
        output.draw_data_hu(obj,**kw)





__all__=["vis","points","powerlaw","powerecut","logparabola","log10parabola","points_hu","formula"]
