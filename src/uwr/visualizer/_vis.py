"""
Visualization core module for UWR project.

This module provides the core visualization functionality for plotting and analyzing
astrophysical models and data. It includes classes for visualizing spectral energy
distributions (SED), spatial distributions, and data points.
"""

import lazy_loader
#ROOT.SetBatch(1)
import matplotlib
import matplotlib.pyplot as plt


import math

import sympy

import  numpy as np
import copy
import json


import autoray
from autoray import numpy as anp

from .. import models
from .. import fitters
from .. import datasets
from .. import util
from ..util import roottool
from ..routine import fit_routine

# Explicitly import model_sum and sed_space from their source file
from ..models import model_sum,sed_space



import logging
from matplotlib.patches import Ellipse

logger=logging.getLogger(__name__)

class vis(object):
    """
    Core visualization class providing static methods for visualizing models and data.
    
    This class contains methods for extracting and visualizing spectral energy distributions (SED),
    spatial distributions, and data points from various model types.
    """

    @staticmethod
    def get_sed(model):
        """
        Extract a SED curve object from a model.
        
        Args:
            model: A model object (sed_space or sed.base)
            
        Returns:
            curve_sed: A curve_sed object representing the SED of the model
            
        Note:
            If the model is a sed_space, extracts the SED component.
            If the model is a sed.base, wraps it in a curve_sed object.
        """
        if isinstance(model,models.sed_space):
            return vis.get_sed(model.m_sed)
        # if isinstance(model,models.model_mul):
        #     for item in model._elements:
        #         if isinstance(item,models.sed.base):
        #             return vis.get_sed(item)
        elif isinstance(model,models.sed.base):
            return curve_sed(model)
        
        logger.error(f"model is unsupported {model}")
        return None

    @staticmethod
    def get_points(model,data,name_f0,model_other=None):
        """
        Calculate flux points for a model using a dataset.
        
        Args:
            model: The model to calculate points for
            data: The dataset to use for calculation
            name_f0: The name of the flux normalization parameter
            model_other: Optional additional model to include in calculation
            
        Returns:
            points: A points object containing the calculated flux points
        """
        tool=fit_routine.point_calculator(model,data,name_f0=name_f0,model_other=model_other)
        tevs,fs,fs_err=tool()
        return points(name=model.name+"_"+data.name,tevs=tevs,fs=fs,fs_err=fs_err)
    
    @staticmethod
    def plot_space(h2d, extent, h2d_valid=None, library="matplotlib", **kw):
        '''
        Plot a 2D spatial distribution map.
        
        Args:
            h2d: 2D array representing the spatial distribution
            extent: tuple (ramin, ramax, decmin, decmax) defining the coordinate boundaries
            h2d_valid: Optional boolean mask indicating valid pixels in h2d
            library: Plotting library to use, either "matplotlib" or "ROOT"
            **kw: Additional keyword arguments for plotting
            
        Returns:
            The matplotlib axes or ROOT pad object containing the plot
            
        Note:
            For matplotlib, uses cartopy for proper celestial coordinate projection
        '''
        ramin, ramax, decmin, decmax = extent # Unpack extent
        '''
        library: "matplotlib"|"ROOT"
        '''

        import cartopy.crs as ccrs
        
        name=kw.pop("name","")
        ax=kw.pop("ax",None)

        h2d=autoray.to_numpy(h2d).astype(np.float64)
        assert len(h2d.shape)==2, f"h2d must be 2D array, but got {h2d.shape}"
        if h2d_valid is not None:
            h2d_valid=autoray.to_numpy(h2d_valid)
            h2d=np.ma.array(h2d,mask=~h2d_valid)

        ramax=autoray.to_numpy(ramax).astype(np.float64)
        ramin=autoray.to_numpy(ramin).astype(np.float64)
        decmax=autoray.to_numpy(decmax).astype(np.float64)
        decmin=autoray.to_numpy(decmin).astype(np.float64)

        
        if library not in ["matplotlib","ROOT"]:
            logger.error(f"library {library} is unsupported, assumed to be matplotlib")
            library="matplotlib"

        if library=="matplotlib":  
            class tick(matplotlib.ticker.Formatter ):
                def __call__(self,x,pos=None):
                    if x<0:
                        x+=360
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

            ax.set_title(name, pad=20)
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

    
    # @staticmethod
    # def plot_model_sed(model,data=None,name_f0=None,tev_power=2,line=True,band=True,tev_min=None,tev_max=None,ax=None,library="matplotlib",**kw):
    #     """Plots the Spectral Energy Distribution (SED) for a given model.
    #     Optionally overlays data points derived from provided datasets onto the plot.
    #     Args:
    #         model: The model object for which to plot the SED.
    #         datas (list, optional): A list of data objects. If provided,
    #             points derived from these data using the model will be
    #             calculated and plotted. Defaults to None.
    #         tev_power (int, optional): The power of 10 for the energy axis
    #             (e.g., E^`tev_power` * dN/dE). Defaults to 2.
    #         line (bool, optional): Whether to plot the SED line. Defaults to True.
    #         band (bool, optional): Whether to plot the SED uncertainty band.
    #             Defaults to True.
    #         tev_min (float, optional): Minimum energy (TeV) for the plot's x-axis.
    #             If None and `datas` is provided, it's determined from the data points.
    #             Otherwise, defaults are handled by the underlying plot function.
    #             Defaults to None.
    #         tev_max (float, optional): Maximum energy (TeV) for the plot's x-axis.
    #             If None and `datas` is provided, it's determined from the data points.
    #             Otherwise, defaults are handled by the underlying plot function.
    #             Defaults to None.
    #         ax (matplotlib.axes.Axes, optional): The matplotlib axes object to plot on.
    #             If None, a new axes object is created. Defaults to None.
    #         **kw: Additional keyword arguments passed to the plot functions
    #             (`Points.plot` and `SED.plot`).
    #     Returns:
    #         matplotlib.axes.Axes: The matplotlib axes object containing the plot.
    #     """
    #     kw_points = kw.copy() # Use a copy for points plot
    #     kw_points["label"]="" # Remove label from points plot
        
    #     point_color = None
        
    #     if (data is not None) and (name_f0 is not None):
    #         if isinstance(model,models.sed_space):
    #             ps=vis.get_points(model,data=data,name_f0=name_f0)
    #             ps.name=model.name+"_"+data.name
    #             # Plot points and capture the returned axes object
    #             ax = ps.plot(tev_power=tev_power,ax=ax,**kw_points)
    #             # Get the color of the last line plotted by errorbar
    #             if ax.get_lines(): # Check if lines exist
    #                 point_color = ax.get_lines()[-1].get_color()
    #             else:
    #                 point_color = None # Fallback if no lines were plotted

    #             if tev_min is None:
    #                 tev_min=ps.tevs[0]/3
    #             if tev_max is None:
    #                 tev_max=ps.tevs[-1]*3

    #         else:
    #             logger.warning(f"only sed_space is supported for point, but got {model}")

    #     # Prepare kwargs for the SED plot
    #     kw_sed = kw.copy() # Use a copy for SED plot
    #     if point_color is not None:
    #         # If points were plotted, force SED color to match
    #         kw_sed['color'] = point_color

    #     sed=vis.get_sed(model)
    #     # Use the potentially modified kwargs for the SED plot
    #     ax = sed.plot(tev_power=tev_power, line=line, band=band, tev_min=tev_min, tev_max=tev_max, ax=ax, **kw_sed)

    #     return ax


    @staticmethod
    def plot_space_marker(*mods):
        """
        Plot spatial markers for model components on the current axes.
        
        Visualizes the spatial components of models by adding markers and shapes
        to represent their positions and extents.
        
        Args:
            *mods: Variable number of model objects to visualize
            
        Returns:
            The matplotlib axes object containing the plot
            
        Note:
            Supports different spatial model types:
            - point: Plots an X marker at the position
            - gaus: Plots an X marker with a circle representing the Gaussian width
            - ellipse: Plots an X marker with an ellipse representing the shape
            - disk: Plots an X marker with a circle representing the disk radius
        """
        ms=[]
        for item in mods:
            if isinstance(item,models.space.base):
                ms.append(item)
            elif isinstance(item,models.sed_space):
                ms.append(item.m_space)
            elif isinstance(item,models.model_sum):
                for subitem in item._elements:
                    if isinstance(subitem,models.space.base):
                        ms.append(subitem)
                    elif isinstance(subitem,models.sed_space):
                        ms.append(subitem.m_space)
            else:
                logger.warning(f"item {item} is not supported")
        if len(ms)==0:
            logger.warning("no model is supported")
            return plt.gca()
            
        
        for mod in ms:
            if isinstance(mod,models.point):
                ra,dec=mod.vas.get_output()
                ra=autoray.to_numpy(ra)
                dec=autoray.to_numpy(dec)
                plt.scatter(ra,dec,label=mod.name,marker="X")
            elif isinstance(mod,models.gaus):
                ra,dec,sigma=mod.vas.get_output()
                ra,dec,sigma=list(map(autoray.to_numpy,[ra,dec,sigma]))
                scatter_plot = plt.scatter(ra, dec, label=mod.name, marker="X")
                # Get the color used by scatter
                point_color = scatter_plot.get_facecolor()[0]
                # Create the circle with the same color (using edgecolor as fill=False)
                # 画一个圈,以ra,dec为中心。以sigma为半径,用Matplotlib里面的函数。
                circle = plt.Circle((ra, dec), sigma, fill=False, edgecolor=point_color)
                plt.gca().add_patch(circle)
            elif isinstance(mod,models.ellipse):
                ra,dec,sigma1,sigma2,theta=mod.vas.get_output()
                ra,dec,sigma1,sigma2,theta=list(map(autoray.to_numpy,[ra,dec,sigma1,sigma2,theta]))
                
                #用Matplotlib画一个椭圆。
                scatter_plot = plt.scatter(ra, dec, marker="X",label=mod.name)
                # Get the color used by scatter
                point_color = scatter_plot.get_facecolor()[0]
                # Create the ellipse with the same color (using edgecolor as fill=False)
                ellipse = Ellipse((ra, dec), width=2*sigma1, height=2*sigma2, angle=np.rad2deg(theta), fill=False, edgecolor=point_color)
                plt.gca().add_patch(ellipse)

            elif isinstance(mod,models.disk):
                ra,dec,dr=mod.vas.get_output()
                ra,dec,dr=list(map(autoray.to_numpy,[ra,dec,dr]))
                
                #用Matplotlib画一个圆。
                scatter_plot = plt.scatter(ra, dec, label=mod.name, marker="X")
                # Get the color used by scatter
                point_color = scatter_plot.get_facecolor()[0]
                # Create the circle with the same color (using edgecolor as fill=False)
                circle = plt.Circle((ra, dec), dr, fill=False, edgecolor=point_color)
                plt.gca().add_patch(circle)
            else:
                logger.warning(f"model {mod} is not supported")
        
        return plt.gca()

    
class points_hu(object):
    """
    Class for handling and plotting flux points from WCDA and KM2A detectors.
    
    This specialized class separates points from different detectors (WCDA and KM2A)
    and plots them with different labels.
    """
    def __init__(self,name,tevs,fs,fs_err,nwcda):
        """
        Initialize a points_hu object.
        
        Args:
            name: Name identifier for the points
            tevs: Array of energy values in TeV
            fs: Array of flux values
            fs_err: Array of flux errors
            nwcda: Number of points from WCDA detector (remaining are from KM2A)
        """
        self.name=name
        self.tevs=tevs
        self.fs=fs*self.tevs**(-2)
        self.fs_err=fs_err *self.tevs**(-2)
        self.nwcda=nwcda
    
    def plot(self,ax=None,tev_power=2,**kw):
        """
        Plot the flux points on a matplotlib axes.
        
        Args:
            ax: Matplotlib axes to plot on (uses current axes if None)
            tev_power: Power of energy to multiply flux by (default: 2 for E²dN/dE)
            **kw: Additional keyword arguments for errorbar
            
        Returns:
            The matplotlib axes containing the plot
        """
        if ax is None:
            ax=plt.gca()

        tevs=self.tevs[:self.nwcda]
        ax.errorbar(tevs,self.fs[:self.nwcda]*tevs**(tev_power),yerr=self.fs_err[:self.nwcda]*tevs**(tev_power),fmt='o',label=self.name+"_wcda",**kw)

        tevs=self.tevs[self.nwcda:]
        ax.errorbar(tevs,self.fs[self.nwcda:]*tevs**(tev_power),yerr=self.fs_err[self.nwcda:]*tevs**(tev_power),fmt='o',label=self.name+"_km2a",**kw)


class points(object):
    """
    Class for handling and plotting flux points from a dataset.
    
    Provides methods for plotting, serialization, and deserialization of flux points.
    """
    def __init__(self,name,tevs,fs,fs_err):
        """
        Initialize a points object.
        
        Args:
            name: Name identifier for the points
            tevs: Array of energy values in TeV
            fs: Array of flux values
            fs_err: Array of flux errors
        """
        self.name=name
        self.tevs=autoray.to_numpy(tevs)
        self.fs=autoray.to_numpy(fs)
        self.fs_err=autoray.to_numpy(fs_err)
        
    
    def plot(self,ax=None,tev_power=2,**kw):
        """
        Plot the flux points on a matplotlib axes.
        
        Args:
            ax: Matplotlib axes to plot on (uses current axes if None)
            tev_power: Power of energy to multiply flux by (default: 2 for E²dN/dE)
            **kw: Additional keyword arguments for errorbar
            
        Returns:
            The matplotlib axes containing the plot
        """
        if ax is None:
            ax=plt.gca()
        
        kw.setdefault("fmt","o")
        kw.setdefault("label",self.name)
        ax.errorbar(self.tevs,self.fs*self.tevs**tev_power,yerr=self.fs_err*self.tevs**tev_power,**kw)
        return ax

    def get_json(self):
        """
        Convert the points object to a JSON-serializable dictionary.
        
        Returns:
            dict: Dictionary containing the points data
        """
        return dict(name=self.name,tevs=self.tevs.tolist(),fs=self.fs.tolist(),fs_err=self.fs_err.tolist())
    
    @classmethod
    def create_from_json(self,config):
        """
        Create a points object from a JSON configuration.
        
        Args:
            config: Dictionary containing the points data
            
        Returns:
            points: A new points object
        """
        config=copy.deepcopy(config)
        keys=["name","tevs","fs","fs_err"]
        info={key:config.pop(key) for key in keys}
        if config!={}:
            logger.warning(f"keys {config.keys()} are not used")
        return points(**info)
    
    def save(self,outfile):
        """
        Save the points object to a JSON file.
        
        Args:
            outfile: Path to the output file
        """
        out={
            "header":"points",
            "info":self.get_json()
        }
        with open(outfile,"w") as f:
            json.dump(out,f)
    
def create(config):
    """
    Create an object from a JSON configuration.
    
    Args:
        config: Dictionary containing configuration data
        
    Returns:
        Object created from the configuration, or None if unsupported
    
    Note:
        Currently only supports creating points objects
    """
    config=copy.deepcopy(config)
    header=config.pop("header")
    if header=="points":
        return points.create_from_json(config["info"])
    else:
        logger.debug(f"header {config} is unsupported")
        return None
    
class curve(object):
    """
    Base class for spectral curves.
    
    Provides methods for evaluating and plotting spectral curves.
    Subclasses implement specific spectral shapes.
    """

    def __init__(self,name=None):
        """
        Initialize a curve object.
        
        Args:
            name: Optional name for the curve
        """
        self.name=name

        self.elements=[]
        self.type="raw"


    def get_ys(self,tevs):
        """
        Get y-values (flux) for given x-values (energy).
        
        Args:
            tevs: Array of energy values in TeV
            
        Returns:
            Array of flux values (to be implemented by subclasses)
        """
        return None
    
    def get_ys_err(self,tevs):
        """
        Get error on y-values for given x-values.
        
        Args:
            tevs: Array of energy values in TeV
            
        Returns:
            Array of flux error values (to be implemented by subclasses)
        """
        return None
    
    def plot(self, tev_min=None, tev_max=None, tev_power=2, line=True, band=True, ax=None, **kw):
        '''
        Plot the curve.

        Args:
            tev_min (float, optional): Minimum TeV value for the plot range. If None, determined from ax or defaults to 0.1. Defaults to None.
            tev_max (float, optional): Maximum TeV value for the plot range. If None, determined from ax or defaults to 2000. Defaults to None.
            tev_power (int, optional): Power of TeV to multiply the flux by for plotting (e.g., E^2 dN/dE). Defaults to 2.
            line (bool, optional): Whether to plot the central value line. Defaults to True.
            band (bool, optional): Whether to plot the uncertainty band. Defaults to True.
            ax (matplotlib.axes.Axes, optional): The axes to plot on. If None, uses plt.gca(). Defaults to None.
            **kw: Additional keyword arguments passed to matplotlib plot/fill_between functions (e.g., color, linestyle).
        '''
        # Initialize plot options, label is taken from the curve name by default
        # User can override label or pass other plt options via **kw
        kw_option = {'label': self.name}

        keys_ignored=["extent"]
        for key in keys_ignored:
            if key in kw:
                del kw[key]
                logger.warning(f"key {key} is ignored")



        is_ax = (ax is not None)
        
        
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
            #ax.set_yscale("log")
            ax.grid(ls="--",axis="both",which="both")

            if tev_power ==2:
                ax.set_ylabel(r"$F\ {\rm [\frac{TeV}{cm^2 s}]}$")
            else:
                ax.set_ylabel(r"$F\ {\rm [\frac{TeV^{"+str(tev_power-1)+"}}{cm^2 s}]}$")
                
            ax.set_xlabel(r"$E\ {\rm [TeV]}$")
            

        tevs=np.geomspace(tev_min,tev_max,301)
        fs=self.get_ys(tevs)
        
        kw_option.update(kw)
        
        if line and band:
            plt_lines=ax.plot(tevs,fs*tevs**tev_power,**kw_option)

            fs_err=self.get_ys_err(tevs)
            kw_option["color"]=plt_lines[0].get_color()
            del kw_option["label"]
            ax.fill_between(tevs,(fs-fs_err)*tevs**(tev_power),(fs+fs_err)*(tevs**tev_power),alpha=0.5,**kw_option)
        
        else:
            if line:
                ax.plot(tevs,fs*tevs**tev_power,**kw_option)
            if band:
                fs_err=self.get_ys_err(tevs)
                ax.fill_between(tevs,(fs-fs_err)*tevs**(tev_power),(fs+fs_err)*(tevs**tev_power),alpha=0.5,**kw_option)

        # if not is_ax:
        #     ax.legend()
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
        if isinstance(c,models.base_variable.variable_base):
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
    """
    Curve class representing a spectral energy distribution (SED) from a model.
    
    Wraps a model object and provides methods to evaluate and plot its SED.
    """
    def __init__(self,model):
        """
        Initialize a curve_sed object.
        
        Args:
            model: A model object with flux and flux_error methods
        """
        model=copy.deepcopy(model)
        self.model=model
        self.name=model.name
    
    def get_ys(self,tevs):
        """
        Get flux values from the model for given energies.
        
        Args:
            tevs: Array of energy values in TeV
            
        Returns:
            Array of flux values
        """
        return self.model.flux(tevs=tevs)
    
    def get_ys_err(self, tevs):
        """
        Get flux error values from the model for given energies.
        
        Args:
            tevs: Array of energy values in TeV
            
        Returns:
            Array of flux error values
        """
        return self.model.flux_error(tevs=tevs)
    


class formula(curve_sed):
    """
    Curve class representing a spectral model defined by a mathematical formula.
    
    Uses sympy to parse and evaluate mathematical expressions for spectral models.
    """
    def __init__(self,name=None,formula="f0*(tev/epiv)**(-alpha)",values={},errors={},epiv=None,local_dict={}) -> None:
        """
        Initialize a formula object.
        
        Args:
            name: Optional name for the formula
            formula: String representation of the mathematical formula
            values: Dictionary of parameter values
            errors: Dictionary of parameter errors
            epiv: Pivot energy value
            local_dict: Dictionary of local symbols for sympy parsing
        """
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
    """
    Power law spectral model: f0*(tev/epiv)**(-alpha)
    
    Common spectral shape for many astrophysical sources.
    """
    def __init__(self,name,**kw) -> None:
        """
        Initialize a power law spectral model.
        
        Args:
            name: Name for the model
            **kw: Additional keyword arguments passed to formula
        """
        super().__init__(name=name,formula="f0*(tev/epiv)**(-alpha)",**kw)
        
class logparabola(formula):
    """
    Log-parabola spectral model: f0*(tev/epiv)**(-alpha-beta*log(tev/epiv))
    
    Spectral shape with energy-dependent spectral index.
    """
    def __init__(self,name,**kw) -> None:
        """
        Initialize a log-parabola spectral model.
        
        Args:
            name: Name for the model
            **kw: Additional keyword arguments passed to formula
        """
        super().__init__(name=name,formula="f0*(tev/epiv)**(-alpha-beta*log(tev/epiv))",**kw,local_dict={"beta":sympy.symbols("beta")})
        
class log10parabola(formula):
    """
    Log10-parabola spectral model: f0*(tev/epiv)**(-alpha-beta*log(tev/epiv)/log(10))
    
    Variant of log-parabola using base-10 logarithm.
    """
    def __init__(self,name,**kw) -> None:
        """
        Initialize a log10-parabola spectral model.
        
        Args:
            name: Name for the model
            **kw: Additional keyword arguments passed to formula
        """
        super().__init__(name=name,formula="f0*(tev/epiv)**(-alpha-beta*log(tev/epiv)/log(10))",**kw,local_dict={"beta":sympy.symbols("beta")})


class powerecut(formula):
    """
    Power law with exponential cutoff: f0*(tev/epiv)**(-alpha)*exp(-tev/ecut)
    
    Spectral shape for sources with high-energy cutoff.
    """
    def __init__(self,name,**kw) -> None:
        """
        Initialize a power law with exponential cutoff spectral model.
        
        Args:
            name: Name for the model
            **kw: Additional keyword arguments passed to formula
        """
        super().__init__(name=name,formula="f0*(tev/epiv)**(-alpha)*exp(-tev/ecut)",**kw)
        



def plot(obj):
    """
    Generic plotting function for model objects.
    
    Args:
        obj: Object to plot
        
    Returns:
        Plot result or NotImplemented if object type is not supported
    
    Note:
        This appears to be a placeholder or incomplete function
    """
    if isinstance(obj,models._core_model.base_model):
        return vis.plot(obj) # Incorrect recursive/method call?
    else:
        logger.error(f"obj is unsupported {obj}")
        return NotImplemented


# def draw_model(model,**kw):
#     output.draw_model(model,**kw)

# def draw_model_compare(*mods,**kw):
#     output.draw_model_compare(*mods,**kw)
    
# def draw_data(data,**kw):
#     output.draw_data(data,**kw)

# def draw_model_data(model,data,**kw):


# def draw(obj,**kw):
#     if isinstance(obj,models.base_model):
#         output.draw_model(obj,**kw)
#     elif isinstance(obj,datasets.data_hu):
#         output.draw_data_hu(obj,**kw)






__all__=["vis","points","powerlaw","powerecut","logparabola","log10parabola","points_hu","formula"]
