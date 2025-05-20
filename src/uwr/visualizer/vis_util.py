import logging
import math 



import numpy as np
import autoray
import matplotlib
import matplotlib.pyplot as plt
import cartopy.crs as ccrs


from autoray import numpy as anp

logger = logging.getLogger(__name__)
# Prevent log messages from propagating to the root logger to avoid duplicate logs
logger.propagate = False



def get_radius_smooth(data):
    """
    Calculate appropriate smoothing radii based on the PSF of the detector.
    
    This method determines the optimal smoothing radius for each energy bin
    based on the point spread function (PSF) of the detector. The smoothing
    radius is typically set to contain a significant fraction of the PSF.
    
    Args:
        data: Dataset object containing detector information
        
    Returns:
        list: List of smoothing radii (in radians) for each energy bin,
                or None if calculation fails
    
    Note:
        - For WCDA detector, uses the sigma from the PSF model
        - For KM2A detector, calculates sigma based on the declination
        - Uses a factor of 1.51 to scale sigma to appropriate containment radius
    """
    
    # Calculate expected excess counts from model and smoothing radii
    radiuss = []
    try:
        from .. import models,fitters,util

        model=models.powerlaw()*models.gaus()
        r = fitters.cost_likelihood(model, data).r
        psf_func = r._load_space()
        _, dec0 = data.get_center()
        hnd_excess = r.resp() # Expected counts from model convolved with PSF/detector response
        if data.hnd_valid is not ...:
            hnd_excess = hnd_excess * data.hnd_valid # Apply validity mask

        hnd_excess = autoray.to_numpy(hnd_excess)

        # Determine smoothing radius based on PSF type for each energy bin
        if isinstance(psf_func, util.fun.fun_psf_wcda):
            zs = autoray.to_numpy(psf_func._zs)
            sigmas = autoray.to_numpy(psf_func._sigmas)
            # Use the sigma corresponding to the larger z value (typically better PSF estimate)
            radius_all = np.where(zs[:, 0] > zs[:, 1], sigmas[:, 0], sigmas[:, 1])
            radius_all *= 1.51 # Standard factor for containment radius (e.g., 68%)
            for ie in data.iergests:
                radiuss.append(radius_all[ie])

        elif isinstance(psf_func, util.fun.fun_psf_km2a):
            for ie in data.iergests:
                sigma2 = psf_func._fun_sigma2(ie, dec0)
                sigma2 = autoray.to_numpy(sigma2)
                temp = anp.sqrt(sigma2) * 1.51
                radiuss.append(temp)
        else:
                logger.warning(f"Unsupported PSF function type: {type(psf_func)}. No smoothing will be applied.")
                radiuss = [0.0] * len(data.iergests) # Fallback to no smoothing

    except Exception as e:
        logger.error(f"Failed to calculate model response or PSF: {e}. Cannot generate model-data plots.")
        return
    
    return radiuss

def get_extent(data):
    """
    Get the extent of the data in RA and Dec.
    
    Args:
        data: Dataset object containing RA and Dec information
    Returns:
        tuple: (ramin, ramax, decmin, decmax) defining the coordinate boundaries
    """
    ramin = data.edge_ra[0]
    ramax = data.edge_ra[-1]
    decmin = data.edge_dec[0]
    decmax = data.edge_dec[-1]

    return (ramin, ramax, decmin, decmax)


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



def get_space_projection(ra0,dec0):
    """
    Get the projection for a given RA and Dec.
    
    Args:
        ra0: Right Ascension in radians
        dec0: Declination in radians
        
    Returns:
        Projection object for the specified RA and Dec
    """
    ra0=autoray.to_numpy(ra0)
    dec0=autoray.to_numpy(dec0)
    import cartopy.crs as ccrs
    
    return ccrs.AzimuthalEquidistant(central_longitude=np.rad2deg(format_ra(ra0)),central_latitude=np.rad2deg(dec0))


def create_axes(ra0,dec0):
    
    import matplotlib.pyplot as plt

    fig = plt.figure()
    proj=get_space_projection(ra0,dec0)
    ax = fig.add_subplot(1, 1, 1, projection=proj)
    
    return ax 


def plot_space(h2d, extent, h2d_valid=None, library="matplotlib", ax=None,name="",**kw_plot):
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


        
    
    import cartopy.crs as ccrs
    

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

        if ax is None:
            ax=create_axes((ramax+ramin)/2,(decmax+decmin)/2)
        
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

        fig = None
        if ax is None:        
            import matplotlib.pyplot as plt
            fig = plt.figure()
            ax = fig.add_subplot(1, 1, 1, projection=ccrs.AzimuthalEquidistant(central_longitude=np.rad2deg(format_ra(ra0)),central_latitude=np.rad2deg(dec0)))
        else:
            fig = ax.figure

        ax.set_extent([np.rad2deg(format_ra(xmin)),np.rad2deg(format_ra(xmax)),np.rad2deg(ymin_plot),np.rad2deg(ymax_plot)],crs=ccrs.PlateCarree())
        kw_plot.setdefault("cmap","jet")

        pic=ax.imshow(h2d.T,extent=[np.rad2deg(format_ra(xmin)),np.rad2deg(format_ra(xmax)),np.rad2deg(ymin),np.rad2deg(ymax)],origin='lower',transform=ccrs.PlateCarree(), **kw_plot)

        if fig is not None: # Ensure fig is defined
            fig.colorbar(pic, ax=ax)

        ax.gridlines(draw_labels=True,xformatter=tick(),yformatter=tick())

        ax.set_title(name, pad=20)
        return ax


    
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
    


__all__=[
    "plot_space",
    "get_extent",
    "create_axes",
    "format_ra",
    "tick",
    "get_radius_smooth"
]