

"""
Data visualization and plotting utilities for UWR project.

This module provides high-level visualization functions for creating publication-quality
plots of astrophysical models and data. It includes methods for plotting spectral energy
distributions (SED), spatial distributions, data maps, and model comparisons.
"""

import logging
from typing import List, Optional, Tuple, Union

import numpy as np
import matplotlib.pyplot as plt
from autoray import numpy as anp
import autoray

from .. import models, datasets, fitters, util
from ._vis import vis

logger = logging.getLogger(__name__)


class OutputVisualizer:
    """Visualization handler for model and data plotting.

    Provides static methods for generating various plots related to astrophysical
    models and observational data, with focus on spatial and spectral energy
    distribution (SED) analysis. This class serves as the main interface for
    creating standardized plots for analysis and publication.
    """

    @staticmethod
    def draw_model_sed(
        model: models.base_model,
        datas: List[datasets.base_data],
        outpre: Optional[str] = None,
        model_other: Optional[models.base_model] = None,
        library: str = "matplotlib"
    ) -> None:
        """Draw model SED and spatial distribution.

        Args:
            model: Model object to plot (sed, space or sed_space)
            datas: List of dataset objects for context/region definition
            outpre: Prefix for output plot filenames
            model_other: Optional other model for comparison
            library: Plotting library to use (default: matplotlib)
        """
        
        plt.figure()
        if isinstance(model,models.model_sum):
            # If mod is a model_sum, plot each component separately
            for i, ele in enumerate(model.elements):
                model_other=sum(model.elements[:i]+model.elements[i+1:])
                OutputVisualizer.draw_model_sed(ele,datas=datas,outpre=outpre,model_other=model_other,library=library)
            
    
        elif isinstance(model,models.sed_space):
            tev_min=np.inf
            tev_max=-np.inf
            for data in datas:

                name_f0=model.vas.get_names()[0]
                # If mod is a sed_space, plot the SED and space components
                ps=vis.get_points(model=model, data=data, name_f0=name_f0,model_other=model_other)
                ps.plot(label="")
                tev_min=min(tev_min,ps.tevs[0])
                tev_max=max(tev_max,ps.tevs[-1])
            
            sed=vis.get_sed(model=model)
            sed.plot(tev_min=tev_min/1.3,tev_max=tev_max*1.3,line=True,band=True,label=model.name)

            # vis.plot_model_sed(mod, data=data, name_f0=name_f0,library=library, label=mod.name+"_"+data.name)

            plt.legend()
            plt.semilogx()
            plt.semilogy()
            plt.grid(which='both', linestyle='--', axis="both")
            plt.title(f"{model.name}")
            filename = f"{outpre}_{model.name}.png"
            plt.savefig(filename)
            logger.info(f"Saved model_sum plot to: {filename}")
            plt.close()

        else:
            logger.warning(f"Model type {type(model)} is not supported by draw_model_sed.")
        # elif isinstance(model,models.sed.base):
        #     if len(datas)!=0:
        #         logger.warning("model is sed.base, but datas is ignored")

        #     sed=vis.get_sed(model=model)
        #     sed.plot(tev_min=tev_min/2,tev_max=tev_max*2,line=True,band=True,label=model.name)

        #     # vis.plot_model_sed(mod, data=data, name_f0=name_f0,library=library, label=mod.name+"_"+data.name)

        #     plt.legend()
        #     plt.semilogx()
        #     plt.semilogy()
        #     plt.grid(which='both', linestyle='--', axis="both")
        #     plt.title(f"{model.name}")
        #     filename = f"{outpre}_{model.name}.png"
        #     plt.savefig(filename)
        #     logger.info(f"Saved model_sum plot to: {filename}")
        #     plt.close()


    @staticmethod
    def draw_model_space(
        model: models.base_model,
        extent: Tuple[float, float, float, float],
        outpre: Optional[str] = None,
        library: str = "matplotlib"
    ) -> None:
        """Draw model spatial distribution.

        Args:
            model: Model object to plot (space or sed_space)
            extent: Spatial extent (ramin, ramax, decmin, decmax)
            outpre: Prefix for output plot filenames
            library: Plotting library to use (default: matplotlib)
        """
        if isinstance(model,models.space.base):
            # If mod is a space.base, plot the spatial distribution
            ras, decs = np.meshgrid(np.linspace(extent[0], extent[1], 101), np.linspace(extent[2], extent[3], 101), indexing="ij")
            fs = mod.flux(ras,decs)
            vis.plot_space(fs, extent, name=f"Spatial Model: {mod.name}", library=library)
            vis.plot_space_marker(mod)

            plt.legend()
            plt.title(f"Spatial Model: {mod.name}")
            filename = f"{outpre}_{mod.name}_space.png"
            plt.savefig(filename)
            logger.info(f"Saved spatial plot to: {filename}")
            plt.close()
        elif isinstance(mod,models.sed_space):
            m_space=mod.m_space
            OutputVisualizer.draw_model_space(m_space,extent=extent,outpre=outpre,library=library)
        elif isinstance(mod,models.model_sum):
            plt.figure()
            vis.plot_space_marker(mod)
            plt.legend()
            plt.title(f"Spatial Model: {mod.name}")
            filename = f"{outpre}_{mod.name}_marker.png"
            plt.savefig(filename)
            logger.info(f"Saved spatial plot to: {filename}")
            plt.close()

            # If mod is a model_sum, plot each component separately
            for i, ele in enumerate(mod.elements):
                if not isinstance(ele,models.sed_space):
                    logger.warning(f"Element {i} of model_sum is not a sed_space model: {type(ele)}")
                else:
                    OutputVisualizer.draw_model_space(ele,extent=extent,outpre=outpre,library=library)
        else:
            logger.error(f"Model type {type(mod)} is not supported by draw_model_space.")
            return None # Return None instead of raising error to allow pipeline continuation



    @staticmethod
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
        

    @staticmethod
    def draw_data(data, outpre, alpha=0.003,radius_smooth=None, **kw):
        """
        Plots basic data maps (ON, Background, Significance) for each energy bin.
        Optionally smooths the maps before plotting.

        Args:
            data: The dataset object (e.g., data_hu).
            outpre (str): Prefix for the output plot file names.
            alpha (float): Background scaling factor for significance calculation.
            radius_smooth (list or None): List of smoothing radii (in radians) per energy bin.
                                          If None, attempts to calculate from PSF. If calculation
                                          fails or radius is 0, no smoothing will be applied for that bin.
            **kw: Additional keyword arguments passed to plot_space.
        """
        logger.info(f"Generating basic data plots for {data.name} with prefix {outpre}")

        # Get 3D data maps
        hnd_on_orig = data.hnd_on
        hnd_bk_orig = data.hnd_bk
        hnd_valid = data.hnd_valid if data.hnd_valid is not ... else None

        if hnd_valid is not None:
            # Apply validity mask - Note: This modifies the arrays used later if not copied
            hnd_on_masked = hnd_on_orig * hnd_valid
            hnd_bk_masked = hnd_bk_orig * hnd_valid
            hnd_valid_np = autoray.to_numpy(hnd_valid)
        else:
            hnd_on_masked = hnd_on_orig
            hnd_bk_masked = hnd_bk_orig
            hnd_valid_np = None

        hnd_on_np = autoray.to_numpy(hnd_on_masked)
        hnd_bk_np = autoray.to_numpy(hnd_bk_masked)

        # Get coordinate grids
        ra_grid = data.edge_ra
        dec_grid = data.edge_dec
        ramin, ramax, decmin, decmax = ra_grid[0], ra_grid[-1], dec_grid[0], dec_grid[-1]

        # Default cmap if not provided
        kw.setdefault('cmap', 'viridis')

        # Determine smoothing radii if not provided
        if radius_smooth is None:
            logger.info("Smoothing radii not provided, attempting to calculate from PSF.")
            radius_smooth = OutputVisualizer.get_radius_smooth(data)
            if radius_smooth is None:
                logger.warning("Failed to calculate smoothing radii from PSF. No smoothing will be applied.")
                radius_smooth = [0.0] * len(data.iergests)
        elif len(radius_smooth) != len(data.iergests):
             logger.error(f"Provided radius_smooth list length ({len(radius_smooth)}) does not match number of energy bins ({len(data.iergests)}). No smoothing will be applied.")
             radius_smooth = [0.0] * len(data.iergests)


        for i, ie in enumerate(data.iergests):
            plot_title_base = f"{data.name}_segment{ie}"
            base_output_path = f"{outpre}_segment{ie}"
            h2d_valid_slice = hnd_valid_np[i] if hnd_valid_np is not None else None

            # --- Smoothing (Optional) ---
            is_smoothed = False # Flag to track if smoothing was applied
            current_radius = radius_smooth[i]
            hnd_on_plot = hnd_on_np[i] # Start with potentially masked, unsmoothed data
            hnd_bk_plot = hnd_bk_np[i]

            radius_deg_str = "Unsmoothed" # Default title suffix
            if current_radius > 0:
                radius_deg = np.rad2deg(current_radius)
                logger.info(f"Applying smoothing for energy bin segment{ie} with radius={radius_deg:.3f} deg")
                # Perform smoothing on copies or the current plot arrays
                hnd_on_plot = util.umath.smooth(hnd_on_plot, (ramin, ramax, decmin, decmax), current_radius, mode='uniform')
                hnd_bk_plot = util.umath.smooth(hnd_bk_plot, (ramin, ramax, decmin, decmax), current_radius, mode='uniform')
                is_smoothed = True
                radius_deg_str = f"Smoothed (R={radius_deg:.2f} deg)" # Update title suffix
            else:
                logger.info(f"No smoothing applied for energy bin segment{ie} (radius={current_radius:.3f})")
                # hnd_on_plot and hnd_bk_plot already hold the unsmoothed data

            # --- Plotting ---
            smooth_suffix_file = "smoothed" if is_smoothed else "raw"
            smooth_log_suffix = "smoothed" if is_smoothed else "raw (unsmoothed)"

            # 1. Plot ON map
            plt.figure(figsize=(10, 8))
            on_title = f"{plot_title_base} - ON Map ({radius_deg_str})"
            vis.plot_space(hnd_on_plot, (ramin, ramax, decmin, decmax), h2d_valid=h2d_valid_slice, name=on_title, **kw)
            plt.title(on_title) # Ensure title is set correctly
            filename = f"{base_output_path}_on_{smooth_suffix_file}.png"
            plt.savefig(filename)
            plt.close()
            logger.info(f"Saved {smooth_log_suffix} ON map plot to: {filename}")

            # 2. Plot BK map
            plt.figure(figsize=(10, 8))
            bk_title = f"{plot_title_base} - Background Map ({radius_deg_str})"
            vis.plot_space(hnd_bk_plot, (ramin, ramax, decmin, decmax), h2d_valid=h2d_valid_slice, name=bk_title, **kw)
            plt.title(bk_title)
            filename = f"{base_output_path}_bk_{smooth_suffix_file}.png"
            plt.savefig(filename)
            plt.close()
            logger.info(f"Saved {smooth_log_suffix} Background map plot to: {filename}")

            # 3. Plot Standard Significance map (Li & Ma)
            sig_map = util.umath.calculate_significance(hnd_on_plot, hnd_bk_plot / alpha, alpha=alpha)
            plt.figure(figsize=(10, 8))
            sig_title = f"{plot_title_base} - Significance (Li&Ma, alpha={alpha:.3f}, {radius_deg_str})"
            # Use a diverging colormap for significance
            sig_kw = kw.copy()
            sig_kw['cmap'] = kw.get('cmap_sig', 'coolwarm') # Allow overriding significance cmap
            vis.plot_space(sig_map, (ramin, ramax, decmin, decmax), h2d_valid=h2d_valid_slice, name=sig_title, **sig_kw)
            plt.title(sig_title)
            filename = f"{base_output_path}_significance_{smooth_suffix_file}.png"
            plt.savefig(filename)
            plt.close()
            logger.info(f"Saved {smooth_log_suffix} Significance map plot to: {filename}")

            # 4. Plot Significance Histogram
            plt.figure(figsize=(10, 8))
            sig_hist_title = f"{plot_title_base} - Significance Distribution ({radius_deg_str})"
            # Filter out invalid pixels *before* flattening for histogram
            valid_sig_map = sig_map
            if h2d_valid_slice is not None:
                 valid_sig_map = sig_map[h2d_valid_slice] # Apply mask if it exists
            # Use only finite values from the (potentially masked) region
            finite_sig_values = valid_sig_map[np.isfinite(valid_sig_map)].flatten()
            if len(finite_sig_values) > 0:
                plt.hist(finite_sig_values, bins=50, histtype='step')
            else:
                logger.warning(f"No finite significance values to plot histogram for bin segment{ie}")
                plt.text(0.5, 0.5, "No finite data", ha='center', va='center', transform=plt.gca().transAxes)

            plt.xlabel("Significance")
            plt.ylabel("Pixels")
            plt.title(sig_hist_title)
            plt.yscale('log')
            plt.grid(True)
            filename = f"{base_output_path}_significance_{smooth_suffix_file}_hist.png"
            plt.savefig(filename)
            plt.close()
            logger.info(f"Saved {smooth_log_suffix} Significance histogram plot to: {filename}")


    # @staticmethod
    # def draw_residual_with_elements(model,data,outpre,alpha=0.003,**kw):
    #     """
    #     Args:
    #         model: The fitted model object.
    #         data: The dataset object (e.g., data_hu).
    #         outpre (str): Prefix for the output plot file names.
    #         alpha (float): Background scaling factor for significance calculation.
    #         **kw: Additional keyword arguments passed to plot_space.
    #     """
    #     # logger.info(f"Generating model-data comparison plots for model {model.name} and data {data.name} with prefix {outpre}")
    #     if not isinstance(model,models.model_sum):
    #         logger.error(f"Model {model.name} is not a model_sum. Cannot draw residuals with elements.")
    #         return 
        
    #     # Default cmap if not provided
    #     kw.setdefault('cmap', 'viridis')
    #     kw.setdefault('cmap_res', 'coolwarm')
    #     for i, ele in enumerate(model.elements):
    #         if not isinstance(ele,models.sed_space):
    #             logger.warning(f"Element {i} of model_sum is not a sed_space model: {type(ele)}")
    #             continue
    #         model_bk=sum(model.elements[:i]+model.elements[i+1:])
    #         c=fitters.cost_likelihood(model_bk,data)
    #         m=fitters.get_minuit(c)
    #         try:
    #             m.migrad()
    #         except Exception as e:
    #             logger.error(f"Failed to fit model {model.name} with element {i}: {e}")
    #             continue
    #         if not m.valid:
    #             logger.error(f"Model {model.name} with element {i} is not valid after fitting.")
    #             continue

    #         fitters.vas_transfer(model_bk,m)

    #         outpre_item=f"{outpre}_{ele.name}"
    #         output.draw_residual_with_segments(model=model,data=data,outpre=outpre_item,alpha=alpha,**kw)
                
            

    @staticmethod
    def draw_residual_with_segments(model,data,outpre,alpha=0.003,**kw):
        """
        Plots model-related maps (Residuals, Residual Significance) after fitting a model
        to data. Requires both model and data. Uses smoothing based on the model's PSF.
        Titles indicate the smoothing radius used.

        Args:
            model: The fitted model object.
            data: The dataset object (e.g., data_hu).
            outpre (str): Prefix for the output plot file names.
            alpha (float): Background scaling factor for significance calculation.
            **kw: Additional keyword arguments passed to plot_space.
        """
        logger.info(f"Generating model-data comparison plots for model {model.name} and data {data.name} with prefix {outpre}")

        # Get 3D data maps
        hnd_on = data.hnd_on
        hnd_bk = data.hnd_bk
        hnd_valid = data.hnd_valid if data.hnd_valid is not ... else None

        if hnd_valid is not None:
            hnd_on = hnd_on * hnd_valid
            hnd_bk = hnd_bk * hnd_valid
            hnd_valid_np = autoray.to_numpy(hnd_valid) # Keep a numpy version for slicing
        else:
            hnd_valid_np = None


        # Get coordinate grids
        ra_grid = data.edge_ra
        dec_grid = data.edge_dec
        ramin, ramax, decmin, decmax = ra_grid[0], ra_grid[-1], dec_grid[0], dec_grid[-1]

        radiuss= OutputVisualizer.get_radius_smooth(data)
        hnd_excess=fitters.cost_likelihood(model,data).r.resp()


        # if model_bk is not None:
        #     r=fitters.cost_likelihood(model_bk,data).r 
        #     hnd_bk_from_model=r.resp()
        #     del r
        # else:
        #     hnd_bk_from_model=0 
        
        # hnd_bk= hnd_bk_from_model + hnd_bk

        # Calculate expected excess counts from model and smoothing radii
        # radiuss = []
        # try:
        #     r = fitters.cost_likelihood(model, data).r
        #     psf_func = r._load_space()
        #     _, dec0 = data.get_center()
        #     hnd_excess = r.resp() # Expected counts from model convolved with PSF/detector response
        #     if data.hnd_valid is not ...:
        #         hnd_excess = hnd_excess * data.hnd_valid # Apply validity mask

        #     hnd_excess_np = autoray.to_numpy(hnd_excess)

        #     # Determine smoothing radius based on PSF type for each energy bin
        #     if isinstance(psf_func, util.fun.fun_psf_wcda):
        #         zs = autoray.to_numpy(psf_func._zs)
        #         sigmas = autoray.to_numpy(psf_func._sigmas)
        #         # Use the sigma corresponding to the larger z value (typically better PSF estimate)
        #         radius_all = np.where(zs[:, 0] > zs[:, 1], sigmas[:, 0], sigmas[:, 1])
        #         radius_all *= 1.51 # Standard factor for containment radius (e.g., 68%)
        #         for ie in data.iergests:
        #             radiuss.append(radius_all[ie])

        #     elif isinstance(psf_func, util.fun.fun_psf_km2a):
        #         for ie in data.iergests:
        #             sigma2 = psf_func._fun_sigma2(ie, dec0)
        #             sigma2 = autoray.to_numpy(sigma2)
        #             temp = anp.sqrt(sigma2) * 1.51
        #             radiuss.append(temp)
        #     else:
        #             logger.warning(f"Unsupported PSF function type: {type(psf_func)}. No smoothing will be applied.")
        #             radiuss = [0.0] * len(data.iergests) # Fallback to no smoothing

        # except Exception as e:
        #     logger.error(f"Failed to calculate model response or PSF: {e}. Cannot generate model-data plots.")
        #     return

        # Default cmap if not provided
        kw.setdefault('cmap', 'viridis') # Default for general maps
        kw.setdefault('cmap_res', 'coolwarm') # Default for residual/significance maps

        for i, ie in enumerate(data.iergests):
            plot_title_base = f"{data.name}_segment{ie}_model_{model.name}"
            base_output_path = f"{outpre}_segment{ie}" # Use the same energy bin suffix
            h2d_valid_slice = hnd_valid_np[i] if hnd_valid_np is not None else None

            # --- Smoothing ---
            radius = radiuss[i]
            radius_deg_str = "Unsmoothed" # Default title suffix
            if radius > 0:
                radius_deg = np.rad2deg(radius)
                radius_deg_str = f"Smoothed (R={radius_deg:.2f} deg)"
                logger.info(f"Smoothing energy bin segment{ie} with radius={radius_deg:.3f} deg")

                h2d_on_smooth = util.umath.smooth(hnd_on[i], (ramin, ramax, decmin, decmax), radius, mode='uniform')
                h2d_bk_smooth = util.umath.smooth(hnd_bk[i], (ramin, ramax, decmin, decmax), radius, mode='uniform')
                h2d_excess_smooth = util.umath.smooth(hnd_excess[i], (ramin, ramax, decmin, decmax), radius, mode='uniform')
            else:
                logger.info(f"No smoothing applied for energy bin segment{ie}")
                h2d_on_smooth = hnd_on[i]
                h2d_bk_smooth = hnd_bk[i]
                h2d_excess_smooth = hnd_excess[i]

            # --- Plot Model-Related Maps (Smoothed or Unsmoothed) ---
            # 0. Plot Model Excess Map (Smoothed or Unsmoothed)
            plt.figure(figsize=(10, 8))
            excess_title = f"{plot_title_base} - Model Excess Map ({radius_deg_str})"
            # Use the general colormap for excess counts
            excess_kw = kw.copy()
            excess_kw['cmap'] = kw['cmap'] # Use the general cmap specified in kw
            vis.plot_space(h2d_excess_smooth, (ramin, ramax, decmin, decmax), h2d_valid=h2d_valid_slice, name=excess_title, **excess_kw)
            plt.title(excess_title) # Set title explicitly
            filename = f"{base_output_path}_model_excess.png" # Consistent filename structure
            plt.savefig(filename)
            plt.close()
            logger.info(f"Saved Model Excess map plot ({radius_deg_str}) to: {filename}")

            # 1. Plot Residual Map (Data - Model - Background)
            # h2d_model_plus_bk_smooth = h2d_bk_smooth + h2d_excess_smooth
            # h2d_residual = h2d_on_smooth - h2d_model_plus_bk_smooth
            h2d_residual=h2d_on_smooth-(h2d_bk_smooth+h2d_excess_smooth)

            plt.figure(figsize=(10, 8))
            res_title = f"{plot_title_base} - Residual Map (ON - BK - Model, {radius_deg_str})"
            # Determine color limits for residual map
            finite_residuals = h2d_residual[np.isfinite(h2d_residual)]
            if finite_residuals.size > 10000:  # Downsample if the array is too large
                finite_residuals = np.random.choice(finite_residuals, size=10000, replace=False)
            
            res_kw = kw.copy()
            res_kw['cmap'] = kw['cmap_res']
            vis.plot_space(h2d_residual, (ramin, ramax, decmin, decmax), h2d_valid=h2d_valid_slice, name=res_title, **res_kw)
            plt.title(res_title) # Set title explicitly
            filename = f"{base_output_path}_residual.png" # Removed smoothing info from filename
            plt.savefig(filename)
            plt.close()
            logger.info(f"Saved Residual map plot ({radius_deg_str}) to: {filename}")

            # 2. Plot Residual Significance Map (using smoothed or unsmoothed maps)
            resid_sig_map = util.umath.calculate_significance(h2d_on_smooth, (h2d_bk_smooth+h2d_excess_smooth) / alpha, alpha=alpha)
            plt.figure(figsize=(10, 8))
            res_sig_title = f"{plot_title_base} - Residual Significance ({radius_deg_str})"
            sig_kw = kw.copy()
            sig_kw['cmap'] = kw['cmap_res']
            vis.plot_space(resid_sig_map, (ramin, ramax, decmin, decmax), h2d_valid=h2d_valid_slice, name=res_sig_title, **sig_kw)
            plt.title(res_sig_title) # Set title explicitly
            filename = f"{base_output_path}_residual_significance.png" # Removed smoothing info from filename
            plt.savefig(filename)
            plt.close()
            logger.info(f"Saved Residual Significance map plot ({radius_deg_str}) to: {filename}")

            # 3. Plot Residual Significance Histogram
            plt.figure(figsize=(10, 8))
            res_sig_hist_title = f"{plot_title_base} - Residual Significance Distribution ({radius_deg_str})"
            # Filter out invalid pixels *before* flattening for histogram
            valid_resid_sig_map = resid_sig_map
            if h2d_valid_slice is not None:
                    valid_resid_sig_map = resid_sig_map[h2d_valid_slice] # Apply mask if it exists
            # Use only finite values from the (potentially masked) region
            finite_resid_sig_values = valid_resid_sig_map[np.isfinite(valid_resid_sig_map)].flatten()

            if len(finite_resid_sig_values) > 0:
                plt.hist(finite_resid_sig_values, bins=50, histtype='step')
            # Set labels, title, scale, grid after potential plotting or text
            plt.ylabel("Pixels")
            plt.title(res_sig_hist_title) # Set title explicitly
            plt.yscale('log')
            plt.grid(True)
            filename = f"{base_output_path}_residual_significance_hist.png" # Removed smoothing info from filename
            plt.savefig(filename)
            plt.close()
            logger.info(f"Saved Residual Significance histogram plot ({radius_deg_str}) to: {filename}")


        
    @staticmethod
    def draw_model_compare(*models, outpre="model_comparison", **kw):
        """
        Compares parameters across multiple models by plotting them.
        
        Creates a multi-panel figure where each parameter gets its own subplot.
        Within each subplot, the x-axis represents the different models being compared,
        and the y-axis represents the parameter's value with error bars.
        
        This visualization is particularly useful for comparing fitted parameters
        across different model configurations or datasets.

        Args:
            *models: Variable number of model objects to compare
            outpre (str): Prefix for the output plot file name
            **kw: Additional keyword arguments (currently unused)
            
        Returns:
            None: The plot is saved to a file with the specified prefix
            
        Note:
            - Automatically determines appropriate y-axis scale (log or linear)
            - Handles missing parameters gracefully
            - Organizes subplots in a grid layout
        """
        if not models:
            logger.warning("No models provided for comparison.")
            return # Return early if no models are given

        param_data = {} # {param_name: {model_index: (value, error)}}
        model_names = [] # List to store names of models successfully processed

        # 1. Extract parameters from each model
        for i, model in enumerate(models):
            # Assign a name to the model for labeling
            model_name = getattr(model, 'name', None) or f"Model_{i}"
            model_names.append(model_name) # Add name even if params fail, to keep indices aligned initially

            try:
                # Extract parameter names, values, and errors
                names = model.vas.get_names()
                values = autoray.to_numpy(model.vas.get_output())
                errors = autoray.to_numpy(model.vas.get_output_error())

                # Store parameter data keyed by parameter name and model index
                for name, value, error in zip(names, values, errors):
                    if name not in param_data:
                        param_data[name] = {}
                    # Use the original model index 'i' as the key within the parameter's dict
                    param_data[name][i] = (value, error)

            except Exception as e:
                # Log warning but continue to next model
                logger.warning(f"Could not extract parameters for model {model_name} (index {i}): {e}")
                # Note: model_names already includes this model's name/placeholder.
                # param_data will simply lack entries for this model index.

        if not param_data:
            logger.warning("No parameters could be extracted from any of the provided models.")
            return

        # Filter model_names to only include those for which we successfully extracted *any* parameters
        # This isn't strictly necessary if we handle missing data during plotting, but can simplify things.
        # However, the current plotting logic iterates through param_data keys first,
        # then finds models *having* that param, so filtering model_names isn't needed here.

        # Get list of unique parameter names found across all models
        param_names = list(param_data.keys()) # Use list for defined order, though dict order is reliable in modern Python
        n_params = len(param_names)

        if n_params == 0:
             logger.warning("No parameters found across models after processing.")
             return

        # 2. Determine subplot layout (aiming for roughly square)
        ncols = int(np.ceil(np.sqrt(n_params)))
        nrows = int(np.ceil(n_params / ncols))

        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5, nrows * 4), squeeze=False,sharex=True)
        plt.subplots_adjust(hspace=0.4) # Adjust space between subplots
        axes_flat = axes.flatten() # Flatten the 2D array of axes for easy iteration

        # 3. Plot each parameter in its own subplot
        for idx, param_name in enumerate(param_names):
            ax = axes_flat[idx] # Get the current subplot axis

            # Data for the current parameter across models that have it
            #model_indices_with_param = sorted(param_data[param_name].keys())
            model_indices_with_param = (param_data[param_name].keys())
            
            # Skip plotting if no models have this parameter (shouldn't happen with current logic, but safe)
            if not model_indices_with_param:
                    ax.set_title(f"{param_name} (No data)")
                    ax.text(0.5, 0.5, "No data available", ha='center', va='center', transform=ax.transAxes)
                    continue

            x_indices = range(len(model_indices_with_param)) # Sequential x-positions (0, 1, 2...)
            y_vals = [param_data[param_name][model_idx][0] for model_idx in model_indices_with_param]
            y_errs = [param_data[param_name][model_idx][1] for model_idx in model_indices_with_param]
            current_model_names = [model_names[model_idx] for model_idx in model_indices_with_param]
            y_vals = np.array(y_vals)
            y_errs = np.array(y_errs)

            # Plot points with error bars for the current parameter
            ax.errorbar(x_indices, y_vals, yerr=y_errs, fmt='o', linestyle='', capsize=5) # Use points, no connecting line

            # --- Configure Axes for the current subplot ---
            # Set x-axis ticks and labels to be the names of the models
            ax.set_xticks(x_indices)
            ax.set_xticklabels(current_model_names, rotation=45, ha='right')
            #ax.set_xlabel("Model") # X-axis represents the models

            ax.set_ylabel("Parameter Value") # Y-axis represents the value
            ax.set_title(f"Parameter: {param_name}") # Title indicates which parameter this subplot shows
            ax.grid(True, axis='y', linestyle='--') # Add horizontal grid lines

            # --- Determine y-axis scale (log or linear) ---
            # Check for valid range for log scale
            valid_for_log = False
            if np.all(y_vals > 0): # Basic check: all central values positive
                    # More robust check: ensure lower error bound is positive
                    if np.all((y_vals - y_errs) > 0):
                        min_val_lower_bound = np.min(y_vals - y_errs)
                        max_val_upper_bound = np.max(y_vals + y_errs)
                        # Use log scale if range is large and all values (incl. error range) are positive
                        if max_val_upper_bound / min_val_lower_bound > 100: # Heuristic for large range
                            valid_for_log = True
                    else:
                        logger.debug(f"Parameter {param_name}: Cannot use log scale due to non-positive lower error bounds.")
            else:
                logger.debug(f"Parameter {param_name}: Cannot use log scale due to non-positive values.")


            if valid_for_log:
                ax.set_yscale('log')
            else:
                ax.set_yscale('linear')
                # Add some padding for linear scale
                min_val = np.min(y_vals - y_errs)
                max_val = np.max(y_vals + y_errs)
                padding = (max_val - min_val) * 0.1
                #padding = max(padding, 0.1 * np.abs(min_val) if min_val != 0 else 0.1) # Ensure some padding
                #print(min_val - padding, max_val + padding)
                ax.set_ylim(min_val - padding, max_val + padding)


        # 4. Clean up unused subplots
        for i in range(n_params, nrows * ncols):
            fig.delaxes(axes_flat[i])

        plt.tight_layout() # Adjust subplot params for a tight layout
        output_filename = f"{outpre}_params_comparison.png"
        plt.savefig(output_filename)
        logger.info(f"Saved parameter comparison plot to: {output_filename}")
        plt.close(fig) # Close the figure to free memory


