"""Configuration handling module for Hu-specific analysis routines.

This module provides classes for processing configuration data and building analysis models
for Hu region analysis in the UWR framework. It handles data selection, ROI definition,
and model construction based on configuration parameters.
"""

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


logger = logging.getLogger(__name__)


import ROOT
ROOT.gROOT.SetBatch(True)

#import uwr 
from .. import models
from .. import fitters
from .. import datasets


from . import fit_routine 

logger = logging.getLogger(__name__)


class config_data(object):
    """Handles configuration data processing for Hu analysis.
    
    This class processes the configuration dictionary and prepares data objects
    for analysis based on the configuration parameters.
    
    Args:
        config (dict): Configuration dictionary
        path_wcda (str): Path to WCDA data file (optional)
        path_km2a (str): Path to KM2A data file (optional)
    """
    
    def __init__(self, config, path_wcda, path_km2a):
        """Initialize config_data with analysis configuration."""
        self.config = config

        # Extract working directory from config
        self.workdir = self.config.pop("WorkDir")

        # Process data configuration
        config_temp = config.pop("DataConfig")
        data_wcda, data_km2a = self._pop_data(config_temp, self.workdir, path_wcda, path_km2a)

        # Currently only CorOpt=0 is supported
        assert self.config.pop("CorOpt") == 0, "only CorOpt=0 supported yet"

        # Apply data segment selection
        config_temp = self.config.pop("DataUsed") 
        data_wcda, data_km2a = self._pop_segment_select(config_temp, data_wcda, data_km2a)

        # Apply ROI selection
        config_temp = self.config.pop("ROI")
        data_wcda, data_km2a = self._pop_roi_select(config_temp, data_wcda, data_km2a)

        self.data_wcda = data_wcda
        self.data_km2a = data_km2a

        # Process analysis tasks
        config_temp = self.config.pop("Fit")
        task = self._pop_task(config_temp)
        self.task = task 

        # Currently ignoring TSmap and Output sections
        self.config.pop("TSmap")
        logger.info("TSmap is ignored")
        self.config.pop("Output")
        logger.info("Output is ignored")
        
        # Ensure all config items have been processed
        assert config == {}, f"Unprocessed config items: {config}"

    @staticmethod
    def _pop_segment_select(config, data_wcda, data_km2a):
        """Select data segments based on configuration.
        
        Args:
            config (dict): Segment selection configuration
            data_wcda: WCDA data object
            data_km2a: KM2A data object
            
        Returns:
            tuple: (data_wcda, data_km2a) with selected segments
        """
        # Currently ignoring SmoothBkg parameter
        config.pop("SmoothBkg")
        logger.info("SmoothBkg is ignored")

        # Process WCDA segment selection
        config_wcda = config.pop("WCDA")
        if data_wcda is not None:    
            if config_wcda.pop("Active", 0) == 0:
                data_wcda = None 
            else:
                # Select energy bins to use
                imin, imax = config_wcda.pop("NbinUsed")
                iergests = np.arange(imin, imax+1)
                data_wcda.set_iergest(iergests)

                # Currently only support no rebinning
                assert config_wcda["ReBin"]["Active"] == 0, "only Active=0 supported yet"
                config_wcda.pop("ReBin")
                assert config_wcda == {}, f"Unprocessed WCDA config: {config_wcda}"

        # Process KM2A segment selection
        config_km2a = config.pop("KM2A")
        if data_km2a is not None:
            if config_km2a.pop("Active", 0) == 0:
                data_km2a = None 
            else:
                # Select and convert energy bins
                imin, imax = config_km2a.pop("NbinUsed")
                nbin = int(round(imax-imin)/0.2)
                ergests = np.linspace(imin, imax, nbin+1)
                ergests = np.diff(ergests)/2 + ergests[:-1]

                # Map to standard energy bins
                config_n = int(round((3.4-0.6)/0.2))
                config_edge_ergest = np.linspace(0.6, 3.4, config_n+1)
                iergests = np.searchsorted(config_edge_ergest, ergests)-1

                data_km2a.set_iergest(iergests)

                assert config_km2a == {}, f"Unprocessed KM2A config: {config_km2a}"
        
        assert config == {}, f"Unprocessed segment config: {config}"
        return data_wcda, data_km2a
        
    @staticmethod
    def _pop_data(config, workdir, path_wcda, path_km2a):
        """Load data files based on configuration.
        
        Args:
            config (dict): Data configuration
            workdir (str): Working directory path
            path_wcda (str): Optional WCDA data path
            path_km2a (str): Optional KM2A data path
            
        Returns:
            tuple: (data_wcda, data_km2a) loaded data objects
        """
        # Handle WCDA data path
        if path_wcda is None:
            path_wcda = config.pop("WCDA")
            path_wcda = workdir + "/" + path_wcda
        else:
            config.pop("WCDA")

        # Handle KM2A data path
        if path_km2a is None:
            path_km2a = config.pop("KM2A")
            path_km2a = workdir + "/" + path_km2a
        else:
            config.pop("KM2A")

        # Load data files
        if path_wcda is None:
            data_wcda = None 
        else:
            data_wcda = datasets.load(path_wcda)

        if path_km2a is None:
            data_km2a = None
        else:
            data_km2a = datasets.load(path_km2a)
        
        # Set data object names
        data_wcda.name = "wcda"
        data_km2a.name = "km2a"

        assert config == {}, f"Unprocessed data config: {config}"
        return data_wcda, data_km2a
        
    @staticmethod
    def _pop_roi_select(config, data_wcda, data_km2a):
        """Apply ROI selection cuts to data objects.
        
        Args:
            config (dict): ROI configuration
            data_wcda: WCDA data object
            data_km2a: KM2A data object
            
        Returns:
            tuple: (data_wcda, data_km2a) with ROI selection applied
        """
        # Currently ROI file not supported
        assert config.pop("ROIfile") == 'none', "ROIfile is not supported yet"

        # Process inclusion region
        include = config.pop("Inlcude", [0]*6)
        
        # Convert degrees to radians for coordinate calculations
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

        # Process exclusion regions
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

        assert config == {}, f"Unprocessed ROI config: {config}"
        return data_wcda, data_km2a

    @staticmethod
    def _pop_task(config):
        """Extract analysis tasks from configuration.
        
        Args:
            config (dict): Task configuration
            
        Returns:
            dict: Dictionary of task flags
        """
        task = {}
            
        task["fitting"] = config.pop("Fitting") == 1
        task["fluxpoint"] = config.pop("FluxPoint") == 1
        task["ts_src"] = config.pop("TS_Src") == 1
        task["ts_bin"] = config.pop("TS_Bin") == 1
        task["fluxul"] = config.pop("FluxUL") == 1

        assert config == {}, f"Unrecognized task config: {config}"
        return task 

    def __repr__(self):
        return f"config_data: {self.config}"


class config_model(object):
    """Handles model configuration and construction.
    
    This class processes the model configuration dictionary and constructs
    the appropriate analysis models.
    """
    
    def __init__(self, config):
        """Initialize with model configuration."""
        self.config = config
        
    def __repr__(self):
        return f"config_model: {self.config}"

    def pop_diff(self):
        """Construct diffuse gamma emission model.
        
        Returns:
            Model object for diffuse emission
        """
        config_diff = self.config.pop("DGE")
        m_diff = self._pop_diff(config_diff)
        return m_diff 

    def pop_src(self):
        """Construct source models.
        
        Returns:
            Combined model object for all sources
        """
        config_srcs = self.config.pop("SRC")
        ms = self._pop_srcs(config_srcs)
        model = sum(ms)

        assert config_srcs == {}, f"Unrecognized source config: {config_srcs}"
        return model

    @staticmethod
    def _pop_diff(config):
        """Construct diffuse emission model from config.
        
        Args:
            config (dict): Diffuse emission configuration
            
        Returns:
            Model object or None if inactive
        """
        activte = config.pop("Active")
        if activte == 0:
            return None 
        
        assert config.pop("ConvoPSF") == 1
        config_template = config.pop("Template0")
        m_diff = config_model._pop_template(config_template)

        assert config == {}, f"Unrecognized diffuse config: {config}"
        return m_diff

    @staticmethod
    def _pop_template(config):
        """Construct template-based model from config.
        
        Args:
            config (dict): Template configuration
            
        Returns:
            Combined SED and spatial model
        """
        # Use predefined dust template
        temp = "/home/lhaaso/hushicong/Standard_prog_lib/Source_Analysis/Space_energy_Joint_fitting/DGE_Template/gll_dust_process_Eqm.root"
        assert config.pop("Tempfile") == temp, f"only Tempfile={temp} is supported"
        config.pop("TempHist", None)

        # Create spatial model
        m_space = models.space.dust()
        
        # Create SED model
        config_sed = config.pop("SEDModel")
        m_sed = config_model._pop_sed(config_sed)
        
        # Combine models
        m_diff = m_sed * m_space
        m_diff.epiv = config.pop("Epiv")
        m_diff.name = config.pop("Name")

        assert config == {}, f"Unrecognized template config: {config}"
        return m_diff

    @staticmethod
    def _pop_srcs(config):
        """Construct multiple source models from config.
        
        Args:
            config (dict): Sources configuration
            
        Returns:
            list: List of source models
        """
        assert config.pop("UseCatalog") == 0, "UseCatalog=1 not supported yet"
        
        if config.pop("Active") == 0:
            return []

        epiv = config.pop("Epiv")

        # Check parameter status
        temp = config.pop("ParStatus")
        temp_expected = {"Position":0, "F0":0, "Index":0, "MorPar":0}
        assert temp == temp_expected, f"ParStatus not supported yet: {temp} vs {temp_expected}"
        
        # Process each source
        i = 0
        name = f"Src{i}"
        ms = []
        while name in config: 
            config_s = config.pop(name)
            m_source = config_model._pop_src(config_s)
            if epiv > 0:
                m_source.epiv = epiv
            ms.append(m_source)

            i += 1
            name = f"Src{i}"

        assert config == {}, f"Unrecognized sources config: {config}"
        return ms 

    @staticmethod
    def _pop_src(config_source):
        """Construct single source model from config.
        
        Args:
            config_source (dict): Source configuration
            
        Returns:
            Combined SED and spatial model
        """
        epiv = config_source.pop("Epiv")
        name = config_source.pop("Name")

        # Create spatial model
        config_space = config_source.pop("MorModel")
        m_space = config_model._pop_space(config_space)
        m_space.name = name + "_space"

        # Create SED model
        config_sed = config_source.pop("SEDModel")
        m_sed = config_model._pop_sed(config_sed)
        m_sed.name = name + "_sed"

        # Combine models
        m = m_sed * m_space
        m.epiv = epiv
        m.name = name

        # Update parameter names
        names = m._vas.get_names()
        m._vas.set_names([m.name + "_" + name for name in names])

        assert config_source == {}, f"Unrecognized source config: {config_source}"
        return m

    @staticmethod
    def _pop_sed(config_sed):
        """Construct SED model from config.
        
        Args:
            config_sed (dict): SED configuration
            
        Returns:
            SED model object
        """
        # Supported SED model types
        model_map = {
            "LP": models.sed.logparabola,
            "PL": models.sed.powerlaw,
            "PEC": models.sed.powerecut
        }
            
        model_type = config_sed.pop("type")
        assert model_type in model_map, f"Unsupported SED type: {model_type}, supported types: {list(model_map.keys())}"
        
        # Process parameters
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
            
            params.append(param)
            
        model = model_map[model_type](*params)
        if unit:
            model.unit = unit

        assert config_sed == {}, f"Unrecognized SED config: {config_sed}"            
        return model
    
    @staticmethod
    def _pop_space(config_space):
        """Construct spatial model from config.
            
        Args:
            config_space (dict): Spatial configuration
            
        Returns:
            Spatial model object
        """
        model_type = config_space.pop("type")

        # Supported spatial model types
        model_map = {
            "Ext_Gaus": models.space.gaus,
            "Ext_gaus": models.space.gaus,
            "Ext_disk": models.space.disk,
            "Point": models.space.point,
            "Ext_EGaus": models.space.ellipse,
            "Ext_Disk": models.space.disk
        }
        
        assert model_type in model_map, f"Unsupported space type: {model_type}, supported types: {list(model_map.keys())}"
        
        # Process parameters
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
            
        assert config_space == {}, f"Unrecognized space config: {config_space}"
        return model_map[model_type](*params)


class tasks(object):
    """Collection of analysis tasks for Hu region."""
    
    @staticmethod
    def fit(*pairs, outpre=None):
        """Perform fitting for multiple model-data pairs.
        
        Args:
            *pairs: Variable number of (model, data) tuples
            outpre (str): Optional output prefix for results
            
        Returns:
            list: List of fitted models
        """
        mods = [copy.deepcopy(pair[0]) for pair in pairs]
        c = sum(fitters.cost_likelihood(pair[0], pair[1]) for pair in pairs)
        m = fitters.fitter.get_minuit(c)
        m.migrad()
        if not m.valid:
            logger.error(f"failed, fit {pairs}")
        else:
            logger.info(f"success, fit {pairs}")
            
        if outpre is not None:
            with open(outpre + "_fit_result.html", "w") as f:
                f.write(m._repr_html_())
                
        # Transfer fitted parameters back to models
        for mod in mods:
            fitters.vas_transfer(m, mod)
            if outpre is not None:
                models.save(outpre + "_" + mod.name + ".json", mod)
    
        return mods

    @staticmethod
    def fit_flux(model, data, outpre=None):
        """Calculate flux points for a model.
        
        Args:
            model: Model to calculate fluxes for
            data: Data object
            outpre (str): Optional output prefix
            
        Yields:
            dict: Flux measurement results for each component
        """
        assert isinstance(model, models._core_model.model_sum), f"model must be model_sum, got {type(model)}"
        logger.info("assuming the first parameters of model_sed is flux")

        n = len(model._elements)
            
        for i in range(n):
            model_item = model.elements[i]
            name_f0 = model_item.m_sed.vas.get_names()[0]

            model_other = sum(model.elements[:i] + model.elements[i+1:])
            
            outpre_item = outpre + "_" + model_item.name if outpre is not None else None
            tool = fit_routine.point_calculator(model, data, name_f0=name_f0, model_other=model_other)
            f0, f0err, tev = tool(outpre=outpre_item)

            yield {"tev": (tev), "f0": (f0), "f0err": (f0err)}

    @staticmethod
    def ts_src(model, data, outpre=None):
        """Calculate test statistic for each source in model.
        
        Args:
            model: Model containing sources
            data: Data object
            outpre (str): Optional output prefix
            
        Yields:
            float: Test statistic value for each source
        """
        assert isinstance(model, models._core_model.model_sum), f"model must be model_sum, got {type(model)}"

        n = len(model._elements)

        for i in range(n):
            model_bk = sum(model._elements[:i] + model._elements[i+1:])
            c = fitters.cost_likelihood(model, data, model_bk=model_bk)
            excess = c.r.resp()[c.hnd_valid]
            bks = c.bks
            ons = c.ons

            if c.r.data.backend == "torch":
                ts = -2*(anp.sum(anp.xlogy(ons, bks/(bks+excess)) + excess))
            else:
                ts = -2*(scipy.special.xlogy(ons, bks/(bks+excess)) + excess).sum()

            ts = autoray.to_numpy(ts).item()
            yield ts

    @staticmethod
    def ts_bin(model, data, outpre=None):
        """Calculate test statistic for each energy bin.
        
        Args:
            model: Model object
            data: Data object
            outpre (str): Optional output prefix
            
        Yields:
            float: Test statistic value for each bin
        """
        assert isinstance(model, models._core_model.model_sum), f"model must be model_sum, got {type(model)}"

        n = len(model._elements)

        for i in range(n):
            # Calculate test statistic for each energy bin of the current model element
            model_item = model._elements[i]
            
            # Skip if the model element doesn't have energy bins
            if not hasattr(model_item, "iergest"):
                continue
                
            # Get energy bins
            iergest = model_item.iergest
            
            # Calculate test statistic for each bin
            for j in range(len(iergest)):
                # Create cost function for likelihood calculation
                c = fitters.cost_likelihood(model, data)
                
                # Get response, background and observed counts
                excess = c.r.resp()[c.hnd_valid]
                bks = c.bks
                ons = c.ons
                
                # Calculate test statistic based on backend
                if c.r.data.backend == "torch":
                    ts = -2*(anp.sum(anp.xlogy(ons, bks/(bks+excess)) + excess))
                else:
                    ts = -2*(scipy.special.xlogy(ons, bks/(bks+excess)) + excess).sum()
                
                # Convert to numpy and yield result
                ts = autoray.to_numpy(ts).item()
                yield ts
