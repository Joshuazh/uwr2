"""
Fitting routines for spectral and spatial models.

This module provides classes for calculating spectral points and test statistics (TS)
for various models and datasets. It supports fitting flux normalization parameters
while keeping other parameters fixed, which is useful for generating spectral energy
distribution (SED) points and significance calculations.
"""

import copy
import numpy as np
import logging
import autoray
from autoray import numpy as anp
import scipy

from ..util import setup_logger

logger = setup_logger(__name__)


from .. import datasets, models, fitters, responses, util


class point_calculator(object):
    """
    Calculator for spectral points by fitting flux normalization parameters.
    
    This class fits a specific flux normalization parameter (F0) for each energy bin
    while keeping other parameters fixed. It's primarily used to generate spectral
    energy distribution (SED) points.
    
    Attributes:
        model: The spectral-spatial model to fit
        data: The binned dataset to fit against
        model_other: Additional model components (background)
        name_f0: Name of the flux normalization parameter to fit
    """
    def __init__(self, model, data, name_f0, model_other=None):
        """
        Initialize the point calculator.
        
        Parameters:
            model: The spectral-spatial model to fit
            data: The binned dataset to fit against
            name_f0: Name of the flux normalization parameter to fit
            model_other: Additional model components (background), default None
        """
        # assert isinstance(model,models.base_model.sed_space), f"model must be sed_space {model}"

        assert isinstance(data, datasets._core.base_data_binned), f"data must be instance of base_data_binned {data}"

        self.model = copy.deepcopy(model)
        self.data = data
        self.model_other = copy.deepcopy(model_other)
        self.name_f0 = name_f0
        

    def get_minuits(self, **kw):
        """
        Get Minuit objects for each energy bin.
        
        Returns:
            list: List of Minuit objects, one for each energy bin
        """
        data = self.data
        model = self.model
        model_other = self.model_other
        model_total = model + model_other  # Combine main model with background
        ms = []
        if isinstance(self.data, datasets.data_hu):
            iergests = data.iergests
            for ibin in range(len(iergests)):
                data_iter = data[ibin, ...]  # Get data for specific energy bin
                
                c_iter = fitters.cost_likelihood(model_total, data_iter)
                
                m = fitters.fitter.get_minuit(c_iter)
                m.fixed = True  # Fix all parameters
                m.fixed[self.name_f0] = False  # Free only the flux normalization parameter
                ms.append(m)
        else:
            raise NotImplementedError
        return ms


    def _fit_f0_sed_space(self, outpre=None, **kw):
        """
        Fit flux normalization parameter for each energy bin in spectral-spatial model.
        
        This method fits the specified flux normalization parameter for each energy bin
        while keeping other parameters fixed. It converts the fitted values to physical
        flux units at the corresponding energy.
        
        Parameters:
            outpre (str, optional): Output prefix for HTML fit results
            **kw: Additional keyword arguments for Minuit minimizer
            
        Returns:
            tuple: (tevs, vs, verrs) - Energy points, flux values, and flux errors
        """
        verbose = kw.pop('verbose', "info")

        # Set print level for migrad minimizer
        if verbose == "debug":
            print_level = 1
        else:
            print_level = 0
        
        data = self.data
        model = self.model
        model_other = self.model_other
        name_f0 = self.name_f0

        tevs = []  # Energy points (TeV)
        vs = []    # Flux values
        verrs = [] # Flux errors

        # vs=np.empty_like(tevs)
        # verrs=np.empty_like(tevs)
        iergests = data.iergests  # Energy bin indices
        if (model_other is not None )and model_other != 0:
            model_total = model + model_other  # Combined model
        else:
            model_total = model
            
        for ibin in range(len(iergests)):
            data_iter = data[ibin, ...]  # Get data for specific energy bin
            model_iter=copy.deepcopy(model)

            # Calculate the characteristic energy for this bin (median energy)
            c_temp = fitters.cost_likelihood(model_iter, data_iter, model_bk=model_other)
            tev = c_temp.r.tev_percent(0.5)[0]  # Get median energy in TeV
            del c_temp 

            logger.info(f"fit {model_iter.name} with {data.name}, bin {iergests[ibin].item()} @ {tev:.3f} TeV")

            # Create likelihood cost function with combined model
            c_iter = fitters.cost_likelihood(model_total, data_iter)

            # Configure Minuit minimizer
            m = fitters.fitter.get_minuit(c_iter)
            m.print_level = print_level
            m.fixed = True  # Fix all parameters
            m.fixed[name_f0] = False  # Free only the flux normalization parameter
            
            # easy to converge
            # f_emedian_temp=model.m_sed.flux(tevs=autoray.to_numpy(tev).reshape(-1))[0]
            # f_epiv_temp=model.m_sed.flux(tevs=autoray.to_numpy(model.epiv).reshape(-1))[0]
            # ratio=f_emedian_temp/f_epiv_temp 
            # m.values[name_f0]=m.values[name_f0]*ratio

            try:
                # Run minimization
                m.migrad(**kw)
            except RuntimeError as e:
                # Handle fit failures
                logger.error(f"fit failed {model_iter} {data_iter}, bin {iergests[ibin].item()} @ {tev:.3f} TeV")
                logger.error(e)
                tevs.append(float(tev))
                vs.append(float("nan"))
                verrs.append(float("nan"))
                continue


            # Save fit results to HTML if output prefix is provided
            if outpre is not None:
                with open(f"{outpre}_{name_f0}_{ibin}.html", "w") as f:
                    f.write(m._repr_html_())

            if m.valid:
                # Extract fitted value and error
                #v, verr = m.values[name_f0], m.errors[name_f0]
                # Convert to physical flux units at the current energy
                # Calculate ratio between flux at current energy and pivot energy
                
                fitters.vas_transfer(m,model_iter)
                names=model_iter.vas.get_names()
                for name in names:
                    if name !=name_f0:
                        model_iter.vas[name].error=0

                f_emedian= model_iter.m_sed.flux(tevs=autoray.to_numpy(tev).reshape(-1))[0]
                f_emidian_err=model_iter.m_sed.flux_error(tevs=autoray.to_numpy(tev).reshape(-1))[0]

                del  model_iter

                v=float(f_emedian)
                verr=float(f_emidian_err)
                # v = float(f_emedian_now * ratio * model.unit)
                # verr = float(f_emidian_now_err * ratio * model.unit)

            else:
                logger.error(f"fit not valid, bin {iergests[ibin].item()} @ {tev:.3f} TeV")
                v = float("nan")
                verr = float("nan")

            tevs.append(float(tev))
            vs.append(v)
            verrs.append(verr)
        
        return tevs, vs, verrs


    def __call__(self, outpre=None, **kw):
        """
        Fit flux normalization parameter for each energy bin.
        
        This is the main entry point for fitting. It dispatches to the appropriate
        fitting method based on the types of data and model.
        
        Parameters:
            outpre (str, optional): Output prefix for HTML fit results
            **kw: Additional keyword arguments for Minuit minimizer
            
        Returns:
            tuple: (tevs, vs, verrs) - Energy points, flux values, and flux errors
        """
        #if isinstance(self.data,datasets.base_data_binned):
            #if isinstance(self.data,datasets.data_hu):
        if isinstance(self.data, datasets.data_hu):
            #if isinstance(self.model,models.sed_space):
            return self._fit_f0_sed_space(outpre=outpre, **kw)
            # elif isinstance(self.model,models.model_sum):
            #     pass
        
        return NotImplemented

        # elif isinstance(self.model,models._core_model.base_sed) and isinstance(self.data,datasets.dataset_sed):
        #     logger.info("not tested")
        #     return self._fit_f0_binned_data(name_f0,**kw)
        # elif isinstance(self.model,models._core_model.base_sed) and isinstance(self.data,datasets.dataset_grb):
            
        #     return self._fit_f0_binned_data(name_f0,**kw)
        # # elif isinstance(self.model,models.base_model.sed_time) and isinstance(self.data,datasets.dataset_grb):
        # #     logger.info("not tested")
        # #     return self._fit_f0_binned_data(name_f0,**kw)
        # else:
        #     logger.error("input is unsupported")


    def _fit_f0_binned_data(self, name_f0, **kw):
        """
        Fit flux normalization parameter for standard binned data.
        
        This is a more general implementation for binned data types.
        Currently not fully implemented for all data types.
        
        Parameters:
            name_f0 (str): Name of the flux normalization parameter to fit
            **kw: Additional keyword arguments for Minuit minimizer
            
        Returns:
            tuple: (tevs, vs, verrs) - Energy points, flux values, and flux errors
        """
        data=self.data 
        model=self.model 
        model_bk=self.model_bk 
        
    
        ibins=data.ibins 
        ibins=ibins[0]

        tevs=[]
        vs=[]
        verrs=[]
        
        for ibin in ibins:

            data_iter=data[ibin]

            c_iter=fitters.cost_likelihood(model,data_iter,model_bk=model_bk)
            tev=c_iter.r.tev_percent(0.5)

            logger.info(f"fit {model.name} with {data.name}, bin {ibin} @ {tev:.3f} TeV")
            m=fitters.fitter.get_minuit(c_iter)

            m.fixed=True 
            m.fixed[name_f0]=False
            m.migrad(**kw) 
            
            if not m.valid:
                logger.error(f"fit not valid {model} {data_iter}, bin {ibin} @ {tev}")


            logger.debug("\n"+str(m))
            
            v,verr=m.values[name_f0],m.errors[name_f0]

            ratio=(model.flux(tevs=np.array([tev]))/model.flux(tevs=np.array([model.epiv])))[0]

            v=v*ratio*model.unit
            verr=verr*ratio*model.unit

            tevs.append(tev)
            vs.append(v)
            verrs.append(verr)
        
        return np.asanyarray(tevs),np.asanyarray(vs),np.asanyarray(verrs)



    def fit_f0_not_use(self, name_f0, **kw):
        """
        Legacy method for fitting flux normalization parameter.
        
        This method is deprecated and not currently used.
        
        Parameters:
            name_f0 (str): Name of the flux normalization parameter to fit
            **kw: Additional keyword arguments for Minuit minimizer
            
        Returns:
            tuple: (tevs, vs, verrs) - Energy points, flux values, and flux errors
        """
        model=self.c.r.model 
        data=self.c.r.data 
        model_bk=self.c.r.data_bk
        
        if isinstance(self.model,models.sed.base) and isinstance(self.data,datasets.dataset_sed):
            
            tevs=responses.sed.sed(model,data).tev_percent(0.5)

            vs=np.empty_like(tevs)
            verrs=np.empty_like(tevs)

            for i,ibin in enumerate(data.unique_iergest):
                select=data.selector(iergest_sel=np.array([ibin]))
                data_iter=data.copy(select)
                c_iter=cost_likelihood(model,data_iter)

                m=fitter.get_minuit(c_iter)
                
                m.fixed=True 
                m.fixed[name_f0]=False
                m.migrad() 
                if not m.valid:
                    logger.error(f"fit not valid {data_iter}  {i}")

                #logger.debug(str(m))

                v,verr=m.values[name_f0],m.errors[name_f0]
                ratio=(model.flux(tevs=tevs[i:i+2])/model.flux(tevs=np.array([model.epiv])))[0]
                v=v*ratio*model.unit
                verr=verr*ratio*model.unit

                vs[i]=v 
                verrs[i]=verr 
                
            return tevs,vs,verrs
        

        elif isinstance(self.data,datasets._dataset_energy_time.dataset_grb_pse):
            pass
        
        elif isinstance(self.c.r,responses.sed_space.sed_space):

            pass 
        else:
            logger.debug("only integrated over selected space region")

            # if self.c.r.data.device=="cpu":
            #     data=self.c.r.data
            # else:
            #     data=copy.deepcopy(self.c.r.data)
            #     data.to_cpu()
            
            data=self.r.data 
            model=self.r.model
            vas_backup=copy.deepcopy(model.vas)

            tevs=responses.m3d.m3d(model,data,enable_psf=True).tev_percent(0.5)
            #tevs=self.tev_percent(0.5)
            
            vs=np.empty_like(tevs)
            verrs=np.empty_like(tevs)

            ibins=data.unique_iergest
            
            for i,(tev,ibin) in enumerate(zip(tevs,ibins)):    
                logger.info(f"fit data {data} with bin {ibin} @ {tev:.3f} TeV")
                #for i,tev in enumerate(tevs):
                select=data.selector(iergest_sel=np.array([ibin]))
                data_iter=data.copy(select)
                
                model.parameters=vas_backup.parameters 

                c_iter=cost_likelihood(model,data_iter,responses.m3d.m3d,enable_psf=True)

                #c_iter=self.c.__class__(model,data_iter,self.c.r.__class__)

                m=fitter.get_minuit(c_iter)
                m.fixed=True 
                m.fixed[name_f0]=False
                m.migrad(**kw) 
                #f.fit(**kw)
                
                if not m.valid:
                    logger.error(f"fit not valid, with {data_iter}, bin {ibin} @ {tev:.3f} TeV")

                logger.debug(str(m))

                v,verr=m.values[name_f0],m.errors[name_f0]
                ps=c_iter.r.get_ps()
                del ps["edge_tevs"]
                ps["tevs"]=np.array(tev)
                fs=np.sum(model.flux(**ps)*c_iter.r.areas_s)
                ps["tevs"]=np.array(model.epiv)
                fs_piv=np.sum(model.flux(**ps)*c_iter.r.areas_s)
                ratio=(fs/fs_piv)

                v=v*ratio*model.unit
                verr=verr*ratio*model.unit

                vs[i]=v 
                verrs[i]=verr

                # del data_iter
                # del c_iter
                # gc.collect()

            
            return tevs,vs,verrs
    
class ts_calcuator(object):
    """
    Calculator for Test Statistic (TS) values.
    
    This class calculates the Test Statistic (TS) for a model against data,
    which is used to quantify the significance of a detection. The TS is defined
    as -2 times the log-likelihood ratio between the model+background and background-only
    hypotheses.
    
    Attributes:
        model: The model to test
        data: The dataset to test against
        model_bk: Background model component
    """
    def __init__(self, model, data, model_bk=None):
        """
        Initialize the TS calculator.
        
        Parameters:
            model: The model to test
            data: The dataset to test against
            model_bk: Background model component, default None
        """
        self.model = copy.deepcopy(model)
        self.data = data
        self.model_bk = copy.deepcopy(model_bk)

    def get_minuit(self):
        """
        Get a Minuit object for the likelihood function.
        
        Returns:
            Minuit object configured for the likelihood function
        """
        c = fitters.cost_likelihood(self.model, self.data, model_bk=self.model_bk)
        m = fitters.fitter.get_minuit(c)
        return m

    def __call__(self):
        """
        Calculate the Test Statistic (TS) value.
        
        The TS is calculated as -2 times the log-likelihood ratio between the
        model+background and background-only hypotheses.
        
        Returns:
            float: The TS value
        """
        # Create likelihood cost function
        c = fitters.cost_likelihood(self.model, self.data, model_bk=self.model_bk)

        # Get model prediction, background counts, and observed counts
        excess = c.r.resp()[c.hnd_valid]  # Model prediction
        bks = c.bks  # Background counts
        ons = c.ons  # Observed counts

        # Calculate TS using appropriate backend (PyTorch or NumPy)
        if c.r.data.backend == "torch":
            # PyTorch implementation
            ts = -2 * (anp.sum(anp.xlogy(ons, bks/(bks+excess)) + excess))
        else:
            # NumPy implementation with SciPy special functions
            ts = -2 * (scipy.special.xlogy(ons, bks/(bks+excess)) + excess).sum()

        # Convert to numpy scalar
        ts = autoray.to_numpy(ts).item()
        return ts

