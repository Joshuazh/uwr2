"""Module for handling combined Spectral Energy Distribution (SED) and spatial responses.

This module provides classes and functions to model and calculate responses that combine 
both spectral (energy) and spatial (position) dimensions. It is primarily used for 
astrophysical data analysis where both energy and positional information are important.
"""

import logging

import scipy.sparse
import scipy.stats
import os
import numpy as np
import scipy
# import numexpr as ne
# import gc

# import ROOT
import uproot
import math

import functools

import autoray
from autoray import numpy as anp

from .. import datasets
from .. import models
from .. import util

from . import _core
import torch


logger = logging.getLogger(__name__)


class base(_core.base):
    """Base response class providing common functionality for response calculations.
    
    This serves as the parent class for all response implementations, providing
    basic feasibility checking and common methods.
    """
    @staticmethod
    def is_feasible(model, data):
        """Check if the given model and data combination is feasible for this response.
        
        Args:
            model: The model to check
            data: The dataset to check
            
        Returns:
            bool: True if the combination is feasible, False otherwise
        """
        if isinstance(data, datasets.data_hu) and isinstance(model, models.base_model):
            return True

        return False


class sed_space(base):
    """Class for combined Spectral Energy Distribution (SED) and spatial response calculations.
    
    This class handles the integration of both energy (SED) and spatial (PSF) responses,
    providing methods to calculate combined responses and perform related operations.
    
    Attributes:
        special_convolve_model (tuple): Tuple of model classes that have special 
            convolution implementations for better performance.
    """
    special_convolve_model = (
        models.space.point,
        models.space.gaus,
        models.space.ellipse,
    )

    def __init__(self, model, data, **kw) -> None:
        """Initialize the SED+space response calculator.
        
        Args:
            model: The model to use for response calculations
            data: The dataset to operate on
            **kw: Additional keyword arguments:
                enable_psf (bool): Whether to enable PSF convolution (default: True)
                kspace (int/float): Precision factor for spatial integration (default: 1)
                ksed (int/float): Precision factor for energy integration (default: 1)
                force_numeric (bool): Force numeric integration even for special cases (default: False)
        """
        kw.setdefault("enable_psf", True)
        kw.setdefault(
            "kspace", 1
        )  # make the integration through space more precise, but more expensive, float or int
        kw.setdefault(
            "ksed", 1
        )  # make the integration through energy more precise, but more expensive, float or int

        kw.setdefault("force_numeric", False)

        super().__init__(model, data, **kw)

    def _fun_integrate_along_log10tev(self, fun_flux_sed, iergest, log10tev):
        """Integrate flux along log10(TeV) energy dimension.
        
        Args:
            fun_flux_sed: Function that returns flux at given energies
            iergest: Energy bin index
            log10tev: log10 of energy in TeV
            
        Returns:
            The integrated flux value weighted by the energy response
        """
        tevs = 10**log10tev
        return fun_flux_sed(tevs=tevs) * self._response_energy(iergest, log10tev)

    def _fun_integrate_along_space(
        self, fun_flux_space, iergest, ras, decs, dras, ddecs
    ):
        """Integrate flux along spatial (RA, Dec) dimensions.
        
        This method calculates the integrand for spatial integration, combining
        the source spatial model with the instrument's Point Spread Function (PSF).
        It accounts for the solid angle element (cos(decs_s)) in spherical coordinates.
        
        The integration is performed over the offset variables dras and ddecs,
        which represent the difference between reconstructed and true positions.
        
        Args:
            fun_flux_space: Function that returns flux at given positions.
                            Typically this is the spatial component of the model.
            iergest: Energy bin index for the reconstructed energy.
            ras: Reconstructed Right Ascension values (radians).
            decs: Reconstructed Declination values (radians).
            dras: RA offsets (True RA - Reco RA) in radians.
            ddecs: Dec offsets (True Dec - Reco Dec) in radians.
            
        Returns:
            The integrand value: flux(ras_s, decs_s) * cos(decs_s) * PSF(ras, decs, dras, ddecs, iergest)
            This represents the contribution to the observed flux from a source at
            position (ras_s, decs_s) being reconstructed at position (ras, decs).
        """
        ras_s = ras + dras
        decs_s = decs + ddecs
        return (
            fun_flux_space(ras=ras_s, decs=decs_s)
            * anp.cos(decs_s)
            * self._response_psf(ras, decs, dras, ddecs, iergest)
        )

    def resp(self):
        """Calculate the combined SED and spatial response.
        
        This performs the full integration over both energy and spatial dimensions
        to calculate the response matrix.
        
        Returns:
            The combined response matrix with shape (n_energy_bins, n_ra_bins, n_dec_bins)
        """
        self._ini_fit()

        iergests = self.data.iergests
        ras = self.data.center_ra
        decs = self.data.center_dec

        if isinstance(self.model, models._core_model.model_sum):
            ms = self.model._elements
        else:
            ms = [self.model]

        shape_sed = iergests.shape
        shape_obs = iergests.shape + ras.shape + decs.shape

        result = 0

        for m in ms:
            # Energy dimension integration
            if self.data._backend == "torch":
                import torch
                result_sed = torch.empty(size=shape_sed, device=self.data._device)
            else:
                result_sed = anp.empty(shape=shape_sed, like=self.data._backend)

            for i in range(len(iergests)):
                fun_integrate = functools.partial(
                    self._fun_integrate_along_log10tev, m.m_sed.flux, iergests[i]
                )
                edges_log10tev = self._resp_list_edges_log10tev[i]
                shape_temp = (1,) * len(shape_obs) + edges_log10tev.shape
                edges_log10tev = edges_log10tev.reshape(shape_temp)
                ksed = self._resp_list_ksed[i]
                result_sed[i] = util.integrate.integrator.integrate(
                    fun_integrate, edges_log10tev, ks=[ksed]
                )

            # Spatial dimension integration
            if not self.enable_psf:
                result_space = m.m_space.flux(ras[:, None], decs[None, :])
            else:
                if self.force_numeric:
                    result_space = self._space_convolve_numeric(m.m_space)
                else:
                    result_space = self.space_convolve(m.m_space)

            # Combine energy and spatial responses
            result += result_sed[:, None, None] * result_space

        return result

    def tev_percent(self, percent):
        """Calculate the energy value corresponding to a given percentile of the response.
        
        Args:
            percent: The percentile value (0-1)
            
        Returns:
            The energy value in TeV corresponding to the requested percentile
        """
        self._ini_fit()

        iergests = self.data.iergests
        ras = self.data.center_ra
        decs = self.data.center_dec

        if isinstance(self.model, models._core_model.model_sum):
            ms = self.model._elements
        else:
            ms = [self.model]

        result = 0

        list_edges_log10tev = self._resp_list_edges_log10tev

        if self.data._backend == "torch":
            import torch
            temps = []
            for i in range(len(iergests)):
                temp = torch.linspace(
                    list_edges_log10tev[i][0],
                    list_edges_log10tev[i][-1],
                    101,
                    device=self.data.device,
                )
                temps.append(temp)
            edges_log10tev = torch.stack(temps, axis=1)
        else:
            temps = []
            for i in range(len(iergests)):
                temp = anp.linspace(
                    list_edges_log10tev[i][0],
                    list_edges_log10tev[i][-1],
                    101,
                    like=iergests,
                )
                temps.append(temp)
            edges_log10tev = torch.stack(temps, axis=1)

        # shape ( ntev, nergest)
        width_log10tev = anp.diff(edges_log10tev, axis=0)
        log10tevs = width_log10tev / 2 + edges_log10tev[:-1, :]

        for m in ms:
            # Energy dimension integration
            if self.data._backend == "torch":
                import torch
                result_sed = torch.empty_like(log10tevs, device=self.data._device)
            else:
                result_sed = anp.empty(log10tevs)

            result_sed = anp.empty_like(log10tevs)
            for i in range(len(iergests)):
                result_sed[:, i] = (
                    self._fun_integrate_along_log10tev(
                        m.m_sed.flux, iergests[i], log10tevs[:, i]
                    )
                    * width_log10tev[:, i]
                )

            # Spatial dimension integration
            if not self.enable_psf:
                result_space = m.m_space.flux(ras, decs).sum()
            else:
                if self.force_numeric:
                    result_space = self._space_convolve_numeric(m.m_space).sum()
                else:
                    result_space = self.space_convolve(m.m_space).sum()

            result += result_sed * result_space

        out = []
        result = autoray.to_numpy(result)
        edges_log10tev = autoray.to_numpy(edges_log10tev)

        for i in range(len(iergests)):
            hist = (result[:, i], edges_log10tev[:, i])
            dist = scipy.stats.rv_histogram(hist, density=True)
            out.append(dist.ppf(percent))

        if self.data._backend == "torch":
            out = torch.tensor(out, dtype=torch.float32, device=self.data.device)
        else:
            out = anp.array(out)
        out = 10**out
        return out

    def _space_special_convolve(self, m_space):
        """Perform special convolution for certain spatial model types.
        
        This provides optimized convolution implementations for specific model types
        (point sources, Gaussians, ellipses) for better performance.
        
        Args:
            m_space: The spatial model to convolve
            
        Returns:
            The convolved spatial response
        """
        ras = self.data.center_ra
        decs = self.data.center_dec
        iergests = self.data.iergests
        shape_out = iergests.shape + ras.shape + decs.shape
        if self.data._backend == "torch":
            import torch
            result_space = torch.empty(size=shape_out, device=self.data._device)
        else:
            result_space = anp.empty(shape_out, like=ras)

        if isinstance(m_space, models.space.point):
            conlv = util.fun.space_convolution(self._response_psf)
            ra0, dec0 = m_space._vas.get_output()
            ra0 = ra0 / 180 * math.pi
            dec0 = dec0 / 180 * math.pi
            for i in range(len(iergests)):
                result_space[i] = conlv.convolve_point(
                    ras[:, None], decs[None, :], iergests[i], ra0, dec0
                )

        elif isinstance(m_space, models.space.gaus):
            conlv = util.fun.space_convolution(self._response_psf)
            ra0, dec0, sigma = m_space._vas.get_output()
            ra0 = ra0 / 180 * math.pi
            dec0 = dec0 / 180 * math.pi
            sigma = sigma / 180 * math.pi
            for i in range(len(iergests)):
                result_space[i] = conlv.convolve_gaus(
                    ras[:, None], decs[None, :], iergests[i], ra0, dec0, sigma
                )
        elif isinstance(m_space, models.space.ellipse):
            conlv = util.fun.space_convolution(self._response_psf)
            ra0, dec0, sigmax, sigmay, theta = m_space._vas.get_output()
            ra0 = ra0 / 180 * math.pi
            dec0 = dec0 / 180 * math.pi
            sigmax = sigmax / 180 * math.pi
            sigmay = sigmay / 180 * math.pi
            theta = theta / 180 * math.pi
            for i in range(len(iergests)):
                result_space[i] = conlv.convolve_ellipse(
                    ras[:, None],
                    decs[None, :],
                    iergests[i],
                    ra0,
                    dec0,
                    sigmax,
                    sigmay,
                    theta,
                )
        else:
            raise ValueError(
                f"analytical space convolution for model {m_space} is unimplemented yet"
            )
        return result_space

    def _space_convolve_numeric(self, m_space):
        """Perform numeric convolution for spatial models.
        
        This is the fallback implementation for models that don't have special
        convolution methods.
        
        Args:
            m_space: The spatial model to convolve
            
        Returns:
            The convolved spatial response
        """
        iergests = self.data.iergests
        ras = self.data.center_ra
        decs = self.data.center_dec
        nsegment = iergests.shape[0]
        shape = iergests.shape + ras.shape + decs.shape

        if self.data.backend == "torch":
            out = torch.empty(size=shape, device=self.data.device)
        else:
            out = anp.empty(size=shape, like=ras)

        for i in range(nsegment):
            # shape: (iergest,ra_obs,dec_obs,ra_s,dec_s)
            paras = [iergests[i], ras[:, None, None, None], decs[None, :, None, None]]

            edges_dra = self._resp_list_edges_dra[i]
            edges_ddec = self._resp_list_edges_ddec[i]

            kra = self._resp_list_kra[i]
            kdec = self._resp_list_kdec[i]

            fun_integrate = functools.partial(
                self._fun_integrate_along_space, m_space.flux, *paras
            )

            temp = util.integrate.integrator.integrate(
                fun_integrate, edges_dra, edges_ddec, ks=[kra, kdec]
            )
            out[i] = temp

        return out

    def space_convolve(self, m_space):
        """Perform spatial convolution with caching support.
        
        This method convolves the spatial model with the instrument's Point Spread Function (PSF)
        to calculate the expected spatial distribution of events. It handles both special cases
        (point sources, Gaussians, ellipses) with optimized implementations and general cases
        with numeric integration.
        
        The method includes caching to improve performance for repeated calculations with
        the same model parameters. The cache is invalidated when model parameters change
        or when gradients are required (e.g., during optimization).
        
        Args:
            m_space: The spatial model to convolve with the PSF. Can be a single model
                    or a composite model (model_sum).
            
        Returns:
            The convolved spatial response array with shape matching the data binning.
            This represents the expected spatial distribution after accounting for
            the instrument's PSF.
        """
        # Handle model expressions (sums of models)
        if isinstance(m_space, models._core_model.model_sum):
            if any(isinstance(m, self.special_convolve_model) for m in ms):
                logger.debug("")
                ms = m_space._elements
                out = self.space_convolve(ms[0])
                for m in ms[1:]:
                    out += self.space_convolve(m)

                return out

        name = m_space.name + str(id(m_space))

        # Check backend and gradients
        requires_grad = False
        if self.data._backend == "torch":
            vs = m_space._vas.get_input()
            if len(vs) > 0:
                requires_grad = getattr(vs[0], "requires_grad", False)

        if not requires_grad and name in self._cache:
            # Check cache
            if isinstance(m_space, models.space.template):
                logger.debug(f"use cached result {name} for {m_space}")
                return self._cache[name]["value"]

            vs = m_space._vas.get_input()
            if all(
                item1 == item2 for item1, item2 in zip(vs, self._cache[name]["input"])
            ):
                logger.debug(f"use cached result {name} for {m_space}")
                return self._cache[name]["value"]

        # Perform the actual convolution
        if isinstance(m_space, self.special_convolve_model):
            out = self._space_special_convolve(m_space)
        else:
            out = self._space_convolve_numeric(m_space)

        # Cache the result
        input = m_space._vas.get_input()
        self._cache[name] = {"value": out, "input": input}

        return out

    def _ini_fit(self):
        """Initialize the response calculation setup.
        
        This prepares all necessary components for response calculations, including:
        - Energy response loading
        - Spatial response loading (if PSF is enabled)
        - Integration edge calculations
        """
        if hasattr(self, "_is_ini_fit") and self._is_ini_fit:
            return self._is_ini_fit

        # Load energy response
        self._response_energy = self._load_sed()

        # Prepare for resp() calculations
        iergests = self.data.iergests
        ras = self.data.center_ra
        decs = self.data.center_dec

        iergests = iergests[:, None, None]
        ras = ras[None, :, None]
        decs = decs[None, None, :]

        shape_obs = np.broadcast_shapes(iergests.shape, ras.shape, decs.shape)
        dim_obs = len(shape_obs)
        shape_temp = (1,) * dim_obs + (2,)

        if self.data._backend == "torch":
            edges_log10tev = anp.linspace(-2, 4, 71, like=ras, device=self.data._device)
        else:
            edges_log10tev = anp.linspace(-2, 4, 71, like=ras)

        log10tevs = (edges_log10tev[:-1] + edges_log10tev[1:]) / 2
        list_edges_log10tev = []
        list_ksed = []
        for ierg in iergests.flatten():
            iergs = anp.full_like(log10tevs, fill_value=ierg, dtype=int)
            h1d = self._response_energy(iergs, log10tevs)
            if self.data._backend == "torch":
                temp = anp.nonzero(h1d, as_tuple=True)[0]  # torch is different
            else:
                temp = anp.nonzero(h1d)[0]
            index0, index1 = temp[0], temp[-1] + 1
            v = anp.array([edges_log10tev[index0], edges_log10tev[index1]], like=ras)
            list_edges_log10tev.append(v)
            list_ksed.append(int((index1 - index0) * self.ksed))

        if self.data._backend == "torch":
            list_edges_log10tev = [
                item.to(self.data._device) for item in list_edges_log10tev
            ]

        self._resp_list_edges_log10tev = list_edges_log10tev
        self._resp_list_ksed = list_ksed

        if self.enable_psf:
            # Load spatial response
            self._response_psf = self._load_space()

            _, dec0 = self.model.get_center()
            if dec0 is None:
                _, dec0 = self.data.get_center()

            if self.data._detector == "wcda":
                sigmas = self._response_psf._sigmas[iergests.reshape(-1), :].max(
                    axis=-1
                )
                if (
                    self.data._backend == "torch"
                ):  # for torch, max() return tuple( v, index )
                    sigmas = sigmas[0]

            else:
                dec0_temp = anp.full_like(iergests, fill_value=dec0)
                temp = self._response_psf._fun_sigma2(
                    iergests.reshape(-1), dec0_temp.reshape(-1)
                )
                sigmas = anp.sqrt(temp)

                if dec0 < np.deg2rad(-15) or dec0 > np.deg2rad(75):
                    logger.warning(
                        f"sigma max {np.rad2deg(sigmas):.2f}, dec: {np.rad2deg(dec0):.2f} (dec<-15 deg or dec>75 deg) may not correct for km2a data"
                    )

            k_sigma = 3

            list_edges_dra = []
            list_edges_ddec = []
            list_kra = []
