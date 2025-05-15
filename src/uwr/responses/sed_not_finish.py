"""Unfinished module for Spectral Energy Distribution (SED) response calculations.

This module provides classes and methods for calculating SED responses 
for astronomical data analysis. It handles energy spectrum calculations,
spatial integrations, and detector-specific responses.

Note: This is an unfinished module as indicated by the filename.
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None

"""

import functools
import logging
import math
import os

# import gc
# import numexpr as ne
from autoray import numpy as anp
import numpy as np
import scipy
import scipy.sparse
import uproot

from .. import datasets
from .. import models
from .. import util
from . import _core

logger = logging.getLogger(__name__)


class base(_core.base):
    """Base class for SED response calculations."""
    
    @staticmethod
    def is_feasible(model, data):
        """Check if the given model and data combination is feasible for SED analysis.
        
        Args:
            model: The model to check
            data: The dataset to check
            
        Returns:
            bool: True if the combination is feasible, False otherwise
        """
        if isinstance(data, datasets.data_hu) and isinstance(model, models.base_model):
            return True

        return False


class sed(base):
    """Main class for Spectral Energy Distribution response calculations.
    
    This class handles the core calculations for SED responses including:
    - Energy spectrum integration
    - Spatial PSF integration
    - Detector-specific response handling
    """
    
    def __init__(self, model, data, **kw) -> None:
        """Initialize the SED response calculator.
        
        Args:
            model: The source model to use
            data: The dataset to analyze
            **kw: Additional keyword arguments:
                - enable_psf: Whether to enable PSF integration (default: True)
                - kspace: Spatial integration precision factor (default: 1)
                - ksed: Energy integration precision factor (default: 1)
        """
        kw.setdefault("enable_psf", True)
        kw.setdefault(
            "kspace", 1
        )  # make the integrarte through space more precise, but more expensive, float or int
        kw.setdefault(
            "ksed", 1
        )  # make the integrarte through energy more precise, but more expensive, float or int

        super().__init__(model, data, **kw)

    def _resp_energy(self, inhits, log10tevs):
        """Calculate energy response for given hits and log10(TeV) values.
        
        This method delegates to the loaded energy response function to calculate
        the detector response for specific energy bins and true energies.
        
        Args:
            inhits: Array of reconstructed energy bin indices.
            log10tevs: Array of log10(True Energy / TeV) values.
            
        Returns:
            Array representing the energy response probability or effective area term.
            Expected unit structure: Events / (Flux Unit * Time * Area) integrated over energy bin.
        """
        return self._response_energy(inhits, log10tevs)

    def _flux_log10tev(self, log10tevs, ras_s, decs_s):
        """Calculate flux per log10(TeV) unit area and time.
        
        Function: dN/(dlog10tev darea dt)
        Unit: 1/(cm^2 s)
        
        Args:
            log10tevs: Array of log10(TeV) values
            ras_s: Right ascension values
            decs_s: Declination values
            
        Returns:
            Array of flux values
        """
        tevs = 10**log10tevs
        return self.model.flux(tevs=tevs, ras=ras_s, decs=decs_s)

    # integrate along log10tev
    def _fun_integrate_along_log10tev(self, fun_flux_sed, iergest, log10tev):
        """Helper function for energy spectrum integration.
        
        Args:
            fun_flux_sed: Flux function to integrate
            iergest: Energy bin index
            log10tev: log10(TeV) value
            
        Returns:
            Integrated value for this energy bin
        """
        tevs = 10**log10tev
        return fun_flux_sed(tevs=tevs) * self._response_energy(iergest, log10tev)

    def resp(self):
        """Calculate the full SED response.
        
        This performs both energy and spatial integrations to calculate
        the complete response matrix.
        
        Returns:
            Array containing the calculated response values
        """
        self._ini_fit()

        iergests = self._resp_iergests
        ras = self._resp_ras
        decs = self._resp_decs

        if isinstance(self.model, models._core_model.model_sum):
            ms = self.model._elements
        else:
            ms = [self.model]

        if self.data._backend == "torch":
            if not HAS_TORCH:
                raise ImportError("torch is required for this functionality")

            result = torch.zeros(size=self._resp_result_shape, device=self.data._device)
        else:
            result = anp.zeros(shape=self._resp_result_shape, like=ras)

        for m in ms:
            if self.data._backend == "torch":
                if not HAS_TORCH:
                    raise ImportError("torch is required for this functionality")

                result_sed = torch.empty(
                    size=self._resp_result_iergest_shape, device=self.data._device
                )
                result_space = torch.empty(
                    size=self._resp_result_space_shape, device=self.data._device
                )
            else:
                result_sed = anp.empty(
                    shape=self._resp_result_iergest_shape, like=self.data._backend
                )
                result_space = anp.empty(
                    shape=self._resp_result_space_shape, like=self.data._backend
                )

            for i in range(len(iergests)):
                fun_integrate = functools.partial(
                    self._fun_integrate_along_log10tev,
                    m.m_sed.flux,
                    iergests[i : i + 1, ...],
                )
                edges_log10tev = self._resp_list_edges_log10tev[i]
                ksed = self._resp_list_ksed[i]
                result_sed[i] = util.integrate.integrator.integrate(
                    fun_integrate, edges_log10tev, ks=[ksed]
                )[0, ...]

            if self.enable_psf:
                # edges_dra=self._resp_edges_dra
                # edges_ddec=self._resp_edges_ddec
                # kra=self._resp_kra
                # kdec=self._resp_kdec
                for i in range(len(iergests)):
                    paras = [iergests[i : i + 1, ...], ras, decs]
                    shape_para = [item.shape + (1, 1) for item in paras]
                    paras = [
                        item.reshape(shape) for item, shape in zip(paras, shape_para)
                    ]

                    edges_dra = self._resp_list_edges_dra[i]
                    edges_ddec = self._resp_list_edges_ddec[i]
                    kra = self._resp_list_kra[i]
                    kdec = self._resp_list_kdec[i]

                    fun_integrate = functools.partial(
                        self._fun_integrate_along_space, m.m_space.flux, *paras
                    )
                    result_space[i] = util.integrate.integrator.integrate(
                        fun_integrate, edges_dra, edges_ddec, ks=[kra, kdec]
                    )[0, ...]

            else:
                result_space = m.m_space.flux(ras, decs)

            result_item = result_sed * result_space
            result += result_item

        return result

    def tev_percent_not(self, percent):  # same like m3d
        """Calculate energy percentiles for the response.
        
        For each reconstructed energy bin, this calculates the true energy value
        below which a specified percentage of the expected signal originates.
        This is useful for understanding energy migration effects and the true
        energy distribution contributing to each reconstructed energy bin.
        
        Args:
            percent: Percentile value(s) to calculate (0-1). Can be a scalar or array.
            
        Returns:
            Array of energy values at requested percentiles in TeV.
            Shape: (nergest,) + percent.shape, where nergest is the number of
            reconstructed energy bins.
        """
        self._ini_fit()

        iergests = self._resp_iergests[..., None]
        ras = self._resp_ras[..., None]
        decs = self._resp_decs[..., None]

        if self.data._detector == "wcda":
            edge_log10tev = anp.linspace(-2, 3, int(50 * self.ksed) + 1, like=ras)
        elif self.data._detector == "km2a":
            edge_log10tev = anp.linspace(0, 4, int(40 * self.ksed) + 1, like=ras)
        else:
            raise ValueError(
                f"only wcda and km2a supported, detector {self.data._detector} not support"
            )

        log10tevs = ((edge_log10tev[:-1] + edge_log10tev[1:]) / 2)[None, None, None, :]

        shape_obs = np.broadcast_shapes(
            iergests.shape, ras.shape, decs.shape, log10tevs.shape
        )
        result = anp.zeros(shape=shape_obs, like=ras)  # (nergest,nra,ndec,nlog10tev)

        if self.enable_psf:
            for i in range(len(iergests)):
                paras = [iergests[i : i + 1, ...], ras, decs, log10tevs]
                shape_para = [item.shape + (1, 1, 1) for item in paras]
                paras = [item.reshape(shape) for item, shape in zip(paras, shape_para)]

                # Create partial function for spatial integration
                # Note: This seems to be missing the flux function as first argument
                # Likely should be: self._fun_integrate_along_space, m.m_space.flux, *paras
                fun_integrate = functools.partial(
                    self._fun_integrate_along_space, *paras
                )
                edges_dra = self._resp_list_edges_dra[i]
                edges_ddec = self._resp_list_edges_ddec[i]
                kra = self._resp_list_kra[i]
                kdec = self._resp_list_kdec[i]
                result[i] = util.integrate.integrator.integrate(
                    fun_integrate, edges_dra, edges_ddec, ks=[kra, kdec]
                )[0, ...]

        else:
            for i in range(len(iergests)):
                paras = [iergests[i : i + 1, ...], ras, decs, log10tevs]
                shape_para = [item.shape + (1, 1, 1) for item in paras]
                paras = [item.reshape(shape) for item, shape in zip(paras, shape_para)]

                # Calculate response without PSF convolution
                # Note: _resp_total_without_psf function is not defined in this file
                # This might be a reference to a function that should be implemented
                vs = self._resp_total_without_psf(*paras)
                result[i] = vs[0, ...]

        h2d_iergest_log10tev = anp.sum(result, axis=(1, 2))

        if isinstance(percent, (float, int)):
            vs = anp.empty(shape=(h2d_iergest_log10tev.shape[0],), like=ras)
        else:
            vs = anp.empty(
                shape=(h2d_iergest_log10tev.shape[0],) + percent.shape, like=ras
            )

        for i in range(len(h2d_iergest_log10tev)):
            dist = scipy.stats.rv_histogram(
                (h2d_iergest_log10tev[i], edge_log10tev), density=False
            )
            vs[i] = dist.ppf(percent)

        vs = anp.power(10, vs)  # log10tev -> tev
        return vs

    def _ini_fit(self):
        """Initialize fitting parameters and response calculations.
        
        Sets up:
        - Energy response function
        - Spatial PSF response (if enabled)
        - Integration parameters
        """
        if hasattr(self, "_is_ini_fit") and self._is_ini_fit:
            return self._is_ini_fit

        # Load energy response function (SED: Spectral Energy Distribution)
        # Function signature: _response_energy(inhits, log10tevs)
        # Input:
        #   - inhits: Reconstructed energy bin indices
        #   - log10tevs: Log10 of true energy in TeV
        # Output:
        #   - Differential response: dN/dlog10tev for each reconstructed energy bin
        #   - Units: N_obs / (flux * TeV * sec * cm^2)
        # Integrated response: N = ∫(output)dlog10tev
        self._response_energy = self._load_sed()

        # for resp() use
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
            v = v.reshape(shape_temp)
            list_edges_log10tev.append(v)
            list_ksed.append(int((index1 - index0) * self.ksed))

        if self.data._backend == "torch":
            list_edges_log10tev = [
                item.to(self.data._device) for item in list_edges_log10tev
            ]

        self._resp_iergests = iergests
        self._resp_ras = ras
        self._resp_decs = decs

        self._resp_list_edges_log10tev = list_edges_log10tev
        self._resp_list_ksed = list_ksed

        self._resp_result_shape = shape_obs
        self._resp_result_iergest_shape = iergests.shape
        self._resp_result_space_shape = np.broadcast_shapes(
            iergests.shape, ras.shape, decs.shape
        )

        if self.enable_psf:
            r"""
            # function:
            # input: ras,decs,dras,ddecs,inhit;
            # output: \frac{d N}{d dras d decs cos(decs) * ( d dra d ddec) } * ( d dras d decs cos(decs) ) , in every iergest bin, every ras,decs bin (already considered bin volume w.r.t. ras_obs,dec_obs)

            output: \frac{d N}{d dra d ddec cos(ddec) d ra d dec cos(dec)} * (dra * ddec * cos(dec))
            so: N= \int output (d dra d ddec)
            """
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
            list_kdec = []
            for i in range(len(iergests.reshape(-1))):
                # for ierg in iergests.flatten():
                dra_max = (sigmas[i] * k_sigma).item()
                ddec_max = (dra_max / np.cos(dec0)).item()
                if self.data._backend == "torch":
                    edges_dra = torch.linspace(
                        -dra_max, dra_max, 2, device=self.data._device
                    ).reshape(shape_temp)
                    edges_ddec = torch.linspace(
                        -ddec_max, ddec_max, 2, device=self.data._device
                    ).reshape(shape_temp)
                else:
                    edges_dra = (anp.linspace(-dra_max, dra_max, 2, like=ras)).reshape(
                        shape_temp
                    )
                    edges_ddec = (
                        anp.linspace(-ddec_max, ddec_max, 2, like=ras)
                    ).reshape(shape_temp)

                list_edges_dra.append(edges_dra)
                list_edges_ddec.append(edges_ddec)
                list_kra.append(
                    int(
                        2
                        * dra_max
                        / (np.deg2rad(0.1) * np.cos(dec0)).item()
                        * self.kspace
                    )
                )
                list_kdec.append(
                    int(2 * ddec_max / (np.deg2rad(0.1)).item() * self.kspace)
                )

            self._resp_list_edges_dra = list_edges_dra
            self._resp_list_edges_ddec = list_edges_ddec
            self._resp_list_kra = list_kra
            self._resp_list_kdec = list_kdec

        self._is_ini_fit = True
        return self._is_ini_fit

    def _load_sed(self):
        """Load SED response data from ROOT files.
        
        Handles detector-specific response files and formats.
        
        Returns:
            Function for calculating energy response
        """
        if os.path.exists(self.data._path + "/response_high_dec.root"):
            ra0, dec0 = self.data.get_center()
            if dec0 > np.deg2rad(28):
                infile_mc = os.path.join(self.data._path, "response_high_dec.root")
            else:
                infile_mc = os.path.join(self.data._path, "response_low_dec.root")
        else:
            infile_mc = os.path.join(self.data._path, "response.root")

        iergests = self.data.iergests

        with uproot.open(infile_mc) as fin:
            edge_log10energy = fin["Resp_0/hresp_0"].axis(0).edges()

            if self.data._detector == "km2a":
                # if edge_log10energy.max()<4.5:#km2a
                edge_log10tevs = edge_log10energy
            elif self.data._detector == "wcda":
                edge_log10tevs = edge_log10energy - 3  # only for wcda

            edge_theta = np.deg2rad(fin["Resp_0/hresp_0"].axis(1).edges())

            width_theta = np.diff(edge_theta)
            center_theta = width_theta / 2 + edge_theta[:-1]

            edge_theta = edge_theta
            edge_tev = np.power(10, edge_log10tevs)

            # ratio of events in each bin,
            # events observed / events total in mc
            # events observed / (flux * d E * d t * (area * cos(theta))
            h3d = np.empty((len(iergests), len(edge_tev) - 1, len(center_theta)))

            for i, ibin in enumerate(iergests):
                h2d_eff = fin[f"Resp_{ibin}/hresp_{ibin}"].values()
                h2d_eff = np.clip(h2d_eff, a_min=0, a_max=None)
                # logger.warning("ask hu for eff>0")
                h3d[i, ...] = h2d_eff

        # compress h3d
        h1d_tev = np.sum(h3d, axis=(0, 2))
        (indexes,) = np.nonzero(h1d_tev)
        index_tev_1, index_tev_2 = indexes[0], indexes[-1]

        h1d_theta = np.sum(h3d, axis=(0, 1))
        (indexes,) = np.nonzero(h1d_theta)
        index_theta_1, index_theta_2 = indexes[0], indexes[-1]

        h3d = h3d[:, index_tev_1 : index_tev_2 + 1, index_theta_1 : index_theta_2 + 1]
        edge_theta = edge_theta[index_theta_1 : index_theta_2 + 2]
        edge_tev = edge_tev[index_tev_1 : index_tev_2 + 2]

        center_theta = np.diff(edge_theta) / 2 + edge_theta[:-1]
        area = self.data._config["simu"]["area"]
        # events observed / (flux * d E * d t *cm^2)
        h3d = h3d * (area * np.cos(center_theta[None, None, :]))

        # cut
        theta_max = np.deg2rad(self.data._config["theta_deg_max"])
        theta_s_max = theta_max + np.deg2rad(5)
        (indexes,) = np.nonzero(center_theta < theta_s_max)
        edge_theta = edge_theta[indexes[0] : indexes[-1] + 2]
        h3d = h3d[:, :, indexes[0] : indexes[-1] + 1]

        if self.data._detector == "wcda":
            ra0, dec0 = self.model.get_center()
            if ra0 is None:
                ra0, dec0 = self.data.get_center()

            # observing seconds in each ra bin
            h1d_ra_lhaaso = self.data._detector_h1d_ra_lhaaso
            edge_ra_lhaaso = self.data._detector_edge_ra_lhaaso
            center_ra_lhaaso = np.diff(edge_ra_lhaaso) / 2 + edge_ra_lhaaso[:-1]
            thetas = util.umath.distance(
                center_ra_lhaaso, util.constants.lat_lhaaso, ra0, dec0
            )

            logger.debug("notice: region cannot be too large")

            # observing seconds in each theta bin
            dt, _ = np.histogram(thetas, weights=h1d_ra_lhaaso, bins=edge_theta)
            # events observed / (flux * d E * (sec * cm^2) )
            h3d = h3d * dt[..., :]
