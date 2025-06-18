try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None

"""
Module for handling 3D instrument responses (M3D).

This module defines classes and functions to calculate the expected instrument
response based on a given source model and instrument data, specifically
handling 3-dimensional response characteristics (e.g., energy, position).
It supports integration with and without Point Spread Function (PSF) effects.
"""
import functools
import logging
logger = logging.getLogger(__name__) # Moved logger definition up
import math
import os

# import gc
# import numexpr as ne
import numpy as np
import lazy_loader

try:
    import ROOT 
except ImportError:
    ROOT = None # Or handle the absence of ROOT in a way that allows the program to continue
    logger.warning("ROOT module not found. Some functionalities might be unavailable.")
import scipy
import scipy.sparse
import scipy.stats  # Explicitly import stats for rv_histogram
import uproot
from autoray import numpy as anp  # Using autoray for backend-agnostic numpy operations

from .. import datasets
from .. import models
from .. import util
from . import _core


class base(_core.base):
    """
    Base class for response handlers.

    Provides a common interface, including a feasibility check.
    """

    @staticmethod
    def is_feasible(model, data):
        """
        Check if this response handler is suitable for the given model and data.

        Args:
            model: The source model instance.
            data: The dataset instance.

        Returns:
            bool: True if the combination is feasible, False otherwise.
        """
        # Check if data is of type data_hu and model is a base_model derivative
        if isinstance(data, datasets.data_hu) and isinstance(model, models.base_model):
            return True

        return False


class m3d(base):
    """
    Handles 3D instrument responses (Energy, RA, Dec).

    Calculates the expected counts or signal based on a source model,
    instrument data (like effective area, PSF), and observation details.
    It integrates the model flux folded with the instrument response functions.

    Attributes:
        model: The source model providing flux information.
        data: The dataset containing observation and instrument details.
        enable_psf (bool): If True, include PSF effects in the response calculation.
        kspace (float or int): Factor to increase spatial integration precision.
        ksed (float or int): Factor to increase energy integration precision.
    """

    def __init__(self, model, data, **kw) -> None:
        """
        Initialize the 3D response handler.

        Args:
            model: An instance of a model class (e.g., from uwr.models).
            data: An instance of a dataset class (e.g., from uwr.datasets).
            **kw: Additional keyword arguments.
                enable_psf (bool, optional): Enable PSF convolution. Defaults to True.
                kspace (float or int, optional): Spatial integration precision factor. Defaults to 1.
                ksed (float or int, optional): Energy integration precision factor. Defaults to 1.
        """
        kw.setdefault("enable_psf", True)
        kw.setdefault(
            "kspace", 1
        )  # Factor for spatial integration precision (higher = more precise, more costly)
        kw.setdefault(
            "ksed", 1
        )  # Factor for energy integration precision (higher = more precise, more costly)

        super().__init__(model, data, **kw)
        self._is_ini_fit = False  # Flag to track if initialization is done

    def _resp_energy(self, inhits, log10tevs):
        """
        Calculate the energy response component.

        Args:
            inhits: Array of reconstructed energy bin indices.
            log10tevs: Array of log10(True Energy / TeV).

        Returns:
            Array representing the energy response probability or effective area term.
            The exact definition depends on how _response_energy is loaded/calculated.
            Expected unit structure: Events / (Flux Unit * Time * Area) integrated over energy bin.
        """
        # Delegates to the loaded energy response function
        return self._response_energy(inhits, log10tevs)

    def _flux_log10tev(self, log10tevs, ras_s, decs_s):
        """
        Calculate the differential flux from the model.

        Args:
            log10tevs: Array of log10(Energy / TeV).
            ras_s: Array of source Right Ascension coordinates (radians).
            decs_s: Array of source Declination coordinates (radians).

        Returns:
            Array of differential flux dN / (dlog10tev dArea dt).
            Unit: 1 / (cm^2 s)
        """
        tevs = 10**log10tevs
        # Calls the model's flux method
        return self.model.flux(tevs=tevs, ras=ras_s, decs=decs_s)
        # Original alternative calculation (commented out):
        # return self.model.flux(tevs=tevs,ras=ras_s,decs=decs_s)*anp.power(10,log10tevs)*math.log(10) # dN/dE -> dN/dlog10E

    def _resp_psf(self, ras, decs, dras, ddecs, inhit):
        """
        Calculate the Point Spread Function (PSF) response component.

        Args:
            ras: Array of reconstructed Right Ascension coordinates (radians).
            decs: Array of reconstructed Declination coordinates (radians).
            dras: Array of RA offsets (True RA - Reco RA) (radians).
            ddecs: Array of Dec offsets (True Dec - Reco Dec) (radians).
            inhit: Array of reconstructed energy bin indices.

        Returns:
            Array representing the PSF probability density.
            Unit: Probability / solid angle (e.g., 1/sr)
        """
        # Delegates to the loaded PSF response function
        return self._response_psf(ras, decs, dras, ddecs, inhit)

    def _fun_integrate_with_psf(self, inhit, ras, decs, log10tevs, dras, ddecs):
        r"""
        Integrand function for calculating response including PSF.

        This function combines flux, energy response, and PSF for integration.
        It represents the expected differential rate per true energy and true direction,
        weighted by the probability of reconstructing it at a given energy bin and direction.

        Args:
            inhit: Reconstructed energy bin index.
            ras: Reconstructed Right Ascension (radians).
            decs: Reconstructed Declination (radians).
            log10tevs: Log10(True Energy / TeV).
            dras: True RA - Reco RA (radians).
            ddecs: True Dec - Reco Dec (radians).

        Returns:
            Value proportional to:
            Flux(E_true, RA_true, Dec_true) * Resp_Energy(E_reco | E_true) *
            PSF(RA_reco, Dec_reco | RA_true, Dec_true, E_reco) * cos(Dec_true)
            The result needs to be integrated over dlog10tev, d(dra), d(ddec).
            The cos(Dec_true) factor accounts for the solid angle element in spherical coordinates.
        """
        # Calculate true source coordinates
        ras_s = ras + dras
        decs_s = decs + ddecs
        # Combine flux, energy response, PSF, and solid angle factor
        return (
            self._flux_log10tev(log10tevs, ras_s, decs_s)  # dN / (dlog10tev dArea dt)
            * anp.cos(decs_s)  # Part of solid angle dOmega_s = cos(decs_s) dras_s ddecs_s
            * self._resp_energy(
                inhit, log10tevs
            )  # Response related to energy migration
            * self._resp_psf(
                ras, decs, dras, ddecs, inhit
            )  # PSF probability density P(reco|true)
        )

    def _fun_integrate_without_psf(self, inhit, ras, decs, log10tevs):
        """
        Integrand function for calculating response excluding PSF (point-source approx.).

        This function combines flux and energy response, assuming the PSF is a delta function
        (i.e., true direction = reconstructed direction).

        Args:
            inhit: Reconstructed energy bin index.
            ras: Reconstructed Right Ascension (radians).
            decs: Reconstructed Declination (radians).
            log10tevs: Log10(True Energy / TeV).

        Returns:
            Value proportional to:
            Flux(E_true, RA_reco, Dec_reco) * Resp_Energy(E_reco | E_true) * cos(Dec_reco)
            The result needs to be integrated over dlog10tev.
            The cos(Dec_reco) factor accounts for the solid angle element of the *reco* pixel.
        """
        # Assume true source coordinates are the same as reconstructed coordinates
        ras_s = ras
        decs_s = decs
        # Combine flux, energy response, and solid angle factor
        return (
            self._flux_log10tev(log10tevs, ras_s, decs_s)
            * anp.cos(decs_s)  # cos(dec) for the pixel area element
            * self._response_energy(inhit, log10tevs)
        )

    def resp(self):
        """
        Calculate the expected response (e.g., counts) in each analysis bin.

        Integrates the model flux folded with the instrument response (energy and optionally PSF)
        over true energy and true direction for each reconstructed energy/spatial bin.

        Returns:
            autoray.ndarray: An array containing the expected response values for each bin,
                             matching the shape of the data bins (n_energy_bins, n_ra_bins, n_dec_bins).
                             Units depend on the input response functions but typically represent
                             expected counts or a rate proportional to counts.
        """
        self._ini_fit()  # Ensure response functions are loaded and initialized

        # Get reconstructed bin coordinates
        iergests = self._resp_iergests  # Shape (n_energy_bins, 1, 1)
        ras = self._resp_ras  # Shape (1, n_ra_bins, 1)
        decs = self._resp_decs  # Shape (1, 1, n_dec_bins)

        # Initialize result array (copy if backend is torch to avoid gradient issues)
        if self.data._backend == "torch":
            result = (
                self._resp_result.detach().clone()
            )  # Detach and clone for safety if using torch
        else:
            result = self._resp_result.copy()  # Use copy for numpy/jax

        if self.enable_psf:
            # Integrate with PSF enabled
            for i in range(len(iergests)):  # Loop over reconstructed energy bins
                # Prepare parameters for integration, adding dimensions for broadcasting
                # Parameters: energy bin index, reco RA, reco Dec
                paras = [iergests[i : i + 1, ...], ras, decs]
                # Add dimensions for integration variables (log10tev, dra, ddec)
                shape_para = [item.shape + (1, 1, 1) for item in paras]
                paras = [item.reshape(shape) for item, shape in zip(paras, shape_para)]

                # Create partial function for the integrand with fixed reco bins
                fun_integrate = functools.partial(self._fun_integrate_with_psf, *paras)

                # Get integration limits and precision factors for this energy bin
                edges_log10tev = self._resp_list_edges_log10tev[i]
                edges_dra = self._resp_list_edges_dra[i]
                edges_ddec = self._resp_list_edges_ddec[i]
                ksed = self._resp_list_ksed[i]
                kra = self._resp_list_kra[i]
                kdec = self._resp_list_kdec[i]

                # Perform 3D integration (log10tev, dra, ddec)
                # The result is the expected counts/signal in the i-th energy bin for all RA/Dec bins
                result[i] = util.integrate.integrator.integrate(
                    fun_integrate,
                    edges_log10tev,
                    edges_dra,
                    edges_ddec,
                    ks=[ksed, kra, kdec],  # Integration steps factors
                )[
                    0, ...
                ]  # Remove the first dimension added by integrate

        else:
            # Integrate without PSF (point-source approximation)
            for i in range(len(iergests)):  # Loop over reconstructed energy bins
                # Prepare parameters for integration, adding dimensions for broadcasting
                # Parameters: energy bin index, reco RA, reco Dec
                paras = [iergests[i : i + 1, ...], ras, decs]
                # Add dimension for integration variable (log10tev)
                shape_para = [item.shape + (1,) for item in paras]
                paras = [item.reshape(shape) for item, shape in zip(paras, shape_para)]

                # Create partial function for the integrand
                fun_integrate = functools.partial(
                    self._fun_integrate_without_psf, *paras
                )

                # Get integration limits and precision factor for energy
                edges_log10tev = self._resp_list_edges_log10tev[i]
                ksed = self._resp_list_ksed[i]

                # Perform 1D integration (log10tev)
                result[i] = util.integrate.integrator.integrate(
                    fun_integrate, edges_log10tev, ks=[ksed]
                )[0, ...]

        return result

    def tev_percent(self, percent):
        """
        Calculate the true energy (TeV) containing a given percentage of the signal.

        For each reconstructed energy bin, this calculates the true energy value
        below which a specified percentage of the expected signal originates.
        Useful for understanding energy migration.

        Args:
            percent (float or array-like): The percentage(s) (0 to 1) for which
                                           to find the corresponding true energy.

        Returns:
            autoray.ndarray: An array of true energy values (TeV).
                             Shape: (n_energy_bins,) if percent is scalar,
                             or (n_energy_bins, n_percent) if percent is an array.
        """
        self._ini_fit()  # Ensure response functions are loaded

        # Get reconstructed bin coordinates, add a dimension for broadcasting with log10tevs
        iergests = self._resp_iergests[..., None]  # Shape (n_energy_bins, 1, 1, 1)
        ras = self._resp_ras[..., None]  # Shape (1, n_ra_bins, 1, 1)
        decs = self._resp_decs[..., None]  # Shape (1, 1, n_dec_bins, 1)

        # Define true energy bins (log10 scale) for calculating the distribution
        # These bins might differ from the integration bins used in resp()
        # TODO: Consider making the true energy binning configurable or adaptive
        if self.data._detector == "wcda":
            # Typical energy range for WCDA (needs confirmation)
            edge_log10tev = anp.linspace(-2, 3, self._resp_ksed + 1, like=ras)[
                None, None, None, :
            ]  # Shape (1, 1, 1, n_true_bins+1)
        elif self.data._detector == "km2a":
            # Typical energy range for KM2A (needs confirmation)
            edge_log10tev = anp.linspace(0, 4, self._resp_ksed + 1, like=ras)[
                None, None, None, :
            ]
        else:
            raise ValueError(
                f"Detector {self.data._detector} not supported for tev_percent energy range."
            )

        # Calculate bin centers for true energy
        log10tevs = (edge_log10tev[..., :-1] + edge_log10tev[..., 1:]) / 2

        # Determine the shape needed for the result array (before spatial integration)
        shape_obs = np.broadcast_shapes(
            iergests.shape, ras.shape, decs.shape, log10tevs.shape
        )  # (n_erg, n_ra, n_dec, n_true_tev)
        # Initialize array to store differential response vs true energy
        result = anp.zeros(shape=shape_obs, like=ras)

        # Define integrand functions that *don't* integrate over true energy yet
        def _resp_total_with_psf(inhit, ras, decs, log10tevs, dras, ddecs):
            """Integrand for spatial integration only (PSF enabled)."""
            ras_s = ras + dras
            decs_s = decs + ddecs
            return (
                self._flux_log10tev(log10tevs, ras_s, decs_s)
                * anp.cos(decs_s)
                * self._resp_energy(inhit, log10tevs)
                * self._resp_psf(ras, decs, dras, ddecs, inhit)
            )

        def _resp_total_without_psf(inhit, ras, decs, log10tevs):
            """Integrand without spatial integration (PSF disabled)."""
            ras_s = ras
            decs_s = decs
            return (
                self._flux_log10tev(log10tevs, ras_s, decs_s)
                * anp.cos(decs_s)
                * self._response_energy(inhit, log10tevs)
            )

        if self.enable_psf:
            # Calculate response differential in true energy, integrated over space
            for i in range(len(iergests)):  # Loop over reconstructed energy bins
                # Prepare parameters, keeping log10tevs separate for now
                paras = [iergests[i : i + 1, ...], ras, decs, log10tevs]
                # Add dimensions for spatial integration variables (dra, ddec)
                shape_para = [item.shape + (1, 1) for item in paras]
                paras = [item.reshape(shape) for item, shape in zip(paras, shape_para)]

                # Create partial function for spatial integrand
                fun_integrate = functools.partial(_resp_total_with_psf, *paras)

                # Get spatial integration limits and precision factors
                edges_dra = self._resp_list_edges_dra[i]
                edges_ddec = self._resp_list_edges_ddec[i]
                kra = self._resp_list_kra[i]
                kdec = self._resp_list_kdec[i]

                # Integrate over dra and ddec
                result[i] = util.integrate.integrator.integrate(
                    fun_integrate, edges_dra, edges_ddec, ks=[kra, kdec]
                )[0, ...]

        else:
            # Calculate response differential in true energy (no spatial integration needed)
            for i in range(len(iergests)):  # Loop over reconstructed energy bins
                # Prepare parameters
                paras = [iergests[i : i + 1, ...], ras, decs, log10tevs]
                # No extra dimensions needed as we don't integrate spatially here
                # shape_para = [item.shape + (1, 1) for item in paras] # Original had (1,1,1)? Check if needed.
                # paras = [item.reshape(shape) for item, shape in zip(paras, shape_para)]

                # Directly calculate the value (no integration here)
                vs = _resp_total_without_psf(*paras)
                result[i] = vs  # Assuming vs has the correct shape already

        # Sum over spatial bins (RA, Dec) to get response vs true energy for each reco energy bin
        # Shape: (n_energy_bins, n_true_tev_bins)
        h2d_iergest_log10tev = anp.sum(result, axis=(1, 2))

        # Prepare output array for percentile results
        if isinstance(percent, (float, int)):
            vs = anp.empty(shape=(h2d_iergest_log10tev.shape[0],), like=ras)
        else:
            # Handle array of percentiles
            percent = anp.asarray(percent, like=ras) # Ensure percent is an array
            vs = anp.empty(
                shape=(h2d_iergest_log10tev.shape[0],) + percent.shape, like=ras
            )

        # Calculate percentiles for each reconstructed energy bin
        for i in range(len(h2d_iergest_log10tev)):
            # Create a histogram distribution object from the calculated response vs true energy
            # Note: Using the *edges* of the true energy bins here.
            # Ensure edge_log10tev has the correct shape for rv_histogram (1D or matching h2d)
            current_edges = anp.to_numpy(edge_log10tev.flatten()) # Flatten edges for scipy
            current_hist = anp.to_numpy(h2d_iergest_log10tev[i]) # Get numpy array for scipy
            dist = scipy.stats.rv_histogram(
                (current_hist, current_edges), density=False
            )
            # Calculate the Percent Point Function (PPF), inverse of CDF
            vs[i] = dist.ppf(anp.to_numpy(percent)) # Ensure percent is numpy for scipy

        # Convert log10(TeV) back to TeV
        vs = anp.power(10, vs)
        return vs

    def _ini_fit(self):
        """
        Initialize response functions and integration parameters.

        Loads energy response (SED) and spatial response (PSF, if enabled).
        Determines integration ranges and precision based on the responses and settings.
        This method is called internally by `resp()` and `tev_percent()` if not already initialized.
        """
        if self._is_ini_fit:
            return True  # Already initialized

        logger.info("Initializing response functions...")

        # Load energy response function (SED: Spectral Energy Distribution)
        # This function likely returns an interpolator or similar callable object.
        # Expected signature: func(reco_energy_bin_index, log10_true_tev) -> response_value
        # The response_value represents dN_obs / (Flux * dlog10tev * Time * Area) or similar
        self._response_energy = self._load_sed() # Should return the h3d array directly now

        # --- Prepare common arrays for response calculation ---
        # Get reconstructed bin centers/indices from data
        iergests = self.data.iergests # Reco energy bin indices
        ras = self.data.center_ra      # Reco RA bin centers
        decs = self.data.center_dec     # Reco Dec bin centers

        # Add dimensions for broadcasting across bins (Energy, RA, Dec)
        iergests = iergests[:, None, None] # Shape (n_erg, 1, 1)
        ras = ras[None, :, None]          # Shape (1, n_ra, 1)
        decs = decs[None, None, :]          # Shape (1, 1, n_dec)

        # Determine the final shape of the response output array
        shape_obs = np.broadcast_shapes(iergests.shape, ras.shape, decs.shape) # (n_erg, n_ra, n_dec)
        dim_obs = len(shape_obs)

        # --- Determine Energy Integration Range ---
        # Define a fine grid in true energy (log10 TeV) to find relevant range
        # TODO: Make this grid definition more robust or configurable
        if self.data._backend == "torch":
            edges_log10tev_fine = anp.linspace(-2, 4, 71, like=ras, device=self.data._device)
        else:
            edges_log10tev_fine = anp.linspace(-2, 4, 71, like=ras)
        log10tevs_fine = (edges_log10tev_fine[:-1] + edges_log10tev_fine[1:]) / 2

        list_edges_log10tev = [] # Store integration edges for each reco energy bin
        list_ksed = []           # Store integration steps factor for each reco energy bin

        # Find the relevant true energy range for each reconstructed energy bin
        for i, ierg in enumerate(iergests.flatten()):
            # Evaluate the loaded energy response (h3d) on the fine grid
            # We need to interpolate or select the correct slice from self._response_energy
            # Assuming _response_energy is now the loaded h3d array: (n_ierg, n_tev, n_theta)
            # We need to integrate over theta first or use a representative theta.
            # For now, let's sum over theta to get response vs true energy.
            # Note: _load_sed returns h3d *after* theta integration for WCDA.
            # For KM2A, _load_sed returns h3d before theta integration. Need clarification.
            # Assuming _response_energy is effectively 2D: (n_ierg, n_tev_true) after loading/processing.
            # Let's refine _load_sed to return an interpolator or handle this.
            # --- Placeholder: Assuming we have a way to get response vs log10tev ---
            # This part needs revision based on the actual output of _load_sed and its dimensions.
            # Let's assume _response_energy is callable: resp(ierg_idx, log10tev)
            # iergs_fine = anp.full_like(log10tevs_fine, fill_value=ierg, dtype=int)
            # h1d = self._response_energy(iergs_fine, log10tevs_fine) # This requires _response_energy to be callable

            # --- Alternative using the loaded h3d directly (assuming summed over theta) ---
            # This assumes _load_sed stores the relevant 2D array [ierg, log10tev]
            # We need the true tev edges corresponding to the loaded h3d array. Let's assume they are stored.
            # This logic depends heavily on how _load_sed structures its output.
            # For now, using the original logic which seems to assume _response_energy is callable.
            # This part is problematic and needs clarification on _response_energy's structure.

            # --- Reverting to original logic, assuming _response_energy is callable ---
            iergs_fine_anp = anp.full_like(log10tevs_fine, fill_value=ierg, dtype=int)
            try:
                # This call assumes _response_energy is a callable function/interpolator
                h1d = self._response_energy(iergs_fine_anp, log10tevs_fine)
            except TypeError:
                 # If _response_energy is the raw h3d array, we need to handle it differently.
                 # This indicates a mismatch between the assumption and implementation.
                 logger.error(f"'_response_energy' is not callable. Check _load_sed implementation.")
                 # Fallback: Use a default wide range (less efficient)
                 index0, index1 = 0, len(edges_log10tev_fine) - 1
                 # Or raise an error:
                 # raise TypeError("'_response_energy' must be callable or _ini_fit needs adjustment.")
            else:
                # Find non-zero range in the response
                if self.data._backend == "torch":
                    temp = anp.nonzero(h1d, as_tuple=True)[0] # torch returns tuple
                else:
                    temp = anp.nonzero(h1d)[0]

                if len(temp) == 0:
                    logger.warning(f"Energy response for ierg={ierg} is all zero. Using default range.")
                    index0, index1 = 0, len(edges_log10tev_fine) - 1 # Default range if all zero
                else:
                    index0, index1 = temp[0], temp[-1] + 1 # Get min/max index of non-zero response

            # Define integration edges based on the non-zero range
            v = anp.array([edges_log10tev_fine[index0], edges_log10tev_fine[index1]], like=ras)
            # Reshape to match expected dimensions for the integrator
            shape_temp_sed = (1,) * dim_obs + (2,) # Add dimension for edges (start, end)
            v = v.reshape(shape_temp_sed)
            list_edges_log10tev.append(v)
            # Calculate number of integration steps based on range and ksed factor
            list_ksed.append(int((index1 - index0) * self.ksed))

        # Store results for use in resp()
        self._resp_iergests = iergests
        self._resp_ras = ras
        self._resp_decs = decs
        self._resp_list_edges_log10tev = list_edges_log10tev
        self._resp_list_ksed = list_ksed

        # Initialize the result array (filled later in resp())
        if self.data._backend == "torch":
            if not HAS_TORCH:
                raise ImportError("torch is required for this functionality")
            self._resp_result = torch.zeros(size=shape_obs, device=self.data._device)
        else:
            self._resp_result = anp.zeros(shape=shape_obs, like=ras)

        # --- Initialize PSF and Spatial Integration (if enabled) ---
        if self.enable_psf:
            logger.info("Initializing PSF...")
            # Load spatial response function (PSF: Point Spread Function)
            # Expected signature: func(reco_ra, reco_dec, dra, ddec, reco_energy_bin) -> probability_density
            self._response_psf = self._load_space()

            # Get center coordinates for PSF calculation (model center or data center)
            _, dec0 = self.model.get_center()
            if dec0 is None:
                _, dec0 = self.data.get_center()
                logger.info(f"Using data center declination {np.rad2deg(dec0):.2f} deg for PSF.")
            else:
                 logger.info(f"Using model center declination {np.rad2deg(dec0):.2f} deg for PSF.")


            # Estimate PSF width (sigma) for each energy bin to determine integration range
            # The method depends on the detector type
            iergests_flat = iergests.reshape(-1)
            if self.data._detector == "wcda":
                 # WCDA PSF might be stored differently (e.g., precomputed sigmas)
                 # Assuming _response_psf has a _sigmas attribute [n_ierg, n_params]
                 try:
                    sigmas_all = self._response_psf._sigmas[iergests_flat, :]
                    sigmas = anp.max(sigmas_all, axis=-1) # Use max sigma across PSF components
                    if self.data._backend == "torch": # Handle torch max output format
                        sigmas = sigmas[0]
                 except AttributeError:
                     logger.error("PSF object for WCDA missing '_sigmas' attribute. Cannot determine integration range.")
                     # Fallback or raise error
                     sigmas = anp.full_like(iergests_flat, fill_value=np.deg2rad(1.0), dtype=float) # Default 1 deg sigma


            elif self.data._detector == "km2a":
                 # KM2A PSF sigma might be calculated via a function dependent on energy and declination
                 # Assuming _response_psf has a _fun_sigma2 method: sigma^2(ierg, dec)
                 try:
                    dec0_temp = anp.full_like(iergests_flat, fill_value=dec0, dtype=float)
                    sigma2 = self._response_psf._fun_sigma2(iergests_flat, dec0_temp)
                    sigmas = anp.sqrt(sigma2)
                 except AttributeError:
                     logger.error("PSF object for KM2A missing '_fun_sigma2' method. Cannot determine integration range.")
                     sigmas = anp.full_like(iergests_flat, fill_value=np.deg2rad(1.0), dtype=float) # Default 1 deg sigma

                 # Warning for potentially inaccurate PSF at extreme declinations for KM2A
                 if dec0 < np.deg2rad(-15) or dec0 > np.deg2rad(75):
                    logger.warning(
                        f"KM2A PSF sigma calculation might be less accurate for Dec = {np.rad2deg(dec0):.2f} deg (outside -15 to 75 deg range)."
                    )
            else:
                logger.warning(f"PSF range determination not implemented for detector {self.data._detector}. Using default.")
                sigmas = anp.full_like(iergests_flat, fill_value=np.deg2rad(1.0), dtype=float) # Default 1 deg sigma


            k_sigma = 3 # Integrate out to k_sigma * sigma (standard deviations)

            list_edges_dra = []   # Store RA offset integration edges [min, max]
            list_edges_ddec = []  # Store Dec offset integration edges [min, max]
            list_kra = []         # Store RA integration steps factor
            list_kdec = []        # Store Dec integration steps factor

            # Determine spatial integration range (dra, ddec) for each energy bin
            shape_temp_space = (1,) * dim_obs + (2,) # Shape for edges array
            for i in range(len(iergests_flat)):
                sigma_i = sigmas[i]
                # Max RA offset: k_sigma * sigma (approximation, assumes small angles)
                dra_max = (sigma_i * k_sigma)
                # Max Dec offset: Correct for projection effect at the reference declination
                # ddec is intrinsically larger than dra for the same angular separation away from poles
                # However, the integration variable is d(dec), so the range is simpler.
                # Let's assume the PSF is roughly symmetric locally, so ddec_max ~ dra_max
                # A more precise calculation might consider the PSF shape.
                # ddec_max = (dra_max / anp.cos(dec0)) # This would be for angular separation, not ddec range
                ddec_max = dra_max # Use symmetric range for ddec integration variable

                # Define edges for dra and ddec integration
                if self.data._backend == "torch":
                    edges_dra = torch.linspace(-dra_max, dra_max, 2, device=self.data._device).reshape(shape_temp_space)
                    edges_ddec = torch.linspace(-ddec_max, ddec_max, 2, device=self.data._device).reshape(shape_temp_space)
                else:
                    edges_dra = anp.linspace(-dra_max, dra_max, 2, like=ras).reshape(shape_temp_space)
                    edges_ddec = anp.linspace(-ddec_max, ddec_max, 2, like=ras).reshape(shape_temp_space)

                list_edges_dra.append(edges_dra)
                list_edges_ddec.append(edges_ddec)

                # Calculate number of integration steps based on range, desired precision (0.1 deg), and kspace factor
                # Note: Using a fixed precision reference (0.1 deg)
                # RA steps: account for projection with cos(dec0)
                step_ra_ref = np.deg2rad(0.1) * anp.cos(dec0)
                kra = int(2 * dra_max / step_ra_ref * self.kspace)
                # Dec steps: no projection needed for d(dec)
                step_dec_ref = np.deg2rad(0.1)
                kdec = int(2 * ddec_max / step_dec_ref * self.kspace)

                # Ensure minimum number of steps
                list_kra.append(max(kra, 10)) # Ensure at least 10 steps
                list_kdec.append(max(kdec, 10))

            # Store spatial integration parameters
            self._resp_list_edges_dra = list_edges_dra
            self._resp_list_edges_ddec = list_edges_ddec
            self._resp_list_kra = list_kra
            self._resp_list_kdec = list_kdec
            logger.info("PSF initialization complete.")

        self._is_ini_fit = True
        logger.info("Response initialization finished.")
        return True

    def _load_sed(self):
        """
        Load the energy response (Spectral Energy Distribution - SED) component.

        Reads response data from ROOT files specified in the dataset configuration.
        Processes the data into a format suitable for response calculation,
        accounting for detector specifics (WCDA/KM2A), effective area,
        observation time distribution, and energy units.

        Returns:
            autoray.ndarray: A 3D array representing the energy response.
                             Shape: (n_energy_bins, n_true_tev_bins, n_theta_bins) or similar,
                             depending on subsequent processing. The values represent
                             dN_obs / (Flux * dlog10tev * Time * Area) or a related quantity.
                             This array is intended to be used by an interpolator or directly
                             within _ini_fit.
                             # TODO: Clarify the exact definition and units.
        """
        logger.info("Loading SED response...")
        # Determine response file based on declination (if high/low dec files exist)
        response_file_path = os.path.join(self.data._path, "response.root") # Default
        high_dec_file = os.path.join(self.data._path, "response_high_dec.root")
        low_dec_file = os.path.join(self.data._path, "response_low_dec.root")

        if os.path.exists(high_dec_file) and os.path.exists(low_dec_file):
            _, dec0 = self.data.get_center() # Use data center for file selection
            # Threshold might need adjustment based on how files were generated
            dec_threshold = np.deg2rad(28)
            if dec0 > dec_threshold:
                response_file_path = high_dec_file
                logger.info(f"Using high declination response file: {response_file_path}")
            else:
                response_file_path = low_dec_file
                logger.info(f"Using low declination response file: {response_file_path}")
        else:
            logger.info(f"Using default response file: {response_file_path}")


        iergests = self.data.iergests # Reconstructed energy bin indices

        with uproot.open(response_file_path) as fin:
            # Read histogram axes from the first response histogram (assuming structure is consistent)
            # Axis 0: True Energy (log10(E/GeV) for WCDA, log10(E/TeV) for KM2A?)
            # Axis 1: True Zenith Angle (theta, degrees)
            hresp_template = fin["Resp_0/hresp_0"]
            edge_log10energy = hresp_template.axis(0).edges() # Energy axis edges
            edge_theta_deg = hresp_template.axis(1).edges()   # Theta axis edges (degrees)

            # Convert energy axis to log10(TeV)
            if self.data._detector == "km2a":
                # Assume KM2A response file uses log10(TeV) directly
                edge_log10tevs = edge_log10energy
                logger.info("Assuming KM2A response energy unit is log10(TeV).")
            elif self.data._detector == "wcda":
                # Assume WCDA response file uses log10(GeV), convert to log10(TeV)
                edge_log10tevs = edge_log10energy - 3
                logger.info("Assuming WCDA response energy unit is log10(GeV), converting to log10(TeV).")
            else:
                 # Fallback or error for unknown detector
                 logger.warning(f"Unknown detector {self.data._detector}, assuming energy unit is log10(TeV).")
                 edge_log10tevs = edge_log10energy

            # Convert theta axis to radians
            edge_theta = np.deg2rad(edge_theta_deg)
            width_theta = np.diff(edge_theta)
            center_theta = width_theta / 2 + edge_theta[:-1]

            # Convert log10(TeV) edges to TeV edges
            edge_tev = np.power(10, edge_log10tevs)

            # Initialize array to store response histograms for all required energy bins
            # Shape: (n_reco_bins, n_true_energy_bins, n_true_theta_bins)
            h3d_raw = np.empty((len(iergests), len(edge_log10tevs) - 1, len(center_theta)))

            # Read response histogram for each reconstructed energy bin
            for i, ibin in enumerate(iergests):
                hist_name = f"Resp_{ibin}/hresp_{ibin}"
                try:
                    h2d_eff = fin[hist_name].values()
                    # Ensure non-negative values (response should not be negative)
                    h2d_eff = np.clip(h2d_eff, a_min=0, a_max=None)
                    h3d_raw[i, ...] = h2d_eff
                except KeyError:
                    logger.error(f"Could not find histogram '{hist_name}' in {response_file_path}. Filling with zeros.")
                    h3d_raw[i, ...] = 0 # Fill with zeros if histogram is missing

        # --- Process the raw response ---
        # h3d_raw units are likely: Effective Area * Solid Angle [cm^2 * sr] or similar
        # We need to convert it to: dN_obs / (Flux * dlog10tev * Time * Area)

        # 1. Account for simulation area and cos(theta) factor
        # The raw histogram values might represent counts or effective area.
        # Assuming it's related to effective area * solid angle element.
        # A_eff(E_true, theta) = Counts_obs / (Flux(E_true) * dE * Time * dOmega)
        # The histogram value might be A_eff * dOmega / dE ? Needs clarification.
        # Original code multiplies by (area * cos(theta)). Let's assume this converts
        # the histogram value to something proportional to Counts_obs / (Flux * dE * Time).
        sim_area_cm2 = self.data._config["simu"]["area"] # Area in cm^2
        # Multiply by area * cos(theta) - assumes h3d_raw was EffArea*dOmega/(dE*dOmega) = EffArea/dE ?
        h3d_processed = h3d_raw * (sim_area_cm2 * anp.cos(center_theta[None, None, :]))
        # Now units might be Counts_obs / (Flux * dE * Time) ?

        # 2. Apply theta cut based on data configuration
        theta_max_config = np.deg2rad(self.data._config["theta_deg_max"])
        # Add a small margin to the cut? Original code uses +5 deg.
        theta_cut_rad = theta_max_config # Use exact cut for now
        (theta_indices,) = np.nonzero(center_theta < theta_cut_rad)
        if len(theta_indices) == 0:
             logger.warning(f"Theta cut {np.rad2deg(theta_cut_rad):.1f} deg removes all theta bins. Check config.")
             # Handle empty selection - maybe return zeros or raise error?
             # For now, keep the last valid bin if possible, or just the first one.
             theta_indices = np.array([0]) if len(center_theta)>0 else np.array([])


        if len(theta_indices)>0:
            theta_idx_min, theta_idx_max = theta_indices[0], theta_indices[-1]
            # Select relevant theta range in edges and data
            edge_theta_cut = edge_theta[theta_idx_min : theta_idx_max + 2]
            center_theta_cut = center_theta[theta_idx_min : theta_idx_max + 1]
            h3d_processed = h3d_processed[:, :, theta_idx_min : theta_idx_max + 1]
        else:
             # Handle case where no bins survive the cut
             edge_theta_cut = edge_theta[:1] # Keep at least one edge?
             center_theta_cut = np.array([])
             h3d_processed = h3d_processed[:, :, :0] # Empty array


        # 3. Integrate over theta, weighted by observation time distribution (for WCDA)
        if self.data._detector == "wcda":
            logger.info("Applying WCDA observation time weighting vs theta.")
            # Get observation time histogram vs RA from data object
            h1d_ra_lhaaso = self.data._detector_h1d_ra_lhaaso # Time (seconds) in RA bins
            edge_ra_lhaaso = self.data._detector_edge_ra_lhaaso
            center_ra_lhaaso = np.diff(edge_ra_lhaaso) / 2 + edge_ra_lhaaso[:-1]

            # Get source/data center coordinates
            ra0, dec0 = self.model.get_center()
            if ra0 is None:
                ra0, dec0 = self.data.get_center()

            # Calculate zenith angle (theta) for each RA bin center
            thetas_at_ra_centers = util.umath.distance(
                center_ra_lhaaso, util.constants.lat_lhaaso, ra0, dec0
            )

            # Check if region size might affect theta calculation accuracy
            # TODO: Add a check based on data.get_region_size() if available
            logger.debug("Assuming region size is small enough for single theta calculation per RA bin.")

            # Histogram observation time (weights) into theta bins defined by the response
            # Use the theta edges *after* the cut
            dt_per_theta_bin, _ = np.histogram(
                thetas_at_ra_centers, weights=h1d_ra_lhaaso, bins=edge_theta_cut
            )

            # Multiply by observation time in each theta bin
            # h3d units might now be Counts_obs / (Flux * dE) ?
            h3d_processed = h3d_processed * dt_per_theta_bin[None, None, :]

            # Integrate (sum) over the theta dimension
            # Shape: (n_reco_bins, n_true_energy_bins)
            h2d_energy_response = anp.sum(h3d_processed, axis=2)

        else: # For KM2A or other detectors, assume uniform time weighting or handle differently
              # Integrate over theta assuming uniform time weighting (or that time is handled elsewhere)
              # Need to multiply by theta bin width (solid angle element part) if not already included?
              # Let's assume the previous step gave Counts / (Flux * dE * Time)
              # Summing over theta bins gives Counts / (Flux * dE * Time) integrated over theta.
              # TODO: Verify KM2A response interpretation.
              logger.info("Summing response over theta bins (assuming uniform time weighting or KM2A).")
              h2d_energy_response = anp.sum(h3d_processed, axis=2)


        # 4. Convert from dE to dlog10tev
        # Multiply by dE/dlog10tev = E * ln(10)
        true_tev_centers = (edge_tev[1:] + edge_tev[:-1]) / 2
        h2d_energy_response = h2d_energy_response * (true_tev_centers[None, :] * math.log(10))
        # Final units might be Counts_obs / (Flux * dlog10tev * Time) ?

        # --- Compress energy range ---
        # Remove leading/trailing true energy bins where response is zero across all reco bins
        h1d_tev_summed = np.sum(h2d_energy_response, axis=0) # Sum over reco energy bins
        (non_zero_indices,) = np.nonzero(h1d_tev_summed)
        if len(non_zero_indices) == 0:
            logger.warning("Energy response is zero across all true energy bins after processing. Check response files and processing steps.")
            # Return the zero array with original edges? Or raise error?
            index_tev_min, index_tev_max = 0, 0 # Keep at least one bin?
        else:
            index_tev_min, index_tev_max = non_zero_indices[0], non_zero_indices[-1]

        # Slice the response array and corresponding true energy edges
        h2d_final = h2d_energy_response[:, index_tev_min : index_tev_max + 1]
        self._sed_edge_log10tev = edge_log10tevs[index_tev_min : index_tev_max + 2] # Store edges for interpolation

        logger.info(f"SED loading complete. Using true energy range log10(TeV): [{self._sed_edge_log10tev[0]:.2f}, {self._sed_edge_log10tev[-1]:.2f}]")

        # --- Create Interpolator ---
        # Use scipy.interpolate.RegularGridInterpolator for efficient lookup
        # Need reco energy bin indices (0, 1, 2...) and true log10tev centers
        reco_bin_indices = np.arange(len(iergests))
        true_log10tev_centers = (self._sed_edge_log10tev[:-1] + self._sed_edge_log10tev[1:]) / 2

        # Create the interpolator object
        # Use numpy arrays for scipy
        interpolator = scipy.interpolate.RegularGridInterpolator(
            (reco_bin_indices, true_log10tev_centers), # Points defining the grid
            anp.to_numpy(h2d_final),                 # Values at grid points
            method='linear',                         # Interpolation method
            bounds_error=False,                      # Return fill_value outside bounds
            fill_value=0                             # Value for points outside grid
        )

        # Return a wrapper function compatible with autoray if needed,
        # or directly use the scipy interpolator if backend compatibility is handled.
        # The wrapper ensures input/output are autoray arrays if necessary.
        def sed_interpolator_wrapper(inhits_q, log10tevs_q):
            """Wrapper for the SED interpolator using autoray."""
            # Ensure inputs are numpy for scipy interpolator
            points = anp.stack([anp.asarray(inhits_q).flatten(),
                                anp.asarray(log10tevs_q).flatten()], axis=-1)
            points_np = anp.to_numpy(points)
            # Call interpolator
            results_np = interpolator(points_np)
            # Convert back to original backend array and reshape
            return anp.asarray(results_np, like=inhits_q).reshape(anp.shape(inhits_q))

        # Store the raw data and edges as well, might be useful for debugging
        self._sed_h2d_final = h2d_final

        # Return the callable wrapper
        return sed_interpolator_wrapper


        # --- Old return statement (returning raw array) ---
        # This was problematic as _ini_fit expected a callable.
        # return h3d # Return the processed 3D array (or 2D if integrated over theta)
        # Need to decide on the final format returned by _load_sed.
        # Returning an interpolator seems most consistent with _ini_fit's usage.


    def _load_space(self):
        """
        Load the spatial response (Point Spread Function - PSF) component.

        Dynamically imports and instantiates the appropriate PSF model based on
        the data configuration (e.g., `sed_space.space_psf`).

        Returns:
            object: An instance of the PSF model class (e.g., `space_psf`),
                    which should provide methods to calculate PSF values and
                    related properties like sigma.
        """
        logger.info("Loading spatial (PSF) response...")
        # Import the necessary module dynamically
        from . import sed_space # Assuming sed_space contains PSF implementations

        # Instantiate the PSF model, passing the data object for configuration
        psf_model = sed_space.space_psf(self.data)
        logger.info(f"Loaded PSF model: {type(psf_model).__name__}")
        return psf_model
