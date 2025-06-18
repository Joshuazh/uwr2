"""
Module for handling time-dependent Spectral Energy Distribution (SED) responses.

This module provides classes and functions for calculating spectral energy distributions
that evolve over time, particularly for transient astrophysical sources like Gamma-Ray
Bursts (GRBs). It incorporates effects such as Extragalactic Background Light (EBL)
absorption, which attenuates high-energy gamma rays traveling over cosmological distances.

The module implements instrument response calculations that combine:
- Energy response (spectral sensitivity)
- Spatial response (point spread function)
- Time-dependent source models
- Cosmological effects (EBL absorption)

NOTE: This module appears to be incomplete or under development,
as indicated by the '_not_finish' suffix in the filename.
"""
import logging
import os

import numpy as np
import pandas as pd
import scipy
from autoray import numpy as anp

from .. import datasets
from .. import models
from . import _core
from . import mc

logger = logging.getLogger(__name__)


class ebl_factor(object):
    """
    Calculates the Extragalactic Background Light (EBL) absorption factor.

    This class loads EBL optical depth data for a given redshift (z)
    and provides a method to calculate the attenuation factor (exp(-tau))
    for specific energies. It uses the EBL model from Saldana-Lopez et al. (2021).

    Attributes:
        _z (float): The redshift for which to calculate the EBL factor.
        _tev (np.ndarray | None): Array of energies (in TeV) from the EBL data file.
        _tau (np.ndarray | None): Array of EBL optical depths corresponding to _tev.
        _interp (scipy.interpolate.interp1d | None): Interpolation function for tau(E).
    """

    def __init__(self, z):
        """
        Initializes the ebl_factor object.

        Args:
            z (float): The redshift.
        """
        self._z = z
        self._tev = None
        self._tau = None
        self._interp = None
        self.load()  # Load data upon initialization

    def load(self):
        """
        Loads the EBL optical depth data from the file.

        Reads the 'tau_saldana-lopez21.out' file, extracts the energy (TeV)
        and optical depth (tau) columns for the specified redshift using interpolation,
        and creates an interpolation function for tau as a function of energy.
        If z=0, no absorption is applied.
        """
        if self._z == 0:
            logger.info("Redshift z=0, EBL absorption factor is 1.")
            return  # No absorption at z=0

        # Construct the path to the EBL data file relative to this script
        infile = os.path.join(os.path.dirname(__file__), "./tau_saldana-lopez21.out")
        if not os.path.exists(infile):
            logger.error(f"EBL data file not found: {infile}")
            raise FileNotFoundError(f"EBL data file not found: {infile}")

        # Read the data file using pandas, skipping comments and handling whitespace
        df = pd.read_csv(infile, comment=r"#", sep=r"\s+", header=None)

        # Define the grid of redshifts available in the data file
        # (Manually listed based on the file structure/documentation)
        zs = [
            0.010, 0.020, 0.030, 0.040, 0.050, 0.060, 0.070, 0.080, 0.090, 0.100,
            0.110, 0.120, 0.130, 0.140, 0.150, 0.160, 0.170, 0.180, 0.190, 0.200,
            0.210, 0.220, 0.230, 0.240, 0.250, 0.260, 0.270, 0.280, 0.290, 0.300,
            0.310, 0.320, 0.330, 0.340, 0.350, 0.360, 0.370, 0.380, 0.390, 0.400,
            0.410, 0.420, 0.430, 0.440, 0.450, 0.460, 0.470, 0.480, 0.490, 0.500,
            0.510, 0.520, 0.530, 0.540, 0.550, 0.560, 0.570, 0.580, 0.590, 0.600,
            0.610, 0.620, 0.630, 0.640, 0.650, 0.660, 0.670, 0.680, 0.690, 0.700,
            0.710, 0.720, 0.730, 0.740, 0.750, 0.760, 0.770, 0.780, 0.790, 0.800,
            0.810, 0.820, 0.830, 0.840, 0.850, 0.860, 0.870, 0.880, 0.890, 0.900,
            0.910, 0.920, 0.930, 0.940, 0.950, 0.960, 0.970, 0.980, 0.990, 1.000,
            1.010, 1.020, 1.030, 1.040, 1.050, 1.060, 1.070, 1.080, 1.090, 1.100,
            1.110, 1.120, 1.130, 1.140, 1.150, 1.160, 1.170, 1.180, 1.190, 1.200,
            1.210, 1.220, 1.230, 1.240, 1.250, 1.260, 1.270, 1.280, 1.290, 1.300,
            1.310, 1.320, 1.330, 1.340, 1.350, 1.360, 1.370, 1.380, 1.390, 1.400,
            1.410, 1.420, 1.430, 1.440, 1.450, 1.460, 1.470, 1.480, 1.490, 1.500,
            1.510, 1.520, 1.530, 1.540, 1.550, 1.560, 1.570, 1.580, 1.590, 1.600,
            1.610, 1.620, 1.630, 1.640, 1.650, 1.660, 1.670, 1.680, 1.690, 1.700,
            1.710, 1.720, 1.730, 1.740, 1.750, 1.760, 1.770, 1.780, 1.790, 1.800,
            1.810, 1.820, 1.830, 1.840, 1.850, 1.860, 1.870, 1.880, 1.890, 1.900,
            1.910, 1.920, 1.930, 1.940, 1.950, 1.960, 1.970, 1.980, 1.990, 2.000,
            2.010, 2.020, 2.030, 2.040, 2.050, 2.060, 2.070, 2.080, 2.090, 2.100,
            2.110, 2.120, 2.130, 2.140, 2.150, 2.160, 2.170, 2.180, 2.190, 2.200,
            2.210, 2.220, 2.230, 2.240, 2.250, 2.260, 2.270, 2.280, 2.290, 2.300,
            2.310, 2.320, 2.330, 2.340, 2.350, 2.360, 2.370, 2.380, 2.390, 2.400,
            2.410, 2.420, 2.430, 2.440, 2.450, 2.460, 2.470, 2.480, 2.490, 2.500,
            2.510, 2.520, 2.530, 2.540, 2.550, 2.560, 2.570, 2.580, 2.590, 2.600,
            2.610, 2.620, 2.630, 2.640, 2.650, 2.660, 2.670, 2.680, 2.690, 2.700,
            2.710, 2.720, 2.730, 2.740, 2.750, 2.760, 2.770, 2.780, 2.790, 2.800,
            2.810, 2.820, 2.830, 2.840, 2.850, 2.860, 2.870, 2.880, 2.890, 2.900,
            2.910, 2.920, 2.930, 2.940, 2.950, 2.960, 2.970, 2.980, 2.990, 3.000,
            3.010, 3.020, 3.030, 3.040, 3.050, 3.060, 3.070, 3.080, 3.090, 3.100,
            3.110, 3.120, 3.130, 3.140, 3.150, 3.160, 3.170, 3.180, 3.190, 3.200,
            3.210, 3.220, 3.230, 3.240, 3.250, 3.260, 3.270, 3.280, 3.290, 3.300,
            3.310, 3.320, 3.330, 3.340, 3.350, 3.360, 3.370, 3.380, 3.390, 3.400,
            3.410, 3.420, 3.430, 3.440, 3.450, 3.460, 3.470, 3.480, 3.490, 3.500,
            3.510, 3.520, 3.530, 3.540, 3.550, 3.560, 3.570, 3.580, 3.590, 3.600,
            3.610, 3.620, 3.630, 3.640, 3.650, 3.660, 3.670, 3.680, 3.690, 3.700,
            3.710, 3.720, 3.730, 3.740, 3.750, 3.760, 3.770, 3.780, 3.790, 3.800,
            3.810, 3.820, 3.830, 3.840, 3.850, 3.860, 3.870, 3.880, 3.890, 3.900,
            3.910, 3.920, 3.930, 3.940, 3.950, 3.960, 3.970, 3.980, 3.990, 4.000,
            4.010, 4.020, 4.030, 4.040, 4.050, 4.060, 4.070, 4.080, 4.090, 4.100,
            4.110, 4.120, 4.130, 4.140, 4.150, 4.160, 4.170, 4.180, 4.190, 4.200,
            4.210, 4.220, 4.230, 4.240, 4.250, 4.260, 4.270, 4.280, 4.290, 4.300,
            4.310, 4.320, 4.330, 4.340, 4.350, 4.360, 4.370, 4.380, 4.390, 4.400,
            4.410, 4.420, 4.430, 4.440, 4.450, 4.460, 4.470, 4.480, 4.490, 4.500,
            4.510, 4.520, 4.530, 4.540, 4.550, 4.560, 4.570, 4.580, 4.590, 4.600,
            4.610, 4.620, 4.630, 4.640, 4.650, 4.660, 4.670, 4.680, 4.690, 4.700,
            4.710, 4.720, 4.730, 4.740, 4.750, 4.760, 4.770, 4.780, 4.790, 4.800,
            4.810, 4.820, 4.830, 4.840, 4.850, 4.860, 4.870, 4.880, 4.890, 4.900,
            4.910, 4.920, 4.930, 4.940, 4.950, 4.960, 4.970, 4.980, 4.990, 5.000,
        ]
        zs = np.array(zs)

        # Extract energy column (first column)
        self._tev = df.iloc[:, 0].values

        # Extract all tau columns (column 1 onwards)
        taus = df.iloc[:, 1:].values

        # Interpolate tau values at the target redshift self._z across the grid of zs
        # scipy.interpolate.interp1d is used along the redshift axis (axis=1)
        interp_z = scipy.interpolate.interp1d(
            zs, taus, axis=1, bounds_error=False, fill_value="extrapolate"
        )
        self._tau = interp_z(self._z) # Get interpolated tau values for the specific z

        # Create an interpolation function for tau as a function of energy (TeV)
        # This allows calculating tau for any energy within the data range
        self._interp = scipy.interpolate.interp1d(
            self._tev, self._tau, bounds_error=False, fill_value="extrapolate"
        )
        logger.info(f"Loaded EBL data for z={self._z} from {infile}")

    def factor(self, tevs):
        """
        Calculates the EBL attenuation factor exp(-tau) for given energies.

        Args:
            tevs (np.ndarray or float): Energy or energies in TeV.

        Returns:
            np.ndarray or float: The EBL attenuation factor(s).
                                 Returns 1.0 if z=0 or if interpolation failed.
        """
        if self._z == 0 or self._interp is None:
            # If redshift is 0 or interpolation wasn't set up, no absorption
            return 1.0

        # Calculate tau for the input energies using the interpolation function
        tau = self._interp(tevs)
        # Ensure tau is non-negative (physical constraint)
        tau = np.maximum(tau, 0)
        # Return the attenuation factor
        return anp.exp(-tau)


class base(_core.base):
    """
    Base class for time-dependent SED response calculation. (Incomplete)

    This class likely aims to calculate the expected counts or flux
    in different energy bins based on a time-evolving source model and
    instrument response functions (IRFs). It appears to handle EBL absorption.

    NOTE: Functionality related to time evolution seems missing or incomplete.

    Attributes:
        model: The astrophysical source model (e.g., from uwr.models).
        data: The dataset containing instrument response and observation info
              (e.g., from uwr.datasets).
        ebl (ebl_factor): An instance of the ebl_factor class for EBL correction.
        _tev_edges (np.ndarray): Edges of the true energy bins.
        _tev_center (np.ndarray): Centers of the true energy bins.
        _tev_width (np.ndarray): Widths of the true energy bins.
        _reco_edges (np.ndarray): Edges of the reconstructed energy bins.
        _reco_center (np.ndarray): Centers of the reconstructed energy bins.
        _reco_width (np.ndarray): Widths of the reconstructed energy bins.
        _theta_edges (np.ndarray): Edges of the offset angle bins.
        _theta_center (np.ndarray): Centers of the offset angle bins.
        _theta_width (np.ndarray): Widths of the offset angle bins.
        _migra_matrix (np.ndarray): Energy migration matrix (EDISP).
        _aeff_values (np.ndarray): Effective area values.
        _psf_values (np.ndarray): Point Spread Function values.
        _exposure (float): Observation exposure time.
        _resp (np.ndarray | None): Calculated response (expected counts/flux).
        _resp_err2 (np.ndarray | None): Squared error on the response.
    """

    @staticmethod
    def is_feasible(model, data):
        """
        Checks if the model and data are compatible with this response class.

        Args:
            model: The source model.
            data: The dataset.

        Returns:
            bool: True if compatible, False otherwise.
        """
        # Check if the model has a spectral component and the data has IRFs
        return hasattr(model, "spectral") and hasattr(data, "irf")

    def __init__(self, model, data):
        """
        Initializes the base response object.

        Args:
            model: The source model instance.
            data: The dataset instance.
        """
        super().__init__(model, data)
        self.ebl = ebl_factor(self.model.spectral.z) # Initialize EBL factor
        self._ini() # Perform initial setup and calculations
        self._resp = None # Initialize response cache
        self._resp_err2 = None # Initialize response error cache

    def _ini(self):
        """
        Internal initialization and pre-calculation steps.

        Loads Instrument Response Functions (IRFs), defines energy and offset angle bins,
        and prepares necessary data structures for response calculation. This method:
        
        1. Extracts energy binning (true and reconstructed) from IRFs
        2. Extracts offset angle binning from IRFs
        3. Loads energy dispersion matrix (EDISP), effective area (AEFF), and PSF
        4. Calculates the model flux with EBL absorption applied
        5. Computes expected counts in each reconstructed energy bin
        
        The calculation accounts for:
        - Energy migration from true to reconstructed energy
        - Effective area as a function of energy and offset angle
        - Exposure time
        - EBL absorption based on source redshift
        """
        # --- Load IRFs and Observation Data ---
        irf = self.data.irf
        obs = self.data.obs

        # --- Energy Binning (True and Reconstructed) ---
        self._tev_edges = irf.energy_true_edges
        self._tev_center = irf.energy_true_center
        self._tev_width = irf.energy_true_width

        self._reco_edges = irf.energy_reco_edges
        self._reco_center = irf.energy_reco_center
        self._reco_width = irf.energy_reco_width

        # --- Offset Angle Binning ---
        self._theta_edges = irf.theta_edges
        self._theta_center = irf.theta_center
        self._theta_width = irf.theta_width

        # --- Load IRF Components ---
        # Energy Dispersion Matrix (EDISP)
        # Represents the probability of a photon with true energy E_true being
        # reconstructed with energy E_reco
        # Shape: (n_theta_bins, n_true_energy_bins, n_reco_energy_bins)
        # Each element: P(E_reco | E_true, theta)
        self._migra_matrix = irf.edisp.T # Transpose to match expected dimensions
        
        # Effective Area (AEFF)
        # Represents the detection efficiency as a function of energy and offset angle
        # Shape: (n_theta_bins, n_true_energy_bins)
        # Units: cm²
        self._aeff_values = irf.aeff.T # Transpose to match expected dimensions
        
        # Point Spread Function (PSF) - assuming radial symmetry
        # Represents the probability density of reconstructed position given true position
        # Shape: (n_true_energy_bins, n_theta_bins)
        # Each element: Probability per solid angle of detecting a photon at offset theta
        # Note: This implementation assumes the PSF is pre-integrated over azimuth
        # and represents the radial probability distribution
        self._psf_values = irf.psf # No transpose needed if shape is (n_tev, n_theta)

        # --- Exposure Time ---
        self._exposure = obs.livetime

        # --- Pre-calculate Model Flux ---
        # Step 1: Calculate intrinsic differential flux dN/dE at true energy bin centers
        # This is the source flux before EBL absorption
        # Units: photons cm^-2 s^-1 TeV^-1
        self._model_dnde = self.model.spectral.dnde(self._tev_center)
        
        # Step 2: Apply EBL absorption to the model flux
        # EBL absorption factor = exp(-τ(E,z)), where τ is the optical depth
        # This accounts for gamma-ray attenuation due to pair production with EBL photons
        ebl_att = self.ebl.factor(self._tev_center)
        self._model_dnde_ebl = self._model_dnde * ebl_att
        
        # Step 3: Integrate flux over true energy bins
        # Approximate the integral using the rectangle method: flux * bin_width
        # This gives the photon flux in each true energy bin
        # Units: photons cm^-2 s^-1
        self._model_flux_true_bin = self._model_dnde_ebl * self._tev_width

        # --- Calculate Expected Counts ---
        # This calculation follows the standard forward-folding approach in gamma-ray astronomy:
        # 1. Start with source model flux
        # 2. Apply instrument response (effective area, energy dispersion, PSF)
        # 3. Calculate expected counts in detector space (reco energy, offset angle)
        
        # Step 1: Multiply flux by effective area (element-wise per theta bin)
        # This gives the rate of photons detected per true energy bin and offset angle bin
        # Expected shape: (n_theta_bins, n_true_energy_bins)
        # Units: photons s^-1
        flux_times_aeff = self._aeff_values * self._model_flux_true_bin[np.newaxis, :]
        
        # Step 2: Apply energy migration (matrix multiplication per theta bin)
        # This redistributes the true energy photons into reconstructed energy bins
        # according to the energy dispersion matrix
        #
        # _migra_matrix shape: (n_theta_bins, n_true_energy_bins, n_reco_energy_bins)
        # flux_times_aeff shape: (n_theta_bins, n_true_energy_bins)
        # Result shape: (n_theta_bins, n_reco_energy_bins)
        #
        # Using Einstein summation notation for clarity:
        # 'ijk,ij->ik' means sum over the j index (true_energy)
        # i: theta_bin, j: true_energy_bin, k: reco_energy_bin
        counts_reco_theta = anp.einsum(
            "ijk,ij->ik", self._migra_matrix, flux_times_aeff
        )

        # Step 3: Account for PSF (Spatial distribution)
        # Note: The PSF handling in this implementation is simplified and may need refinement
        #
        # In a complete implementation, we would:
        # 1. Convolve the spatial model with the PSF
        # 2. Integrate over the analysis region
        # 3. Account for energy-dependent PSF effects
        #
        # The calculation flow should be:
        # ∫∫∫ [dN/dE(E_true) * Aeff(E_true,θ) * EDISP(E_reco|E_true,θ) *
        #      PSF(θ_obs|θ_true,E_true) * T] dE_true dθ_true dφ_true
        #
        # Alternative calculation approach:
        # Calculate counts per true energy bin first, then apply energy migration
        
        # Counts entering detector per true_energy bin, per theta bin:
        # dN/dE(E_true) * Aeff(E_true, theta) * T * dE_true
        # Shape: (n_theta_bins, n_true_energy_bins)
        # Units: photons
        counts_true_theta = self._model_flux_true_bin[np.newaxis, :] * self._aeff_values
        
        # Apply energy migration:
        # Redistribute true energy counts into reconstructed energy bins
        # Sum over true_energy: counts_true_theta(theta, E_true) * migra(theta, E_true, E_reco)
        # Using einsum: 'ij,ijk->ik'
        # i: theta_bin, j: true_energy_bin, k: reco_energy_bin
        counts_reco_theta_migrated = anp.einsum(
            "ij,ijk->ik", counts_true_theta, self._migra_matrix
        )
        
        # PSF handling considerations:
        # - For point sources: PSF determines the fraction of photons falling in each theta bin
        # - For extended sources: Need to convolve source spatial model with PSF
        # - The PSF should ideally be applied before energy migration for physical accuracy
        #
        # In this implementation, we assume:
        # 1. The source is point-like or the PSF is already convolved with spatial model
        # 2. The theta bins adequately capture the PSF extent for the analysis
        # 3. The counts_reco_theta_migrated represents the rate in each (reco_energy, theta) bin
        #
        # Shape of counts_reco_theta_migrated: (n_theta_bins, n_reco_energy_bins)
        # Units: photons/second

        # Step 4: Multiply by exposure time to get total counts
        # This converts the rate (photons/second) to total counts over the observation
        # Units: photons (counts)
        total_counts_reco_theta = counts_reco_theta_migrated * self._exposure
        
        # Step 5: Integrate over Theta Bins
        # Sum over the theta axis to get counts per reconstructed energy bin
        # This assumes the response is integrated over the relevant spatial region
        # For point-source analysis, this is appropriate if theta bins cover the PSF extent
        self._resp = anp.sum(total_counts_reco_theta, axis=0) # Sum over theta bins
        # Result shape: (n_reco_energy_bins,)
        # Units: counts
        
        # Step 6: Error Calculation
        # For now, use simple Poisson statistics: variance = mean
        # This assumes independent Poisson processes in each bin
        # A more sophisticated approach would propagate errors through the calculation
        # or use Monte Carlo simulations to estimate uncertainties
        self._resp_err2 = self._resp # Variance = counts (for Poisson statistics)

        # logger.debug(f"Initialized response calculation. Reco energy bins: {self._reco_center.shape}")
        # logger.debug(f"Calculated response shape: {self._resp.shape}")

    def resp_with_err2(self):
        """
        Returns the calculated response (expected counts/flux) and its squared error.

        Returns:
            tuple[np.ndarray, np.ndarray]: A tuple containing:
                - resp: The calculated response array (e.g., expected counts per reco bin).
                - resp_err2: The squared error on the response array.
        """
        if self._resp is None or self._resp_err2 is None:
            # Recalculate if not cached (e.g., if parameters changed)
            # In this version, _ini does the calculation, but a separate calc method might be better.
            logger.warning("Response accessed before calculation or after reset. Recalculating.")
            self._ini() # Rerun initialization/calculation

        # Ensure calculation succeeded
        if self._resp is None or self._resp_err2 is None:
             raise RuntimeError("Response calculation failed in _ini.")

        return self._resp, self._resp_err2

    def resp(self):
        """
        Returns the calculated response (expected counts/flux).

        Returns:
            np.ndarray: The calculated response array.
        """
        resp, _ = self.resp_with_err2()
        return resp

    def tev_percent(self, percent):
        """
        Calculates the energy (TeV) below which a certain percentage of the
        expected counts fall. This is useful for determining effective energy
        thresholds or characterizing the energy distribution of the response.
        
        This method uses linear interpolation within energy bins to estimate
        the precise energy value corresponding to the requested percentile.
        
        Args:
            percent (float): The desired cumulative percentage (0 to 1).
                             For example, 0.5 returns the median energy.

        Returns:
            float: The energy (TeV) corresponding to the cumulative percentage.
                   Returns NaN if the response is not calculated or is empty.
        """
        resp = self.resp()
        if resp is None or len(resp) == 0:
            return np.nan

        # Calculate cumulative sum of response across reconstructed energy bins
        cumsum = anp.cumsum(resp)
        total = cumsum[-1]

        if total <= 0:
            return np.nan # Avoid division by zero or negative total

        # Find the index where the cumulative sum exceeds the target percentage
        target_sum = percent * total
        indices = anp.where(cumsum >= target_sum)[0]

        if len(indices) == 0:
            # If target is never reached (e.g., percent=1 and total > 0), return the edge of the last bin
            return self._reco_edges[-1]

        # Interpolate to find the energy value within the bin
        idx = indices[0] # First index where cumulative sum >= target

        if idx == 0:
            # If target is met in the first bin, interpolate from the lower edge
            lower_edge = self._reco_edges[0]
            upper_edge = self._reco_edges[1]
            bin_resp = resp[0]
            frac = target_sum / bin_resp if bin_resp > 0 else 0
            return lower_edge + frac * (upper_edge - lower_edge)
        else:
            # Interpolate between the edges of the bin where the target is crossed
            lower_edge = self._reco_edges[idx]
            upper_edge = self._reco_edges[idx + 1]
            lower_cumsum = cumsum[idx - 1]
            bin_resp = resp[idx] # Response in the target bin (cumsum[idx] - lower_cumsum)
            frac = (target_sum - lower_cumsum) / bin_resp if bin_resp > 0 else 0
            return lower_edge + frac * (upper_edge - lower_edge)

# TODO: Implement actual time-dependent calculations if needed.
# TODO: Clarify the PSF handling and spatial model integration.
# TODO: Refine error calculation beyond simple Poisson assumption if necessary.
# TODO: Add support for time-varying spectral parameters.
# TODO: Implement proper handling of extended sources with PSF convolution.
# TODO: Consider adding methods for calculating time-integrated fluence.
