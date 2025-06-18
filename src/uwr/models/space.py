try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None

"""
Defines spatial models used in astrophysical source modeling.

This module provides various classes representing different spatial distributions
for astronomical sources, such as point sources, Gaussian distributions, disks,
ellipses, and template-based models (e.g., for dust emission). These models
calculate the spatial flux distribution given sky coordinates (Right Ascension, Declination).
"""
from abc import ABC, abstractmethod

import numpy as np

# import scipy
import math

import autoray
from autoray import numpy as anp # Use autoray for backend-agnostic numpy operations
import uproot # For reading ROOT files (used in template models)

import copy
import os
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None

from .. import util # Utility functions, likely including coordinate transformations and math helpers

from . import _core_model as _core_model # Base model definitions
from . import base_variable # Variable handling for model parameters
import logging

logger = logging.getLogger(__name__)


base = _core_model.base_space # Base class for spatial models


class const_space(base):
    """
    A constant spatial model, representing uniform emission across the sky.

    This model returns a constant flux value of 1 for all input coordinates,
    effectively representing a spatially flat distribution.
    """
    def flux(self, ras, decs, **kw):
        """
        Calculate the flux at given sky coordinates.

        Args:
            ras (NDArray): Right Ascension coordinates (in radians).
            decs (NDArray): Declination coordinates (in radians).
            **kw: Additional keyword arguments (ignored).

        Returns:
            NDArray: An array of ones with the broadcasted shape of ras and decs.
        """
        shape = np.broadcast_shapes(np.shape(ras), np.shape(decs))
        return anp.ones(shape, like=ras) # Return 1 everywhere


class base_special(base):
    """Base class for specific spatial models like point, Gaussian, etc."""
    pass


class point(base_special):
    """
    Represents an idealized point source in the sky.

    Due to binning in analysis, this is often represented as a flat distribution
    within the single bin containing the source coordinates.

    Attributes:
        ra0 (base_variable.variable): Right Ascension of the source center (degrees).
        dec0 (base_variable.variable): Declination of the source center (degrees).
    """
    is_instanced = False # Flag to log info only once

    def __init__(self, ra0=None, dec0=None, *args, **kw) -> None:
        """
        Initialize the point source model.

        Args:
            ra0 (base_variable.variable, optional): Source Right Ascension (degrees). Defaults to Variable(0).
            dec0 (base_variable.variable, optional): Source Declination (degrees). Defaults to Variable(0).
            *args: Additional positional arguments for the base class.
            **kw: Additional keyword arguments for the base class.
        """
        # Default parameter initialization if not provided
        if ra0 is None:
            ra0 = base_variable.variable("ra0", 0, None, -180, 180)
        if dec0 is None:
            dec0 = base_variable.variable("dec0", 0, None, -90, 90)

        super().__init__(ra0, dec0, *args, **kw)

        self._name = "point"

        # Log information about point source representation once
        if not point.is_instanced:
            logger.info(
                "Point source is represented by a flat distribution in a single spatial bin."
            )
        point.is_instanced = True

    def get_center(self):
        """
        Get the center coordinates of the point source.

        Returns:
            tuple[float, float]: (ra0, dec0) in radians.
        """
        ra0, dec0 = self._vas.get_output() # Get parameter values
        # Ensure values are floats if they are tensors/arrays
        if not isinstance(ra0, (int, float)):
            ra0 = ra0.item()
            dec0 = dec0.item()
        # Convert degrees to radians
        ra0 = ra0 / 180 * math.pi
        dec0 = dec0 / 180 * math.pi
        return ra0, dec0

    def flux(self, *, ras, decs, **kw):
        r"""
        Calculate the flux distribution for the point source.

        Represents the point source as a flat distribution within a small
        0.1 x 0.1 degree bin centered on (ra0, dec0). The flux density
        within this bin is 1 / bin_volume.

        Args:
            ras (NDArray): Right Ascension coordinates (in radians).
            decs (NDArray): Declination coordinates (in radians).
            **kw: Additional keyword arguments (ignored).

        Returns:
            NDArray: Flux density array. Non-zero only within the source bin.
        """
        ra0, dec0 = self._vas.get_output() # Get parameter values
        # Convert degrees to radians
        ra0 = ra0 / 180 * math.pi
        dec0 = dec0 / 180 * math.pi

        # Calculate the approximate solid angle (volume) of the 0.1x0.1 deg bin
        # Volume ~ cos(dec) * dra * ddec
        bin_width_rad = np.deg2rad(0.1)
        volume = math.cos(dec0) * (bin_width_rad ** 2)
        flux_density_in_bin = 1 / volume if volume > 0 else np.inf # Flux density inside the bin

        # Initialize output array with zeros
        shape = np.broadcast_shapes(np.shape(ras), np.shape(decs))
        out = anp.zeros(shape=shape, like=ras)

        # Select the bin centered around (ra0, dec0) with a half-width of 0.05 deg
        bin_half_width_rad = np.deg2rad(0.05)
        sel = (anp.abs(ras - ra0) < bin_half_width_rad) & \
              (anp.abs(decs - dec0) < bin_half_width_rad)

        # Assign the calculated flux density to the selected bin
        out[sel] = flux_density_in_bin
        return out


class gaus(base_special):
    """
    Represents a symmetric 2D Gaussian spatial distribution.

    Attributes:
        ra0 (base_variable.variable): Right Ascension of the Gaussian center (degrees).
        dec0 (base_variable.variable): Declination of the Gaussian center (degrees).
        sigma (base_variable.variable): Standard deviation (width) of the Gaussian (degrees).
                                       Only the absolute value is considered.
    """
    def __init__(self, ra0=None, dec0=None, sigma=None, *args, **kw) -> None:
        """
        Initialize the Gaussian model.

        Args:
            ra0 (base_variable.variable, optional): Center Right Ascension (degrees). Defaults to Variable(83.63).
            dec0 (base_variable.variable, optional): Center Declination (degrees). Defaults to Variable(22.02).
            sigma (base_variable.variable, optional): Gaussian width (degrees). Defaults to Variable(1).
            *args: Additional positional arguments for the base class.
            **kw: Additional keyword arguments for the base class.
        """
        # Default parameter initialization
        if ra0 is None:
            ra0 = base_variable.variable("ra0", 83.63, None, -180, 360) # Crab Nebula RA
        if dec0 is None:
            dec0 = base_variable.variable("dec0", 22.02, None, -40, 90) # Crab Nebula Dec
        if sigma is None:
            sigma = base_variable.variable("sigma", 1, None, -10, 10) # Default width 1 degree

        super().__init__(ra0, dec0, sigma, *args, **kw)

        self._name = "gaus"

    def get_center(self):
        """
        Get the center coordinates of the Gaussian.

        Returns:
            tuple[float, float]: (ra0, dec0) in radians.
        """
        ra0, dec0, _ = self._vas.get_output() # Get parameter values (ignore sigma here)
        # Ensure values are floats
        if not isinstance(ra0, (int, float)):
            ra0 = ra0.item()
            dec0 = dec0.item()
        # Convert degrees to radians
        ra0, dec0 = map(np.deg2rad, [ra0, dec0])
        return ra0, dec0

    def flux(self, ras, decs, **kw):
        """
        Calculate the normalized flux density of the Gaussian distribution.

        The flux is calculated as exp(-0.5 * drs^2 / sigma^2) / normalization_integral,
        where drs is the angular distance from the center.

        Args:
            ras (NDArray): Right Ascension coordinates (in radians).
            decs (NDArray): Declination coordinates (in radians).
            **kw: Additional keyword arguments (ignored).

        Returns:
            NDArray: Normalized flux density array.
        """
        ra0, dec0, sigma = self._vas.get_output() # Get parameter values

        # Convert degrees to radians
        ra0 = ra0 / 180 * math.pi
        dec0 = dec0 / 180 * math.pi
        sigma = sigma / 180 * math.pi

        # Use absolute value of sigma and calculate sigma squared
        sigma = anp.abs(sigma)
        sigma2 = sigma * sigma

        # Calculate angular distance (drs) between each point (ras, decs) and the center (ra0, dec0)
        drs = util.umath.distance(ras, decs, ra0, dec0)

        # Calculate the Gaussian function value (unnormalized)
        vs = anp.exp(-0.5 * drs**2 / sigma2)

        # Calculate the normalization integral for the Gaussian on a sphere
        value_int = util.umath.integrate_gaus(sigma)

        # Avoid division by zero or infinity if sigma is too small or large
        if value_int <= 0 or anp.isinf(value_int):
            logger.warning(f"Gaussian integral is non-positive or infinite for sigma={sigma}. Returning zero flux.")
            return anp.zeros_like(vs)

        # Return normalized flux density
        return vs / value_int


class ellipse(base_special):
    """
    Represents an elliptical 2D Gaussian spatial distribution.

    Attributes:
        ra0 (base_variable.variable): Right Ascension of the ellipse center (degrees).
        dec0 (base_variable.variable): Declination of the ellipse center (degrees).
        sigmax (base_variable.variable): Standard deviation along the major axis (degrees).
        sigmay (base_variable.variable): Standard deviation along the minor axis (degrees).
        theta (base_variable.variable): Position angle of the major axis (degrees),
                                       measured East of North (counter-clockwise from North).
                                       The internal calculation uses clockwise from x-axis.
    """
    def __init__(
        self, ra0=None, dec0=None, sigmax=None, sigmay=None, theta=None, *args, **kw
    ) -> None:
        """
        Initialize the elliptical Gaussian model.

        Args:
            ra0 (base_variable.variable, optional): Center RA (degrees). Defaults to Variable(83.63).
            dec0 (base_variable.variable, optional): Center Dec (degrees). Defaults to Variable(22.02).
            sigmax (base_variable.variable, optional): Major axis sigma (degrees). Defaults to Variable(0.2).
            sigmay (base_variable.variable, optional): Minor axis sigma (degrees). Defaults to Variable(0.2).
            theta (base_variable.variable, optional): Position angle (degrees). Defaults to Variable(0).
            *args: Additional positional arguments for the base class.
            **kw: Additional keyword arguments for the base class.
        """
        # Default parameter initialization
        if ra0 is None:
            ra0 = base_variable.variable("ra0", 83.63, None, -180, 360)
        if dec0 is None:
            dec0 = base_variable.variable("dec0", 22.02, None, -40, 90)
        if sigmax is None:
            sigmax = base_variable.variable("sigmax", 0.2)
        if sigmay is None:
            sigmay = base_variable.variable("sigmay", 0.2)
        if theta is None:
            theta = base_variable.variable("theta", 0, None, -180, 360) # Angle East of North

        super().__init__(ra0, dec0, sigmax, sigmay, theta, *args, **kw)

        self._name = "ellipse"

    def get_center(self):
        """
        Get the center coordinates of the ellipse.

        Returns:
            tuple[float, float]: (ra0, dec0) in radians.
        """
        ra0, dec0, _, _, _ = self._vas.get_output() # Ignore sigmas and theta
        # Ensure values are floats
        if not isinstance(ra0, (int, float)):
            ra0 = ra0.item()
            dec0 = dec0.item()
        # Convert degrees to radians
        ra0, dec0 = map(np.deg2rad, [ra0, dec0])
        return ra0, dec0

    def flux(self, ras, decs, **kw):
        """
        Calculate the normalized flux density of the elliptical Gaussian distribution.

        Uses the standard formula for a rotated 2D Gaussian.

        Args:
            ras (NDArray): Right Ascension coordinates (in radians).
            decs (NDArray): Declination coordinates (in radians).
            **kw: Additional keyword arguments (ignored).

        Returns:
            NDArray: Normalized flux density array.
        """
        ra0, dec0, sigma1, sigma2, theta = self._vas.get_output() # Get parameters

        # Convert degrees to radians
        ra0, dec0, sigma1, sigma2, theta = map(
            lambda item: item / 180 * math.pi, [ra0, dec0, sigma1, sigma2, theta]
        )

        # Convert position angle (East of North) to rotation angle (clockwise from x-axis)
        # Assuming a standard astronomical convention where theta is angle E of N.
        # The formula below uses theta as the clockwise angle from the positive x-axis (RA)
        # to the ellipse's major axis. If input theta is E of N, need conversion.
        # Let's assume the formula uses theta as clockwise from x-axis for now.
        # theta_calc = math.pi / 2 - theta # If theta is E of N
        theta_calc = -theta # The original code uses -theta, implying input theta is counter-clockwise from x-axis? Needs clarification.
                        # Let's stick to the original code's convention for now.

        # Use absolute values for sigma
        sigma1 = anp.abs(sigma1)
        sigma2 = anp.abs(sigma2)
        sigmax2 = sigma1**2
        sigmay2 = sigma2**2

        # Avoid division by zero if sigma is zero
        if sigmax2 <= 0 or sigmay2 <= 0:
            logger.warning(f"Ellipse sigma is non-positive ({sigma1=}, {sigma2=}). Returning zero flux.")
            return anp.zeros_like(ras)

        # Normalization factor (approximation for small angles, exact integral is complex)
        # The integral of a 2D Gaussian is 2 * pi * sigma_x * sigma_y
        factor = 1 / (2 * math.pi * anp.sqrt(sigmax2 * sigmay2))

        # Coordinate differences (approximation for small angles: dra ~ dx, ddec ~ dy)
        # More accurate calculation would involve spherical geometry rotation
        dra = ras - ra0
        ddec = decs - dec0

        # Pre-calculate terms for the exponent quadratic form
        cos_theta = anp.cos(theta_calc)
        sin_theta = anp.sin(theta_calc)
        cos2_theta = cos_theta**2
        sin2_theta = sin_theta**2
        sin_2theta = anp.sin(2 * theta_calc)

        # Coefficients of the quadratic form in the exponent: a*dra^2 + b*ddec^2 + c*dra*ddec
        # See https://en.wikipedia.org/wiki/Gaussian_function#Two-dimensional_Gaussian_function
        a = cos2_theta / (2 * sigmax2) + sin2_theta / (2 * sigmay2)
        b = sin2_theta / (2 * sigmax2) + cos2_theta / (2 * sigmay2)
        c = -sin_2theta / (4 * sigmax2) + sin_2theta / (4 * sigmay2) # Note: Wikipedia uses 2c for the cross term

        # Calculate the exponent term: -(a*dra^2 + b*ddec^2 + 2*c*dra*ddec)
        # The original code seems to have a slightly different formula structure. Let's match it:
        # q2 = fxx * dra^2 + fyy * ddec^2 + fxy * dra*ddec
        # where exp(-0.5 * q2) is the target.
        # Comparing coefficients: fxx = 2a, fyy = 2b, fxy = 4c

        fxx = cos2_theta / sigmax2 + sin2_theta / sigmay2
        fyy = sin2_theta / sigmax2 + cos2_theta / sigmay2
        fxy = sin_2theta * (1 / sigmay2 - 1 / sigmax2) # Matches original code: sin(2*theta_calc) * (1/sigmax2 - 1/sigmay2) = -sin(2*theta) * (1/sigmax2 - 1/sigmay2)

        q2 = fxx * dra**2 + fyy * ddec**2 + fxy * dra * ddec

        # Calculate the flux density
        vs = factor * anp.exp(-0.5 * q2)

        # The normalization factor used (1 / (2 * pi * sigma1 * sigma2)) assumes integration over a flat plane (dx dy).
        # For integration over the sphere (dOmega = cos(dec) dra ddec), the normalization might need adjustment,
        # especially for large ellipses. However, for small sources, this is often a sufficient approximation.

        return vs


class disk(base_special):
    """
    Represents a uniform disk spatial distribution.

    Attributes:
        ra0 (base_variable.variable): Right Ascension of the disk center (degrees).
        dec0 (base_variable.variable): Declination of the disk center (degrees).
        dr (base_variable.variable): Radius of the disk (degrees). Only the absolute value is used.
    """
    def __init__(self, ra0=None, dec0=None, dr=None, *args, **kw) -> None:
        """
        Initialize the disk model.

        Args:
            ra0 (base_variable.variable, optional): Center RA (degrees). Defaults to Variable(83.63).
            dec0 (base_variable.variable, optional): Center Dec (degrees). Defaults to Variable(22.02).
            dr (base_variable.variable, optional): Disk radius (degrees). Defaults to Variable(0.5).
            *args: Additional positional arguments for the base class.
            **kw: Additional keyword arguments for the base class.
        """
        # Default parameter initialization
        if ra0 is None:
            ra0 = base_variable.variable("ra0", 83.63, None, -180, 360)
        if dec0 is None:
            dec0 = base_variable.variable("dec0", 22.02, None, -40, 90)
        if dr is None:
            dr = base_variable.variable("dr", 0.5, None, -10, 10) # Default radius 0.5 degrees

        super().__init__(ra0, dec0, dr, *args, **kw)

        self._name = "disk" # Note: Original code had ("disk",) - likely a typo

    def get_center(self):
        """
        Get the center coordinates of the disk.

        Returns:
            tuple[float, float]: (ra0, dec0) in radians.
        """
        ra0, dec0, _ = self._vas.get_output() # Ignore dr
        # Ensure values are floats
        if not isinstance(ra0, (int, float)):
            ra0 = ra0.item()
            dec0 = dec0.item()
        # Convert degrees to radians
        ra0, dec0 = map(np.deg2rad, [ra0, dec0])
        return ra0, dec0

    # def is_source_region(self, ras, decs):
    #     """
    #     Check if given coordinates are within the disk radius.

    #     Args:
    #         ras (NDArray): Right Ascension coordinates (in radians).
    #         decs (NDArray): Declination coordinates (in radians).

    #     Returns:
    #         NDArray[bool]: Boolean array indicating if points are inside the disk.
    #     """
    #     ra0, dec0, dr = self._vas.get_output() # Get parameters
    #     # Convert degrees to radians
    #     ra0 = ra0 / 180 * math.pi
    #     dec0 = dec0 / 180 * math.pi
    #     dr = dr / 180 * math.pi

    #     # Use absolute value of radius
    #     dr = anp.abs(dr)

    #     # Calculate angular distance from the center
    #     drs = util.umath.distance(ras, decs, ra0, dec0)

    #     # Return True if distance is less than the radius
    #     return drs < dr

    def flux(self, ras=None, decs=None, **kw):
        """
        Calculate the normalized flux density for the uniform disk.

        Flux density is 1 / solid_angle inside the disk and 0 outside.
        Solid angle of a spherical cap: 2 * pi * (1 - cos(radius)).
        For small angles (radius << 1 rad), solid_angle ≈ pi * radius^2.

        Args:
            ras (NDArray): Right Ascension coordinates (in radians).
            decs (NDArray): Declination coordinates (in radians).
            **kw: Additional keyword arguments (ignored).

        Returns:
            NDArray: Normalized flux density array.
        """
        ra0, dec0, dr = self._vas.get_output() # Get parameters
        # Convert degrees to radians
        ra0 = ra0 / 180 * math.pi
        dec0 = dec0 / 180 * math.pi
        dr = dr / 180 * math.pi

        # Use absolute value of radius
        dr = anp.abs(dr)

        # Calculate angular distance from the center
        drs = util.umath.distance(ras, decs, ra0, dec0)

        # Calculate the solid angle of the disk (using small angle approximation)
        # solid_angle = 2 * math.pi * (1 - anp.cos(dr)) # More accurate formula
        solid_angle_approx = math.pi * dr**2 # Small angle approximation used in original code

        # Avoid division by zero if radius is zero
        if solid_angle_approx <= 0:
            logger.warning(f"Disk radius is non-positive ({dr=}). Returning zero flux.")
            return anp.zeros_like(ras)

        flux_density = 1 / solid_angle_approx

        # Initialize result array
        if autoray.infer_backend(ras) == "torch":
            if not HAS_TORCH:
                raise ImportError("torch is required for this functionality")
            result = torch.zeros_like(ras) # Initialize with zeros
        else:
            result = anp.zeros_like(ras) # Initialize with zeros

        # Select points inside the disk
        sel = drs < dr

        # Assign constant flux density inside the disk
        # Ensure flux_density is compatible with the array backend
        if isinstance(result, torch.Tensor):
            result[sel] = torch.tensor(flux_density, device=result.device, dtype=result.dtype)
        else:
            result[sel] = flux_density

        return result


class template(base, ABC):
    """
    Abstract base class for spatial models defined by a template map (histogram).

    Subclasses must implement the loading and processing of the template data.
    Provides a generic `flux` method that uses an interpolation function (`_fun`)
    derived from the template histogram. Handles backend conversion (e.g., numpy to torch).

    Attributes:
        backend (str): The preferred computation backend ('numpy', 'torch').
        device (str): The device for torch tensors ('cpu', 'cuda').
        _fun (callable): Interpolation function created from the histogram.
    """
    @abstractmethod
    def _load(self):
        """Abstract method to load and prepare the template histogram."""
        raise NotImplementedError

    def flux(self, ras, decs):
        """
        Calculate flux density based on the interpolated template map.

        Ensures the template is loaded and performs interpolation using `self._fun`.
        Handles input/output array backend conversions if necessary.

        Args:
            ras (NDArray): Right Ascension coordinates (in radians).
            decs (NDArray): Declination coordinates (in radians).

        Returns:
            NDArray: Interpolated flux density array.
        """
        # Ensure the template data and interpolation function are loaded
        self._load()

        # Store original backend and potentially convert input arrays
        backend_orig = autoray.infer_backend(ras)
        if backend_orig != self.backend:
            if self.backend == "torch":
                if not HAS_TORCH:
                    raise ImportError("torch is not available. Please install with: pip install uwr[accelerated]")
                try:
                    ras_in = torch.as_tensor(ras, device=self.device)
                    decs_in = torch.as_tensor(decs, device=self.device)
                except Exception as e:
                    logger.error(f"Failed to convert input to torch tensor on {self.device}: {e}")
                    raise
            else:
                # If target backend is numpy, assume input is numpy-compatible
                # or conversion happens implicitly later.
                ras_in = ras
                decs_in = decs
                # logger.warning(f"Template backend is {self.backend}, but input is {backend_orig}. Conversion not implemented for this case.")
                # return NotImplemented # Or attempt conversion if possible
        else:
            ras_in = ras
            decs_in = decs

        # Perform interpolation using the loaded function
        vs = self._fun(ras_in, decs_in)

        # Convert result back to the original backend if necessary
        if backend_orig != self.backend:
            if backend_orig == "numpy":
                try:
                    vs_out = autoray.to_numpy(vs)
                except Exception as e:
                    logger.error(f"Failed to convert result back to numpy: {e}")
                    # Decide on fallback: return torch tensor, raise error, or return zeros?
                    # Returning the tensor as is might be the least surprising option.
                    vs_out = vs
            else:
                # If original backend was not numpy (e.g., cupy), conversion might fail or be complex.
                # Returning the tensor in the template's backend format.
                vs_out = vs
                # logger.warning(f"Input backend was {backend_orig}, template backend is {self.backend}. Returning result in {self.backend} format.")
                # return NotImplemented
        else:
            vs_out = vs

        return vs_out


class template_customize(template):
    """
    A template model initialized directly from a histogram object.

    Attributes:
        _fun (callable): Interpolation function created from the provided histogram.
    """
    def __init__(self, hist, **kw):
        """
        Initialize the custom template model.

        Args:
            hist (tuple): A tuple containing (h2d_density, edge_ra, edge_dec),
                          where h2d_density is the 2D histogram array, and
                          edge_ra, edge_dec are the bin edges in radians.
            **kw: Additional keyword arguments passed to the base `template` class
                  (e.g., backend, device).
        """
        h2d_density, edge_ra, edge_dec = hist

        # Create the interpolation function directly from the input histogram data
        self._fun = util.fun.fun_hnd(h2d_density, [edge_ra, edge_dec])

        # Set default backend/device if not provided
        kw.setdefault("backend", autoray.infer_backend(h2d_density))
        if kw["backend"] == "torch":
            kw.setdefault("device", h2d_density.device)
        else:
            kw.setdefault("device", None)

        super().__init__(**kw)
        self._name = "template_customize" # Identify the model type

    def _load(self):
        """Load method is not needed as the function is created in __init__."""
        if not hasattr(self, "_fun") or self._fun is None:
            raise RuntimeError("Custom template interpolation function not initialized.")
        # No operation needed here, _fun is set during initialization.
        pass

    def __repr__(self):
        return f"<{self.__class__.__name__} backend={self.backend}>"


class template_special(template):
    """
    A template model loaded from a ROOT file containing a TH2 histogram.

    Handles reading the histogram, extracting relevant slices, normalizing it
    to represent a probability density over solid angle (integral dOmega = 1),
    and creating the interpolation function.

    Attributes:
        infile (str): Path to the ROOT file and histogram (e.g., 'path/to/file.root:hist_name').
        backend (str): Preferred backend ('torch' or 'numpy').
        device (str): Device for torch tensors ('cpu' or 'cuda').
        _fun (callable): Interpolation function created from the loaded histogram.
    """
    def __init__(self, **kw) -> None:
        """
        Initialize the template model from a file.

        Args:
            **kw: Keyword arguments including:
                infile (str): Path to the ROOT file and histogram name.
                backend (str, optional): Computation backend. Defaults to 'torch'.
                device (str, optional): Torch device. Defaults to 'cuda' if available, else 'cpu'.
        """
        # Set default values for keyword arguments
        kw.setdefault("infile", None)
        kw.setdefault("backend", "torch")
        kw.setdefault("device", "cuda" if torch.cuda.is_available() else "cpu")

        super().__init__(**kw)
        self._fun = None # Initialize interpolation function as None, loaded lazily
        self._name = "template_special"

        if self.infile is None:
            raise ValueError("`infile` must be specified for template_special.")

    def _load_hist(self):
        """
        Loads the 2D histogram from the specified ROOT file, processes, and normalizes it.

        Steps:
        1. Reads TH2 values and bin edges from the ROOT file using uproot.
        2. Converts bin edges (degrees) to radians.
        3. Finds the minimal slice containing non-zero bins to reduce memory/computation.
        4. Extracts the relevant sub-histogram and edges.
        5. Calculates the solid angle (dOmega) for each bin.
        6. Normalizes the histogram density such that its integral over solid angle is 1.
           (Density = bin_value / integral(bin_value * dOmega)).
        7. Converts arrays to the specified backend (torch or numpy).

        Returns:
            tuple: (h2d_density, edge_ra, edge_dec)
                   Normalized density array and corresponding bin edges in radians,
                   potentially converted to the target backend (e.g., torch tensors).
        """
        if not os.path.exists(self.infile.split(':')[0]):
            raise FileNotFoundError(f"Template file not found: {self.infile}")

        try:
            obj = uproot.open(self.infile) # Open ROOT file and get histogram object
            # Assuming the object name specified after ':' is the histogram
            # If no name is specified, uproot might try to guess or take the first object.
            # It's safer to access by name if the file structure is known.
            # hist_name = self.infile.split(':')[1]
            # h_obj = obj[hist_name]
            # For simplicity, assuming obj behaves like the histogram directly as in original code
            h_obj = obj
            h2d = h_obj.values() # Get bin contents
            edge_ra_deg = h_obj.axis(0).edges() # Get RA bin edges (degrees)
            edge_dec_deg = h_obj.axis(1).edges() # Get Dec bin edges (degrees)
        except Exception as e:
            raise IOError(f"Failed to read histogram from ROOT file {self.infile}: {e}")

        # Convert edges from degrees to radians
        edge_ra = np.deg2rad(edge_ra_deg)
        edge_dec = np.deg2rad(edge_dec_deg)

        # Find the minimal slice containing non-zero data
        slice_ra, slice_dec = util.umath.nonzero_slice(h2d)
        if slice_ra.start is None or slice_dec.start is None:
            logger.warning(f"Template histogram in {self.infile} appears to be empty or all zeros.")
            # Return empty arrays or handle appropriately
            # For now, let's create minimal valid arrays for the interpolation function
            empty_hist = np.zeros((1, 1), dtype=h2d.dtype)
            empty_ra_edges = np.array([edge_ra[0], edge_ra[1]]) if len(edge_ra) > 1 else np.array([0, 0.1])
            empty_dec_edges = np.array([edge_dec[0], edge_dec[1]]) if len(edge_dec) > 1 else np.array([0, 0.1])
            h2d_sliced = empty_hist
            edge_ra_sliced = empty_ra_edges
            edge_dec_sliced = empty_dec_edges
        else:
            # Slice the histogram and edges
            h2d_sliced = copy.deepcopy(h2d[slice_ra, slice_dec])
            i0_ra, i1_ra = slice_ra.start, slice_ra.stop
            i0_dec, i1_dec = slice_dec.start, slice_dec.stop
            edge_ra_sliced = copy.deepcopy(edge_ra[i0_ra : i1_ra + 1])
            edge_dec_sliced = copy.deepcopy(edge_dec[i0_dec : i1_dec + 1])

        # Calculate bin widths and centers (in radians)
        width_ra = anp.diff(edge_ra_sliced)
        width_dec = anp.diff(edge_dec_sliced)
        decs_center = (edge_dec_sliced[:-1] + edge_dec_sliced[1:]) / 2

        # Calculate solid angle dOmega = dra * ddec * cos(dec) for each bin
        # Use broadcasting: width_ra[:, None] * width_dec[None, :] * cos(decs_center[None, :])
        dOmega = width_ra[:, None] * width_dec[None, :] * anp.cos(decs_center[None, :])

        # Calculate the normalization integral: sum(bin_value * dOmega)
        value_int = (h2d_sliced * dOmega).sum()

        # Normalize the histogram to represent density (integral = 1)
        if value_int <= 0:
            logger.warning(f"Template integral is non-positive ({value_int=}). Normalization failed. Returning zero density.")
            h2d_density = anp.zeros_like(h2d_sliced)
        else:
            h2d_density = h2d_sliced / value_int

        # Convert to the target backend if needed
        if self.backend == "torch":
            if not HAS_TORCH:
                raise ImportError("torch is not available. Please install with: pip install uwr[accelerated]")
            try:
                h2d_density_out = torch.as_tensor(h2d_density, device=self.device)
                edge_ra_out = torch.as_tensor(edge_ra_sliced, device=self.device)
                edge_dec_out = torch.as_tensor(edge_dec_sliced, device=self.device)
            except Exception as e:
                logger.error(f"Failed to convert template arrays to torch on {self.device}: {e}")
                raise # Re-raise the error
        else: # Assume numpy backend otherwise
            h2d_density_out = anp.asarray(h2d_density)
            edge_ra_out = anp.asarray(edge_ra_sliced)
            edge_dec_out = anp.asarray(edge_dec_sliced)

        return h2d_density_out, edge_ra_out, edge_dec_out

    def _load(self):
        """
        Loads the histogram data and creates the interpolation function if not already done.
        This is called lazily by the `flux` method.
        """
        if self._fun is not None: # Check if already loaded
            return
        logger.debug(f"Loading template histogram from: {self.infile}")
        h2d_density, edge_ra, edge_dec = self._load_hist()
        self._fun = util.fun.fun_hnd(h2d_density, [edge_ra, edge_dec])
        logger.debug(f"Template histogram loaded and interpolation function created.")

    # flux method is inherited from the base `template` class

    def __repr__(self):
        return f"{self.__class__.__name__}(infile='{self.infile}', backend='{self.backend}')"


class dust(template_special):
    """
    A specific template model for Galactic diffuse emission (dust) based on a
    predefined Fermi-LAT model file.

    Inherits from `template_special` and hardcodes the input file path.
    """
    def __init__(self,**kw) -> None:
        """
        Initialize the dust template model.

        Args:
            **kw: Keyword arguments passed to `template_special` (e.g., backend, device).
                  The `infile` argument is overridden.
        """
        # Hardcoded path to the standard dust template file within the package
        infile = os.path.join(
            os.path.dirname(__file__), # Directory of the current file (space.py)
            "template_lib/gll_dust_process_Eqm.root:hTemp_ana",
        )
        # # Ensure the hardcoded infile is used, potentially overriding user input
        # if "infile" in kw and kw["infile"] != infile:
        #     logger.warning(f"Overriding provided infile '{kw['infile']}' with standard dust template '{infile}'")
        kw["infile"] = infile

        super().__init__(**kw)
        self._name = "dust" # Specific name for this model

    # __repr__ is inherited but will show the hardcoded infile
    # _load, _load_hist, flux are inherited




class dust_local(dust):
    """
    A dust template model where emission within a specified radius around a
    central point is masked (set to zero).

    Useful for modeling diffuse emission while excluding a central source region.

    Attributes:
        ra0 (float): Right Ascension of the exclusion region center (radians).
        dec0 (float): Declination of the exclusion region center (radians).
        radius (float): Radius of the exclusion region (radians).
    """
    def __init__(self, *, ra0, dec0, radius, **kw) -> None:
        """
        Initialize the local dust model with an exclusion region.

        Args:
            ra0 (float): Center RA of exclusion zone (degrees).
            dec0 (float): Center Dec of exclusion zone (degrees).
            radius (float): Radius of exclusion zone (degrees).
            **kw: Additional keyword arguments passed to the base `dust` class.
        """
        # Store exclusion parameters (convert degrees to radians)
        self.ra0 = np.deg2rad(ra0)
        self.dec0 = np.deg2rad(dec0)
        self.radius = np.deg2rad(radius)

        super().__init__(**kw) # Initialize the base dust model
        self._name = "dust_local"
        self._fun = None # Reset fun, needs recalculation with mask

    def _load(self):
        """
        Loads the base dust histogram, applies the exclusion mask, renormalizes,
        and creates the interpolation function.
        """
        if self._fun is not None: # Check if already loaded
            return

        logger.debug(f"Loading local dust template from: {self.infile} with exclusion zone.")
        # 1. Load the original, normalized histogram density and edges from the base class
        h2d_density_base, edge_ra, edge_dec = self._load_hist() # This loads the full, normalized map

        # 2. Calculate bin centers
        ras_center = (edge_ra[:-1] + edge_ra[1:]) / 2
        decs_center = (edge_dec[:-1] + edge_dec[1:]) / 2

        # 3. Calculate distance of each bin center from the exclusion center
        # Need to handle backend (torch/numpy) for distance calculation
        backend = autoray.infer_backend(h2d_density_base)
        if backend == "torch":
            # Ensure ra0, dec0, radius are tensors on the correct device
            dev = h2d_density_base.device
            ra0_t = torch.tensor(self.ra0, device=dev)
            dec0_t = torch.tensor(self.dec0, device=dev)
            radius_t = torch.tensor(self.radius, device=dev)
            # Calculate distance on the device
            drs = util.umath.distance(ras_center[:, None], decs_center[None, :], ra0_t, dec0_t)
            sel_exclude = drs < radius_t # Mask condition
        else: # Assume numpy
            drs = util.umath.distance(ras_center[:, None], decs_center[None, :], self.ra0, self.dec0)
            sel_exclude = drs < self.radius # Mask condition

        # 4. Apply the mask: Set density to zero inside the exclusion radius
        h2d_density_masked = copy.deepcopy(h2d_density_base) # Start with the base density
        h2d_density_masked[sel_exclude] = 0

        # 5. Recalculate the normalization integral for the masked map
        width_ra = anp.diff(edge_ra)
        width_dec = anp.diff(edge_dec)
        # Need decs_center again, ensure correct backend
        if backend == "torch":
            decs_center_t = (edge_dec[:-1] + edge_dec[1:]) / 2
            dOmega = width_ra[:, None] * width_dec[None, :] * anp.cos(decs_center_t[None, :])
        else:
            decs_center_np = (edge_dec[:-1] + edge_dec[1:]) / 2
            dOmega = width_ra[:, None] * width_dec[None, :] * anp.cos(decs_center_np[None, :])

        value_int_masked = (h2d_density_masked * dOmega).sum()

        # 6. Renormalize the masked map
        if value_int_masked <= 0:
            logger.warning(f"Masked dust template integral is non-positive ({value_int_masked=}). Renormalization failed. Using zero density.")
            h2d_density_final = anp.zeros_like(h2d_density_masked)
        else:
            h2d_density_final = h2d_density_masked / value_int_masked

        # 7. Optional: Slice again to remove zero padding introduced by masking (might not be necessary)
        # slice_ra_new, slice_dec_new = util.umath.nonzero_slice(h2d_density_final)
        # ... (slicing logic if needed) ...
        # For now, use the potentially larger array with zeros

        # 8. Create the interpolation function with the final masked and renormalized density
        self._fun = util.fun.fun_hnd(h2d_density_final, [edge_ra, edge_dec])
        logger.debug(f"Local dust template loaded with exclusion mask applied and renormalized.")

    # flux method is inherited from the base `template` class


class dust_local_hu(dust):
    """
    A dust template model representing emission ONLY within a specified radius
    around a central point (inverse of dust_local).

    The flux density within the region is based on the original dust template,
    but the overall normalization is adjusted. The interpretation of the
    normalization parameter (f0) associated with this model might change.
    The comment suggests f0 represents flux / dOmega (intensity).

    Attributes:
        ra0 (float): Right Ascension of the region center (radians).
        dec0 (float): Declination of the region center (radians).
        radius (float): Radius of the region (radians).
    """
    def __init__(self, *, ra0, dec0, radius, **kw):
        """
        Initialize the local dust model representing emission within a region.

        Args:
            ra0 (float): Center RA of the region (degrees).
            dec0 (float): Center Dec of the region (degrees).
            radius (float): Radius of the region (degrees).
            **kw: Additional keyword arguments passed to the base `dust` class.
        """
        # Store region parameters (convert degrees to radians)
        self.ra0 = np.deg2rad(ra0)
        self.dec0 = np.deg2rad(dec0)
        self.radius = np.deg2rad(radius)

        # Pass parameters also to base class if needed by its __init__ or other methods
        # The original code puts them directly in kw, let's follow that.
        kw["ra0"] = ra0 # Pass degrees back to base? Or expect base to handle degrees? Check base class. Assuming base expects degrees if not specified.
        kw["dec0"] = dec0
        kw["radius"] = radius
        kw.setdefault("_comment", "Normalization factor f0 represents flux/dOmega [1/(TeV cm^2 s sr)]")

        super().__init__(**kw) # Initialize the base dust model
        self._name = "dust_local_hu"
        self._fun = None # Reset fun, needs recalculation with mask

    def _load(self):
        """
        Loads the base dust histogram, applies the inclusion mask (keeps only
        emission within the radius), renormalizes appropriately based on the
        commented interpretation, and creates the interpolation function.
        """
        if self._fun is not None: # Check if already loaded
            return

        logger.debug(f"Loading local_hu dust template from: {self.infile} with inclusion radius.")
        # 1. Load the original, normalized histogram density and edges
        h2d_density_base, edge_ra, edge_dec = self._load_hist() # Density integrates to 1 over dOmega

        # 2. Calculate bin centers
        ras_center = (edge_ra[:-1] + edge_ra[1:]) / 2
        decs_center = (edge_dec[:-1] + edge_dec[1:]) / 2

        # 3. Calculate distance from the region center
        backend = autoray.infer_backend(h2d_density_base)
        if backend == "torch":
            dev = h2d_density_base.device
            ra0_t = torch.tensor(self.ra0, device=dev)
            dec0_t = torch.tensor(self.dec0, device=dev)
            radius_t = torch.tensor(self.radius, device=dev)
            drs = util.umath.distance(ras_center[:, None], decs_center[None, :], ra0_t, dec0_t)
            sel_outside = drs > radius_t # Mask condition: select bins *outside* the radius
        else: # Assume numpy
            drs = util.umath.distance(ras_center[:, None], decs_center[None, :], self.ra0, self.dec0)
            sel_outside = drs > self.radius # Mask condition

        # 4. Apply the mask: Set density to zero *outside* the inclusion radius
        h2d_density_masked = copy.deepcopy(h2d_density_base)
        h2d_density_masked[sel_outside] = 0

        # 5. Optional: Slice to minimal region (might improve performance)
        slice_ra, slice_dec = util.umath.nonzero_slice(h2d_density_masked)
        if slice_ra.start is None or slice_dec.start is None:
            logger.warning(f"No dust template bins found within the specified radius ({self.radius=}).")
            # Handle empty case: create minimal empty arrays
            empty_hist = anp.zeros((1, 1), dtype=h2d_density_masked.dtype)
            empty_ra_edges = anp.array([edge_ra[0], edge_ra[1]]) if len(edge_ra) > 1 else anp.array([0, 0.1])
            empty_dec_edges = anp.array([edge_dec[0], edge_dec[1]]) if len(edge_dec) > 1 else anp.array([0, 0.1])
            if backend == "torch":
                dev = h2d_density_masked.device
                h2d_density_final = torch.as_tensor(empty_hist, device=dev)
                edge_ra_final = torch.as_tensor(empty_ra_edges, device=dev)
                edge_dec_final = torch.as_tensor(empty_dec_edges, device=dev)
            else:
                h2d_density_final = empty_hist
                edge_ra_final = empty_ra_edges
                edge_dec_final = empty_dec_edges
        else:
            # Slice the masked density and corresponding edges
            h2d_density_sliced = copy.deepcopy(h2d_density_masked[slice_ra, slice_dec])
            edge_ra_final = copy.deepcopy(edge_ra[slice_ra.start : slice_ra.stop + 1])
            edge_dec_final = copy.deepcopy(edge_dec[slice_dec.start : slice_dec.stop + 1])
            h2d_density_final = h2d_density_sliced # Use the sliced density

        # 6. Renormalization according to the comment: "make f0 means flux/dOmega"
        # The base density `h2d_density_base` already integrates to 1.
        # The masked density `h2d_density_final` (before this step) integrates to < 1.
        # If f0 is intensity (flux/dOmega), the spatial part should represent the
        # *shape* of the emission within the region, normalized such that its integral
        # over dOmega within the region equals the solid angle of the region?
        # Let's re-read the original code's logic:
        # - Calculates `value_int` = integral(masked_density * dOmega) [This is the integral of the *original* density over the *masked region*]
        # - Divides `h2d_density` (which is the masked density) by `value_int`. This makes the *masked* density integrate to 1 over the *masked region*.
        # - Calculates `solid_angle` = 2 * pi * (1 - cos(radius)).
        # - Multiplies the renormalized density by `solid_angle`.

        # Let's replicate this logic:
        width_ra = anp.diff(edge_ra_final)
        width_dec = anp.diff(edge_dec_final)
        decs_center_final = (edge_dec_final[:-1] + edge_dec_final[1:]) / 2

        if backend == "torch":
            dOmega_final = width_ra[:, None] * width_dec[None, :] * anp.cos(decs_center_final[None, :])
        else:
            dOmega_final = width_ra[:, None] * width_dec[None, :] * anp.cos(decs_center_final[None, :])

        value_int_masked = (h2d_density_final * dOmega_final).sum() # Integral of masked density over its non-zero region

        if value_int_masked <= 0:
            logger.warning(f"Masked dust template integral is non-positive ({value_int_masked=}). Using zero density.")
            # h2d_density_final remains zero if already handled above
        else:
            # Renormalize the masked density to integrate to 1 over the masked region
            h2d_density_renorm = h2d_density_final / value_int_masked

            # Calculate solid angle of the inclusion region
            solid_angle = 2 * math.pi * (1 - anp.cos(self.radius))
            logger.debug(
                f"Region radius: {self.radius / math.pi * 180:.2f} deg, Solid angle: {solid_angle:.4f} sr"
            )
            logger.debug(
                f"Normalization check: Integral of masked density * dOmega = {value_int_masked:.4f} (before final scaling)"
            )

            # Scale by solid angle
            h2d_density_final = h2d_density_renorm * solid_angle

            # Final check: integral(h2d_density_final * dOmega) should now be approx solid_angle
            final_integral = (h2d_density_final * dOmega_final).sum()
            logger.debug(f"Final check: Integral of final density * dOmega = {final_integral:.4f}")

        # 7. Create the interpolation function
        self._fun = util.fun.fun_hnd(h2d_density_final, [edge_ra_final, edge_dec_final])
        logger.debug(f"Local_hu dust template loaded with inclusion mask applied and scaled.")

    def flux(self, ras, decs):
        """
        Calculate flux density using the loaded and processed local dust template.

        Overrides the base implementation only to ensure the correct _load method is called.
        The actual calculation logic is handled by the `template.flux` method.

        Args:
            ras (NDArray): Right Ascension coordinates (in radians).
            decs (NDArray): Declination coordinates (in radians).

        Returns:
            NDArray: Interpolated flux density array.
        """
        # Ensure our specific _load method (which applies the mask) is called
        self._load()
        # Call the flux calculation method from the parent `template` class
        return super(template_special, self).flux(ras, decs) # Call template.flux explicitly


# List of models intended for export
__all__ = ["point", "gaus", "ellipse", "disk", "template", "template_customize", "template_special", "dust", "dust_local", "dust_local_hu", "const_space"]
