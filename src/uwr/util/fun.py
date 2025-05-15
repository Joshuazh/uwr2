"""
Function handling utilities for astronomical data processing.

This module provides classes for handling functions over discrete and continuous domains,
particularly for point spread functions (PSFs) and spatial convolutions used in
astronomical data analysis.
"""

from autoray import numpy as anp
import autoray
import math
import copy
import numpy as np
import lazy_loader

from . import umath


class fun_hnd(object):
    """
    Function handler for multi-dimensional interpolation and lookup.
    
    This class provides a way to handle functions defined over discrete or continuous
    domains, supporting both direct lookup for discrete domains and interpolation
    for continuous domains.
    
    Attributes:
        _edges: List of edge arrays for each dimension
        _hnd: The function values array
        _dim: Number of dimensions
        _discrete: List of booleans indicating whether each dimension is discrete
    """
    
    def __init__(self, hnd, edges, discrete=None):
        """
        Initialize a function handler.
        
        Args:
            hnd: Array of function values
            edges: List of arrays defining the domain edges for each dimension
            discrete: List of booleans indicating whether each dimension is discrete.
                     If None, all dimensions are assumed to be continuous.
            
        Raises:
            AssertionError: If the shape of hnd doesn't match the number of edges,
                           or if discrete values are not unique.
        """

        assert len(hnd.shape) == len(edges), "shape of hnd must be equal to len(edges)"

        if discrete is None:
            discrete = [False] * len(edges)

        self._discrete = discrete

        _edges = []
        _hnd = hnd
        for i, edge_ in enumerate(edges):
            backend = autoray.infer_backend(edge_)

            if self._discrete[i]:
                # For discrete dimensions, create a lookup table
                assert anp.unique(edge_).shape[0] == edge_.shape[0], (
                    "discrete values must be unique"
                )
                index_max = anp.max(edge_).item()
                if backend == "torch":
                    if not HAS_TORCH:
                        raise ImportError("torch is not available. Please install with: pip install uwr[accelerated]")

                    ibin = torch.full(
                        size=(index_max + 1,),
                        fill_value=-10000,
                        dtype=int,
                        device=edge_.device,
                    )
                    ibin[edge_] = anp.arange(
                        len(edge_), like=edge_, device=edge_.device
                    )
                else:
                    ibin = anp.full(
                        shape=(index_max + 1,), fill_value=-10000, dtype=int, like=edge_
                    )
                    ibin[edge_] = anp.arange(len(edge_), like=edge_)
                _edges.append(ibin)
            else:
                # For continuous dimensions, pad the array with zeros and extend edges
                shape_temp = list(_hnd.shape)
                shape_temp[i] = 1
                temp = anp.zeros(shape=shape_temp, like=hnd)
                _hnd = anp.concatenate([temp, _hnd, temp], axis=i)

                if backend == "torch":
                    edge = anp.concatenate(
                        [
                            anp.array([-math.inf], device=edge_.device, like=edge_),
                            edge_,
                            anp.array([math.inf], device=edge_.device, like=edge_),
                        ]
                    )
                else:
                    edge = anp.concatenate(
                        [
                            anp.array([-math.inf], like=edge_),
                            edge_,
                            anp.array([math.inf], like=edge_),
                        ]
                    )
                _edges.append(edge)

        self._edges = _edges
        self._hnd = _hnd
        self._dim = len(self._edges)

    def __call__(self, *xs):
        """
        Evaluate the function at the given coordinates.
        
        For discrete dimensions, performs a direct lookup.
        For continuous dimensions, finds the appropriate bin using binary search.
        
        Args:
            *xs: Coordinate arrays, one for each dimension
            
        Returns:
            Function values at the specified coordinates
        """
        index = []
        for i in range(self._dim):
            if self._discrete[i]:
                index.append(self._edges[i][xs[i]])
            else:
                index.append(anp.searchsorted(self._edges[i], xs[i]) - 1)
        index = tuple(index)
        return self._hnd[index]


class fun_psf_wcda(object):
    """
    Point Spread Function (PSF) for the Water Cherenkov Detector Array (WCDA).
    
    This class implements a double-Gaussian PSF model for the WCDA detector,
    which is part of the LHAASO observatory. The PSF describes how a point source
    appears in the detector due to instrumental effects and physical processes.
    
    Attributes:
        _volume: Integration volume factor
        _zs: Weights for the two Gaussian components
        _sigmas: Standard deviations for the two Gaussian components
        _sigmas2: Squared standard deviations
        _factor: Pre-computed factors for efficiency
    """
    
    def __init__(self, sigmas, zs, volume):
        r"""
        Initialize the WCDA PSF model.
        
        Args:
            sigmas: Array of standard deviations, shape (nergest, 2) where each row
                   contains (sigmamax, sigmamin) for an energy bin
            zs: Array of weights, either shape (nergest) or (nergest, 2)
                If shape is (nergest), the second component weight is computed as 1-zs
            volume: Integration volume factor (dra * ddec)
            
        Notes:
            The PSF is normalized such that:
            \frac{d N}{d dra d ddec cos(ddec) } * ( d ra * d dec * cos(dec) )
            so: N = \int output d dra d ddec = \int output d ra_s d dec_s
            
        Raises:
            AssertionError: If zs contains values outside the range [0, 1]
        """

        if zs.shape != sigmas.shape:
            zs = anp.stack([zs, 1 - zs], axis=-1)
        assert (zs >= 0).all() and (zs <= 1).all(), f"zs must be in range (0, 1), {zs}"

        self._volume = volume
        self._zs = zs
        self._sigmas = sigmas

        self._sigmas2 = sigmas**2
        self._factor = 1 / (2 * math.pi * self._sigmas2) * self._zs * self._volume

    def get_sigma_max(self, iergests, dec0):
        """
        Get the maximum sigma value for the given energy bin.
        
        Args:
            iergests: Energy bin index
            dec0: Declination in radians (not used in this implementation)
            
        Returns:
            float: Maximum sigma value
        """
        return self._sigmas[iergests, :].max().item()

    def __call__(self, ras, decs, dras, ddecs, iergest):
        """
        Evaluate the PSF at the given coordinates.
        
        This method computes the PSF value for a point source observed at
        coordinates (ras, decs) with offsets (dras, ddecs) for a specific
        energy bin (iergest).
        
        Args:
            ras: Right ascension of the observed position in radians
            decs: Declination of the observed position in radians
            dras: Right ascension offset from the source in radians
            ddecs: Declination offset from the source in radians
            iergest: Energy bin index
            
        Returns:
            Array of PSF values
        """
        if not isinstance(iergest, int):
            iergest = iergest.item()

        decs_s = decs - ddecs

        # Calculate angular distance using the Haversine formula
        temp1 = anp.sin(ddecs / 2) ** 2
        temp2 = anp.sin(dras / 2) ** 2
        drs = 2 * anp.arcsin(anp.sqrt(temp1 + anp.cos(decs) * anp.cos(decs_s) * temp2))

        # Apply double Gaussian model
        vs = self._factor[iergest, 0] * anp.exp(
            -(drs**2) / (2 * self._sigmas2[iergest, 0])
        )
        vs += self._factor[iergest, 1] * anp.exp(
            -(drs**2) / (2 * self._sigmas2[iergest, 1])
        )

        # Apply declination correction factor
        vs *= anp.cos(decs)
        return vs


class fun_psf_km2a(object):
    def __init__(self, sigmas, iergest, edge_dec, volume):
        r"""
        sigmaxs: NDArray, shape: (nergest,ndec)
        volume: dra * ddec
        output: \frac{d N}{d dra d ddec cos(ddec) } * (dra * ddec * cos(dec) )
        so: N= \int output d dra d ddec = \int output d ra_s d dec_s
        """

        sigmas2 = sigmas**2
        factor = 1 / (2 * math.pi * sigmas2) * volume

        self._sigmas = sigmas
        self._iergest = iergest
        self._edge_dec = edge_dec
        self._volume = volume

        self._sigmas2 = sigmas2

        self._fun_sigma2 = fun_hnd(
            sigmas2, edges=[iergest, edge_dec], discrete=[True, False]
        )
        self._fun_factor = fun_hnd(
            factor, edges=[iergest, edge_dec], discrete=[True, False]
        )

    def get_sigma_max(self, iergests, dec0):
        decs = anp.full_like(iergests, fill_value=dec0, like=iergests)
        sigma2 = self._fun_sigma2(iergests, decs)
        return anp.sqrt(anp.max(sigma2)).item()

    def __call__(self, ras, decs, dras, ddecs, iergest):
        if not isinstance(iergest, int):
            # assert iergest.size==1,"iergest must be a scalar"
            iergest = iergest.item()

        sigma2 = self._fun_sigma2(iergest, decs)
        factor = self._fun_factor(iergest, decs)

        decs_s = decs - ddecs
        drs = 2 * anp.arcsin(
            anp.sqrt(
                anp.sin(ddecs / 2) ** 2
                + anp.cos(decs) * anp.cos(decs_s) * anp.sin(dras / 2) ** 2
            )
        )

        vs = factor * anp.exp(-(drs**2) / (2 * sigma2))
        vs *= anp.cos(decs)

        return vs


class space_convolution(object):
    def __init__(self, fun_psf):
        self._fun_psf = copy.deepcopy(fun_psf)

        if isinstance(self._fun_psf, fun_psf_wcda):
            self._detector = "wcda"

            self._sigmas2 = self._fun_psf._sigmas2
            self._zs = self._fun_psf._zs
            self._volume = self._fun_psf._volume

        elif isinstance(self._fun_psf, fun_psf_km2a):
            self._detector = "km2a"

            self._sigmas2 = self._fun_psf._sigmas2
            self._volume = self._fun_psf._volume
            self._edge_dec = self._fun_psf._edge_dec

        else:
            raise ValueError(
                f"fun_psf must be fun_psf_wcda or fun_psf_km2a, but got {type(fun_psf)}"
            )

    def convolve_point(self, ras, decs, iergest, ra0, dec0):
        if not isinstance(iergest, int):
            iergest = iergest.item()

        if self._detector == "wcda":
            sigmas2 = self._sigmas2[iergest, :]
            zs = self._zs[iergest, :]
            volume = self._volume
            factor = 1 / (2 * math.pi * sigmas2) * zs * volume

            drs = umath.distance(ras, decs, ra0, dec0)
            # dra=ras-ra0
            # ddec=decs-dec0
            # drs=2*anp.arcsin(anp.sqrt(anp.sin(ddec/2)**2+anp.cos(decs)*anp.cos(dec0)*anp.sin(dra/2)**2))
            drs2 = drs**2

            vs = factor[0] * anp.exp(-drs2 / (2 * sigmas2[0]))
            vs += factor[1] * anp.exp(-drs2 / (2 * sigmas2[1]))
            vs *= anp.cos(decs)
            return vs
        elif self._detector == "km2a":
            sigmas2 = self._fun_psf._fun_sigma2(iergest, decs)
            volume = self._volume
            factor = 1 / (2 * math.pi * sigmas2) * volume

            drs = umath.distance(ras, decs, ra0, dec0)
            # dras=ras-ra0
            # ddecs=decs-dec0
            # drs=2*anp.arcsin(anp.sqrt(anp.sin(ddecs/2)**2+anp.cos(ddecs)*anp.cos(dec0)*anp.sin(dras/2)**2))
            drs2 = drs**2

            vs = factor * anp.exp(-drs2 / (2 * sigmas2))
            vs *= anp.cos(decs)
            return vs

    def convolve_gaus(self, ras, decs, iergest, ra0, dec0, sigma):
        if not isinstance(iergest, int):
            iergest = iergest.item()

        if self._detector == "wcda":
            sigmas2 = self._sigmas2[iergest, :] + sigma**2
            zs = self._zs[iergest, :]
            volume = self._volume
            factor = 1 / (2 * math.pi * sigmas2) * zs * volume

            drs = umath.distance(ras, decs, ra0, dec0)

            # dra=ras-ra0
            # ddec=decs-dec0
            # drs=2*anp.arcsin(anp.sqrt(anp.sin(ddec/2)**2+anp.cos(decs)*anp.cos(dec0)*anp.sin(dra/2)**2))
            drs2 = drs**2

            vs = factor[0] * anp.exp(-drs2 / (2 * sigmas2[0]))
            vs += factor[1] * anp.exp(-drs2 / (2 * sigmas2[1]))
            vs *= anp.cos(decs)
            return vs
        elif self._detector == "km2a":
            sigmas2 = self._fun_psf._fun_sigma2(iergest, decs) + sigma**2
            volume = self._volume
            factor = 1 / (2 * math.pi * sigmas2) * volume

            drs = umath.distance(ras, decs, ra0, dec0)

            # dras=ras-ra0
            # ddecs=decs-dec0
            # drs=2*anp.arcsin(anp.sqrt(anp.sin(ddecs/2)**2+anp.cos(ddecs)*anp.cos(dec0)*anp.sin(dras/2)**2))
            drs2 = drs**2

            vs = factor * anp.exp(-drs2 / (2 * sigmas2))
            vs *= anp.cos(decs)
            return vs

    def convolve_ellipse(self, ras, decs, iergest, ra0, dec0, sigmax, sigmay, theta):
        theta = -theta
        if not isinstance(iergest, int):
            iergest = iergest.item()

        if self._detector == "wcda":
            sigmas2 = self._sigmas2[iergest, :]
            zs = self._zs[iergest, :]
            volume = self._volume

            ndim_space = len(np.broadcast_shapes(ras.shape, decs.shape))
            # ndim_sigma=len(sigmas2.shape)
            sigmas2 = sigmas2[(...,) + (None,) * ndim_space]
            zs = zs[(...,) + (None,) * ndim_space]
            ras = ras[(None,) + (...,)]
            decs = decs[(None,) + (...,)]

            sigmax2 = sigmas2 + sigmax**2
            sigmay2 = sigmas2 + sigmay**2

            factor = 1 / (2 * math.pi * anp.sqrt(sigmax2 * sigmay2)) * zs * volume

            dra = ras - ra0
            ddec = decs - dec0

            dra2 = dra**2
            ddec2 = ddec**2
            draddec = dra * ddec

            # (simgax^2 Cos[theta]^2 + sigmay^2 Sin[theta]^2) xx^2
            # (simgay^2 Cos[theta]^2 + sigmax^2 Sin[theta]^2) yy^2
            fxx = 1 / sigmax2 * anp.cos(theta) ** 2 + 1 / sigmay2 * anp.sin(theta) ** 2
            fyy = 1 / sigmay2 * anp.cos(theta) ** 2 + 1 / sigmax2 * anp.sin(theta) ** 2
            fxy = anp.sin(2 * theta) * (1 / sigmay2 - 1 / sigmax2)

            q2 = fxx * dra2 + fyy * ddec2 + fxy * draddec
            vs = anp.exp(-0.5 * q2) * factor
            vs = anp.sum(vs, axis=0) * anp.cos(decs[0, ...])
            return vs

        elif self._detector == "km2a":
            sigmas2 = self._fun_psf._fun_sigma2(iergest, decs)
            volume = self._volume
            # factor=1/(2*math.pi*sigmas2)*volume

            # sigmas2=self._sigmas2[iergest,:]
            # zs=self._zs[iergest,:]
            # volume=self._volume

            sigmax2 = sigmas2 + sigmax**2
            sigmay2 = sigmas2 + sigmay**2

            factor = 1 / (2 * math.pi * anp.sqrt(sigmax2 * sigmay2)) * volume
            # factor=1/(2*math.pi*anp.sqrt(sigmax2*sigmay2))*zs*volume

            dra = ras - ra0
            ddec = decs - dec0

            dra2 = dra**2
            ddec2 = ddec**2
            draddec = dra * ddec

            # (simgax^2 Cos[theta]^2 + sigmay^2 Sin[theta]^2) xx^2
            # (simgay^2 Cos[theta]^2 + sigmax^2 Sin[theta]^2) yy^2
            fxx = 1 / sigmax2 * anp.cos(theta) ** 2 + 1 / sigmay2 * anp.sin(theta) ** 2
            fyy = 1 / sigmay2 * anp.cos(theta) ** 2 + 1 / sigmax2 * anp.sin(theta) ** 2
            fxy = anp.sin(2 * theta) * (1 / sigmay2 - 1 / sigmax2)

            q2 = fxx * dra2 + fyy * ddec2 + fxy * draddec
            vs = anp.exp(-0.5 * q2) * (factor * anp.cos(decs))

            return vs
