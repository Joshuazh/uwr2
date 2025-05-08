"""
Geographic and astronomical coordinate utility functions.

This module provides functions for working with astronomical coordinates,
particularly for creating histograms of sky coordinates (RA/Dec) and
handling angle wrapping in spherical coordinate systems.
"""

import math
from autoray import numpy as anp
# import numexpr as ne

import logging

logger = logging.getLogger(__name__)


def histogram2d(ras, decs, bins, weights=1, extend=0):
    """
    Create a 2D histogram of sky coordinates (RA/Dec) with proper handling of spherical coordinates.
    
    This function creates a 2D histogram of right ascension and declination values,
    accounting for the spherical nature of the coordinate system. It automatically
    determines appropriate bin edges to cover all data points.
    
    Args:
        ras: Array of right ascension values in radians
        decs: Array of declination values in radians
        bins: Tuple of (nbin_ra, nbin_dec) specifying the number of bins in each dimension
        weights: Weights for each data point (default=1, meaning equal weights)
        extend: Amount to extend the histogram range beyond the data range (in radians)
        
    Returns:
        tuple: (h2d, edge_ra, edge_dec) where:
            - h2d is the 2D histogram array
            - edge_ra is the array of right ascension bin edges
            - edge_dec is the array of declination bin edges
            
    Note:
        The function handles the spherical nature of coordinates by adjusting bin widths
        based on declination (accounting for the cos(dec) factor in spherical coordinates).
    """

    nbin_ra, nbin_dec = bins

    # Calculate declination (y-axis) bin parameters
    ywidth = math.pi / nbin_dec
    ymin = float(anp.min(decs) - ywidth / 2)
    ymax = float(anp.max(decs) + ywidth / 2)
    ratio = 1 / min(anp.cos(ymin), anp.cos(ymax))
    yextend = int(anp.round(extend / ywidth)) * ywidth
    ymin -= yextend
    ymax += yextend

    nbiny = int(anp.round((ymax - ymin) / ywidth))

    # Calculate right ascension (x-axis) bin parameters
    xwidth = 2 * math.pi / nbin_ra
    xmin = float(anp.min(ras))
    xmax = float(anp.max(ras))

    # Handle RA wrapping at 2π
    if xmax - xmin > math.pi:
        ras[ras > math.pi] = ras[ras > math.pi] - 2 * math.pi
        xmin = float(anp.min(ras))
        xmax = float(anp.max(ras))

    xmin -= xwidth / 2
    xmax += xwidth / 2

    xextend = int(anp.round(extend / xwidth)) * xwidth
    xmin -= xextend * ratio
    xmax += xextend * ratio
    nbinx = int(anp.round((xmax - xmin) / xwidth))

    # Create the histogram
    if isinstance(weights, int) and weights == 1:
        h2d, edge_ra, edge_dec = anp.histogram2d(
            ras, decs, bins=[nbinx, nbiny], range=[[xmin, xmax], [ymin, ymax]]
        )
    else:
        h2d, edge_ra, edge_dec = anp.histogram2d(
            ras,
            decs,
            weights=weights,
            bins=[nbinx, nbiny],
            range=[[xmin, xmax], [ymin, ymax]],
        )
    return h2d, edge_ra, edge_dec


def angle_wrap_at(angles, anglemax):
    """
    Wrap angles to be within the range [anglemax-2π, anglemax).
    
    This function ensures that all angles in the input array are wrapped to be
    within a 2π range below the specified maximum angle.
    
    Args:
        angles: Array of angles in radians
        anglemax: Maximum angle value in radians
        
    Returns:
        Array of wrapped angles in radians
    """
    sel = angles >= anglemax
    angles[sel] = angles[sel] - 2 * math.pi
    sel = angles < anglemax - 2 * math.pi
    angles[sel] = angles[sel] + 2 * math.pi
    return angles
