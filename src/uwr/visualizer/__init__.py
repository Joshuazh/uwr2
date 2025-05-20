"""Visualization module for UWR project.

This module provides tools for visualizing models and data in astrophysics analysis.
It includes functionality for plotting spectral energy distributions (SED), spatial
distributions, and data points from various astrophysical models and datasets.

The module consists of two main components:
1. Core visualization tools in _vis.py for basic plotting functionality
2. High-level visualization handlers in _draw.py for creating publication-quality plots
"""

#from .vis_util import set_axes_projection, plot_space, get_extent, format_ra, tick


from . import vis_util
from ._vis import vis, points, powerlaw, powerecut, logparabola, log10parabola,plot
from ._draw import OutputVisualizer




__all__ = [
    'vis',
    'points',
    'powerlaw',
    'powerecut',
    'logparabola',
    "log10parabola",
    'plot',
    'OutputVisualizer'
]

def create(config):
    """Create a visualization object from configuration.
    
    Factory function that creates visualization objects based on a configuration
    dictionary. Currently supports creating points objects for flux point visualization.
    
    Args:
        config: Configuration dictionary for visualization, must contain a 'header'
               field specifying the type of object to create
        
    Returns:
        Visualization object based on config, or None if the header is unsupported
    """
    from ._vis import create as _create
    return _create(config)