"""
Numerical integration utilities for multi-dimensional functions.

This module provides classes and functions for performing numerical integration,
particularly using Simpson's rule for multi-dimensional integrals. It supports
integration over arbitrary domains and grid-based integration.
"""

import numpy as np

# import torchquad
from autoray import numpy as anp
import logging
import math
import lazy_loader

logger = logging.getLogger(__name__)

# Commented out legacy code for reference
# def integrate_4d(flux,tevs,ras,decs,secs,width_tevs,width_spaces,width_secs):
#     #width_tev=width_log10tevs*np.log(10)*tevs
#     return flux(tevs,ras,decs,secs)*(width_spaces**2*width_tevs*width_secs)


# class integrator_less_memory_not_test(object):
#     @staticmethod
#     def integrate(flux,*edges_x,npoint=1001):
#         simp=torchquad.Simpson()


#         dim=len(edges_x)

#         vs=anp.empty(len(edges_x[0]))
#         N=int(npoint**(1/dim))
#         if N%2==0:
#             N+=1
#         for i,domain in enumerate(zip(*edges_x)):
#             domain=anp.asanyarray(domain)
#             vs[i]=simp.integrate(flux,dim=dim,integration_domain=domain,N=N)
#         return vs

#     @staticmethod
#     def integrate_grid(flux,edge_tev=None,edge_ra=None,edge_dec=None,edge_sec=None,npoint=1001):
#         simp=torchquad.Simpson()
#         axis=list(filter(lambda x:x is not None,[edge_tev,edge_ra,edge_dec,edge_sec]))
#         dim=len(axis)
#         shape=tuple(map(lambda item:len(item)-1,axis))
#         vs=np.empty(shape,dtype=edge_tev.dtype)
#         N=int(npoint**(1/dim))
#         if N%2==0:
#             N+=1

#         edges=list(map(lambda item:list(zip(item[:-1],item[1:])),axis))
#         if dim==4:
#             for i,d0 in enumerate(edges[0]):
#                 for j,d1 in enumerate(edges[1]):
#                     for k,d2 in enumerate(edges[2]):
#                         for l,d3 in enumerate(edges[3]):

#                             vs[i,j,k,l]=simp.integrate(flux,dim=dim,integration_domain=[d0,d1,d2,d3],N=N)

#         elif dim==3:
#             for i,d0 in enumerate(edges[0]):
#                 for j,d1 in enumerate(edges[1]):
#                     for k,d2 in enumerate(edges[2]):
#                         vs[i,j,k]=simp.integrate(flux,dim=dim,integration_domain=[d0,d1,d2],N=N)

#         elif dim==2:
#             for i,d0 in enumerate(edges[0]):
#                 for j,d1 in enumerate(edges[1]):
#                     vs[i,j]=simp.integrate(flux,dim=dim,integration_domain=[d0,d1],N=N)

#         elif dim==1:
#             for i,d0 in enumerate(edges[0]):
#                 vs[i]=simp.integrate(flux,dim=dim,integration_domain=[d0],N=N)

#         return vs


#     @staticmethod
#     def integrate_sed(flux,epivs,width_log10tev):
#         k_scake=10**width_log10tev
#         fun=functools.partial(flux,epiv=epivs)
#         simp=torchquad.Simpson()
#         return simp.integrate(fun,dim=1,integration_domain=[[1,k_scake]],N=1001)


class integrator(object):
    """
    A class providing methods for numerical integration using Simpson's rule.
    
    This class implements multi-dimensional integration using Simpson's rule,
    with support for different numerical backends (numpy, torch, cupy).
    """
    @staticmethod
    def _integrate(flux, axis, ks):
        """
        Internal method to perform multi-dimensional integration using Simpson's rule.
        
        Args:
            flux: Function to integrate. Should accept arrays for each dimension.
            axis: Integration domains for each dimension. Shape: (naxis, nsample, 2)
                  where the last dimension contains [lower_bound, upper_bound].
            ks: Number of points to use in each dimension. Must be odd integers.
            
        Returns:
            Array of integration results with shape (nsample,)
            
        Note:
            This is an internal method used by the public integrate methods.
        """

        dim = len(axis)

        xs = []
        for i in range(dim):
            import autoray

            backend = autoray.infer_backend(axis[i])
            if backend == "torch":
                # only support one ergest, ras_s, decs_s bin
                if not HAS_TORCH:
                    raise ImportError("torch is not available. Please install with: pip install uwr[accelerated]")

                x = torch.linspace(
                    axis[i][..., 0].item(),
                    axis[i][..., 1].item(),
                    ks[i],
                    device=axis[i].device,
                )
            else:
                x = anp.linspace(
                    axis[i][..., 0], axis[i][..., 1], ks[i], endpoint=True, axis=-1
                )  # shape: (nsample, ks[i])
            xs.append(x)

        shapes = (
            xs[i].shape[:-1] + (1,) * i + (ks[i],) + (1,) * (dim - 1 - i)
            for i in range(dim)
        )
        xs = [anp.reshape(x, shape) for x, shape in zip(xs, shapes)]

        fs = flux(*xs)  # shape: (nsample,ks[0],ks[1],...)
        # logger.debug(f"fs shape: {fs.shape} -> {math.prod(fs.shape)}")

        widths = [(axis[i][..., 1] - axis[i][..., 0]) / (ks[i] - 1) for i in range(dim)]
        factor = anp.array([widths[i] / 3 for i in range(dim)], like=axis[0])
        factor = math.prod(factor)

        for cur_dim in range(dim):
            fs = (
                fs[..., 0:-2][..., ::2]
                + 4 * fs[..., 1:-1][..., ::2]
                + fs[..., 2:][..., ::2]
            )
            fs = anp.sum(fs, axis=len(fs.shape) - 1)

        fs *= factor

        return fs  # shape: (nsample,)

    @staticmethod
    def integrate(flux, *edges_x, npoint=None, ks=None):
        """
        Integrate a function over multiple dimensions.
        
        This method integrates a function over multiple dimensions using Simpson's rule.
        It automatically determines the number of points to use in each dimension based
        on the desired total number of points.
        
        Args:
            flux: Function to integrate. Should accept arrays for each dimension.
            *edges_x: Integration domains for each dimension. Each should be an array
                     with shape (npoint+1, 2) where the last dimension contains
                     [lower_bound, upper_bound].
            npoint: Total number of points to use for integration. If None, a default
                   value is calculated based on the number of dimensions.
            ks: Optional list specifying the number of points to use in each dimension.
                If provided, npoint is ignored.
                
        Returns:
            Array of integration results
            
        Example:
            >>> def f(x, y):
            ...     return x**2 + y**2
            >>> x_domain = np.array([[[0, 1]]])  # Domain for x: [0, 1]
            >>> y_domain = np.array([[[0, 2]]])  # Domain for y: [0, 2]
            >>> integrator.integrate(f, x_domain, y_domain)
        """

        dim = len(edges_x)
        shape_sample = np.broadcast_shapes(*[a.shape for a in edges_x])
        nsample = math.prod(shape_sample) // 2
        # nsample=edges_x[0].shape[0]
        if npoint is None:
            npoint = 10**dim * nsample
            if npoint > 10000000:
                npoint = 10000000

        if ks is None:
            k = int((npoint / nsample) ** (1 / dim))
            if k % 2 == 0:
                k -= 1
            if k < 3:
                k = 3
            ks = [k] * dim
        else:
            if len(ks) < dim:
                ks = list(ks) + [None] * (dim - len(ks))
            ks_set = [i for i in ks if i is not None]
            dim_set = len(ks_set)

            if dim > dim_set:
                k = int(
                    (npoint / (nsample * math.prod(ks_set))) ** (1 / (dim - dim_set))
                )
                for i in range(dim):
                    if ks[i] is None:
                        ks[i] = k

            for i in range(dim):
                if ks[i] % 2 == 0:
                    ks[i] -= 1
                if ks[i] < 3:
                    ks[i] = 3

        # logger.debug(f"npoint: {nsample*math.prod(ks)}, sample: {shape_sample}, ks: {ks}")
        return integrator._integrate(flux, edges_x, ks)

    @staticmethod
    def integrate_grid(flux, nbins, domain, npoint=3, backend=None):  # simpson method
        r"""
        args and kw are passed to flux
        def flux(*axis):
            pass
        """
        if backend is None:
            backend = "cupy"

        dim = len(domain)
        if isinstance(nbins, int):
            nbins = [nbins] * dim

        nbin = math.prod(nbins)

        if npoint is None:
            npoint = 10**dim * nbin
            if npoint > 100000:
                npoint = 100000

        k = (npoint / nbin) ** (1 / dim)
        if k % 2 == 0:
            k += 1
        if k < 3:
            k = 3

        xs = []
        for i in range(dim):
            x = anp.linspace(domain[i][0], domain[i][1], nbins[i] + 1, endpoint=True)
            x = anp.linspace(x[:-1], x[1:], k, endpoint=True, axis=-1)
            xs.append(x)

        xs = anp.meshgrid(*xs, indexing="ij", sparse=True)
        fs = flux(
            *xs
        )  # shape: (ns_per_dim[0],ns_per_dim[1],ns_per_dim[2],ns_per_dim[3], ...)
        shape_new = []
        for i in range(dim):
            shape_new.append(nbins[i])
            shape_new.append(k)
        fs = anp.reshape(fs, tuple(shape_new))

        source = list(range(1, 2 * dim, 2))
        dest = list(range(dim, 2 * dim, 1))
        fs = anp.moveaxis(fs, source, dest)

        widths = [
            (domain[i][1] - domain[i][0]) / ((k - 1) * nbins[i]) for i in range(dim)
        ]
        for cur_dim in range(dim):
            fs = (
                widths[cur_dim]
                / 3.0
                * (
                    fs[..., 0:-2][..., ::2]
                    + 4 * fs[..., 1:-1][..., ::2]
                    + fs[..., 2:][..., ::2]
                )
            )
            fs = anp.sum(fs, axis=len(fs.shape) - 1)
        return fs
