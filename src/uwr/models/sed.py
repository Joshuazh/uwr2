"""
Defines various Spectral Energy Distribution (SED) models.

This module provides classes for common SED models used in astrophysics,
inheriting from the base SED class in _core_model. Each class represents
a specific spectral shape and implements methods to calculate the differential
flux (`flux`) and optionally the integrated flux (`flux_inte`).

Available models:
- const_sed: A constant flux model.
- powerlaw: A simple power-law model.
- logparabola: A log-parabolic model.
- powerecut: A power-law model with an exponential cutoff.
"""

import numpy as np
from autoray import numpy as anp
import scipy
import math

import scipy.special


from . import _core_model as _core_model
from . import base_variable

import logging

logger = logging.getLogger(__name__)

base = _core_model.base_sed


class const_sed(base):
    """
    Represents a constant Spectral Energy Distribution (SED).

    The flux is constant across all energies.

    Parameters
    ----------
    f0 : base_variable.variable or float, optional
        The constant flux value. If None, defaults to a variable named "f0"
        with value 1, bounds (0, inf).
    **kw : dict
        Additional keyword arguments passed to the base class constructor.
    """
    def __init__(self, f0=None, **kw):
        if f0 is None:
            # Default flux parameter if not provided
            f0 = base_variable.variable("f0", 1, None, 0, np.inf)

        super().__init__(f0, **kw)
        #self._name = "const_sed" # Model identifier

    # def flux_inte(self, edge_tevs=None, **kw):
    #     """Calculate the integrated flux over energy bins."""
    #     f0,=self._vas.get_output()
    #     return f0*self.unit*np.diff(edge_tevs,axis=-1)[...,0]

    def flux(self, tevs, **kw):
        """
        Calculate the differential flux at given energies.

        Parameters
        ----------
        tevs : array_like
            Energies (in TeV) at which to calculate the flux.
        **kw : dict
            Additional keyword arguments (ignored).

        Returns
        -------
        array_like
            The differential flux at the given energies.
        """
        (f0,) = self._vas.get_output() # Get the current flux parameter value
        # Return an array of the same shape as tevs, filled with the constant flux
        return anp.infer_backend(tevs).full_like(tevs, fill_value=self.unit * f0)


class powerlaw(base):
    """
    Represents a power-law Spectral Energy Distribution (SED).

    The flux is defined as: F(E) = f0 * (E / epiv)^(-alpha)

    Parameters
    ----------
    f0 : base_variable.variable or float, optional
        The normalization flux at the pivot energy `epiv`. If None,
        defaults to a variable named "f0" with value 100, bounds (0, inf).
    alpha : base_variable.variable or float, optional
        The spectral index of the power law. If None, defaults to a
        variable named "alpha" with value 2.5, bounds (0, 5).
    epiv : float, optional
        The pivot energy (in TeV). Defaults to the value in the base class.
    unit : float, optional
        A scaling unit for the flux. Defaults to the value in the base class.
    **kw : dict
        Additional keyword arguments passed to the base class constructor.
    """
    def __init__(self, f0=None, alpha=None, **kw) -> None:
        if f0 is None:
            # Default normalization flux parameter
            f0 = base_variable.variable("f0", 100, None, 0, np.inf)
        if alpha is None:
            # Default spectral index parameter
            alpha = base_variable.variable("alpha", 2.5, None, 0, 5)

        super().__init__(f0, alpha, **kw)
        #self._name = "powerlaw" # Model identifier

    # def flux(self,*,edge_tevs=None,tevs=None,**kw):
    #     if edge_tevs is not None:
    #         return self._flux_inte(edge_tevs=edge_tevs)
    #     elif tevs is not None:
    #         return self._flux(tevs=tevs)
    #
    #     raise ValueError("edge_tevs or tevs must be given")

    def flux(self, tevs, **kw):
        """
        Calculate the differential flux at given energies using the power-law model.

        Parameters
        ----------
        tevs : array_like
            Energies (in TeV) at which to calculate the flux.
        **kw : dict
            Additional keyword arguments (ignored).

        Returns
        -------
        array_like
            The differential flux at the given energies.
        """
        f0, alpha = self._vas.get_output() # Get current parameter values
        return self.eval(tevs, f0, alpha) # Call the evaluation function

    # @functools.partial(ar.backend("jax").jit,static_argnums=(0,))
    def eval(self, tevs, *args):
        """
        Evaluate the power-law function.

        F(E) = f0 * (E / epiv)^(-alpha)

        Parameters
        ----------
        tevs : array_like
            Energies (in TeV).
        *args : tuple
            Model parameters (f0, alpha).

        Returns
        -------
        array_like
            The calculated flux values.
        """
        f0, alpha = args
        f0 = self.unit * f0 # Apply flux unit scaling
        # Calculate power-law flux
        return f0 * (tevs / self.epiv) ** (-alpha)

    def flux_inte(self, edge_tevs, **kw):
        """
        Calculate the integrated flux over energy bins using the power-law model.

        Integral of F(E) dE = f0 * epiv^alpha * [E^(1-alpha) / (1-alpha)]

        Parameters
        ----------
        edge_tevs : array_like, shape (N, 2)
            Array of energy bin edges (in TeV). Each row contains [E_min, E_max].
        **kw : dict
            Additional keyword arguments (ignored).

        Returns
        -------
        array_like, shape (N,)
            The integrated flux within each energy bin.
        """
        f0, alpha = self._vas.get_output() # Get current parameter values
        f0 = self.unit * f0 # Apply flux unit scaling
        edge_r = edge_tevs / self.epiv # Normalize energy edges by pivot energy

        xp = anp.infer_backend(edge_tevs) # Infer backend (numpy, cupy, etc.)
        # Calculate the difference of the integrated function at the bin edges
        # Integral[E^(-alpha)] = E^(1-alpha) / (1-alpha)
        vs = xp.diff(edge_r ** (1 - alpha), axis=-1)
        # Apply normalization constants
        vs = vs * (self.epiv / (1 - alpha) * f0)
        return vs


class logparabola(base):
    """
    Represents a log-parabola Spectral Energy Distribution (SED).

    The flux is defined as: F(E) = f0 * (E / epiv)^(-alpha - beta * log(E / epiv))

    Parameters
    ----------
    f0 : base_variable.variable or float, optional
        The normalization flux at the pivot energy `epiv`. If None,
        defaults to a variable named "f0" with value 100, bounds (0, inf).
    alpha : base_variable.variable or float, optional
        The spectral index parameter. If None, defaults to a variable
        named "alpha" with value 2.5, bounds (0, 5).
    beta : base_variable.variable or float, optional
        The curvature parameter. If None, defaults to a variable named "beta"
        with value 0.1, bounds (0, 1).
    epiv : float, optional
        The pivot energy (in TeV). Defaults to the value in the base class.
    unit : float, optional
        A scaling unit for the flux. Defaults to the value in the base class.
    **kw : dict
        Additional keyword arguments passed to the base class constructor.
    """
    def __init__(self, f0=None, alpha=None, beta=None, **kw) -> None:
        if f0 is None:
            # Default normalization flux parameter
            f0 = base_variable.variable("f0", 100, None, 0, np.inf)
        if alpha is None:
            # Default spectral index parameter
            alpha = base_variable.variable("alpha", 2.5, None, 0, 5)
        if beta is None:
            # Default curvature parameter
            beta = base_variable.variable("beta", 0.1, None, 0, 1)

        super().__init__(f0, alpha, beta, **kw)
        #self._name = "logparabola" # Model identifier

    # def flux(self,*,tevs=None,edge_tevs=None ,**kw):
    #     if edge_tevs is not None:
    #         return self._flux_inte(edge_tevs=edge_tevs)
    #     elif tevs is not None:
    #         return self._flux(tevs=tevs)
    #
    #     raise ValueError("edge_tevs or tevs must be given")

    def flux(self, tevs, **kw):
        """
        Calculate the differential flux at given energies using the log-parabola model.

        Parameters
        ----------
        tevs : array_like
            Energies (in TeV) at which to calculate the flux.
        **kw : dict
            Additional keyword arguments (ignored).

        Returns
        -------
        array_like
            The differential flux at the given energies.
        """
        f0, alpha, beta = self._vas.get_output() # Get current parameter values
        return self.eval(tevs, f0, alpha, beta) # Call the evaluation function

        # f0=self.unit*f0
        #
        # tevs_normal=tevs/self.epiv
        # return f0*(tevs_normal)**(-alpha-beta*np.log(tevs_normal))

    def eval(self, tevs, *args):
        """
        Evaluate the log-parabola function.

        F(E) = f0 * (E / epiv)^(-alpha - beta * log(E / epiv))

        Parameters
        ----------
        tevs : array_like
            Energies (in TeV).
        *args : tuple
            Model parameters (f0, alpha, beta).

        Returns
        -------
        array_like
            The calculated flux values.
        """
        f0, alpha, beta = args
        f0 = self.unit * f0 # Apply flux unit scaling
        tevs_normal = tevs / self.epiv # Normalize energy by pivot energy
        # Calculate log-parabola flux
        return f0 * (tevs_normal) ** (-alpha - beta * anp.log(tevs_normal))

    def flux_inte(self, edge_tevs, **kw):
        """
        Calculate the integrated flux over energy bins using the log-parabola model.

        Uses analytical integration involving special functions (erfcx, dawsn).

        Parameters
        ----------
        edge_tevs : array_like, shape (N, 2)
            Array of energy bin edges (in TeV). Each row contains [E_min, E_max].
        **kw : dict
            Additional keyword arguments (ignored).

        Returns
        -------
        array_like, shape (N,)
            The integrated flux within each energy bin.
        """
        f0, alpha, beta = self._vas.get_output() # Get current parameter values

        f0_scale = self.unit * f0 # Apply flux unit scaling
        edge_tev_temp = edge_tevs / self.epiv # Normalize energy edges by pivot energy
        # edge_tev_temp=self.data_set.edge_tev/self.epiv_tev

        # Analytical integration method (Method 0)
        # This method uses special functions for precise integration.
        if beta > 0:
            # Integration formula for beta > 0 using erfcx (scaled complementary error function)
            temp1 = (
                -f0_scale
                * edge_tevs
                * np.sqrt(math.pi)
                * (edge_tev_temp) ** (-alpha - beta * np.log(edge_tev_temp))
                / (2 * np.sqrt(beta))
            )
            temp2 = scipy.special.erfcx(
                (-1 + alpha + 2 * beta * np.log(edge_tev_temp)) / (2 * np.sqrt(beta))
            )
            temp = temp1 * temp2
        elif beta < 0:
            # Integration formula for beta < 0 using Dawson's function
            temp1 = (
                -f0_scale
                * edge_tevs
                * (edge_tev_temp) ** (-alpha - beta * np.log(edge_tev_temp))
                / (math.sqrt(-beta))
            )

            xp = anp.infer_backend(edge_tevs) # Infer backend
            if xp is np: # Use scipy's dawsn for numpy backend
                temp2 = scipy.special.dawsn(
                    (-1 + alpha + 2 * beta * np.log(edge_tev_temp))
                    / (2 * math.sqrt(-beta))
                )
            else: # Use scipy's dawsn and convert back for other backends (e.g., cupy)
                # Note: Assumes dawsn is available in scipy even if using cupy array
                temp2 = xp.array(
                    scipy.special.dawsn(
                        (-1 + alpha + 2 * beta * np.log(edge_tev_temp.get())) # .get() for cupy
                        / (2 * math.sqrt(-beta))
                    )
                )

            temp = temp1 * temp2
        else: # beta == 0: Reduces to power-law integration
            temp = edge_tevs * (edge_tev_temp) ** (-alpha) / (1 - alpha) * f0_scale

        # Calculate the difference of the integrated function at the bin edges
        excess = np.diff(temp, axis=-1)

        """
        #method 1  useful, fast, less precise (Numerical integration via sampling)
        n_sample=10000
        temp=cp.linspace(cp.log10(self.data_set.edge_tev[0]),cp.log10(self.data_set.edge_tev[-1]),(n_sample)*(len(self.data_set.edge_tev)-1)+1)
        width_sample=cp.diff(cp.power(10,temp))
        center_sample=cp.power(10,cp.diff(temp)/2+temp[:-1])
        values_integral=f0*(center_sample/self.epiv_tev)**(-alpha-beta*cp.log(center_sample/self.epiv_tev))*width_sample
        excess,_=cp.histogram(center_sample,weights=values_integral,bins=self.data_set.edge_tev)
        """

        """
        #method 2 (Alternative analytical form, potentially using cupyx)
        if True:
            temp1=(alpha-1)**2/(4*beta)
            temp2=cp.log(f0*self.epiv_tev*cp.sqrt(cp.pi)/(2*cp.sqrt(beta)))+temp1
            temp2=cp.exp(temp2)
            temp3=-cupyx.scipy.special.erfc((-1+alpha+2*beta*cp.log(self.data_set.edge_tev/self.epiv_tev))/(2*cp.sqrt(beta)))
            temp4=temp2*temp3
            excess=(temp4[1:]-temp4[:-1])
        """

        """
        #method 3,  too slow to finish job!!!!! (Symbolic integration using sympy)
        
        temp4=[]
        temp=sympy.sympify("f0*exp((alpha+1)**2/(4*beta))*epiv*sqrt(pi)/(2*sqrt(beta))*(-erfc((-1+alpha+2*beta*log(e/epiv))/(2*sqrt(beta))))",locals={"beta":sympy.symbols("beta")})
        for i in range(len(self.data_set.edge_tev)):
            e=float(self.data_set.edge_tev[i].get())
            temp4.append(temp.evalf(subs={"f0":f0,"alpha":alpha,"beta":beta,"epiv":3,"e":e},n=30))

        excess=cp.empty(shape=(len(self.data_set.edge_tev)-1,))
        for i in range(len(excess)):
            excess[i]=float(sympy.re(temp4[i+1]-temp4[i]))
        """

        """
        #method 4   useful (Numerical integration using ROOT TF1)
        f1=ROOT.TF1("f1","[f0]*(x/[epiv])**(-[alpha]-[beta]*log(x/[epiv]))")
        f1.SetParameter("f0",f0)
        f1.SetParameter("alpha",alpha)
        f1.SetParameter("beta",beta)
        f1.SetParameter("epiv",self.epiv_tev)
        excess=cp.empty(shape=(len(self.data_set.edge_tev)-1,))
        for i in range(len(self.data_set.edge_tev)-1):
            excess[i]=f1.Integral(self.data_set.edge_tev[i],self.data_set.edge_tev[i+1])
        """

        # np.nan_to_num(excess,copy=False,nan=np.inf,posinf=None,neginf=None)

        # self.f0_last=f0
        # self.alpha_last=alpha
        # self.beta_last=beta
        # self.excess_energy_last=excess

        return excess


class powerecut(base):
    """
    Represents a power-law with exponential cutoff Spectral Energy Distribution (SED).

    Also known as ExpCutoffPowerLaw (ECPL).
    The flux is defined as: F(E) = f0 * (E / epiv)^(-alpha) * exp(-E / ecut)

    Parameters
    ----------
    f0 : base_variable.variable or float, optional
        The normalization flux at the pivot energy `epiv`. If None,
        defaults to a variable named "f0" with value 100, bounds (0, inf).
    alpha : base_variable.variable or float, optional
        The spectral index of the power law part. If None, defaults to a
        variable named "alpha" with value 2.6, bounds (1, 5).
    ecut : base_variable.variable or float, optional
        The cutoff energy (in TeV). If None, defaults to a variable named
        "ecut" with value 50, bounds (0.1, inf).
    epiv : float, optional
        The pivot energy (in TeV). Defaults to the value in the base class.
    unit : float, optional
        A scaling unit for the flux. Defaults to the value in the base class.
    **kw : dict
        Additional keyword arguments passed to the base class constructor.
    """

    def __init__(self, f0=None, alpha=None, ecut=None, **kw) -> None:
        if f0 is None:
            # Default normalization flux parameter
            f0 = base_variable.variable("f0", 100, None, 0)
        if alpha is None:
            # Default spectral index parameter
            alpha = base_variable.variable("alpha", 2.6, None, 1, 5)
        if ecut is None:
            # Default cutoff energy parameter
            ecut = base_variable.variable("ecut", 50, None, 1 / 10)

        super().__init__(f0, alpha, ecut, **kw)

        #self._name = "powerecut" # Model identifier
        self.tevs = None # Placeholder for potential optimization during fitting
        self.is_in_fit = False # Flag for fitting state

    def flux(self, tevs, **kw):
        """
        Calculate the differential flux at given energies using the power-law
        with exponential cutoff model.

        Parameters
        ----------
        tevs : array_like
            Energies (in TeV) at which to calculate the flux.
        **kw : dict
            Additional keyword arguments (ignored).

        Returns
        -------
        array_like
            The differential flux at the given energies.
        """
        f0, alpha, ecut = self._vas.get_output() # Get current parameter values
        f0 = self.unit * f0 # Apply flux unit scaling
        # Calculate power-law with exponential cutoff flux
        return f0 * ((tevs / self.epiv) ** (-alpha) * anp.exp(-(tevs / ecut)))

    # def flux(self,*,tevs=None,edge_tevs=None,**kw):
    #     """Calculate differential or integrated flux (using numerical integration)."""
    #     f0,alpha,ecut=self._vas.get_output()
    #     f0=self.unit*f0
    #
    #     if tevs is not None:
    #         # Differential flux calculation
    #         return f0*((tevs/self.epiv)**(-alpha)*np.exp(-(tevs/ecut)))
    #     elif edge_tevs is not None:
    #         # Integrated flux calculation using numerical integration (trapezoidal rule)
    #         num=2**5+1 # Number of points for numerical integration
    #         if self.is_in_fit: # Optimization: reuse energy points during fitting
    #             if self.tevs is None:
    #                 self.tevs=np.geomspace(edge_tevs[:,0],edge_tevs[:,1],num=num,endpoint=True,axis=-1)
    #
    #             xs=self.tevs
    #         else: # Generate energy points if not fitting or first time
    #             xs=np.geomspace(edge_tevs[:,0],edge_tevs[:,1],num=num,endpoint=True,axis=-1)
    #         # Calculate flux at sample points
    #         ys=f0*((xs/self.epiv)**(-alpha)*np.exp(-(xs/ecut)))
    #         # Integrate using trapezoidal rule
    #         return np.trapz(y=ys,x=xs,axis=-1)
    #
    #     else:
    #         raise ValueError("edge_tevs or tevs must be given")


__all__ = ["powerlaw", "logparabola", "powerecut", "const_sed"] # Added const_sed
