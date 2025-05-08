"""
Cost functions and fitters for model optimization in the UWR package.

This module implements various cost functions (statistics) for model fitting
and provides interfaces to optimization backends like Minuit. It is designed
to work seamlessly with model and data objects defined within the UWR package.

Classes:
    cost_base: Abstract base class for all cost functions.
    cost: Core cost function class using response objects to evaluate model-data fit.
    Supports automatic differentiation via PyTorch if available.

    cost_sum: Combines multiple cost functions by summation. Preserves gradients.
    cost_empty: A null cost function that always returns 0. Useful as a placeholder.
    cost_chi2: Implements chi-squared statistics, considering data, background, and errors.
    cost_likelihood: Implements Poisson likelihood statistics, suitable for count data.
    fitter_base: Abstract base class for fitter implementations.
    fitter: Main fitter class interfacing with the iminuit Minuit optimizer.

Dependencies:
    - iminuit: For the Minuit optimization algorithm.
    - numpy/autoray: For numerical operations, supporting different backends.
    - torch (optional): For automatic differentiation capabilities.
    - scipy: For special functions (e.g., in likelihood calculations).

Notes:
    - The module leverages `autoray` to support both NumPy and PyTorch backends.
    - Automatic gradient calculation is enabled when using the PyTorch backend,
      which can accelerate optimization.
"""

import math
import numpy as np
import copy
import logging

from iminuit import Minuit
import scipy.special
from autoray import numpy as anp # Use autoray's numpy for backend flexibility

from .. import responses
from .. import models

logger = logging.getLogger(__name__)


class cost_base(object):
    """
    Abstract base class for cost functions.
    
    This class defines the interface that all cost functions must implement.
    Cost functions evaluate the goodness-of-fit between model predictions and
    observed data, returning a scalar value that quantifies the fit quality.
    Lower values typically indicate better fits.
    
    Subclasses must implement:
    - vas property: Returns the variables associated with the cost function
    - __call__ method: Evaluates the cost function for given parameter values
    """

    @property
    def vas(self):
        """Get the variables associated with this cost function."""
        raise NotImplementedError

    def __call__(self, paras):
        """Evaluate the cost function for the given parameters."""
        raise NotImplementedError


class cost(cost_base):
    """
    Core cost function class based on a model, data, and a response class.

    This class calculates a cost (statistic) value representing the goodness-of-fit
    between a model prediction and observed data, using a specified response class
    to handle the interaction between model and data structures. It can optionally
    include a background model.

    Attributes:
        model (models.base_model): The primary model being fitted.
        data: The data object being fitted to.
        r_class (type): The response class used to calculate model predictions for the data.
        model_bk (models.base_model, optional): A background model. Defaults to None.
        r (responses.response_base): An instance of the response class.
        hnd_bk_from_model (array-like): Pre-calculated response from the background model.
        _parameters_name (list): Names of the parameters involved in the fit.
        grad (callable, optional): Gradient function (available if using PyTorch backend).
    """

    def __init__(self, model, data, r_class=None, model_bk=None, **kw):
        """
        Initializes the cost function.

        Args:
            model (models.base_model): The primary model object.
            data: The data object.
            r_class (type, optional): The response class. If None, it's automatically
                determined using `responses.get_response`. Defaults to None.
            model_bk (models.base_model, optional): A background model. Defaults to None.
            **kw: Additional keyword arguments passed to the response class constructor.
        """
        model = copy.deepcopy(model) # Work with a copy to avoid modifying the original

        self.r = None # Response object instance
        self.model_bk = copy.deepcopy(model_bk) # Optional background model
        self._kw = kw # Store keyword arguments for response class

        # Automatically determine the response class if not provided
        if r_class is None:
            r_class = responses.get_response(model, data)

        assert r_class is not None, (
            f"No response class found for the model-data pair: {model}, {data}"
        )

        logger.debug(f"Using response class: {r_class}")
        self.r_class = r_class

        # Instantiate the response class
        self.r = r_class(model, data, **kw)

        # Calculate response from the background model if provided
        if model_bk is not None:
            r_class_bk = responses.get_response(model_bk, data)
            assert r_class_bk is not None, (
                f"No response class found for the background model-data pair: {model_bk}, {data}"
            )
            r_bk = r_class_bk(model_bk, data, **kw)
            self.hnd_bk_from_model = r_bk.resp() # Pre-calculate background response
        else:
            self.hnd_bk_from_model = 0 # No background model contribution

        # Store parameter names
        self._parameters_name = self.r.model._vas.get_names()

        # Set up gradient calculation if using PyTorch backend
        if self.r.data._backend == "torch":
            try:
                import torch

                def grad(paras):
                    """Calculates the gradient of the cost function using PyTorch autograd."""
                    _paras = torch.tensor(
                        paras, requires_grad=True, device=self.r.data.device
                    )
                    # Temporarily set model parameters to the tensor requiring gradients
                    self.r.model.parameters = _paras
                    # Calculate the cost (chi2 or likelihood)
                    cost_value = self.chi2()
                    # Compute gradients
                    _fit_grad = torch.autograd.grad(
                        cost_value, _paras, retain_graph=False, create_graph=False
                    )[0]
                    # Detach gradient from computation graph
                    _fit_grad = _fit_grad.detach()
                    logger.debug(f"Gradient calculated: {_fit_grad}")
                    return _fit_grad

                self.grad = grad # Assign the gradient function
            except ImportError:
                logger.warning("PyTorch not found, gradient calculation disabled.")
                self.grad = None # No gradient function if torch is unavailable
        else:
            self.grad = None # No gradient function for non-torch backends

    @property
    def vas(self):
        """Variables associated with the primary model."""
        return self.r.model.vas

    @vas.setter
    def vas(self, value):
        """Set the variables for the primary model (uses a deep copy)."""
        self.r.model.vas = copy.deepcopy(value)

    def __deepcopy__(self, memo):
        """Custom deepcopy implementation to recreate the cost object."""
        model = self.r.model
        data = self.r.data
        r_class = self.r.__class__
        model_bk = self.model_bk
        kw = self._kw
        # Create a new instance with copied components
        new_copy = self.__class__(model, data, r_class, model_bk, **kw)
        memo[id(self)] = new_copy # Store in memo to handle circular references
        return new_copy

    def __add__(self, other):
        """Adds this cost function to another, returning a cost_sum object."""
        if isinstance(other, cost_empty) or other == 0:
            return self # Adding zero changes nothing
        return cost_sum(self, other)

    def __radd__(self, other):
        """Handles addition when this cost object is on the right side (e.g., 0 + cost)."""
        return self.__add__(other)

    def __call__(self, paras):
        """
        Evaluates the cost function for the given parameters.

        Args:
            paras (array-like): Numerical values of the parameters.

        Returns:
            float: The calculated cost value (e.g., chi-squared or -2*log-likelihood).
        """
        logger.debug(f"Setting parameters: {dict(zip(self._parameters_name, paras))}")

        # Handle parameters based on the backend
        if self.r.data._backend == "torch":
            try:
                import torch
                # Convert parameters to a torch tensor (without gradient tracking for evaluation)
                _paras = torch.tensor(paras, requires_grad=False, device=self.r.data.device)
                self.r.model.parameters = _paras
                # Calculate the specific cost statistic (implemented by subclasses)
                cost_value = self.chi2()
                cost_value = cost_value.item() # Convert to Python float
            except ImportError:
                logger.error("PyTorch backend selected but torch is not installed.")
                return np.inf # Return infinity on error
        else:
            # Use NumPy/autoray for other backends
            _paras = anp.asanyarray(paras)
            self.r.model.parameters = _paras
            # Calculate the specific cost statistic
            cost_value = self.chi2()

        logger.debug(f"Calculated cost value: {cost_value}")
        # Ensure a standard float is returned, handle potential NaNs
        return float(cost_value) if not anp.isnan(cost_value) else np.inf

    def chi2(self):
        """
        Placeholder for the actual cost statistic calculation.
        Subclasses (cost_chi2, cost_likelihood) must override this method.
        """
        raise NotImplementedError("Subclasses must implement the chi2() method.")


class cost_sum(cost_base):
    """
    Combines multiple cost functions by summing their values.

    This class takes multiple cost objects and creates a single cost function
    whose value is the sum of the individual costs. It handles the combined
    set of parameters and correctly maps them to the individual cost functions.
    Gradient calculation is supported if the underlying cost functions use PyTorch.
    
    This is particularly useful for:
    1. Fitting a model to multiple datasets simultaneously
    2. Combining different types of constraints (e.g., chi-squared + regularization)
    3. Implementing complex fitting scenarios with multiple components
    
    The class intelligently manages parameter mapping, ensuring that each sub-cost
    function receives only its relevant parameters during evaluation.

    Attributes:
        cs (list): List of the individual cost objects.
        vas (models.variable_expr): Combined variables from all cost objects.
        index_parameters (list): List of index arrays mapping combined parameters
                                 to each individual cost function's parameters.
        _parameters_name (list): Names of the combined parameters.
        grad (callable, optional): Combined gradient function (if using PyTorch).
        ndata (int, optional): Total number of data points if available from all sub-costs.
    """

    def __init__(self, *cs):
        """
        Initializes the summed cost function.

        Args:
            *cs: Variable number of cost objects (cost_base instances) to be summed.
        """
        # Deepcopy individual costs and filter out empty ones
        cs = list(copy.deepcopy(cs))
        cs = list(filter(lambda item: not isinstance(item, cost_empty), cs))
        cs = list(filter(lambda item: item != 0, cs)) # Also filter numerical zero
        self.cs = cs

        if not self.cs:
            logger.warning("cost_sum initialized with no valid cost functions.")
            self._vas = models.variable_expr() # Empty variables
            self.index_parameters = []
            self._parameters_name = []
            self.grad = None
            self.ndata = 0
            return

        # Calculate total number of data points if available
        if all([hasattr(c, "ndata") for c in self.cs]):
            self.ndata = sum([c.ndata for c in self.cs])
        else:
            self.ndata = None # Not available if any sub-cost doesn't have ndata

        # Combine variables from all cost functions
        self._vas = models.variable_expr(*[c.vas for c in cs])

        # Determine parameter names and indices for mapping
        names = self._vas.get_names()
        index_parameters = []
        for c in self.cs:
            # Find indices of this cost's parameters within the combined list
            indices = [names.index(n) for n in c.vas.get_names()]
            index_parameters.append(indices)

        self.index_parameters = index_parameters # Store the index mappings
        self._parameters_name = names # Store combined parameter names

        # Set up combined gradient calculation if using PyTorch
        if self.cs and self.cs[0].r.data._backend == "torch":
            try:
                import torch

                def grad(paras):
                    """Calculates the gradient of the summed cost function."""
                    _paras = torch.tensor(
                        paras, requires_grad=True, device=self.cs[0].r.data.device
                    )
                    total_cost = 0
                    # Calculate cost for each sub-function and sum them up
                    for i, c in enumerate(self.cs):
                        # Extract parameters relevant to this sub-cost
                        item_paras = _paras[self.index_parameters[i]]
                        # Temporarily set parameters for the sub-cost model
                        c.r.model.parameters = item_paras
                        # Add its cost to the total
                        total_cost = total_cost + c.chi2()

                    # Calculate gradient of the total cost w.r.t. all parameters
                    _fit_grad = torch.autograd.grad(
                        total_cost, _paras, retain_graph=False, create_graph=False
                    )[0]
                    _fit_grad = _fit_grad.detach() # Detach from graph
                    logger.debug(f"Summed gradient calculated: {_fit_grad}")
                    return _fit_grad

                self.grad = grad
            except ImportError:
                logger.warning("PyTorch not found, gradient calculation disabled for cost_sum.")
                self.grad = None
        else:
            self.grad = None # No gradient if not using PyTorch

    @property
    def vas(self):
        return copy.deepcopy(self._vas)

    @vas.setter
    def vas(self, value):
        """Sets the combined variables and updates variables in sub-costs."""
        self._vas = copy.deepcopy(value)
        # Propagate changes to the underlying cost functions
        if hasattr(self._vas, '_elements_output'): # Check if it's a variable_expr
            for i in range(len(self.cs)):
                if i < len(self._vas._elements_output):
                    self.cs[i].vas = self._vas._elements_output[i]
                else:
                    logger.warning(f"Index {i} out of bounds for vas._elements_output in cost_sum setter.")
        else:
             logger.warning("Cannot propagate vas setter in cost_sum as _vas is not a variable_expr.")

    def __deepcopy__(self, memo):
        """Custom deepcopy for cost_sum."""
        # Deepcopy the list of cost functions
        copied_cs = [copy.deepcopy(c, memo) for c in self.cs]
        # Create a new instance with the copied costs
        new_copy = self.__class__(*copied_cs)
        memo[id(self)] = new_copy
        return new_copy

    def __add__(self, other):
        """Adds another cost function or cost_sum to this one."""
        if isinstance(other, cost_empty) or other == 0:
            return self # Adding zero changes nothing
        elif isinstance(other, cost_sum):
            # Combine the lists of cost functions
            return cost_sum(*self.cs, *other.cs)
        else:
            # Add a single cost function
            return cost_sum(*self.cs, other)

    def __call__(self, paras):
        """
        Evaluates the summed cost function for the given combined parameters.

        Args:
            paras (array-like): Numerical values of the combined parameters.

        Returns:
            float: The total calculated cost value.
        """
        if not self.cs: return 0.0 # Return 0 if no cost functions

        info = {key: value for key, value in zip(self._parameters_name, paras)}
        logger.debug(f"Setting parameters for summed cost: {info}")

        total_cost = 0

        # Handle parameters and calculate sum based on the backend
        if self.cs[0].r.data._backend == "torch":
            try:
                import torch
                _paras = torch.tensor(
                    paras, requires_grad=False, device=self.cs[0].r.data.device
                )
                # Iterate through sub-costs, extract parameters, calculate cost, and sum
                for i, c in enumerate(self.cs):
                    item_paras = _paras[self.index_parameters[i]]
                    c.r.model.parameters = item_paras
                    total_cost = total_cost + c.chi2() # Summing tensor costs
                total_cost = total_cost.item() # Convert final sum to Python float
            except ImportError:
                logger.error("PyTorch backend selected but torch is not installed for cost_sum.")
                return np.inf
        else:
            _paras = anp.asanyarray(paras)
            # Iterate and sum costs using NumPy/autoray
            for i, c in enumerate(self.cs):
                item_paras = _paras[self.index_parameters[i]]
                c.r.model.parameters = item_paras
                total_cost = total_cost + c.chi2() # Summing numerical costs

        logger.debug(f"Calculated summed cost value: {total_cost}")
        return float(total_cost) if not anp.isnan(total_cost) else np.inf


class cost_empty(cost):
    """
    A null cost function that always returns zero and has no parameters.
    
    This class serves as a placeholder or identity element for cost summation.
    It's useful in several scenarios:
    
    1. As a default or initial value when building cost functions dynamically
    2. As a no-op element in cost_sum operations (cost_empty + cost = cost)
    3. For testing or debugging when you need a cost function that doesn't affect results
    4. As a structural element in complex fitting scenarios where some components
       might be conditionally included
    
    All operations with cost_empty preserve the identity property, making it
    safe to use in any cost function context.
    """

    def __init__(self):
        """Initializes the empty cost function."""
        self._vas = models.variable_expr() # No variables
        self._parameters_name = []
        self.grad = None
        self.ndata = 0

    @property
    def vas(self):
        return self._vas

    @vas.setter
    def vas(self, value):
        pass # Setting variables has no effect

    def chi2(self):
        """Returns the cost value, which is always 0."""
        return 0.0

    def __call__(self, paras):
        """Evaluates the cost, always returning 0."""
        return 0.0

    def __deepcopy__(self, memo):
        """Deepcopy returns a new instance of cost_empty."""
        new_copy = cost_empty()
        memo[id(self)] = new_copy
        return new_copy

    def __add__(self, other):
        """Adding an empty cost to another cost returns the other cost."""
        return other

    def __radd__(self, other):
        """Handles addition when empty cost is on the right."""
        return other


class cost_chi2(cost):
    """
    Cost function implementing chi-squared statistics.

    Calculates the chi-squared value based on observed data (`on`), expected signal (`s`),
    background (`bk`), and their associated errors. It assumes Gaussian errors.

    Formula: sum(((on - (s + bk))^2) / (on_err^2 + s_err^2 + bk_err^2))
    where on_err^2 is often approximated by `on` for Poisson data, and bk_err^2
    and s_err^2 are provided or calculated.
    
    Chi-squared statistics are most appropriate when:
    1. Data counts are sufficiently high (typically > 10 per bin)
    2. Errors are approximately Gaussian-distributed
    3. The model is linear in its parameters or can be approximated as such
    
    This implementation handles both data and model backgrounds, and properly
    accounts for errors from all sources (data, signal model, and background).

    Attributes:
        hnd_valid (array-like): Boolean mask indicating valid data bins.
        ons (array-like): Observed data counts in valid bins.
        bks (array-like): Background counts (data background + model background) in valid bins.
        bks_err2 (array-like): Squared error on the background counts in valid bins.
        ndata (int): Number of valid data points (bins) used in the calculation.
    """

    def __init__(self, *args, **kw):
        """
        Initializes the chi-squared cost function.

        Args:
            *args: Arguments passed to the base `cost` class constructor (model, data).
            **kw: Keyword arguments passed to the base `cost` class constructor.
        """
        super().__init__(*args, **kw) # Initialize base class

        # Get mask for valid data bins
        self.hnd_valid = self.r.data.hnd_valid
        # Get observed counts in valid bins
        self.ons = self.r.data.hnd_on[self.hnd_valid]

        # Check for low counts, which might bias chi-squared results
        if anp.any(self.ons < 10):
            logger.warning(
                "Chi2 cost: Some observed counts ('ons') are less than 10. "
                "This might introduce bias. Consider using cost_likelihood."
            )

        # Calculate total background (data background + optional model background)
        self.bks = (self.r.data.hnd_bk + self.hnd_bk_from_model)[self.hnd_valid]

        # Get squared error on the background (typically from data object)
        self.bks_err2 = self.r.data.hnd_bk_err2[self.hnd_valid]

        # Calculate the number of data points used in the fit
        if self.hnd_valid is ...: # Ellipsis means all data is valid
            self.ndata = math.prod(self.ons.shape)
        else:
            self.ndata = anp.sum(self.hnd_valid) # Sum of True values in the mask

    def chi2(self):
        """
        Calculates the chi-squared statistic.
        
        This method implements the chi-squared formula:
        χ² = Σ[(observed - expected)² / variance]
        
        where:
        - observed is the data count in each bin
        - expected is the model prediction (signal + background)
        - variance includes contributions from data, signal, and background errors
        
        The chi-squared statistic assumes approximately Gaussian-distributed errors.
        For low-count data (< 10 counts per bin), the likelihood statistic may be
        more appropriate.

        Returns:
            float: The calculated chi-squared value.
        """
        # Get expected signal counts and their squared error from the response object
        s, s_err2 = self.r.resp_with_err2()
        s = s[self.hnd_valid] # Select valid bins for signal

        # Ensure signal error is handled correctly (scalar or array)
        if not isinstance(s_err2, (int, float)):
            s_err2 = s_err2[self.hnd_valid] # Select valid bins for signal error

        # Calculate total expected counts (signal + background)
        exps = s + self.bks
        # Calculate squared error on total expected counts (signal error + background error)
        exps_err2 = s_err2 + self.bks_err2
        # Calculate total variance for each bin (Poisson error of 'on' + error of expected)
        # Approximating Var(on) = on
        err2 = self.ons + exps_err2

        # Calculate chi-squared: sum of squared differences divided by variance
        # Use nansum to ignore potential NaN values resulting from division by zero if err2 is 0
        chi2_value = anp.nansum((self.ons - exps) ** 2 / err2)

        return chi2_value


class cost_likelihood(cost):
    """
    Cost function implementing Poisson likelihood statistics (Cash statistic).

    Calculates -2 * log(Likelihood) assuming Poisson distributed observed counts (`on`).
    Suitable for low-count data where chi-squared might be biased.

    Formula: -2 * sum(on * log(exp) - exp - (on * log(on) - on))
    The (on * log(on) - on) part is constant for a given dataset and is included
    in the `offset` for efficiency. `exp` is the total expected count (signal + background).
    
    Likelihood statistics are particularly appropriate when:
    1. Data counts are low (< 10 per bin)
    2. Data follows a Poisson distribution (typical for count data)
    3. Maximum likelihood estimation is desired
    
    This implementation uses the Cash statistic, which is -2 times the log-likelihood
    ratio. The factor of -2 makes the statistic approximately follow a chi-squared
    distribution, facilitating confidence interval estimation.
    
    The implementation handles both data and model backgrounds, and uses special
    functions (xlogy) to properly handle bins with zero counts.

    Attributes:
        hnd_valid (array-like): Boolean mask indicating valid data bins.
        ons (array-like): Observed data counts in valid bins.
        bks (array-like): Background counts (data background + model background) in valid bins.
        offset (float): Pre-calculated constant part of the likelihood formula.
        ndata (int): Number of valid data points (bins) used in the calculation.
    """

    def __init__(self, *args, **kw):
        """
        Initializes the likelihood cost function.

        Args:
            *args: Arguments passed to the base `cost` class constructor (model, data).
            **kw: Keyword arguments passed to the base `cost` class constructor.
        """
        super().__init__(*args, **kw) # Initialize base class

        # Get mask for valid data bins
        self.hnd_valid = self.r.data.hnd_valid
        # Get observed counts
        self.ons = self.r.data.hnd_on
        # Get background counts from data
        self.bks = self.r.data.hnd_bk

        # Select valid bins for observed and background counts
        self.ons = self.ons[self.hnd_valid]
        # Combine data background and model background
        self.bks = (self.bks + self.hnd_bk_from_model)[self.hnd_valid]

        # Pre-calculate the constant offset term: sum(on * log(on) - on)
        # This term depends only on the observed data and doesn't change during fitting.
        if self.r.data._backend == "torch":
            try:
                import torch
                # Use torch.xlogy for 0 * log(0) = 0 handling
                self.offset = -(torch.xlogy(self.ons, self.ons) - self.ons).sum()
            except ImportError:
                logger.error("PyTorch backend selected but torch is not installed for likelihood offset.")
                self.offset = np.nan # Indicate error
        else:
            # Use scipy.special.xlogy for NumPy backend
            self.offset = -(scipy.special.xlogy(self.ons, self.ons) - self.ons).sum()

        # Calculate the number of data points used in the fit
        if self.hnd_valid is ...:
            self.ndata = math.prod(self.ons.shape)
        else:
            self.ndata = anp.sum(self.hnd_valid)

    def chi2(self):
        """
        Calculates the likelihood statistic (-2 * logL).
        
        Note: Despite the method name, it calculates the likelihood statistic,
              not chi-squared, for compatibility with the fitter interface.
        
        This method implements the Cash statistic (Poisson likelihood):
        -2 * logL = -2 * Σ[observed * log(expected) - expected - (observed * log(observed) - observed)]
        
        where:
        - observed is the data count in each bin
        - expected is the model prediction (signal + background)
        - The last term (observed * log(observed) - observed) is constant for a given dataset

          and is pre-calculated in the constructor as the 'offset'
        
        The likelihood statistic is particularly suitable for low-count data where
        the chi-squared statistic may be biased.

        Returns:
            float: The calculated -2 * logL value.
        """
        # Get expected signal counts from the response object for valid bins
        s = self.r.resp()[self.hnd_valid]
        # Calculate total expected counts (signal + background)
        exps = s + self.bks

        # Ensure expected counts are non-negative (log requires positive values)
        # Small epsilon might be needed if exps can be exactly zero, depending on backend.
        # exps = anp.maximum(exps, 1e-9) # Optional: Add epsilon if needed

        # Calculate the log-likelihood term: sum(on * log(exp) - exp)
        if self.r.data._backend == "torch":
            try:
                import torch
                # Use torch.xlogy for safe 0 * log(exp) calculation
                logl_term = (torch.xlogy(self.ons, exps) - exps).sum()
            except ImportError:
                 logger.error("PyTorch backend selected but torch is not installed for likelihood calculation.")
                 return np.inf
        else:
            # Use scipy.special.xlogy for NumPy backend
            logl_term = (scipy.special.xlogy(self.ons, exps) - exps).sum()

        # Combine with the pre-calculated offset
        logl = logl_term + self.offset

        # Return -2 * logL
        # Handle potential NaNs if logl calculation failed
        return -2 * logl if not anp.isnan(logl) else np.inf


class fitter_base(object):
    """
    Abstract base class for fitter implementations.
    
    This class serves as a common interface for different optimization backends
    that can be used to minimize cost functions. Concrete implementations like
    the `fitter` class provide specific optimization algorithms.
    
    Fitters are responsible for:
    1. Configuring optimizers with model parameters
    2. Executing the optimization process
    3. Transferring optimized parameters back to models
    """
    pass


class fitter(fitter_base):
    """
    Fitter class that interfaces with the iminuit Minuit optimizer.

    Provides static methods to:
    1. Create a `Minuit` object from a UWR cost function (`get_minuit`).
    2. Transfer parameter states (values, errors, limits, fixed status)

       between UWR model objects and `Minuit` optimizer objects
       (`vas_transfer`, `model2optimizer`, `optimizer2model`).
    """

    @staticmethod
    def get_minuit(c):
        """
        Creates and configures an iminuit.Minuit object from a cost function.
        
        This method sets up a Minuit optimizer with the appropriate configuration
        for minimizing the provided cost function. It handles:
        
        1. Parameter initialization with values from the cost function's variables
        2. Setting parameter names, step sizes/errors, and limits
        3. Configuring fixed/free status for each parameter
        4. Setting the appropriate error definition (1.0 for chi-squared, 0.5 for likelihood)
        5. Configuring gradient calculation if available
        
        The resulting Minuit object is ready to be used for optimization with
        methods like migrad(), hesse(), minos(), etc.

        Args:
            c (cost_base): The cost function object (e.g., cost_chi2, cost_likelihood, cost_sum).
                           A deep copy is made to avoid modifying the original.

        Returns:
            iminuit.Minuit: A configured Minuit optimizer instance ready for fitting.
        """
        # Work with a copy of the cost function
        c = copy.deepcopy(c)
        vas = c.vas # Get the variables associated with the cost function

        # Get initial parameter values
        value_init = vas.get_input()
        # Ensure initial values are standard Python floats (Minuit requirement)
        value_init = list(
            map(
                lambda item: item.item() if hasattr(item, 'item') else float(item),
                value_init,
            )
        )

        # Create the Minuit object, passing the cost function and initial values
        m = Minuit(c, value_init)

        # Configure Minuit parameters based on the cost function's variables
        names = vas.get_names()
        m.parameters = names # Ensure parameter names match

        for name in names:
            var = vas[name] # Get the variable object by name
            # Set initial step size/error
            if var.error is not None:
                m.errors[name] = float(var.error)
            # Set parameter limits
            m.limits[name] = (
                float(var.low) if var.low is not None else None,
                float(var.up) if var.up is not None else None,
            )
            # Set fixed status
            fixed = var.kw.get("fixed", False)
            m.fixed[name] = fixed

        # Set Minuit's error definition level (1.0 for chi-squared/likelihood)
        m.errordef = Minuit.LEAST_SQUARES if isinstance(c, cost_chi2) else Minuit.LIKELIHOOD # 1.0 for chi2, 0.5 for -2lnL

        # Configure Minuit behavior (e.g., handling NaNs)
        # Throwing NaN helps in debugging issues within the cost function
        m.throw_nan = True # Recommended setting
        if logger.isEnabledFor(logging.DEBUG):
            m.print_level = 1 # Print more info during fit if debugging

        # Set gradient function if available from the cost object
        if hasattr(c, 'grad') and c.grad is not None:
            m.gradient = c.grad
            logger.debug("Gradient function assigned to Minuit object.")

        return m

    @staticmethod
    def vas_transfer(obj1, obj2):
        """
        Transfers variable states between a UWR model and an optimizer object.

        Dispatches to either `model2optimizer` or `optimizer2model` based on
        the types of the input objects.

        Args:
            obj1: The source object (model or optimizer).
            obj2: The destination object (optimizer or model).

        Returns:
            bool: True if transfer was successful, False or NotImplemented otherwise.
        """
        if isinstance(obj1, models._core_model.base_model) and isinstance(obj2, Minuit):
            # Model -> Optimizer
            return fitter.model2optimizer(obj1, obj2)
        elif isinstance(obj1, Minuit) and isinstance(obj2, models._core_model.base_model):
            # Optimizer -> Model
            return fitter.optimizer2model(obj1, obj2)
        else:
            logger.warning(f"vas_transfer not implemented for types: {type(obj1)} -> {type(obj2)}")
            return NotImplemented

    @staticmethod
    def model2optimizer(model, opt):
        """
        Transfers parameter states from a UWR model to a Minuit optimizer.

        Updates the optimizer's parameter values, errors (step sizes), limits,
        and fixed status based on the model's current variable states.
        
        This method is typically used to:
        1. Initialize a Minuit optimizer with updated parameter values from a model
        2. Ensure consistency between model and optimizer parameter states
        3. Prepare for a new fit with modified parameter constraints
        
        The method checks for parameter name consistency between the model and optimizer,
        and logs warnings if there are mismatches.

        Args:
            model (models.base_model): The source UWR model.
            opt (iminuit.Minuit): The destination Minuit optimizer object.

        Returns:
            bool: True if transfer was successful.
        """
        if isinstance(opt, Minuit):
            vas = model._vas # Get variables from the model
            m = opt          # Alias for the Minuit object

            # Check for consistency in parameter names
            opt_params = set(list(m.parameters))
            model_params = set(vas.get_names())
            if opt_params != model_params:
                logger.warning(f"Parameter name mismatch between model and optimizer: "
                               f"Optimizer only: {opt_params - model_params}, "
                               f"Model only: {model_params - opt_params}")

            # Transfer states for common parameters
            common_params = opt_params & model_params
            for name in common_params:
                var = vas[name]
                m.values[name] = float(var.value) # Set value
                if var.error is not None:
                    m.errors[name] = float(var.error) # Set error/step size
                m.limits[name] = (
                    float(var.low) if var.low is not None else None,
                    float(var.up) if var.up is not None else None,
                ) # Set limits
                m.fixed[name] = var.kw.get("fixed", False) # Set fixed status
            logger.debug(f"Transferred states for {len(common_params)} parameters from model to optimizer.")
            return True
        else:
            logger.error("model2optimizer requires an iminuit.Minuit object as the second argument.")
            return False # Indicate failure or not implemented

    @staticmethod
    def optimizer2model(opt, model):
        """
        Transfers parameter states from a Minuit optimizer back to a UWR model.

        Updates the model's variable values and errors based on the optimizer's
        state, typically after a fit has been performed. Limits and fixed status
        are usually not transferred back as they are properties of the fit setup.
        
        This method is typically used to:
        1. Update a model with optimized parameter values after fitting
        2. Retrieve parameter uncertainties estimated by the optimizer
        3. Prepare the model for evaluation with the best-fit parameters
        
        The method handles parameter name mismatches gracefully, transferring
        only the parameters that exist in both the optimizer and model.

        Args:
            opt (iminuit.Minuit): The source Minuit optimizer object.
            model (models.base_model): The destination UWR model.

        Returns:
            bool: True if transfer was successful.
        """
        if isinstance(opt, Minuit):
            vas = model._vas # Get variables from the model
            m = opt          # Alias for the Minuit object

            # Check for consistency in parameter names
            opt_params = set(list(m.parameters))
            model_params = set(vas.get_names())
            if opt_params != model_params:
                logger.warning(f"Parameter name mismatch between optimizer and model: "
                               f"Optimizer only: {opt_params - model_params}, "
                               f"Model only: {model_params - opt_params}")

            # Transfer states for common parameters
            common_params = opt_params & model_params
            for name in common_params:
                # Update model variable value from optimizer result
                vas[name].value = m.values[name]
                # Update model variable error from optimizer result
                if name in m.errors: # Check if error exists in Minuit object
                    vas[name].error = m.errors[name]
                else:
                    vas[name].error = None # Or handle as appropriate if error is missing
                # Optionally update fixed status if needed, though usually not transferred back
                # vas[name].kw['fixed'] = m.fixed[name]
            logger.debug(f"Transferred states for {len(common_params)} parameters from optimizer to model.")
            return True
        else:
            logger.error("optimizer2model requires an iminuit.Minuit object as the first argument.")
            return False # Indicate failure or not implemented
