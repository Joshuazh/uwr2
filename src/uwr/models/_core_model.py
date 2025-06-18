"""
Core model definitions for the uwr package.

This module provides the fundamental building blocks for defining and composing
astronomical source models. It includes base classes like `base_model` and
`model_expr` for handling parameters, evaluation, serialization, and
composition through arithmetic operations (+, *, -).

Key components:
- `_base_model`: An internal base class, not intended for direct use.
- `base_model`: The primary base class for all specific source models (e.g., spectral, spatial).
  Handles parameter management (`vas`), serialization (`get_json`, `create_from_json`, `save`, `load`),
  and basic arithmetic operations for model composition.
- `model_expr`: Base class for models composed of other models (e.g., `model_sum`, `model_scale`).
  Manages the combined parameters and evaluation logic.
- `model_sum`: Represents the sum of multiple models.
- `model_scale`: Represents a model multiplied by a scalar variable.
- `model_mul`: Represents the product of multiple models.
- `energy_density`: Abstract base class for models providing energy density flux.
- `base_sed`: Base class for spectral energy distribution (SED) models.
- `base_space`: Base class for spatial models.
- `sed_space`: Represents a combined spectral and spatial model, typically formed by multiplying
  a `base_sed` and a `base_space` model.
- `vas_transfer`: Utility function to transfer parameter values between compatible models.
- `load`, `create`: Functions to deserialize models from files or dictionaries.
"""
from abc import abstractmethod
from typing import Any, Optional, Tuple, Dict, List, Union

import copy
import numpy as np
import os
import math
import json
import logging

from .. import util
from . import base_variable

logger = logging.getLogger(__name__)


class _base_model(json.JSONDecodeError):
    """
    Internal base class for models.

    Provides foundational attributes and methods. Inherits from JSONDecodeError
    likely for historical reasons or specific error handling needs, though unusual.
    Not intended for direct instantiation or subclassing by users.
    """

    def __init__(self) -> None:
        """Initializes internal flux cache attributes."""
        self._flux = None  # Cache for differential flux
        self._flux_inte = None  # Cache for integrated flux
        # self._parameters=None # Deprecated or internal parameter storage

    def get_center(self) -> Tuple[Optional[float], Optional[float]]:
        """
        Returns the spatial center coordinates (e.g., RA, Dec) of the model.

        Returns:
            tuple: A tuple containing (center_coord1, center_coord2), or (None, None)
                   if the model doesn't have a defined spatial center.
        """
        return None, None

    @property
    def vas(self) -> base_variable.variable_expr:
        """
        Gets a deep copy of the variable expression (`variable_expr`) associated with the model.

        The `variable_expr` manages the model's parameters. Returning a deep copy
        ensures that modifications to the returned object don't affect the internal state.
        """
        return copy.deepcopy(self._vas)

    @vas.setter
    def vas(self, value: base_variable.variable_expr) -> None:
        """
        Sets the variable expression (`variable_expr`) for the model using a deep copy.

        Args:
            value: The `variable_expr` object to set.
        """
        self._vas = copy.deepcopy(value)

    @property
    def parameters(self) -> List[Union[int, float]]:
        """
        Gets the current values of the model's input parameters.

        This is an alias for `self._vas.get_input()`.
        """
        return self._vas.get_input()

    @parameters.setter
    def parameters(self, values: List[Union[int, float]]) -> None:
        """
        Sets the values of the model's input parameters.

        This is an alias for `self._vas.set_input(values)`.

        Args:
            values: A list of numerical values corresponding to the model's input parameters.
        """
        return self._vas.set_input(values)

    # will cause bug in model fitters
    # @property
    # def _cache_parameters(self) -> List[Union[int, float]]:
    #     r"""
    #     Gets the current values of the model's input parameters (cached implementation).

    #     This property is intended for potential speedup in specific backends (like
    #     those without automatic differentiation) by caching results. It checks if
    #     the parameters have changed before recalculating.
    #     Note: Standard backends like PyTorch might not benefit significantly.
    #     """
    #     return self._vas.get_input()

    # @_cache_parameters.setter
    # def _cache_parameters(self, values: np.ndarray) -> None:
    #     r"""
    #     Sets the model's input parameters with caching logic.

    #     If the new values are the same as the current ones, it returns early
    #     to avoid unnecessary updates and cache invalidation. Otherwise, it updates
    #     the parameters and clears the flux cache (`_cachedv_flux`). It also ensures
    #     that parameters of any sub-elements (in composite models) are refreshed.

    #     Args:
    #         values: A NumPy array of numerical values for the parameters.
    #     """
    #     temp = self._vas.get_input()
    #     # Check if parameters actually changed to potentially skip updates
    #     if all(item1 == item2 for item1, item2 in zip(temp, values)):
    #         # Speedup for optimization algorithms like migrad that might set the same parameters repeatedly
    #         return
    #     else:
    #         self._vas.set_input(values)
    #         # Invalidate cached flux value if parameters change
    #         self._cachedv_flux = None

    #         # Ensure parameters of composite elements are also updated (if applicable)
    #         if hasattr(self, "_elements"):
    #             for i in range(len(self._elements)):
    #                 # Recursively set parameters for sub-models
    #                 self._elements[i].parameters = self._elements[i]._vas.get_input()

    @abstractmethod
    def flux(self, *args, **kw) -> Union[float, np.ndarray]:
        """
        Abstract method to calculate the differential flux of the model.

        Subclasses must implement this method to define how the model's flux
        (e.g., photons / TeV / cm^2 / s) is calculated based on input coordinates
        (like energy `tevs`, spatial coordinates `ras`, `decs`).

        Args:
            *args: Positional arguments specific to the subclass implementation (e.g., energy bins).
            **kw: Keyword arguments specific to the subclass implementation.

        Returns:
            The calculated differential flux, typically a float or NumPy array.

        Raises:
            NotImplementedError: If the subclass does not implement this method.
        """
        logger.error(f"flux not implemented for {self}")
        raise NotImplementedError
        # return NotImplemented # This line is unreachable due to raise

    # def _cache_flux(self, **kw) -> Union[float, np.ndarray]:
    #     """
    #     Internal method to get the cached flux value.

    #     If the cache (`_cachedv_flux`) is empty, it calls the actual `flux`
    #     calculation method (likely intended to be `self.flux`, though written
    #     as `self._cache_flux` recursively here, which seems incorrect)
    #     and stores the result.

    #     Args:
    #         **kw: Keyword arguments passed to the flux calculation.

    #     Returns:
    #         The cached flux value. Does not return a copy.
    #     """
    #     # Potential bug: Recursively calls itself instead of self.flux(**kw)
    #     if self._cachedv_flux is None:
    #         self._cachedv_flux = self.flux(**kw) # Corrected to call self.flux

    #     return self._cachedv_flux

    def __repr__(self) -> str:
        """Returns a string representation of the model, including its name and variables."""
        return f"<{self.name} ({repr(self._vas)})>"

    def _repr_html_(self) -> str:
        """Returns an HTML representation of the model for Jupyter notebooks."""
        # Reuse the HTML representation from variable_expr
        vas_html = self._vas._repr_html_() if hasattr(self._vas, '_repr_html_') else str(self._vas)
        
        # Get additional header content (can be overridden by subclasses)
        header_content = self._get_header_content() if hasattr(self, '_get_header_content') else ""
        
        return f"""
        <div style="border: 1px solid #ddd; padding: 10px; border-radius: 5px; background-color: #f9f9f9; margin-bottom: 10px;">
            <h4 style="color: #2980b9; margin-top: 0;">{self.name} (<code style="color: #c0392b; background-color: #ecf0f1; padding: 2px 4px; border-radius: 3px;">{self.__class__.__name__}</code>)</h4>
            {header_content}
            {vas_html}
        </div>
        """

    def _get_header_content(self) -> str:
        """
        Returns additional content to be inserted after the name/class header.
        
        This method can be overridden by subclasses to add custom information
        (e.g., unit, epiv for SED models).
        
        Returns:
            HTML string with additional header content, or empty string.
        """
        return ""


class base_model(_base_model):
    """
    Base class for specific astronomical source models (e.g., spectral, spatial).

    This class provides the core functionality for models, including:
    - Parameter management via `variable_expr` (`vas`).
    - Naming (`name`).
    - Serialization and deserialization (`get_json`, `create_from_json`, `save`, `load`).
    - Support for model composition using arithmetic operators (`+`, `-`, `*`).
    - Deep copying (`__deepcopy__`).

    Attributes:
        _name (Optional[str]): The custom name assigned to the model instance.
        _vas (base_variable.variable_expr): Manages the model's parameters.
        _keys (List[str]): Stores the keys of keyword arguments passed during initialization,
                           used for serialization and deep copying.
    """
    def __init__(self, *variables: base_variable.variable_base, **kw: Any) -> None:
        """
        Initializes a base_model instance.

        Args:
            *variables: Positional arguments representing the model's parameters
                        (instances of `variable_base` subclasses). The order matters.
            **kw: Keyword arguments for additional configuration or attributes specific
                  to subclasses (e.g., `unit`, `epiv` for SED models). These are stored
                  in `_keys` and set as attributes on the instance.
        """
        super().__init__()

        # Attributes typically managed by the top-level model instance
        self._name: Optional[str] = None
        # Initialize the variable expression manager with the provided variables
        self._vas: base_variable.variable_expr = base_variable.variable_expr(*variables)

        # Store keyword arguments as attributes
        for key, value in kw.items():
            setattr(self, key, value)

        # Keep track of the keyword argument keys for serialization/copying
        self._keys: List[str] = list(kw.keys())

    def __deepcopy__(self, memo: Dict) -> 'base_model':
        """
        Creates a deep copy of the model instance.

        Ensures that the variable expression and other attributes are properly copied.

        Args:
            memo: The memo dictionary used by `copy.deepcopy`.

        Returns:
            A new, independent instance of the model.
        """
        # Retrieve keyword arguments stored during initialization
        kw = {key: getattr(self, key) for key in self._keys}
        # Create a new instance with copied variables and keyword arguments
        # Note: _vas._elements_output provides the underlying variable objects
        obj = self.__class__(*self._vas._elements_output, **kw)
        # Copy the name attribute
        obj._name = self._name
        return obj

    @classmethod
    def create(cls) -> 'base_model':
        """
        Class method intended for creating specific model instances (e.g., from presets).

        Should be implemented by subclasses if specific creation logic is needed.

        Returns:
            A new model instance.

        Raises:
            NotImplementedError: If not implemented by the subclass.
        """
        return NotImplemented # Should return an instance or raise

    @property
    def name(self) -> str:
        """
        Gets the name of the model.

        Returns the custom assigned name (`_name`) if set, otherwise defaults
        to the class name.
        """
        if self._name is not None:
            return self._name
        else:
            return self.__class__.__name__

    @name.setter
    def name(self, value: str) -> None:
        """
        Sets a custom name for the model instance.

        Args:
            value: The desired name string.
        """
        self._name = value

    def __radd__(self, other: Union[int, 'base_model']) -> 'model_sum':
        """Right addition: Handles `0 + model`."""
        return self.__add__(other)

    def __add__(self, other: Union[int, 'base_model']) -> 'model_sum':
        """
        Adds this model to another model or zero.

        If `other` is 0, wraps the current model in `model_sum`.
        If `other` is a `base_model`, creates a `model_sum` containing both.

        Args:
            other: The model or zero to add.

        Returns:
            A `model_sum` instance representing the addition.

        Raises:
            TypeError: If `other` is not 0 or a `base_model` instance.
        """
        if other == 0: # Allows sum(models) starting with 0
            return model_sum(self)

        if not isinstance(other, base_model):
            return NotImplemented # Standard way to indicate unsupported operation

        return model_sum(self, other)

    def __sub__(self, other: 'base_model') -> 'model_sum':
        """
        Subtracts another model from this model.

        Implemented as `self + (-1 * other)`.

        Args:
            other: The model to subtract.

        Returns:
            A `model_sum` instance representing the subtraction.

        Raises:
            TypeError: If `other` is not a `base_model` instance.
        """
        if not isinstance(other, base_model):
            return NotImplemented
        # Subtraction is addition with a negatively scaled model
        return model_sum(self, model_scale(other, scale=-1))

    def __mul__(self, other: Union[float, int, 'base_model', base_variable.variable_base]) -> Union['sed_space', 'model_mul', 'model_scale']:
        """
        Multiplies this model by a scalar, another model, or a variable.

        - If `other` is a number, it's wrapped in `variable_const`.
        - If `other` is a `base_model`:
            - Tries to create a specialized `sed_space` model (if one is SED and the other is spatial).
            - Otherwise, creates a generic `model_mul`.
        - If `other` is a `variable_base`, creates a `model_scale`.

        Args:
            other: The scalar, model, or variable to multiply by.

        Returns:
            A `sed_space`, `model_mul`, or `model_scale` instance representing the product.

        Raises:
            TypeError: If `other` has an unsupported type.
        """
        # Allow multiplication by constants
        if hasattr(other, "__float__"): # Check if it can be treated as a number
            other = base_variable.variable_const(float(other))

        if isinstance(other, base_model):
            # Check if specialized sed*space multiplication applies
            # Assumes sed_space is imported or defined later
            out = sed_space.create(self, other)
            if out is None: # If not sed*space, use generic multiplication
                out = model_mul(self, other)
            return out
        elif isinstance(other, base_variable.variable_base):
            # Multiplication by a variable results in scaling
            return model_scale(self, other)
        else:
            return NotImplemented

    def __rmul__(self, other: Union[float, int, 'base_model', base_variable.variable_base]) -> Union['sed_space', 'model_mul', 'model_scale']:
        """Right multiplication: Handles `scalar * model` or `variable * model`."""
        return self.__mul__(other)

    def get_json(self) -> Dict[str, Any]:
        """
        Serializes the model configuration to a JSON-compatible dictionary.

        Includes class name, instance name, variable expression details, and
        keyword arguments used during initialization.

        Returns:
            A dictionary representing the model's state.
        """
        re = {
            "__class__.__name__": self.__class__.__name__, # Store class name for reconstruction
            "name": self._name, # Store instance name
            "vas": self._vas.get_json(), # Serialize the variable manager
            "_kw": {key: getattr(self, key) for key in self._keys}, # Store original keyword args
        }
        return re

    @classmethod
    def create_from_json(cls, info: Dict[str, Any]) -> 'base_model':
        """
        Deserializes a model instance from a JSON-compatible dictionary.

        Reconstructs the variable expression and keyword arguments to create
        a new instance of the correct class.

        Args:
            info: The dictionary created by `get_json`.

        Returns:
            A new model instance reconstructed from the dictionary.
        """
        # Recreate the variable expression from its serialized form
        vas = base_variable.variable_expr.create_from_json(info["vas"])
        # Extract the individual variable objects
        variables = vas._elements # Note: Accessing protected member
        # Get the original keyword arguments
        kw = info["_kw"]
        # Create a new instance of the class
        obj = cls(*variables, **kw)
        # Restore the instance name
        obj.name = info["name"]
        return obj

    def save(self, outfile: str) -> None:
        """
        Saves the model's JSON representation to a file.

        Creates the output directory if it doesn't exist.

        Args:
            outfile: The path to the file where the model should be saved.
        """
        outfile = os.path.abspath(outfile)
        outdir = os.path.dirname(outfile)
        if not os.path.exists(outdir):
            os.makedirs(outdir)

        info = self.get_json()
        # Wrap the model info with a header for identification
        info_disk = {"header": "model", "info": info}
        with open(outfile, "w") as f:
            json.dump(info_disk, f, indent=4) # Save as formatted JSON


# Registry for models (currently unused)
# _sources_registered=[]
# def register(cls):
#     _sources_registered.append({"name":cls.__name__,"__class__":cls})


def create(content: Dict[str, Any], *args, **kw) -> Optional[base_model]:
    """
    Factory function to create a model instance from a dictionary (e.g., loaded from JSON).

    Identifies the correct model class based on "__class__.__name__" stored in the
    dictionary and calls its `create_from_json` method.

    Args:
        content: The dictionary containing the serialized model data, including a "header".
        *args: Additional arguments (currently unused).
        **kw: Additional keyword arguments (currently unused).

    Returns:
        The reconstructed model instance, or None if the header is incorrect or
        the class cannot be found.
    """
    # Check if the dictionary represents a model
    if content.get("header") != "model":
        logger.warning("Dictionary does not represent a saved model (missing or incorrect 'header').")
        return None

    info_model = content["info"]
    classname = info_model.get("__class__.__name__")
    if not classname:
        logger.warning("Model dictionary missing '__class__.__name__'.")
        return None

    # Find the corresponding model class among all subclasses of base_model
    models = util.py.all_subclasses(base_model)
    for item in models:
        if item.__name__ == classname:
            # Found the class, delegate creation to its method
            return item.create_from_json(info_model)

    logger.warning(f"Model class '{classname}' not found.")
    return None


def load(infile: str, *args, **kw) -> Optional[base_model]:
    """
    Loads a model from a JSON file.

    Reads the file, parses the JSON, and uses the `create` function to
    reconstruct the model instance.

    Args:
        infile: Path to the JSON file containing the saved model.
        *args: Additional arguments passed to `create`.
        **kw: Additional keyword arguments passed to `create`.

    Returns:
        The loaded model instance, or None if loading fails.
    """
    try:
        with open(infile) as f:
            content = json.load(f)
        return create(content, *args, **kw)
    except FileNotFoundError:
        logger.error(f"Model file not found: {infile}")
        return None
    except json.JSONDecodeError:
        logger.error(f"Error decoding JSON from model file: {infile}")
        return None
    except Exception as e:
        logger.error(f"An unexpected error occurred while loading model from {infile}: {e}")
        return None


def vas_transfer(model1: base_model, model2: base_model) -> None:
    """
    Transfers parameter values, bounds, and errors from model1 to model2.

    Matches parameters by name. Only transfers parameters present in both models.
    Useful for initializing one model with the fitted parameters of another
    compatible model.

    Args:
        model1: The source model.
        model2: The destination model (will be modified).
    """
    v1 = model1._vas  # Source variable expression (view)
    v2 = model2._vas  # Destination variable expression (view)

    names1 = set(v1.get_names())
    names2 = set(v2.get_names())

    # Warn if parameter sets are not identical
    if names1 != names2:
        logger.debug(f"Variable sets differ between models for vas_transfer:")
        logger.debug(f"  Model 1 only: {names1 - names2}")
        logger.debug(f"  Model 2 only: {names2 - names1}")

    # Transfer parameters common to both
    common_names = names1 & names2
    if not common_names:
        logger.warning("No common variables found between models for vas_transfer.")
        return

    logger.debug(f"Transferring common variables: {common_names}")
    for name in common_names:
        try:
            v2[name].value = v1[name].value
            # Transfer bounds and errors if they exist on the source variable
            if hasattr(v1[name], 'up'): v2[name].up = v1[name].up
            if hasattr(v1[name], 'low'): v2[name].low = v1[name].low
            if hasattr(v1[name], 'error'): v2[name].error = v1[name].error
        except Exception as e:
            logger.warning(f"Could not transfer variable '{name}': {e}")


# Example of a constant model (commented out)
# class model_const(base_model):
#     def __init__(self,const=None,**kw) -> None:
#         if const is None:
#             const=variable("const",1)
#         super().__init__(const,**kw)
#
#     def flux(self,**kw):
#         c,=self._vas.get_output()
#         return c


class model_expr(base_model):
    """
    Base class for models composed of other models (e.g., sum, product, scale).

    Manages the combined variable expression (`vas`) of its constituent elements
    and provides mechanisms for accessing and setting attributes potentially
    shared across elements.

    Attributes:
        _elements (List[base_model]): The list of constituent model instances.
        _vas (base_variable.variable_expr): The combined variable expression for all elements.
        _keys (List[str]): Keys of keyword arguments passed during initialization.
    """

    # def __setattr__(self, name, value):
    #     if name in ["epiv","unit"]:
    #         logger.error(f"Setting {name} directly on {self.__class__.__name__} is not allowed.")
    #     else:
    #         return super().__setattr__(name, value)
    
    
    # def __setattr__(self, __name: str, __value: Any) -> None:
    #     """
    #     Custom attribute setting.

    #     If the attribute name corresponds to a keyword argument provided during
    #     initialization (`_keys`), it attempts to set this attribute recursively
    #     on all constituent `_elements`. Otherwise, it performs a standard attribute set
    #     on the `model_expr` instance itself.

    #     This allows setting shared properties (like `epiv` or `unit`) across
    #     all components of a composite model simultaneously.

    #     Args:
    #         __name: The name of the attribute to set.
    #         __value: The value to set the attribute to.
    #     """
    #     # Helper function to recursively set attributes on elements
    #     def set_v_through_k(eles: List[base_model], key: str, value: Any) -> None:
    #         for ele in eles:
    #             if isinstance(ele, base_model):
    #                 # Use object.__setattr__ to bypass potential custom __setattr__ in elements
    #                 object.__setattr__(ele, key, value)
    #             elif isinstance(ele, model_expr):
    #                 # Recursively call for nested model expressions
    #                 set_v_through_k(object.__getattribute__(ele, "_elements"), key, value)
    #             else:
    #                 # Should not happen if _elements only contains models
    #                 logger.error(f"Unexpected element type in model_expr: {type(ele)}")
    #                 raise TypeError(
    #                     f"Inner error: only base_model and model_expr are allowed in _elements, found {type(ele)}"
    #                 )

    #     #Check if the attribute name is one of the keywords managed by this expression
    #     #Need to check if _keys exists first, as __setattr__ is called during __init__
    #     if hasattr(self, "_keys") and __name in object.__getattribute__(self, "_keys"):
    #         # If it's a managed key, propagate the setting to elements
    #          set_v_through_k(object.__getattribute__(self, "_elements"), __name, __value)
    #          # Also set it on the model_expr itself if needed (optional, depends on desired behavior)
    #          # object.__setattr__(self, __name, __value)
    #     else:
    #         # Otherwise, set the attribute normally on the model_expr instance
    #         object.__setattr__(self, __name, __value)


    # def __getattribute__(self, __name: str) -> Any:
    #     """
    #     Custom attribute access.

    #     If the attribute name corresponds to a keyword argument (`_keys`), it
    #     retrieves the attribute's value from all constituent `_elements` and
    #     returns them in a dictionary, keyed by element name. Otherwise, it
    #     performs standard attribute access on the `model_expr` instance.

    #     Args:
    #         __name: The name of the attribute to get.

    #     Returns:
    #         The attribute value, or a dictionary of values if the attribute is
    #         managed across elements.
    #     """
    #     # Helper function to recursively get attributes from elements
    #     def get_v_from_k(eles: List[base_model], key: str) -> Dict[str, Any]:
    #         vs = {}
    #         for ele in eles:
    #             v = None
    #             ele_name = object.__getattribute__(ele, "name") # Get element name safely
    #             if isinstance(ele, base_model):
    #                 try:
    #                     # Use object.__getattribute__ to bypass potential custom __getattribute__
    #                     v = object.__getattribute__(ele, key)
    #                 except AttributeError:
    #                     v = None # Attribute might not exist on all elements
    #             elif isinstance(ele, model_expr):
    #                 # Recursively call for nested model expressions
    #                 v = get_v_from_k(object.__getattribute__(ele, "_elements"), key)
    #             else:
    #                 logger.error(f"Unexpected element type in model_expr: {type(ele)}")
    #                 raise TypeError(
    #                     f"Inner error: only base_model and model_expr are allowed in _elements, found {type(ele)}"
    #                 )
    #             vs[ele_name] = v
    #         return vs

    #     # Need to check for _keys existence first
    #     try:
    #         keys = object.__getattribute__(self, "_keys")
    #         elements_exist = hasattr(self, "_elements") # Check if elements are initialized
    #     except AttributeError:
    #         # If _keys doesn't exist yet (during early __init__), perform standard access
    #         return object.__getattribute__(self, __name)

    #     # If it's a managed key and elements exist, get values from elements
    #     if elements_exist and __name in keys:
    #         return get_v_from_k(object.__getattribute__(self, "_elements"), __name)
    #     else:
    #         # Otherwise, perform standard attribute access
    #         return object.__getattribute__(self, __name)


    @property
    def vas(self) -> base_variable.variable_expr:
        """Gets a deep copy of the combined variable expression."""
        # Overrides _base_model.vas to ensure deep copy behavior
        return copy.deepcopy(self._vas)

    @vas.setter
    def vas(self, value: base_variable.variable_expr) -> None:
        """
        Sets the combined variable expression using a deep copy.

        Crucially, it also updates the `_vas` attribute of each constituent
        `_elements` to point to the corresponding sub-expression within the
        newly set combined `variable_expr`. This keeps the parameter management
        consistent between the composite model and its parts.

        Args:
            value: The combined `variable_expr` to set.
        """
        self._vas = copy.deepcopy(value)

        # Function to recursively update _vas references in elements
        def refresh_element_vas(model: 'model_expr') -> None:
            if not hasattr(model, '_elements') or not hasattr(model, '_vas'):
                 return # Not fully initialized yet or not a model_expr
            if not hasattr(model._vas, '_elements_output'):
                 logger.warning(f"Combined vas for {model.name} seems incomplete (_elements_output missing). Cannot refresh element vas.")
                 return

            if len(model._elements) != len(model._vas._elements_output):
                logger.warning(f"Mismatch between number of elements ({len(model._elements)}) and vas outputs ({len(model._vas._elements_output)}) in {model.name}. Cannot refresh element vas.")
                return

            for i in range(len(model._elements)):
                # Assign the corresponding sub-expression to the element's _vas
                # Note: Assigning the view, not a deep copy, is intended here
                # so parameter changes propagate correctly.
                model._elements[i]._vas = model._vas._elements_output[i]
                # Recurse if the element is also a composite model
                if isinstance(model._elements[i], model_expr):
                    refresh_element_vas(model._elements[i])

        # Start the refresh process from the current model
        refresh_element_vas(self)


    @property
    def elements(self) -> List[base_model]:
        """Gets a list containing deep copies of the constituent model elements."""
        return [copy.deepcopy(item) for item in self._elements]

    def __init__(self, *models: base_model, **kw: Any) -> None:
        """
        Initializes a model expression.

        Args:
            *models: The constituent model instances.
            **kw: Keyword arguments intended to be managed across elements (e.g., `unit`).
                  These keys are stored in `_keys`.
        """
        # Initialize the base part (flux caches etc.)
        _base_model.__init__(self)

        self._name: Optional[str] = None
        # Store deep copies of the input models to ensure independence
        self._elements: List[base_model] = list(copy.deepcopy(models))
        # Create the combined variable expression from the elements' vas
        # This links the parameters of the elements together.
        combined_vas = base_variable.variable_expr(*[item._vas for item in self._elements])
        # Use the vas setter to ensure element vas references are updated correctly
        self.vas = combined_vas
        # Store the keys of keyword arguments managed by this expression
        self._keys: List[str] = list(kw.keys())
        # Set the keyword arguments themselves (using custom __setattr__)
        for key, value in kw.items():
             setattr(self, key, value)


    # --- Parameter properties override base_model to use the combined _vas ---
    @property
    def parameters(self) -> List[Union[int, float]]:
        """Gets the input parameters from the combined variable expression."""
        return self._vas.get_input()

    @parameters.setter
    def parameters(self, values: List[Union[int, float]]) -> None:
        """Sets the input parameters in the combined variable expression."""
        # Setting via combined _vas automatically propagates to elements if vas.setter worked correctly
        return self._vas.set_input(values)

    # @property
    # def _cache_parameters(self) -> List[Union[int, float]]:
    #     """Gets input parameters with caching logic (using combined vas)."""
    #     return self._vas.get_input()

    # @_cache_parameters.setter
    # def _cache_parameters(self, values: np.ndarray) -> None:
    #     """Sets input parameters with caching logic (using combined vas)."""
    #     temp = self._vas.get_input()
    #     if all(item1 == item2 for item1, item2 in zip(temp, values)):
    #         return
    #     else:
    #         self._vas.set_input(values)
    #         # Invalidate flux caches (assuming flux depends on parameters)
    #         self._flux = None
    #         self._flux_inte = None
    #         self._cachedv_flux = None # Also clear the other cache if used

    #         # Explicitly update parameters in elements using their own setters
    #         # This might seem redundant if vas setter works perfectly, but adds robustness.
    #         # It ensures element-specific logic in their parameter setters is triggered.
    #         # This assumes the parameter order in 'values' matches the combined vas input order.
    #         # We need to correctly slice 'values' for each element.
    #         current_idx = 0
    #         for i in range(len(self._elements)):
    #              num_params_element = len(self._elements[i].parameters) # Get number of params for this element
    #              element_params = values[current_idx : current_idx + num_params_element]
    #              # Use the element's own parameter setter (could be standard or cached version)
    #              self._elements[i].parameters = element_params # Or _cache_parameters if that's intended
    #              current_idx += num_params_element


    def __deepcopy__(self, memo: Dict) -> 'model_expr':
        """Creates a deep copy of the model expression and its elements."""
        kw = {key: getattr(self, key) for key in self._keys}
        # Deep copy elements individually before passing to constructor
        copied_elements = [copy.deepcopy(el, memo) for el in self._elements]
        obj = self.__class__(*copied_elements, **kw)
        # Copy the name if it exists
        obj._name = getattr(self, "_name", None)
        # Memoization is handled by copy.deepcopy and the memo dict
        return obj

    # --- Disk input and output ---
    def get_json(self) -> Dict[str, Any]:
        """
        Serializes the model expression to a JSON-compatible dictionary.

        Includes the class name, instance name (if set), and serialized representations
        of all constituent elements. Keyword arguments (`_keys`) are implicitly
        handled by serializing elements which should contain them.
        """
        re = {
            "__class__.__name__": self.__class__.__name__,
        }
        # Only include name if it's explicitly set on the expression itself
        if hasattr(self, "_name") and self._name is not None:
            re["name"] = self._name

        # Recursively serialize each element
        re["elements"] = [item.get_json() for item in self._elements]
        # Keyword arguments (_kw) are not stored directly here, assumed to be part of elements' JSON
        return re

    @classmethod
    def create_from_json(cls, info: Dict[str, Any]) -> 'model_expr':
        """
        Deserializes a model expression instance from a JSON-compatible dictionary.

        Recursively deserializes all elements based on their stored class names
        and then creates a new instance of this `model_expr` subclass.

        Args:
            info: The dictionary created by `get_json`.

        Returns:
            A new model expression instance reconstructed from the dictionary.
        """
        instance_name = info.pop("name", None) # Get name if present
        elements_info = info.get("elements", [])
        if not elements_info:
             logger.warning(f"No 'elements' found in JSON for {cls.__name__}. Creating an empty instance.")
             return cls() # Return empty instance if no elements


        reconstructed_models = []
        # Find all available model classes
        available_models = {item.__name__: item for item in util.py.all_subclasses(base_model)}

        for element_info in elements_info:
            classname = element_info.get("__class__.__name__")
            if not classname:
                logger.warning("Element info missing '__class__.__name__'. Skipping.")
                continue

            model_class = available_models.get(classname)
            if model_class:
                try:
                    # Delegate creation to the element's class method
                    reconstructed_models.append(model_class.create_from_json(element_info))
                except Exception as e:
                    logger.error(f"Failed to create element of class {classname} from JSON: {e}")
            else:
                logger.warning(f"Element class '{classname}' not found. Skipping.")

        # Create the model expression instance with the reconstructed elements
        # Keyword arguments are handled within the __init__ of the specific subclass (e.g., model_sum)
        obj = cls(*reconstructed_models)
        obj.name = instance_name # Set the name on the reconstructed expression
        return obj

    def _repr_html_(self) -> str:
        """Returns an HTML representation of the composite model for Jupyter notebooks."""
        elements_html = ""
        for ele in self._elements:
            if hasattr(ele, '_repr_html_'):
                elements_html += f"<li>{ele._repr_html_()}</li>"
            else:
                elements_html += f"<li>{repr(ele)}</li>"

        return f"""
        <div style="border: 1px solid #ddd; padding: 10px; border-radius: 5px; background-color: #f9f9f9; margin-bottom: 10px;">
            <h4 style="color: #2980b9; margin-top: 0;">{self.name} (<code style="color: #c0392b; background-color: #ecf0f1; padding: 2px 4px; border-radius: 3px;">{self.__class__.__name__}</code>)</h4>
            <details>
                <summary style="cursor: pointer; color: #3498db; font-weight: bold;">Elements ({len(self._elements)})</summary>
                <ul style="list-style-type: none; padding-left: 20px; border-left: 1px dashed #ccc; margin-top: 5px;">
                    {elements_html}
                </ul>
            </details>
        </div>
        """


class energy_density(base_model):
    """
    Abstract base class for models that represent an energy density spectrum.

    Requires subclasses to implement `flux_energy_density`.
    """
    @abstractmethod
    def flux_energy_density(self, tevs: np.ndarray) -> np.ndarray:
        """
        Calculates the energy density flux (e.g., E^2 * dN/dE).

        Args:
            tevs: Array of energy values (in TeV).

        Returns:
            Array of energy density flux values corresponding to `tevs`.
        """
        pass


class model_sum(model_expr):
    """
    Represents the sum of multiple models.

    Inherits from `model_expr` to manage combined parameters and elements.
    Implements the `flux` method by summing the fluxes of its constituent elements.
    """
    def __init__(self, *models: base_model) -> None:
        """
        Initializes a model sum.

        Flattens any nested `model_sum` instances within the input `models`.

        Args:
            *models: The models to be summed.
        """
        ms = []
        # Flatten input models: if an input is already a sum, add its elements directly
        for m in models:
            if isinstance(m, model_sum):
                ms.extend(m._elements) # Add elements of the nested sum
            elif isinstance(m, base_model):
                ms.append(m) # Add individual model
            # Silently ignore non-model inputs? Or raise error? Currently ignores.

        # Initialize the base model_expr with the flattened list of models
        # No specific keyword arguments are typically managed by model_sum itself
        super().__init__(*ms)

    def __setattr__(self, __name: str, __value: Any) -> None:
        """Overrides __setattr__ to warn if 'epiv' is set directly on the sum."""
        if (__name == "epiv"):
            # epiv is usually specific to SED models, setting it on the sum might be ambiguous
            logger.warning("Setting 'epiv' directly on model_sum is not bypassed to its elements. Set it on individual SED elements instead.")
        # Call the parent class's __setattr__ to handle propagation or normal setting
        super().__setattr__(__name, __value)

    def flux(self, **kw: Any) -> Union[float, np.ndarray]:
        """
        Calculates the total flux by summing the fluxes of all constituent elements.

        Args:
            **kw: Keyword arguments passed to the `flux` method of each element
                  (e.g., `tevs`, `ras`, `decs`).

        Returns:
            The sum of fluxes from all elements.
        """
        if not self._elements:
            logger.warning("Calculating flux for an empty model_sum. Returning 0.")
            # Need to determine expected shape based on kw if possible, otherwise return scalar 0
            # This part is tricky without knowing the expected output type/shape.
            # Returning scalar 0 might cause issues if an array is expected.
            return 0.0

        # Calculate flux of the first element
        total_flux = self._elements[0].flux(**kw)
        # Add fluxes of the remaining elements
        for ele in self._elements[1:]:
            total_flux = total_flux + ele.flux(**kw)
            # Debugging for NaNs/Infs during summation
            # logger.debug(f"NaN detected after adding {ele.name}: {np.isnan(total_flux).any()}")
            # logger.debug(f"Inf detected after adding {ele.name}: {np.isinf(total_flux).any()}")

        return total_flux


class model_scale(model_expr):
    """
    Represents a model multiplied by a scaling factor (which is a `variable_base`).

    The scaling factor itself can be a variable parameter.

    Attributes:
        scale (base_variable.variable_base): The scaling factor variable.
    """
    def __init__(self, model: base_model, scale: base_variable.variable_base) -> None:
        """
        Initializes a scaled model.

        Args:
            model: The model to be scaled.
            scale: The scaling factor (must be a `variable_base` instance, e.g., `variable`).
        """
        if not isinstance(scale, base_variable.variable_base):
             raise TypeError(f"Scale factor must be a variable_base instance, got {type(scale)}")
        # Initialize model_expr with the model being scaled.
        # Pass 'scale' as a keyword argument so its value can be accessed via getattr.
        super().__init__(model, scale=scale) # Pass scale as kw for potential __getattribute__ access

        # Manually add the scale variable to the combined variable expression.
        # The '|' operator merges variable expressions.
        self._vas = self._vas | base_variable.variable_expr(scale)
        # Ensure element vas references are correct after modifying self._vas
        self.vas = self._vas # Trigger the setter to refresh element vas


    # Property to access the scale variable directly
    @property
    def scale(self) -> base_variable.variable_base:
         """Returns the scaling factor variable."""
         # Assumes the scale variable is the last one in the combined vas input list
         # Or retrieve it from the stored kwarg if __init__ saved it reliably.
         # A more robust way might be needed if vas structure changes.
         # return self._vas._elements_input[-1] # Risky if vas structure changes
         return self._kw['scale'] # Safer if __init__ stores it in _kw


    def flux(self, **kw: Any) -> Union[float, np.ndarray]:
        """
        Calculates the flux of the scaled model.

        Multiplies the flux of the original model by the current value of the
        scaling factor variable.

        Args:
            **kw: Keyword arguments passed to the original model's `flux` method.

        Returns:
            The scaled flux.
        """
        # Get the current value of the scale variable
        scale_value = self.scale() # Assumes scale is callable variable_base
        # Calculate the original model's flux
        original_flux = self._elements[0].flux(**kw)
        return scale_value * original_flux


class model_mul(model_expr):
    """
    Represents the product of multiple models.

    Used for generic model multiplication when a more specialized class like
    `sed_space` is not applicable.
    """
    def flux(self, **kw: Any) -> Union[float, np.ndarray]:
        """
        Calculates the total flux by multiplying the fluxes of all constituent elements.

        Args:
            **kw: Keyword arguments passed to the `flux` method of each element.

        Returns:
            The product of fluxes from all elements.
        """
        if not self._elements:
             logger.warning("Calculating flux for an empty model_mul. Returning 1.0.")
             # Similar shape issue as model_sum with empty elements.
             return 1.0

        # Use math.prod for efficient multiplication
        # Requires fluxes to be numerical types
        fluxes = [ele.flux(**kw) for ele in self._elements]
        try:
            return math.prod(fluxes)
        except TypeError:
             # Handle cases where fluxes might be arrays (math.prod needs numbers)
             # Use numpy product for arrays
             if all(isinstance(f, np.ndarray) for f in fluxes):
                  result = np.prod(np.stack(fluxes), axis=0)
                  return result
             elif all(isinstance(f, (int, float)) for f in fluxes):
                  # Should have worked with math.prod, maybe mixed types?
                  result = 1.0
                  for f in fluxes:
                       result *= f
                  return result
             else:
                  logger.error(f"Cannot multiply fluxes of mixed or unsupported types: {[type(f) for f in fluxes]}")
                  raise TypeError("Unsupported types for flux multiplication in model_mul")


# --- Spectral Energy Distribution (SED) Models ---

# Metaclass for instance checking (commented out)
# class metaclass_sed(type): ...

class base_sed(energy_density):
    """
    Base class for Spectral Energy Distribution (SED) models.

    Represents the flux as a function of energy. Inherits from `energy_density`.

    Attributes:
        dim (int): Dimensionality, typically 1 for SED.
        unit (float): A scaling factor applied to the flux output (default 1e-14).
        epiv (float): Pivot energy (in TeV) used by some spectral models (default 10).
    """
    dim = 1 # Dimensionality (1 for energy)

    def __init__(self, *args: base_variable.variable_base, **kw: Any) -> None:
        """
        Initializes a base SED model.

        Sets default values for 'unit' and 'epiv' if not provided in `kw`.

        Args:
            *args: Variable parameters for the spectral model.
            **kw: Keyword arguments, potentially including 'unit' and 'epiv'.
        """
        # Set default values for common SED attributes
        kw.setdefault("unit", 1e-14) # Default flux normalization unit
        kw.setdefault("epiv", 10.0)   # Default pivot energy in TeV

        # Initialize the base_model with variables and keywords
        super().__init__(*args, **kw)

    @abstractmethod # Make flux explicitly abstract here too
    def flux(self, tevs: np.ndarray, **kw) -> np.ndarray:
        """
        Calculates the differential flux dN/dE (photons / TeV / cm^2 / s).

        Subclasses must implement this method to define the specific spectral shape.
        The output should be scaled by `self.unit`.

        Args:
            tevs: Array of energy values (in TeV).
            **kw: Additional keyword arguments (rarely used for SED flux).

        Returns:
            Array of differential flux values corresponding to `tevs`.
        """
        # Implementation should calculate base flux and multiply by self.unit
        raise NotImplementedError # Ensure subclasses implement this

    def flux_energy_density(self, tevs: np.ndarray) -> np.ndarray:
        """
        Calculates the energy density flux E^2 * dN/dE.

        By default, assumes `flux` returns dN/dE and multiplies by E^2.
        Subclasses can override if they calculate energy density directly.

        Args:
            tevs: Array of energy values (in TeV).

        Returns:
            Array of energy density flux values.
        """
        # Assumes self.flux returns dN/dE
        # Note: tevs should be > 0 to avoid issues
        tevs_safe = np.maximum(tevs, 1e-10) # Avoid division by zero or log(0) issues if used later
        return self.flux(tevs=tevs_safe) * tevs_safe**2

    # def flux_inte(self, edge_tevs: np.ndarray, **kw: Any) -> np.ndarray:
    #     """
    #     Calculates the integrated flux within energy bins defined by `edge_tevs`.

    #     Uses numerical integration (`util.integrate_sed.quad`) by default.

    #     Args:
    #         edge_tevs: Array of energy bin edges (in TeV). Must have length N+1 for N bins.
    #         **kw: Additional keyword arguments passed to the integration tool (if any).

    #     Returns:
    #         Array of integrated flux values for each bin (length N).
    #     """
    #     # Use a numerical integration helper
    #     integrator = util.integrate_sed.quad(self) # Pass the model instance itself
    #     integrator.set_ps(edge_tevs=edge_tevs) # Set the integration limits
    #     return integrator.eval() # Perform the integration

    def flux_error(self, tevs: np.ndarray, **kw: Any) -> np.ndarray:
        """
        Estimates the uncertainty in the differential flux based on parameter errors.

        Uses a simple finite difference method (symmetric derivative) for each parameter
        with a defined error and combines the contributions in quadrature.

        Args:
            tevs: Array of energy values (in TeV) where errors are needed.
            **kw: Additional keyword arguments (passed to internal `flux` calls).

        Returns:
            Array of estimated flux errors corresponding to `tevs`.
        """
        # Backup current parameters and their errors
        paras_backup = list(self._vas.get_input())
        paras_err_backup = list(self._vas.get_input_error()) # Assumes get_input_error exists

        # Replace None errors with 0 for calculation
        paras_err = [0.0 if (e is None or np.isnan(e)) else e for e in paras_err_backup]

        # Array to store flux difference for each parameter perturbation
        diff = np.empty((len(paras_backup), len(tevs)), dtype=float)

        # Iterate through each parameter
        for i in range(len(paras_backup)):
            if paras_err[i] == 0:
                # No error defined for this parameter, contribution is zero
                diff[i, :] = 0.0
            else:
                # Calculate flux at p + dp
                paras_perturbed_up = paras_backup.copy()
                paras_perturbed_up[i] += paras_err[i]
                self.parameters = paras_perturbed_up # Temporarily set parameters
                flux_up = self.flux(tevs=tevs, **kw)

                # Calculate flux at p - dp
                paras_perturbed_down = paras_backup.copy()
                paras_perturbed_down[i] -= paras_err[i]
                self.parameters = paras_perturbed_down # Temporarily set parameters
                flux_down = self.flux(tevs=tevs, **kw)

                # Symmetric difference approximation of derivative * error
                diff[i, :] = (flux_up - flux_down) / 2.0

        # Restore original parameters
        self.parameters = paras_backup

        # Combine errors in quadrature (sqrt of sum of squares)
        total_error_sq = np.sum(diff * diff, axis=0)
        return np.sqrt(total_error_sq)
    
    def _get_header_content(self) -> str:
        """
        Returns additional HTML content to be inserted after the name/class header.
        
        Provides SED-specific information like unit, epiv, and dim.
        
        Returns:
            HTML string with SED-specific header content.
        """
        return f"""
            <p style="margin: 5px 0; font-size: 0.9em; color: #666;">
                <strong>Unit:</strong> {self.unit} | 
                <strong>Pivot Energy:</strong> {self.epiv} TeV
            </p>
        """
    
    


# --- Spatial Models ---

# Metaclass for instance checking (commented out)
# class metaclass_space(type): ...


class base_space(base_model):
    """
    Base class for spatial models.

    Represents the distribution of flux across spatial coordinates (e.g., RA, Dec).
    The `flux` method should return a spatial density normalized to 1 when integrated
    over the relevant space.
    """

    def flux_inte(self, **kw: Any) -> Union[float, np.ndarray]:
        """
        Placeholder for integrated flux.

        For a purely spatial model normalized to 1, the integral over energy
        doesn't change the spatial distribution. This might need adjustment
        depending on the exact definition required. Often returns the spatial
        flux itself or 1.0. Here it returns the differential flux, assuming
        it represents the normalized spatial distribution.

        Args:
            **kw: Keyword arguments passed to `flux`.

        Returns:
            The result of `self.flux(**kw)`.
        """
        # Assumes flux returns the normalized spatial distribution
        return self.flux(**kw)

    def get_center(self) -> Tuple[Optional[float], Optional[float]]:
        """
        Returns the nominal center of the spatial model.

        Subclasses (like PointSource, Gaussian) should override this.

        Returns:
            Tuple (coord1, coord2) in radians, or (None, None).
        """
        # Default implementation returns None, subclasses should provide actual center
        return None, None

    # def is_source_region(self, ras: np.ndarray, decs: np.ndarray) -> Union[bool, np.ndarray]:
    #     """
    #     Checks if given coordinates are within the source's defined region.

    #     Useful for optimization, e.g., skipping calculations outside the source extent.
    #     Default implementation assumes the source covers all points.

    #     Args:
    #         ras: Array of Right Ascension values (in radians).
    #         decs: Array of Declination values (in radians).

    #     Returns:
    #         A boolean or a boolean array indicating if each coordinate pair is
    #         within the source region. Defaults to True.
    #     """
    #     # Subclasses (like Disk, Box) can implement specific checks
    #     return True

    @abstractmethod
    def flux(self, *, ras: np.ndarray, decs: np.ndarray) -> np.ndarray:
        """
        Calculates the spatial density at given coordinates.

        The output must be normalized such that its integral over the relevant
        spatial domain (e.g., solid angle) equals 1.

        Args:
            ras: Array of Right Ascension values (in radians). Keyword-only.
            decs: Array of Declination values (in radians). Keyword-only.

        Returns:
            Array of normalized spatial density values corresponding to the input coordinates.
        """
        raise NotImplementedError # Subclasses must define the spatial shape




# --- Combined SED and Spatial Model ---

class sed_space(model_mul):
    """
    Represents a combined spectral and spatial model.

    Typically created by multiplying a `base_sed` model and a `base_space` model.
    Inherits from `model_mul` for the multiplication logic but provides specific
    handling for SED and spatial components.

    Attributes:
        m_sed (base_sed): The spectral component model.
        m_space (base_space): The spatial component model.
    """
    @classmethod
    def create(cls, *models: base_model) -> Optional['sed_space']:
        """
        Factory method to create a `sed_space` instance if inputs are compatible.

        Checks if exactly two models are provided, one being a `base_sed` and
        the other a `base_space`.

        Args:
            *models: The models to combine (should be one SED, one spatial).

        Returns:
            A `sed_space` instance if inputs are valid, otherwise None.
        """
        if len(models) == 2:
            m1, m2 = models
            # Check if one is SED and the other is Space
            is_sed1 = isinstance(m1, base_sed)
            is_space1 = isinstance(m1, base_space)
            is_sed2 = isinstance(m2, base_sed)
            is_space2 = isinstance(m2, base_space)

            if (is_sed1 and is_space2) or (is_space1 and is_sed2):
                 # Valid combination, create the instance
                 return cls(*models) # Pass models to __init__
            else:
                 # Invalid combination for sed_space
                 return None
        else:
            # Wrong number of models
            return None

    def __init__(self, *args: base_model, **kw: Any) -> None:
        """
        Initializes the combined SED and spatial model.

        Identifies which input model is SED and which is spatial and stores
        references in `m_sed` and `m_space`.

        Args:
            *args: Should contain exactly one `base_sed` and one `base_space` instance.
            **kw: Keyword arguments passed to `model_mul`.
        """
        if len(args) != 2:
             raise ValueError("sed_space requires exactly one SED and one spatial model.")

        super().__init__(*args, **kw) # Initialize model_mul with the two models

        # Identify and store references to the SED and spatial components
        if isinstance(self._elements[0], base_sed) and isinstance(self._elements[1], base_space):
            self.m_sed: base_sed = self._elements[0]
            self.m_space: base_space = self._elements[1]
        elif isinstance(self._elements[1], base_sed) and isinstance(self._elements[0], base_space):
            self.m_sed: base_sed = self._elements[1]
            self.m_space: base_space = self._elements[0]
        else:
            # This should ideally be caught by create(), but double-check
            raise TypeError("sed_space arguments must be one base_sed and one base_space instance.")

        # Ensure combined vas is correctly set up (might be redundant if model_mul handles it)
        #self.vas = self.m_sed._vas | self.m_space._vas


    # --- Properties to access SED-specific attributes ---
    @property
    def unit(self) -> float:
        """Gets the 'unit' attribute from the spectral component."""
        return self.m_sed.unit

    @unit.setter
    def unit(self, value: float) -> None:
        """Sets the 'unit' attribute on the spectral component."""
        self.m_sed.unit = value

    @property
    def epiv(self) -> float:
        """Gets the 'epiv' attribute from the spectral component."""
        return self.m_sed.epiv

    @epiv.setter
    def epiv(self, value: float) -> None:
        """Sets the 'epiv' attribute on the spectral component."""
        self.m_sed.epiv = value

    # --- Delegate spatial methods ---
    def get_center(self) -> Tuple[Optional[float], Optional[float]]:
        """Gets the spatial center from the spatial component."""
        return self.m_space.get_center()

    # Note: flux method is inherited from model_mul, which multiplies
    # m_sed.flux(tevs=...) * m_space.flux(ras=..., decs=...)
    # This assumes the user provides all necessary args (tevs, ras, decs) when calling flux.


# class source_sum(model_sum):
#     """
#     Represents a sum of source models.

#     Inherits from `model_sum` to manage multiple source components.
#     """
#     def __init__(self, *models: base_model) -> None:
#         """
#         Initializes a source sum.

#         Flattens any nested `source_sum` instances within the input `models`.

#         Args:
#             *models: The source models to be summed.
#         """
#         # Initialize the model_sum with the flattened list of models
#         super().__init__(*models)
#         # Set the name of the source sum to "source_sum" by default
#         self._name = "source_sum"
        
#     @property
#     def epiv(self) -> float:
#         return [item.m_sed.epiv for item in self._elements]
    
#     @epiv.setter
#     def epiv(self, value: float) -> None:
#         """
#         Sets the pivot energy for all source models in the sum.

#         Args:
#             value: The pivot energy (in TeV).
#         """
#         for item in self._elements:
#             item.m_sed.epiv = value

#     @property
#     def unit(self) -> float:
#         return [item.m_sed.unit for item in self._elements]
#     @unit.setter
#     def unit(self, value: float) -> None:
#         """
#         Sets the unit for all source models in the sum.

#         Args:
#             value: The unit scaling factor.
#         """
#         for item in self._elements:
#             item.m_sed.unit = value


    

# Module-level docstring (alternative location)
# __doc__ = """
# base, independent to data
# """

# Control exported names (commented out)
# __all__=["variable","variable_expr"]
# #__all__.extend["model_and","base_model"]
# __all__.extend(["load"])
