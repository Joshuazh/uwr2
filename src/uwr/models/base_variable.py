"""
Defines the base classes for representing variables and expressions within a modeling framework.

This module provides the foundational components for building complex models
where parameters can be represented as `variable` objects, and relationships
between them can be defined using `variable_expr` and its subclasses.
It supports arithmetic operations, function wrapping, and serialization/deserialization.
"""

import inspect
import copy
import numpy as np
import math
import logging

from .. import util

logger = logging.getLogger(__name__)


def _describe_impl_inspect(callable):
    """
    Inspects a callable's signature to extract parameter names.

    Args:
        callable: The function or method to inspect.

    Returns:
        A list of parameter names, stopping at variable or keyword arguments.
        Returns an empty list if inspection fails (e.g., for built-in functions).
    """
    try:
        signature = inspect.signature(callable)
    except ValueError:  # raised when used on built-in function
        return []

    r = []
    for name, par in signature.parameters.items():
        # stop when variable number of arguments is encountered
        if par.kind is inspect.Parameter.VAR_POSITIONAL:
            break
        # stop when keyword argument is encountered
        if par.kind is inspect.Parameter.VAR_KEYWORD:
            break

        r.append(name)
        # r[name] = _get_limit(par.annotation) # Potential future enhancement for limits
    return r


class variable_base(object):
    """
    Abstract base class for all variable types in the modeling framework.

    Defines the common interface for variables and expressions, including
    support for standard arithmetic operations through operator overloading.
    Subclasses must implement the `__call__` method to return their value.
    """

    # Potential decorator for type checking in operations (commented out)
    # @staticmethod
    # def check_type(fun):
    #     def wrapper(self,other):
    #         if hasattr(other,"__float__"):
    #             other=variable_const(other) # Convert numeric types if needed

    #         if not isinstance(other,variable_base):
    #             return  NotImplemented # Indicate unsupported operation type

    #         return fun(self,other)
    #     return wrapper

    def __add__(self, other):
        """Overloads the '+' operator."""
        return variable_sum(self, other)

    def __radd__(self, other):
        """Overloads the right-hand '+' operator (e.g., 5 + variable)."""
        return variable_sum(other, self) # Ensure consistent order for sum

    def __sub__(self, other):
        """Overloads the '-' operator."""
        return variable_sub(self, other)

    def __mul__(self, other):
        """Overloads the '*' operator."""
        return variable_mul(self, other)

    def __rmul__(self, other):
        """Overloads the right-hand '*' operator (e.g., 5 * variable)."""
        return variable_mul(other, self) # Ensure consistent order for multiplication

    def __truediv__(self, other):
        """Overloads the '/' operator (true division)."""
        return variable_truediv(self, other)

    def __pow__(self, other):
        """Overloads the '**' operator (power)."""
        return variable_pow(self, other)

    def __repr__(self) -> str:
        """Returns a string representation, typically the variable's name."""
        # Ensure _name exists before accessing
        return getattr(self, '_name', super().__repr__())


    @property
    def name(self):
        """Gets the name of the variable or expression."""
        return self._name

    @name.setter
    def name(self, value):
        """Sets the name of the variable or expression."""
        self._name = value

    # Properties for bounds and error - may not be applicable to all subclasses (like expressions)
    # but defined here for potential use in concrete variables.
    @property
    def low(self):
        """Gets the lower bound of the variable (if applicable)."""
        # Provide default if not set by subclass
        return getattr(self, '_low', -np.inf)


    @low.setter
    def low(self, value):
        """Sets the lower bound of the variable."""
        self._low = value

    @property
    def up(self):
        """Gets the upper bound of the variable (if applicable)."""
        # Provide default if not set by subclass
        return getattr(self, '_up', np.inf)


    @up.setter
    def up(self, value):
        """Sets the upper bound of the variable."""
        self._up = value

    @property
    def error(self):
        """Gets the error associated with the variable's value (if applicable)."""
        # Provide default if not set by subclass
        return getattr(self, '_error', None)


    @error.setter
    def error(self, value):
        """Sets the error associated with the variable's value."""
        self._error = value

    def __call__(self):
        """
        Evaluates the variable or expression and returns its current value.

        Must be implemented by subclasses.
        """
        return NotImplemented

    def get_json(self):
        """
        Serializes the variable/expression state into a JSON-compatible dictionary.

        Must be implemented by subclasses that support serialization.
        """
        raise NotImplementedError("Subclasses should implement get_json if serialization is needed.")

    @classmethod
    def create_from_json(cls, kw):
        """
        Creates an instance of the variable/expression from a JSON dictionary.

        Must be implemented by subclasses that support deserialization.
        """
        raise NotImplementedError("Subclasses should implement create_from_json if deserialization is needed.")


class variable(variable_base):
    """
    Represents a fundamental, independent parameter in a model.

    Holds a value, optional error, bounds (low, up), and fitting attributes (like 'fixed').
    This is the basic building block for model parameters that might be fitted.

    Attributes:
        name (str): The unique identifier for the variable.
        value (float): The current numerical value of the variable.
        error (float, optional): The uncertainty or error associated with the value. Defaults to None.
        low (float): The lower bound constraint for the variable's value. Defaults to -inf.
        up (float): The upper bound constraint for the variable's value. Defaults to +inf.
        kw (dict): Additional keyword arguments, often used for fitting control (e.g., {'fixed': True}).
    """
    def __init__(self, name, value=1, error=None, low=-np.inf, up=np.inf, **kw) -> None:
        """
        Initializes a new variable.

        Args:
            name (str): The name of the variable.
            value (float, optional): The initial value. Defaults to 1.
            error (float, optional): The initial error. Defaults to None.
            low (float, optional): The lower bound. Defaults to -infinity.
            up (float, optional): The upper bound. Defaults to +infinity.
            **kw: Additional keyword arguments (e.g., fixed=False).
        """
        self.name = name
        self._value = value
        self._error = error

        # Set default bounds if None is provided
        if low is None:
            low = -np.inf
        if up is None:
            up = np.inf

        self._low = low
        self._up = up

        # Store additional keyword arguments, ensuring 'fixed' has a default
        self.kw = {
            "fixed": False,
        }
        self.kw.update(**kw)

    @property
    def value(self):
        """Gets the current value of the variable."""
        return self._value

    @value.setter
    def value(self, value):
        """Sets the value of the variable."""
        # Potential validation could be added here (e.g., check bounds)
        self._value = value

    def get_json(self):
        """
        Serializes the variable's state into a JSON-compatible dictionary.

        Includes class name for reconstruction.

        Returns:
            dict: A dictionary containing the variable's attributes.
        """
        re = {
            "__class__.__name__": self.__class__.__name__,
            "name": self.name,
            "value": self.value,
            "error": self.error,
            "low": self.low,
            "up": self.up,
            "kw": self.kw,
        }
        return re

    @classmethod
    def create_from_json(cls, kw):
        """
        Creates a variable instance from a JSON dictionary.

        Args:
            kw (dict): The dictionary containing variable attributes.

        Returns:
            variable: A new instance of the variable class.
        """
        # Extract attributes, handling potential missing keys if format changes
        name = kw.pop("name")
        value = kw.pop("value")
        error = kw.pop("error", None) # Provide default if missing
        low = kw.pop("low", -np.inf)
        up = kw.pop("up", np.inf)
        kw_other = kw.pop("kw", {}) # Provide default if missing
        return cls(name, value, error, low, up, **kw_other)

    def __call__(self):
        """Returns the current value of the variable."""
        return self.value


class variable_expr(variable_base):
    """
    Base class for expressions involving one or more variables or constants.

    Represents a derived quantity whose value depends on other `variable`
    or `variable_expr` instances. It manages the underlying unique variables
    and provides methods to get/set their values and calculate the expression's
    output and error.

    Attributes:
        _elements_output (tuple): The original sequence of variables/constants/expressions passed during initialization.
        _elements (list): A list of unique `variable` instances involved in the expression.
        _map (dict): A mapping from variable names to the unique `variable` instances.
        _keys (dict_keys): Keys of additional keyword arguments passed during initialization.
    """
    @staticmethod
    def _get_unique(va_list):
        """
        Extracts unique `variable` instances from a list containing variables,
        expressions, or constants.

        Recursively flattens nested expressions to find all underlying base variables.

        Args:
            va_list (list): A list potentially containing `variable`, `variable_expr`,
                          or other types.

        Returns:
            list: A list of unique `variable` instances found.
        """

        def flatten(item):
            """Helper function to recursively flatten expressions."""
            if isinstance(item, variable):
                return [item]
            elif isinstance(item, variable_expr):
                # Recursively flatten elements within the expression
                re = []
                # Use _elements_output if available, otherwise fallback might be needed
                elements_to_flatten = getattr(item, '_elements_output', [])
                for sub_item in elements_to_flatten:
                    re.extend(flatten(sub_item))
                return re
            else:
                # Ignore non-variable/expression types during flattening
                return []

        # Flatten all items in the input list
        elements_temp = []
        for item in va_list:
            elements_temp.extend(flatten(item))

        # Deduplicate based on variable name while preserving order and original objects
        out = []
        names = set()
        for item in elements_temp:
            # Ensure item has a name before adding
            if hasattr(item, 'name') and item.name not in names:
                names.add(item.name)
                out.append(item)
            elif not hasattr(item, 'name'):
                 # Handle items without names if necessary, e.g., constants
                 # Decide whether to include them or log a warning
                 pass


        return out

    def __init__(self, *vas, **kw) -> None:
        """
        Initializes a variable expression.

        Args:
            *vas: A variable number of arguments, which can be `variable` instances,
                  `variable_expr` instances, or constants (like numbers).
            **kw: Additional keyword arguments to store with the expression.
        """
        # Using list copy - might need adjustment based on intent for deep vs shallow copy
        vas_copied = list(vas)

        self._elements_output = tuple(vas_copied) # Store the structure as passed
        self._elements = self._get_unique(vas_copied) # Extract unique base variables

        # Store additional keywords
        kw = kw.copy()
        self._keys = kw.keys()
        for key, value in kw.items():
            setattr(self, key, value)

        # Create a map for easy access to unique variables by name
        # Ensure items have names before adding to map
        self._map = {item.name: item for item in self._elements if hasattr(item, 'name')}


        # Set a default name based on representation if not provided
        if not hasattr(self, '_name'):
             self._name = repr(self)


    def get_names(self):
        """Returns the names of the unique underlying variables."""
        return [item.name for item in self._elements if hasattr(item, 'name')]


    def set_names(self, values):
        """
        Sets the names of the unique underlying variables.

        Warning: Renaming might break consistency if names are used elsewhere.

        Args:
            values (list): A list of new names corresponding to the order in `_elements`.
        """
        if len(values) != len(self._elements):
            raise ValueError("Number of names must match the number of unique elements.")
        for i in range(len(self._elements)):
             if hasattr(self._elements[i], 'name'): # Check if element has name attr
                self._elements[i].name = values[i]


        # Rebuild the name map after renaming
        self._map = {item.name: item for item in self._elements if hasattr(item, 'name')}


    def get_input(self):
        """Returns the current values of the unique underlying variables."""
        # Ensure elements have 'value' attribute
        return [item.value for item in self._elements if hasattr(item, 'value')]


    def get_input_error(self):
        """Returns the errors of the unique underlying variables."""
         # Use getattr for safe access with default None
        return [getattr(item, 'error', None) for item in self._elements]


    def set_input(self, values):
        """
        Sets the values of the unique underlying variables.

        Args:
            values (list): A list of new values corresponding to the order in `_elements`.
        """
        if len(values) != len(self._elements):
            raise ValueError("Number of values must match the number of unique elements.")
        for i, item in enumerate(self._elements):
            # Ensure item can have its value set
            if hasattr(item, 'value'):
                item.value = values[i]


    def get_output(self):
        """
        Calculates and returns the current value of the expression.

        Delegates to the `__call__` method.
        """
        return self.__call__()

    def get_output_error(self):
        """
        Estimates the error of the expression's output using error propagation.

        Uses a numerical differentiation approach (finite differences) based on
        the input errors. Assumes input errors are standard deviations and uncorrelated.

        Returns:
            list: A list containing the estimated error(s) for the output(s).
                  Returns NaN where input errors are None or zero.
        """
        input_values = self.get_input()
        input_errors = self.get_input_error()

        # Handle None or zero errors gracefully
        valid_errors = [(err if err is not None and err != 0 else np.nan) for err in input_errors]

        # Store original values to restore later
        original_values = input_values[:]

        output_partials_sq = []

        # Calculate partial derivatives numerically
        for i in range(len(input_values)):
            if i >= len(valid_errors) or np.isnan(valid_errors[i]): # Check index bounds
                # If input error is NaN, contribution to output error is NaN
                # Need to determine the shape of the output to create NaNs correctly
                self.set_input(original_values) # Ensure clean state
                try:
                    output_shape = np.shape(self.get_output())
                    partial_sq = np.full(output_shape, np.nan)
                except Exception: # Fallback if output calculation fails
                    partial_sq = np.nan # Assume scalar if shape fails
                output_partials_sq.append(partial_sq)
                continue

            # Perturb input up
            temp_up = original_values[:]
            temp_up[i] += valid_errors[i]
            self.set_input(temp_up)
            try:
                out_up = np.asanyarray(self.get_output())
            except Exception as e:
                logger.warning(f"Error calculating output during error propagation (up) for var {i}: {e}")
                self.set_input(original_values) # Restore before potentially failing
                # Try to get output shape again for fallback NaN array
                try:
                    output_shape = np.shape(self.get_output())
                    return [np.full(output_shape, np.nan)]
                except Exception:
                    return [np.nan] # Ultimate fallback


            # Perturb input down
            temp_down = original_values[:]
            temp_down[i] -= valid_errors[i]
            self.set_input(temp_down)
            try:
                out_down = np.asanyarray(self.get_output())
            except Exception as e:
                logger.warning(f"Error calculating output during error propagation (down) for var {i}: {e}")
                self.set_input(original_values) # Restore
                 # Try to get output shape again for fallback NaN array
                try:
                    output_shape = np.shape(self.get_output())
                    return [np.full(output_shape, np.nan)]
                except Exception:
                    return [np.nan] # Ultimate fallback


            # Central difference approximation of partial derivative * input_error
            partial_times_error = (out_up - out_down) / 2.0
            output_partials_sq.append(partial_times_error**2)

        # Restore original values
        self.set_input(original_values)

        # Sum of squares of (partial_derivative * input_error)
        try:
            # Use nan-aware sum for robustness
            # Ensure all elements in output_partials_sq are arrays for np.nansum
            array_partials_sq = [np.asanyarray(p) for p in output_partials_sq]
            sum_sq = np.nansum(np.array(array_partials_sq), axis=0)
            final_error = np.sqrt(sum_sq)
        except Exception as e:
            logger.warning(f"Error summing partial errors: {e}")
            # Attempt to determine output shape for NaNs
            try:
                output_shape = np.shape(self.get_output())
                final_error = np.full(output_shape, np.nan)
            except Exception:
                final_error = np.nan # Fallback to scalar NaN

        # Return as list, consistent with get_output if it returns multiple values
        if hasattr(final_error, "__len__") and not isinstance(final_error, (str, bytes)):
            return list(final_error)
        else:
            return [final_error] # Wrap scalar in list

    def __getitem__(self, key):
        """Allows accessing unique underlying variables by their name."""
        if key not in self._map:
             raise KeyError(f"Variable '{key}' not found in expression {self.name}")
        return self._map[key]


    def __call__(self):
        """
        Evaluates the expression based on its structure (`_elements_output`).

        Recursively calls `__call__` on nested variables/expressions and combines
        constants. The exact evaluation logic depends on the specific subclass
        (e.g., `variable_sum`, `variable_func`). This base implementation
        provides a generic structure evaluation suitable for simple containers
        or subclasses that don't define specific operations.

        Returns:
            list: A list containing the evaluated results of each element in `_elements_output`.
                  Subclasses (like arithmetic ones) often override this to return a single value.
        """
        output = []
        for item in self._elements_output:
            if isinstance(item, variable_base): # If it's a variable or expression, call it
                result = item()
                # Handle cases where a sub-expression might return multiple values
                # Check if it's an expression but NOT arithmetic (which return single values)
                is_multi_output_expr = (isinstance(item, variable_expr) and
                                        not isinstance(item, variable_arithmetic))
                # Check if result is iterable (and not string-like)
                is_iterable_result = hasattr(result, '__iter__') and not isinstance(result, (str, bytes))

                if is_multi_output_expr and is_iterable_result:
                     output.extend(result)
                else:
                    output.append(result)
            else: # Otherwise, assume it's a constant value
                output.append(item)

        # If output has only one element, return it directly for convenience?
        # Or always return list for consistency? Current: always list.
        return output


    def __deepcopy__(self, memo):
        """
        Custom deep copy implementation for expressions.

        Creates a new instance with deep copies of the elements and keywords.
        Crucially, it aims to preserve the *link* to the original unique
        `variable` instances if they were part of the original expression,
        rather than deep-copying the base variables themselves.

        Args:
            memo (dict): The memo dictionary used by `copy.deepcopy`.

        Returns:
            variable_expr: A new, deep-copied instance of the expression.
        """
        # Check memo first
        if id(self) in memo:
            return memo[id(self)]

        # Copy keywords safely using getattr
        kw = {}
        if hasattr(self, '_keys'):
             kw = {key: copy.deepcopy(getattr(self, key, None), memo) for key in self._keys}


        # Deep copy the structure (_elements_output), potentially linking
        # back to original base variables via the memo dictionary.
        new_elements_output = []
        if hasattr(self, '_elements_output'):
            for element in self._elements_output:
                new_elements_output.append(copy.deepcopy(element, memo))


        # Create the new instance using the copied elements and keywords
        try:
            new_instance = self.__class__(*new_elements_output, **kw)
        except TypeError as e:
             logger.error(f"Error creating deep copy of {self.__class__.__name__}: {e}. Elements: {new_elements_output}, Kwargs: {kw}")
             # Fallback or re-raise
             raise


        # Store in memo
        memo[id(self)] = new_instance
        return new_instance

    def __or__(self, other):
        """Overloads the '|' operator to combine expressions or variables."""
        # Creates a new expression containing both operands
        return variable_expr(self, other)

    def __ior__(self, other):
        """Overloads the '|=' operator (in-place OR)."""
        # Note: This is not truly in-place; it returns a new combined expression.
        # Consider if a mutable version is needed.
        return variable_expr(self, other)

    def get_json(self):
        """
        Serializes the expression state into a JSON-compatible dictionary.

        Recursively serializes the elements within `_elements_output`.

        Returns:
            dict: A dictionary containing the expression's class name and serialized elements.
        """
        re = {
            "__class__.__name__": self.__class__.__name__,
            "elements": [],
            # Include keywords if they were added during init
            "kw": {}
        }
        # Safely access _keys and attributes
        if hasattr(self, '_keys'):
            re["kw"] = {key: getattr(self, key, None) for key in self._keys}


        if hasattr(self, '_elements_output'):
            for ele in self._elements_output:
                if isinstance(ele, variable_base):
                    # Serialize variable/expression elements
                    try:
                        re["elements"].append(ele.get_json())
                    except NotImplementedError:
                         logger.warning(f"Element {ele} of type {type(ele)} does not support get_json(). Skipping.")
                         re["elements"].append(None) # Or some placeholder
                else:
                    # Assume constants can be directly serialized
                    # Add check for JSON serializability?
                    try:
                         import json
                         json.dumps(ele) # Test serializability
                         re["elements"].append(ele)
                    except TypeError:
                         logger.warning(f"Constant element {ele} is not JSON serializable. Storing as string.")
                         re["elements"].append(str(ele))



        return re

    @classmethod
    def create_from_json(cls, info):
        """
        Creates an expression instance from a JSON dictionary.

        Recursively reconstructs elements based on their stored class names.

        Args:
            info (dict): The dictionary containing expression attributes.

        Returns:
            variable_expr: A new instance of the expression class.
        """
        elements_info = info.get("elements", []) # Handle missing 'elements' key
        kw_other = info.get("kw", {}) # Handle missing 'kw' key
        models = []
        # Find all subclasses of variable_base to map class names to classes
        # Ensure util.py.all_subclasses is robust
        try:
            all_subs = util.py.all_subclasses(variable_base)
            subclasses = {sub.__name__: sub for sub in all_subs}
        except Exception as e:
             logger.error(f"Failed to get subclasses of variable_base: {e}")
             subclasses = {} # Fallback to empty dict


        subclasses[variable.__name__] = variable # Ensure the base variable class is included
        # Add arithmetic classes explicitly if not found by subclass search
        for arith_cls in [variable_sum, variable_sub, variable_mul, variable_truediv, variable_pow, variable_func, variable_arithmetic]:
             subclasses[arith_cls.__name__] = arith_cls


        for element_data in elements_info:
            if isinstance(element_data, dict) and "__class__.__name__" in element_data:
                classname = element_data.pop("__class__.__name__")
                if classname in subclasses:
                    # Recursively create nested variables/expressions
                    try:
                        models.append(subclasses[classname].create_from_json(element_data))
                    except Exception as e:
                         logger.error(f"Failed to create '{classname}' from JSON: {e}. Data: {element_data}")
                         # Decide how to handle: skip, add placeholder, raise?
                         models.append(None) # Placeholder
                else:
                    logger.warning(f"Unknown class name '{classname}' during deserialization. Skipping element.")
                    # Decide how to handle unknown classes: skip, raise error, or add placeholder?
                    models.append(None) # Placeholder
            else:
                # Assume it's a constant value
                models.append(element_data)

        # Filter out None placeholders before creating instance
        valid_models = [m for m in models if m is not None]
        return cls(*valid_models, **kw_other)


    def __repr__(self):
        """Provides a concise representation of the expression."""
        # Shorten class name for brevity (e.g., variable_sum -> sum)
        class_name_short = self.__class__.__name__.replace("variable_", "")
        # Join the names of unique underlying variables safely
        element_names = ",".join([getattr(item, 'name', '?') for item in self._elements])

        return f"<{class_name_short}({element_names})>"

    # name property removed as it defaulted to repr() which is now handled in __init__


    def _repr_html_(self) -> str:
        """
        Returns HTML representation for Jupyter notebook display.
        
        Returns:
            Complete HTML string for displaying the variable expression in notebooks.
        """
        
        # Build as a styled list
        html = f"""
    <ul style="border: 1px solid #bdc3c7; border-radius: 5px; padding: 10px; margin: 5px 0; background-color: #f8f9fa; list-style: none;">
        {self._get_params_html()}
    </ul>
    """
        return html

    def _get_params_html(self) -> str:
        """
        Returns HTML representation of parameters for this variable expression.
        
        This method can be overridden by subclasses to customize parameter display.
        
        Returns:
            HTML string representing the expression's underlying parameters.
        """
        params_html = ""
        for var in self._elements:
            if hasattr(var, 'name') and hasattr(var, 'value'):
                name = var.name
                value = var.value
                error = getattr(var, 'error', None)
                
                if error is not None and not np.isnan(error):
                    error_str = f" ± {error:.4g}"
                    error_color = "#27ae60"  # Green for valid error
                else:
                    error_str = " (no error)"
                    error_color = "#95a5a6"  # Gray for no error
                
                params_html += f"""<li style="color: #3498db;">
                        <strong style="color: #2c3e50;">{name}:</strong>
                        <span style="color: #e74c3c;">{value:.4g}</span>
                        <span style="color: {error_color};">{error_str}</span>
                    </li>"""
        return params_html


class variable_func(variable_expr):
    """
    Represents an expression that applies a Python function to variables.

    Wraps a given function (`func`) and evaluates it using the current values
    of the input variables (`vas`).

    Attributes:
        func (callable): The Python function to be evaluated.
    """

    # Static method factory pattern (commented out) - alternative way to create instances
    # @staticmethod
    # def create_va(*vas):
    #     def decorate(func):
    #         @functools.wraps(func)
    #         def wrapper():
    #             processed_vas = list(vas)
    #             if not processed_vas: # If no variables provided, inspect func
    #                 names = _describe_impl_inspect(func)
    #                 processed_vas = [variable(name) for name in names]
    #             # Ensure all inputs are variable_base instances
    #             if any(not isinstance(item, variable_base) for item in processed_vas):
    #                 raise TypeError(f"All inputs must be variable_base instances, got: {processed_vas}")
    #             return variable_func(*processed_vas, func=func)
    #         return wrapper() # Immediately call the wrapper to return the instance
    #     return decorate

    def __init__(self, *vas, func) -> None:
        """
        Initializes a function-based variable expression.

        Args:
            *vas: The input variables or expressions for the function.
            func (callable): The Python function to wrap.
        """
        if not callable(func):
            raise TypeError("`func` must be a callable function.")
        # Pass func as a keyword argument to the base class initializer
        super().__init__(*vas, func=func)
        # Explicitly set name after super init
        self._name = self._generate_name()


    def _generate_name(self):
        """Generates the descriptive name for the function expression."""
        func_name = getattr(self.func, '__name__', 'unknown_func')
        element_names = ",".join([getattr(item, 'name', '?') for item in self._elements])
        return f"<{func_name}({element_names})>"


    def __call__(self):
        """
        Evaluates the wrapped function with the current values of input variables.

        Returns:
            The result of the function call, potentially reshaped into a flat array.
            The reshaping might need adjustment depending on expected output dimensions.
        """
        # Evaluate input variables/expressions first
        input_values = [item() for item in self._elements]
        # Call the wrapped function
        try:
            result = self.func(*input_values)
        except Exception as e:
             logger.error(f"Error executing wrapped function {getattr(self.func, '__name__', '?')} in {self.name}: {e}")
             # Decide return value on error: raise, return NaN, None?
             return np.nan # Example: return NaN


        # Ensure result is array-like and flatten (consider if flattening is always desired)
        try:
            return np.asanyarray(result).reshape(-1)
        except Exception as e:
             logger.error(f"Error reshaping result of {self.name}: {e}")
             return result # Return original result if reshaping fails


    # name property removed, name set in __init__ and uses _generate_name


    def get_json(self):
        """
        Serializes the function expression.

        Warning: Directly serializing functions is generally not possible or safe.
        This implementation relies on the function being available by name during
        deserialization in the target environment. It stores the function's name.

        Returns:
            dict: A dictionary representation, including the function's name.
        """
        re = super().get_json()
        # Store function name instead of the function object itself
        func_name = getattr(self.func, '__name__', None)
        if func_name:
             re['kw']['func_name'] = func_name
        else:
             logger.warning(f"Cannot serialize function for {self.name} as it has no __name__.")
             re['kw']['func_name'] = None # Explicitly store None


        if 'func' in re['kw']: del re['kw']['func'] # Remove the actual function object

        return re

    @classmethod
    def create_from_json(cls, info):
        """
        Creates a function expression instance from a JSON dictionary.

        Warning: Requires the function named `func_name` to be resolvable
        in the current scope during deserialization. This is fragile.
        Consider using a registry or fully qualified names for functions.

        Args:
            info (dict): The dictionary containing expression attributes.

        Returns:
            variable_func: A new instance of the function expression class.

        Raises:
            ValueError: If the function name cannot be resolved or is missing.
        """
        kw_other = info.get("kw", {})
        func_name = kw_other.pop('func_name', None)

        if func_name is None:
            raise ValueError("Missing 'func_name' in JSON data for variable_func.")

        # Attempt to resolve the function by name (still fragile)
        # Option 1: Globals (as before)
        resolved_func = globals().get(func_name)
        # Option 2: A dedicated registry (safer)
        # func_registry = getattr(util, 'function_registry', {}) # Example registry
        # resolved_func = func_registry.get(func_name)
        # Option 3: Importlib (if you store module path)
        # module_path = kw_other.pop('func_module', None)
        # if module_path:
        #     import importlib
        #     module = importlib.import_module(module_path)
        #     resolved_func = getattr(module, func_name)

        if not callable(resolved_func):
            raise ValueError(f"Could not resolve '{func_name}' to a callable function during deserialization.")


        # Deserialize elements using the base class logic but pass resolved_func
        # Need to reconstruct elements first before calling cls constructor
        elements_info = info.get("elements", [])
        models = []
        try:
            all_subs = util.py.all_subclasses(variable_base)
            subclasses = {sub.__name__: sub for sub in all_subs}
        except Exception as e:
             logger.error(f"Failed to get subclasses of variable_base: {e}")
             subclasses = {}
        subclasses[variable.__name__] = variable
        for arith_cls in [variable_sum, variable_sub, variable_mul, variable_truediv, variable_pow, variable_func, variable_arithmetic]:
             subclasses[arith_cls.__name__] = arith_cls

        for element_data in elements_info:
            if isinstance(element_data, dict) and "__class__.__name__" in element_data:
                classname = element_data.pop("__class__.__name__")
                if classname in subclasses:
                    try:
                        models.append(subclasses[classname].create_from_json(element_data))
                    except Exception as e:
                         logger.error(f"Failed to create '{classname}' from JSON: {e}. Data: {element_data}")
                         models.append(None)
                else:
                    logger.warning(f"Unknown class name '{classname}' during deserialization. Skipping element.")
                    models.append(None)
            else:
                models.append(element_data)

        valid_models = [m for m in models if m is not None]
        return cls(*valid_models, func=resolved_func, **kw_other)



class variable_arithmetic(variable_expr):
    """
    Base class for arithmetic expressions (+, -, *, /, **) that typically
    combine two or more operands and return a single numerical value.

    Inherits from `variable_expr` but usually overrides `__call__` to perform
    a specific calculation.
    """

    def __call__(self):
        """
        Placeholder evaluation for arithmetic operations.
        Subclasses (sum, sub, mul, etc.) MUST override this method
        to perform their specific calculation.
        """
        raise NotImplementedError(f"{self.__class__.__name__} must implement __call__")

    # Commented out: Potential optimization for separating constants (might be complex)
    # def __init__(self,*vas,**kw):
    #     super().__init__(*vas,**kw)
    #     # Separate constants from variables for potential optimization
    #     temp = self._elements_output # Use _elements_output for structure
    #     self._elements_const = [item for item in temp if not isinstance(item, variable_base)]
    #     self._elements_vars = [item for item in temp if isinstance(item, variable_base)]
    #     # Note: _get_unique still operates on the original structure via super().__init__


# Commented out: A potential dedicated class for constants if needed.
# class variable_const(variable_arithmetic):
#     """Represents a constant numerical value within the expression framework."""
#     def __init__(self, const) -> None:
#         # Use super init for consistency? Or manual setup?
#         # super().__init__(const) # This might not work as expected
#         self.const = float(const)
#         self._name = str(self.const) # Name is the string representation
#         self._elements_output = (self.const,) # Structure for consistency
#         self._elements = [] # No underlying variables
#         self._map = {}
#         self._keys = []
#
#     def __call__(self):
#         """Returns the constant value."""
#         return self.const
#
#     def get_json(self):
#         """Serializes the constant."""
#         return {"__class__.__name__": self.__class__.__name__, "const": self.const}
#
#     @classmethod
#     def create_from_json(cls, info):
#         """Deserializes the constant."""
#         return cls(info["const"])


class variable_sum(variable_arithmetic):
    """Represents the sum of multiple variables, expressions, or constants."""
    def __call__(self):
        """Calculates the sum of all elements."""
        total = 0
        if not hasattr(self, '_elements_output'): return 0 # Handle case where init failed

        for item in self._elements_output:
            # Evaluate if variable/expression, otherwise use the constant value
            try:
                value = item() if isinstance(item, variable_base) else item
                # Ensure value is numeric before adding
                if isinstance(value, (int, float, np.number)):
                     total += value
                else:
                     logger.warning(f"Non-numeric value '{value}' encountered in sum {self.name}. Skipping.")
            except Exception as e:
                 logger.error(f"Error evaluating item {item} in sum {self.name}: {e}. Skipping.")

        return total


class variable_sub(variable_arithmetic):
    """Represents the subtraction of the second element from the first."""
    def __call__(self):
        """Calculates the difference between the first two elements."""
        if not hasattr(self, '_elements_output') or len(self._elements_output) != 2:
            logger.error(f"Subtraction requires exactly two operands. Got {len(getattr(self, '_elements_output', []))} for {self.name}")
            return np.nan # Return NaN or raise error?

        # Evaluate operands if they are variables/expressions
        try:
            op1 = self._elements_output[0]() if isinstance(self._elements_output[0], variable_base) else self._elements_output[0]
            op2 = self._elements_output[1]() if isinstance(self._elements_output[1], variable_base) else self._elements_output[1]
            # Ensure numeric
            if not isinstance(op1, (int, float, np.number)) or not isinstance(op2, (int, float, np.number)):
                 logger.warning(f"Non-numeric operand encountered in subtraction {self.name}. op1: {op1}, op2: {op2}")
                 return np.nan
            return op1 - op2
        except Exception as e:
             logger.error(f"Error evaluating subtraction for {self.name}: {e}")
             return np.nan



class variable_mul(variable_arithmetic):
    """Represents the product of multiple variables, expressions, or constants."""
    def __call__(self):
        """Calculates the product of all elements."""
        product = 1
        if not hasattr(self, '_elements_output'): return 1 # Handle case where init failed

        for item in self._elements_output:
            # Evaluate if variable/expression, otherwise use the constant value
            try:
                value = item() if isinstance(item, variable_base) else item
                 # Ensure value is numeric before multiplying
                if isinstance(value, (int, float, np.number)):
                    product *= value
                else:
                     logger.warning(f"Non-numeric value '{value}' encountered in product {self.name}. Skipping.")
            except Exception as e:
                 logger.error(f"Error evaluating item {item} in product {self.name}: {e}. Skipping.")


        return product
        # Alternative using math.prod (requires Python 3.8+)
        # try:
        #     return math.prod(item() if isinstance(item, variable_base) else item
        #                       for item in self._elements_output)
        # except Exception as e:
        #      logger.error(f"Error calculating product for {self.name}: {e}")
        #      return np.nan


class variable_truediv(variable_arithmetic):
    """Represents the true division of the first element by the second."""
    def __call__(self):
        """Calculates the division of the first element by the second."""
        if not hasattr(self, '_elements_output') or len(self._elements_output) != 2:
            logger.error(f"Division requires exactly two operands. Got {len(getattr(self, '_elements_output', []))} for {self.name}")
            return np.nan

        # Evaluate operands if they are variables/expressions
        try:
            op1 = self._elements_output[0]() if isinstance(self._elements_output[0], variable_base) else self._elements_output[0]
            op2 = self._elements_output[1]() if isinstance(self._elements_output[1], variable_base) else self._elements_output[1]

            # Ensure numeric
            if not isinstance(op1, (int, float, np.number)) or not isinstance(op2, (int, float, np.number)):
                 logger.warning(f"Non-numeric operand encountered in division {self.name}. op1: {op1}, op2: {op2}")
                 return np.nan

            # Check for division by zero
            if op2 == 0:
                logger.warning(f"Division by zero encountered in {self.name}")
                return np.inf if op1 > 0 else (-np.inf if op1 < 0 else np.nan)
            return op1 / op2
        except Exception as e:
             logger.error(f"Error evaluating division for {self.name}: {e}")
             return np.nan


class variable_pow(variable_arithmetic):
    """Represents the first element raised to the power of the second."""
    def __call__(self):
        """Calculates the power operation (op1 ** op2)."""
        if not hasattr(self, '_elements_output') or len(self._elements_output) != 2:
            logger.error(f"Power operation requires exactly two operands. Got {len(getattr(self, '_elements_output', []))} for {self.name}")
            return np.nan

        # Evaluate operands if they are variables/expressions
        try:
            op1 = self._elements_output[0]() if isinstance(self._elements_output[0], variable_base) else self._elements_output[0]
            op2 = self._elements_output[1]() if isinstance(self._elements_output[1], variable_base) else self._elements_output[1]

            # Ensure numeric
            if not isinstance(op1, (int, float, np.number)) or not isinstance(op2, (int, float, np.number)):
                 logger.warning(f"Non-numeric operand encountered in power operation {self.name}. op1: {op1}, op2: {op2}")
                 return np.nan

            # Add checks for domain errors (e.g., negative base to fractional power)
            if op1 < 0 and isinstance(op2, float) and op2 % 1 != 0:
                 logger.warning(f"Domain error: Negative base to fractional power in {self.name}. op1: {op1}, op2: {op2}")
                 return np.nan

            return op1 ** op2
        except Exception as e:
             logger.error(f"Error evaluating power operation for {self.name}: {e}")
             return np.nan


# Module-level __all__ definition (currently commented out)
# __all__=["variable","variable_expr"]
# #__all__.extend["model_and","base_model"] # Example extension
# __all__.extend(["load"]) # Example extension
