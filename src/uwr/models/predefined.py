"""
Discovers and collects predefined model classes available within the uwr library.

This module uses introspection to find all concrete subclasses of `_core_model.base_model`
and makes them available in the `predefined_models` list. This allows users and
other parts of the library to easily access and instantiate available models
without needing to import them explicitly.
"""

from .. import util
from . import _core_model
import inspect

# Discover all subclasses of the base model class.
predefined_models = util.py.all_subclasses(_core_model.base_model)

# Filter out private classes (those starting with an underscore).
predefined_models = list(
    filter(lambda x: not x.__name__.startswith("_"), predefined_models)
)

# Filter out classes explicitly named as base classes (ending with 'base').
predefined_models = list(
    filter(lambda x: not x.__name__.endswith("base"), predefined_models)
)

# Filter out classes explicitly named as base classes (starting with 'base').
# This might be redundant with the previous filter but kept for robustness.
predefined_models = list(
    filter(lambda x: not x.__name__.startswith("base"), predefined_models)
)

# Filter out abstract base classes (ABCs) which cannot be instantiated directly.
predefined_models = list(filter(lambda x: not inspect.isabstract(x), predefined_models))

# Final list of concrete, non-base model classes available for use.
"""
List[Type[_core_model.base_model]]: A list containing all discovered concrete
model classes derived from `_core_model.base_model`. These models are intended
for direct use and instantiation.
"""
