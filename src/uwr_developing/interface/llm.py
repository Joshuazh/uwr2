"""
Provides interfaces for Large Language Models (LLMs) and model-related information.

This module defines functions that retrieve data relevant to models,
designed for consumption by an LLM or a system interacting with one.
It serves as a bridge between the UWR package's internal model representations
and external systems that may need to access model information.

The module currently focuses on retrieving predefined model information
in formats suitable for external consumption (e.g., JSON), but may be
extended with additional LLM interaction capabilities in the future.

Functions:
    get_predefined_models(): Returns a JSON string containing names of all
                            predefined models available in the UWR package.
"""

import json
from ..models.predefined import predefined_models


def get_predefined_models():
    """Retrieves the names of predefined models as a JSON string.

    Reads the `predefined_models` collection from `uwr.models.predefined`
    and extracts the class names of the models defined within it. It handles
    cases where `predefined_models` might be a dictionary (using values)
    or a list/tuple of class objects.

    The function is designed to be robust against different data structures
    that might be used to store predefined models, gracefully handling
    potential errors during iteration or attribute access.

    Returns:
        str: A JSON string representing a list of predefined model class names.
             Returns '[]' if `predefined_models` is empty or not iterable
             in the expected ways.

    Example:
        >>> from uwr.interface import llm
        >>> model_names = llm.get_predefined_models()
        >>> print(model_names)
        '["ModelClass1", "ModelClass2", ...]'
    """
    model_names = []
    try:
        # Check if predefined_models is a dictionary
        if isinstance(predefined_models, dict):
            # Extract class names from the dictionary values (assuming values are classes)
            model_names = [model_cls.__name__ for model_cls in predefined_models.values() if hasattr(model_cls, '__name__')]
        # Check if predefined_models is an iterable (list, tuple, etc.) but not a string or dict
        elif hasattr(predefined_models, '__iter__') and not isinstance(predefined_models, (str, bytes)):
            # Extract class names directly from the iterable (assuming elements are classes)
            model_names = [model_cls.__name__ for model_cls in predefined_models if hasattr(model_cls, '__name__')]
        # If it's neither a dict nor a suitable iterable, model_names remains empty.
        # An else block isn't strictly necessary as model_names is initialized to [].
    except TypeError:
        # Handle potential errors during iteration or attribute access gracefully.
        # This could happen if predefined_models has an unexpected structure
        # or if elements don't have the expected attributes.
        # Consider logging an error here if logging is set up.
        pass # Keep model_names as []

    # Convert the list of names to a JSON string.
    return json.dumps(model_names)
