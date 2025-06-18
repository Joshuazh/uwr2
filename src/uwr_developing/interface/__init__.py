"""
Interface package initialization.

This module serves as the entry point for the `uwr.interface` package.
It defines the public API for interfaces designed to interact with external
software, such as Large Language Models (LLMs).

The interface package provides standardized methods for interacting with
external systems and services. Currently, it focuses on LLM-related
functionality, but may be extended to support other interfaces in the future.

By importing submodules or specific objects here, we control what is exposed
when users import `uwr.interface`.

Modules:
    llm: Provides interfaces for interacting with Large Language Models
         and retrieving model-related information.

Example:
    >>> from uwr.interface import llm
    >>> model_names = llm.get_predefined_models()
    >>> print(model_names)  # Returns JSON string of available model names
"""

# Import the llm submodule to make it accessible via uwr.interface.llm
from . import llm

# Define the public API of this package (optional but good practice)
# If uncommented, only 'llm' would be importable via 'from uwr.interface import *'
# __all__ = ["llm"]