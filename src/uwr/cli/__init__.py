"""
This package initializes the command-line interface (CLI) tools for the uwr project.

It imports and exposes the main command functions defined in other modules within this package,
making them accessible through the `uwr.cli` namespace. These commands provide functionality
for analyzing astronomical data, converting datasets and models, drawing visualizations,
and listing predefined models.

The following commands are available:
- cmd_analyse: Run analysis tasks using specified model and data files
- cmd_analyse_hu: Run the 'analyse_hu' workflow with more flexible data handling options
- cmd_convert_dataset: Convert dataset configuration from YAML to a standardized directory structure
- cmd_convert_model: Convert model definition files from YAML format to JSON format
- cmd_draw: Generate visualizations of astronomical models and data
- cmd_list_models: List all predefined models available in the package
"""
from .cmd_analyse import cmd_analyse
from .cmd_analyse_hu import cmd_analyse_hu
from .cmd_convert_dataset import cmd_convert_dataset
from .cmd_convert_model import cmd_convert_model
from .cmd_draw import cmd_draw
from .cmd_list_predefined_models import cmd_list_models
from .cmd_setting import app as cmd_setting


# Defines the public API of the uwr.cli package
__all__ = [
    "cmd_analyse",
    "cmd_analyse_hu",
    "cmd_convert_dataset",
    "cmd_convert_model",
    "cmd_draw",
    "cmd_list_models",
    "cmd_setting",
]
