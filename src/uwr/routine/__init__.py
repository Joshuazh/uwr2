"""Package initialization for routine operations.

This module serves as the main entry point for the routine package,
exposing key functionality for analysis, configuration, fitting routines,
and input/output operations.

The following submodules are imported and made available:
- analyse: Contains analysis routines
- config_hu: Handles configuration settings
- fit_routine: Provides fitting procedures 
- io: Manages input/output operations
"""

# Import core functionality from submodules
from . import analyse, config_hu, fit_routine, io  # noqa: F401
