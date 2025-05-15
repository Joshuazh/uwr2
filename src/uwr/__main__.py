# -*- coding: utf-8 -*-
"""
Main entry point for the UWR (Unified Wrapper) Command Line Interface (CLI).

This module initializes the Typer application, attempts to import command functions
defined in the `uwr.cli` submodule, and handles import failures by registering
placeholder commands. Finally, it defines the `main` function to launch the CLI app.
"""
import typer
from uwr import _
import sys

# Attempt to import command functions from uwr.cli
# These functions are typically defined in src/uwr/cli.py or src/uwr/cli/__init__.py
try:
    # Try importing all required command handler functions
    from uwr.cli import (
        cmd_analyse,
        cmd_analyse_hu,
        cmd_convert_dataset,
        cmd_convert_model,
        cmd_draw,
        cmd_list_models,
        # cmd_setting, # This will be an app, not a direct command function
    )
    from uwr.cli import cmd_setting # Import the setting app module

    commands_imported = True  # Flag indicating successful command import
except ImportError as e:
    # Execute this block if an ImportError occurs during import
    print(_("Warning: Could not import commands from uwr.cli: {error}").format(error=e)) # Print the specific import error
    print(
        _("Please ensure command functions (cmd_*) are defined in src/uwr/cli.py or src/uwr/cli/__init__.py.")
    )
    print(_("Using placeholder commands instead.")) # Inform the user that placeholders will be used
    commands_imported = False  # Flag indicating command import failure

    # --- Placeholder Command Definition ---
    # Define a higher-order function to create placeholder commands.
    # This allows the CLI to start and provide useful error messages even if
    # imports fail, rather than crashing completely.
    def _placeholder_cmd(name: str):
        """
        Creates a placeholder command function.

        When the original command is unavailable due to import errors, this
        placeholder function will print an error message and exit with a non-zero
        status code when called, indicating failure.

        Args:
            name: The name of the original command that failed to load (e.g., "analyse").

        Returns:
            A function object suitable as a Typer command handler. When this
            returned function is called, it executes the placeholder logic
            (prints error and exits).
        """
        def func():
            # This is the actual logic executed by the placeholder command
            typer.echo(_("Error: Command '{name}' is unavailable due to import errors.").format(name=name)) # Display error to the user
            raise typer.Exit(code=1) # Exit with a non-zero code, indicating failure

        # Return the inner function `func`
        return func

    # Create placeholder function instances for all expected commands
    # These placeholders will be registered instead of the actual command functions if import fails
    cmd_analyse = _placeholder_cmd("analyse")
    cmd_analyse_hu = _placeholder_cmd("analyse-hu")
    cmd_convert_dataset = _placeholder_cmd("convert-dataset")
    cmd_convert_model = _placeholder_cmd("convert-model")
    cmd_draw = _placeholder_cmd("draw")
    cmd_list_models = _placeholder_cmd("list-models")
    # No placeholder for cmd_setting as it's an app, Typer handles its absence if module not found.


# --- Typer Application Initialization ---
# Create the Typer application instance and configure its basic behavior
app = typer.Typer(
    name="uwr",  # Name of the CLI application, shown in help messages
    help=_("Unified Wrapper CLI for scientific modeling and analysis."), # Top-level help message for the app
    add_completion=False,  # Disable Typer's default shell completion suggestions
    no_args_is_help=True,  # Show help message if the program is run without arguments or commands
)

# --- Command Registration ---
# Conditionally register commands to the Typer app `app` based on the `commands_imported` flag

if commands_imported:
    # If commands were imported successfully, register the actual command functions with help text
    app.command("analyse", help=_("Perform analysis tasks."))(cmd_analyse)
    app.command("analyse-hu", help=_("Perform specific analysis tasks from Hu."))(cmd_analyse_hu)
    app.command("convert-dataset", help=_("Convert dataset formats."))(cmd_convert_dataset)
    app.command("convert-model", help=_("Convert model formats."))(cmd_convert_model)
    app.command("draw", help=_("Draw analysis results."))(cmd_draw)
    app.command("list-models", help=_("List available models."))(cmd_list_models)
    # Add the setting sub-application
    # Check if cmd_setting was imported, though Typer might handle this gracefully
    if 'cmd_setting' in globals() and isinstance(cmd_setting, typer.Typer): # cmd_setting is the app from cli/__init__.py
        app.add_typer(cmd_setting, name="setting", help=_("Manage uwr settings."))
    elif not commands_imported: # If other commands also failed, add a placeholder for setting if desired
        # This part is tricky as _placeholder_cmd expects a function, not an app.
        # For now, if cmd_setting module itself fails to import, Typer won't show it.
        # If only its internal structure is wrong, Typer might error.
        # We could add a specific placeholder if cmd_setting.app is not found but module is.
        pass # Or log a warning that setting command could not be fully registered

else:
    # If import failed, register the placeholder command functions created earlier
    # Note: No `help` argument is provided here, as the placeholder itself provides the error message
    app.command("analyse")(cmd_analyse)
    app.command("analyse-hu")(cmd_analyse_hu)
    app.command("convert-dataset")(cmd_convert_dataset)
    app.command("convert-model")(cmd_convert_model)
    app.command("draw")(cmd_draw)
    app.command("list-models")(cmd_list_models)


def main():
    """Main entry point for the UWR CLI application.

    This function invokes the Typer application instance, initiating the
    command-line interface processing.
    """
    # Run the Typer app; Typer handles parsing arguments and calling the appropriate command function
    app()


# --- Main Execution Block ---
# Standard Python idiom: Check if the script is being run directly
# (as opposed to being imported by another module)
if __name__ == "__main__":
    # If run directly, call the main function to start the CLI application
    main()
