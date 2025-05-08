"""
This module provides a command-line interface (CLI) command
to convert model definition files from YAML format to JSON format.

It uses the Typer library for creating the CLI and handles file loading,
conversion, and saving, along with error management.
"""
import typer
from pathlib import Path
import logging
import yaml
import traceback

from .. import models
from ..routine.io import load_models_from_paths  # Assuming this function loads data


logger = logging.getLogger(__name__)


def cmd_convert_model(
    infile_yml: Path = typer.Argument(
        ..., exists=True, help=_("Path to the input YAML/YML model file.")
    ),
    outfile_json: Path = typer.Argument(
        None,
        help=_("Path for the output JSON file. Defaults to the input filename with a .json extension."),
    ),
    force: bool = typer.Option(
        False, "--force", "-f", help=_("Overwrite the output JSON file if it already exists.")
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help=_("Enable detailed output.")),
):
    """
    Converts a model definition file from YAML/YML format to JSON format.

    This command reads a model definition from a specified YAML file,
    converts it, and saves it to a JSON file. The conversion process uses
    the `load_models_from_paths` function to parse the YAML structure and
    the `models.save` function to serialize the model to JSON format.

    Args:
        infile_yml: The path to the input YAML model file. Must exist.
        outfile_json: The path for the output JSON file. If not provided,
                      it defaults to the same name as the input file but with
                      a .json extension.
        force: If True, allows overwriting an existing output file.
               Defaults to False.
        verbose: If True, enables verbose logging output. Defaults to False.

    Raises:
        typer.Abort: If the output file exists and 'force' is not set,
                     or if any file operation or conversion error occurs.
                     
    The JSON format is preferred for model definitions in the uwr framework
    as it provides better compatibility with various tools and libraries.
    """
    # Configure logging level based on verbosity flag
    log_level = logging.DEBUG if verbose else logging.INFO
    logging.getLogger().setLevel(log_level)  # Set root logger level

    # Determine the output file path if not explicitly provided
    if outfile_json is None:
        outfile_json = infile_yml.with_suffix(".json")
        if verbose:
            logger.info(_(f"Output file not specified, using default: {outfile_json}"))

    # Check if the output file exists and if overwriting is allowed
    if outfile_json.exists() and not force:
        typer.secho(
            _(f"Error: Output file '{outfile_json}' already exists. Use --force to overwrite."),
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Abort()

    try:
        # Load the model(s) from the specified YAML file path
        mods = load_models_from_paths([infile_yml])

        # Ensure exactly one model was loaded as expected for this command
        assert len(mods) == 1, "Expected exactly one model to be loaded from the input file."
        model = mods[0] # Extract the single model object

        if verbose:
            logger.info(_(f"Successfully loaded YAML file: {infile_yml} using load_models_from_paths"))

        # Ensure the parent directory for the output file exists
        outfile_json.parent.mkdir(parents=True, exist_ok=True)

        # Save the loaded model data to the specified JSON file
        models.save(outfile_json, model)
        if verbose:
            logger.info(_(f"Successfully wrote data to JSON file: {outfile_json}"))

        # Print success message to the console
        typer.secho(_(f"Successfully converted {infile_yml} to {outfile_json}"), fg=typer.colors.GREEN)

    # Handle potential errors during file processing and conversion
    except (
        yaml.YAMLError
    ) as e:  # Catch errors specifically from YAML parsing
        typer.secho(
            _(f"YAML parsing error in file: {infile_yml}: {e}"), fg=typer.colors.RED, err=True
        )
        raise typer.Abort()
    except IOError as e: # Catch file input/output errors
        typer.secho(_(f"File operation error: {e}"), fg=typer.colors.RED, err=True)
        raise typer.Abort()
    except AssertionError as e: # Catch assertion errors (e.g., wrong number of models loaded)
         typer.secho(_(f"Assertion error: {e}"), fg=typer.colors.RED, err=True)
         raise typer.Abort()
    except Exception as e: # Catch any other unexpected errors
        typer.secho(_(f"An unexpected error occurred: {str(e)}"), fg=typer.colors.RED, err=True)
        if verbose:
            # Print the full traceback if verbose mode is enabled
            traceback.print_exc()
        raise typer.Abort()
