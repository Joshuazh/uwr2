"""
This module defines the command-line interface command for listing
all available predefined models within the uwr package.

It utilizes the Typer library for CLI argument parsing and the Rich library
for creating and displaying a formatted table of models.
"""
import typer
from rich.console import Console
from rich.table import Table

from uwr.models.predefined import predefined_models

# Initialize a Rich Console for printing formatted output
console = Console()


def cmd_list_models():
    """
    Lists all predefined models available in the uwr package.

    This function retrieves the list of predefined model classes,
    extracts their names and the first line of their docstrings (as descriptions),
    formats them into a table using the Rich library, and prints the table
    to the console.
    
    Predefined models are ready-to-use model templates that can be instantiated
    with specific parameters for various astronomical analyses. This command
    provides a convenient way to discover available models without having to
    browse through the source code.
    
    The output is formatted as a two-column table with model names and their
    brief descriptions, making it easy to identify suitable models for specific
    analysis tasks.
    """
    # Create a table instance with a title
    table = Table(title=_("Predefined Models"))

    # Define table columns with specific styles
    table.add_column(_("Model Name"), style="cyan", no_wrap=True)
    table.add_column(_("Description"), style="magenta")

    # Iterate through the list of imported predefined model classes
    for model_cls in predefined_models:
        # Get the docstring of the model class, default to "No description" if none
        doc = model_cls.__doc__ or _("No description")
        # Extract the first line of the docstring to use as a concise description
        first_line_doc = doc.strip().split("\n")[0]
        # Add a row to the table with the model's name and its description
        table.add_row(model_cls.__name__, first_line_doc)

    # Print the populated table to the console
    console.print(table)


# Entry point for running the script directly
if __name__ == "__main__":
    # Use Typer to run the command function
    typer.run(cmd_list_models)
