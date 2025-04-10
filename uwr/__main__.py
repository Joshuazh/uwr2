import click
from uwr.cli import convert_cmd
from uwr.cli import analyse_cmd
"""
Main entry point for the UWR2 package.
Imports and executes the command line interface analysis function.
"""

if __name__ == "__main__":
    cli = click.Group()
    cli.add_command(convert_cmd)
    cli.add_command(analyse_cmd)
    cli()
