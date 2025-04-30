import typer # Added

# Import the command functions directly
from uwr.cli.cmd_convert_dataset import cmd_convert_dataset # Assuming this is converted to Typer function
from uwr.cli.cmd_convert_model import cmd_convert_model # Assuming this is converted to Typer function
from uwr.cli.cmd_analyse_hu import cmd_analyse_hu
from uwr.cli.cmd_analyse import cmd_analyse # Added
from uwr.cli.cmd_draw import cmd_draw
from uwr.cli.cmd_list_predifined_model import cmd_list_models # Added

# Create the main Typer app
app = typer.Typer(
    help="Unified Wrapper for scientific modeling and analysis (UWR2)"
)

# Register the imported command functions with the app
# The function signature is automatically used for arguments/options
app.command("convert_dataset")(cmd_convert_dataset) # Assuming cmd_convert_dataset is defined for Typer
app.command("convert_model")(cmd_convert_model) # Assuming cmd_convert_model is defined for Typer
app.command("analyse_hu")(cmd_analyse_hu)
app.command("analyse")(cmd_analyse) # Added
app.command("draw")(cmd_draw)
app.command("list_models")(cmd_list_models) # Added


def main():
    """Main entry point for the UWR2 package CLI."""
    app() # Run the Typer app

if __name__ == "__main__":
    # Debugging code removed, main() is called

    # import sys 
    # sys.argv="uwr analyse ./ParRes_debug.yaml wcda.dat km2a.dat outdebug2 --force-overwrite --verbose debug".split()
    # import os 
    # os.chdir("/home/normal/code/uwr2/work/w44")

    
    main()