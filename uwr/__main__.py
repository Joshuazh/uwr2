import click
from uwr.cli import convert_cmd
from uwr.cli import analyse_cmd
"""
Main entry point for the UWR2 package.
Imports and executes the command line interface analysis function.
"""


if __name__ == "__main__":
    # import sys 
    # sys.argv=[".exe","analyse","modelmy.yaml","datamy.yaml","temp5","--force_transform","--verbose","debug"]
    import os 
    os.chdir("/home/lhaaso/lasimu/uwr2_dev/uwr2/work/w44")
    if os.path.exists("temp5"):
        import shutil
        shutil.rmtree("temp5")

    cli = click.Group()
    cli.add_command(convert_cmd)
    cli.add_command(analyse_cmd)

    cli()
    
