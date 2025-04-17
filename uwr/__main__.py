import click
# from uwr.cli import convert_cmd
# from uwr.cli import analyse_cmd
from uwr.cli import draw_cmd,convert_cmd,analyse_cmd

"""
Main entry point for the UWR2 package.
Imports and executes the command line interface analysis function.
"""

def main():

    cli = click.Group()
    cli.add_command(convert_cmd)
    cli.add_command(analyse_cmd)
    cli.add_command(draw_cmd)

    cli()

if __name__ == "__main__":
    # import sys 
    # sys.argv=[".exe","analyse","Example1_Crab/ParInit.yaml","Example1_Crab/Fit.yaml","outdebug1","--force_transform","--verbose","debug"]
    # import os 
    # os.chdir("/home/lhaaso/lasimu/uwr2_dev/uwr2/work/w44")
    # if os.path.exists("outdebug1"):
    #     import shutil
    #     shutil.rmtree("outdebug1")
    main()