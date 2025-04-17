import sys 
import os

_dir_now = os.path.abspath(os.path.dirname(__file__))
_path_uwr = os.path.abspath(os.path.join(_dir_now, "..", ".."))
sys.path.append(_path_uwr)
import uwr 

import logging
logger = logging.getLogger(__name__)

def analyse_hu(args):
    infile_data = args.infile_data 
    infile_model = args.infile_model 
    outdir = args.outdir
    verbose = args.verbose

    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    ch.setLevel(getattr(logging, verbose.upper()))
    logger = logging.getLogger("uwr")
    logger.setLevel(getattr(logging, verbose.upper()))
    if logger.hasHandlers():
        logger.handlers.clear()
    logger.addHandler(ch)
    
    from uwr.task import task 

    config_data = task.load_config(infile_data)
    config_model = task.load_config(infile_model)
    task.analyse(config_model=config_model, config_data=config_data, outdir=outdir)

import argparse
parser = argparse.ArgumentParser()

subparsers = parser.add_subparsers(dest="command", required=True)

# Add 'task' subcommand
task_parser = subparsers.add_parser("task", help="Task-related commands")
task_parser.add_argument("infile_data", type=str)
task_parser.add_argument("infile_model", type=str)
task_parser.add_argument("--outdir", default=None, help="if not provided, use Workdir/Outdir in infile_data")
task_parser.add_argument("--verbose", default="info", choices=["debug", "info", "warning", "error", "critical"], help="[debug,info,warning,error,critical]")
task_parser.set_defaults(func=analyse_hu)

def main():
    args = parser.parse_args()
    if hasattr(args, 'func'):
        args.func(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
