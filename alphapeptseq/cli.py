#!python
import logging
import yaml
import os


# external
import argparse
from colorama import just_fix_windows_console


# local
from alphapeptseq.step.registry import dag_registry
from alphapeptseq import constants

just_fix_windows_console()
logging.basicConfig(level=logging.INFO)
parser = argparse.ArgumentParser()

main_subparsers = parser.add_subparsers(dest="subparser")
parser_pipeline = main_subparsers.add_parser("step", help="Run single step in pipeline")
parser_pipeline.add_argument("-a", "--alpha", dest="alpha", help="Alpha description")

parser_init = main_subparsers.add_parser(
    "init-global-config", help="Initialize a new dataset"
)
parser_init.add_argument(
    "-d", "--directory", dest="directory", help="Dataset directory", default=os.getcwd()
)

step_subparsers = parser_pipeline.add_subparsers(dest="step")

for name, cls in dag_registry.steps.items():
    cls.register_parser(step_subparsers)


def run():
    args = parser.parse_args()

    # show help if no arguments are given
    if not vars(args):
        parser.print_help()
        parser.exit()

    # get directory from cli context
    directory = os.getcwd()
    if directory in args:
        directory = args.directory

    elif args.subparser == "init-global-config":
        init_global_config(args.directory)

    # print help if no arguments are given
    else:
        parser.print_help()
        parser.exit()


def init_global_config(directory):
    global_config_path = os.path.join(directory, constants.GLOBAL_CONFIG_NAME)
    if os.path.exists(global_config_path):
        logging.warning(f"Global config already exists at {global_config_path}.")

    config = constants.GLOBAL_CONFIG

    with open(global_config_path, "w") as f:
        yaml.dump(config, f)
