#!python
import logging
import yaml
import os


# external
import argparse
from colorama import just_fix_windows_console, Fore, Style


# local
from alphapeptseq.dataset.base import MetaPTCMDataset
from alphapeptseq.step.discover import Discover
from alphapeptseq.step.mzml import MzML
from alphapeptseq.step.sage import Sage
from alphapeptseq.step.annotate import Annotate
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

parser_discover = step_subparsers.add_parser(
    "discover", help="Perform discovery for a dataset"
)
parser_discover.add_argument(
    "-d", "--directory", dest="directory", help="Dataset directory"
)

parser_discover.add_argument(
    "--clean",
    dest="clean",
    help="Force cleaning of previous state",
    action="store_true",
)

parser_mzml = step_subparsers.add_parser(
    "mzml", help="Perform mzml conversion for a dataset"
)
parser_mzml.add_argument(
    "-d",
    "--directory",
    dest="directory",
    help="Dataset directory",
)

parser_mzml.add_argument(
    "--clean",
    dest="clean",
    help="Force cleaning of previous state",
    action="store_true",
)

parser_mzml.add_argument(
    "-p",
    "--processes",
    dest="processes",
    help="Number of processes to use",
    type=int,
    default=4,
)

parser_mzml.add_argument(
    "-f",
    "--force",
    dest="force",
    help="Force mzml conversion",
    action="store_true",
)

parser_sage = step_subparsers.add_parser("sage", help="Run sage for DDA search")
parser_sage.add_argument(
    "-d",
    "--directory",
    dest="directory",
    help="Dataset directory",
)

parser_sage.add_argument(
    "--clean",
    dest="clean",
    help="Force cleaning of previous state",
    action="store_true",
)

parser_sage.add_argument(
    "-c",
    "--config",
    dest="config",
    help="Sage configuration file",
)

parser_sage.add_argument(
    "-t",
    "--threads",
    dest="threads",
    help="Number of threads to use per file",
    type=int,
    default=2,
)

parser_sage.add_argument(
    "--batch-size",
    dest="batch_size",
    help="Number of files to process in parallel",
    type=int,
    default=0,
)

parser_annotation = step_subparsers.add_parser("annotate", help="Load dataset annotation. Empty table will be created if not present.")
parser_annotation.add_argument(
    "-d",
    "--directory",
    dest="directory",
    help="Dataset directory",
    default=os.getcwd(),
)

parser_annotation.add_argument(
    "--clean",
    dest="clean",
    help="Force cleaning of previous state",
    action="store_true",
)

parser_annotation.add_argument(
    "-f",
    "--force",
    dest="force",
    help="Delete existing annotation and create empty table",
    action="store_true",
)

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

    if args.subparser == "step":
        if args.step == "discover":
            dataset = MetaPTCMDataset(directory, load=not args.clean)
            dataset["discover"] = Discover(dataset)
            dataset["discover"]()
            dataset.save_to_file()

        elif args.step == "mzml":
            dataset = MetaPTCMDataset(directory, load=not args.clean)
            dataset["discover"] = Discover(dataset)
            dataset["discover"]()
            dataset["mzml"] = MzML(dataset, processes=args.processes, force=args.force)
            dataset["mzml"]()
            dataset.save_to_file()

        elif args.step == "sage":
            dataset = MetaPTCMDataset(directory, load=not args.clean)
            dataset["discover"] = Discover(dataset)
            dataset["discover"].run()
            dataset["annotate"] = Annotate(dataset)
            dataset["annotate"]()
            dataset["sage"] = Sage(
                dataset,
                config_path=args.config,
                threads=args.threads,
                batch_size=args.batch_size,
            )
            dataset["sage"]()
            dataset.save_to_file()

        elif args.step == "annotate":
            dataset = MetaPTCMDataset(directory, load=not args.clean)
            dataset["discover"] = Discover(dataset)
            dataset["discover"]()
            dataset["annotate"] = Annotate(dataset, force=args.force)
            dataset["annotate"]()
            dataset.save_to_file()
        else:
            raise NotImplementedError(f"Step {args.step} not implemented.")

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