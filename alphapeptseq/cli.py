#!python
import logging
import yaml
import os


# external
import argparse
from colorama import just_fix_windows_console, Fore, Style


# local
from alphapeptseq.dataset.base import MetaPTCMDataset, MetaPTCMPipeline
from alphapeptseq.step.registry import dag_registry
from alphapeptseq.step.discover import Discover
from alphapeptseq.step.mzml import MzML
from alphapeptseq.step.sage import Sage
from alphapeptseq.step.annotate import Annotate
from alphapeptseq.step.psmdiscover import MaxQuantDiscovery
from alphapeptseq.step.speclib import SpecLib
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

    if args.subparser == "step":

        pipeline = MetaPTCMPipeline(directory, load=not args.clean)
        pipeline.add_step(dag_registry.get(args.step)(args))
        pipeline.run()
        pipeline.save_to_file()

        return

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

        elif args.step == "MaxQuantPSMDiscovery":
            pipeline = MetaPTCMPipeline(directory, load=not args.clean)
            pipeline.add_step(MaxQuantPSMDiscovery())
            pipeline.run()
            pipeline.save_to_file()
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