#!python
import logging
logging.basicConfig(level=logging.INFO)
import os


# external
import argparse

# local
import alphapeptseq
from alphapeptseq.dataset.base import MetaPTCMDataset
from alphapeptseq import step
from alphapeptseq.step.discover import Discover
from alphapeptseq.step.mzml import MzML

parser = argparse.ArgumentParser()

main_subparsers = parser.add_subparsers(dest='subparser')
parser_pipeline = main_subparsers.add_parser('step', help='Run single step in pipeline')
parser_pipeline.add_argument(
    '-a', '--alpha', dest='alpha', help='Alpha description')

step_subparsers = parser_pipeline.add_subparsers(dest='step')
parser_a = step_subparsers.add_parser('a', help='Step A help')
parser_a.add_argument(
    '-a', '--alpha', dest='alpha', help='Alpha description')

parser_b = step_subparsers.add_parser('discover', help='Perform discovery for a dataset')
parser_b.add_argument(
    '-d', '--directory', dest='directory', help='Dataset directory')

parser_b.add_argument(
    '--clean', dest='clean', help='Force cleaning of previous state', action='store_true')

parser_b = step_subparsers.add_parser('mzml', help='Perform mzml conversion for a dataset')
parser_b.add_argument(
    '-d', '--directory', dest='directory', help='Dataset directory')

parser_b.add_argument(
    '--clean', dest='clean', help='Force cleaning of previous state', action='store_true')

parser_b.add_argument(
    '-p', '--processes', dest='processes', help='Number of processes to use', type=int, default=4)

parser_b.add_argument(
    '-f', '--force', dest='force', help='Force mzml conversion', action='store_true')

def run():
    args = parser.parse_args()

    # show help if no arguments are given
    if not vars(args):
        parser.print_help()
        parser.exit()

    # get directory from cli context
    directory = os.getcwd()
    if args.directory:
        directory = args.directory

    if args.subparser == 'step':
        if args.step == 'discover':
            dataset = MetaPTCMDataset(directory, load = not args.clean)
            dataset['discover'] = Discover(dataset)
            dataset['discover'].run()
            dataset.save_to_file()

        elif args.step == 'mzml':
            dataset = MetaPTCMDataset(directory, load = not args.clean)
            dataset['mzml'] = MzML(dataset, processes=args.processes, force=args.force)
            dataset['mzml'].run()
            dataset.save_to_file()

        else:
            raise NotImplementedError(f"Step {args.step} not implemented.")