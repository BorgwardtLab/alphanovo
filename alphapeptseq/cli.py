#!python


# external
import argparse

# local
import alphapeptseq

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
    '-v', '--verbose', dest='verbose', help='Verbose description')


parser_b = main_subparsers.add_parser('run', help='Run the whole pipeline')
parser_b.add_argument(
    '-b', '--beta', dest='beta', help='Beta description')

def run():
    args = parser.parse_args()

    # show help if no arguments are given
    if not vars(args):
        parser.print_help()
        parser.exit()