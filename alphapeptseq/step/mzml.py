from alphapeptseq.step import base
from alphapeptseq import constants


import os
import pandas as pd
import logging

class MzML(base.Step):
    def __init__(self, dataset, processes=4, force=False):
        super().__init__(dataset)

        self.processes = processes
        self.force = force

    def run(self):
        logging.info(f"Running MzML conversion with {self.processes} processes.")

        files_to_convert = self.get_files_to_convert(self.dataset['discover'].raw_files)
        self.convert_files(files_to_convert)

    def validate(self):
        assert self.dataset['discover'], "No discovery step found. Please run discover first."

    def get_files_to_convert(self, raw_files):
        # check for each file with type 'raw' if mzml exists
        mzml_file_set = set(raw_files[raw_files['type'].isin(['mzml'])]['file'].values)
        raw_file_set = set(raw_files[raw_files['type'].isin(['raw'])]['file'].values)

        files_to_convert = list(raw_file_set - mzml_file_set)

        return raw_files[raw_files['file'].isin(files_to_convert)]

    def convert_files(self, files_to_convert):
        logging.info(f"Converting {len(files_to_convert)} files.")