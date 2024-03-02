from alphapeptseq.step import base
from alphapeptseq import constants


import os
import logging

from multiprocessing import Pool
from tqdm import tqdm
import subprocess


class MzML(base.Step):
    def __init__(self, dataset, processes=4, force=False):
        super().__init__(dataset)

        self.processes = processes
        self.force = force

    def run(self):
        logging.info(f"Running MzML conversion with {self.processes} processes.")

        if self.force:
            files_to_convert = self.dataset["discover"].raw_files[
                self.dataset["discover"].raw_files["type"].isin(["raw"])
            ]
        else:
            files_to_convert = self.get_files_to_convert(
                self.dataset["discover"].raw_files
            )
        self.convert_files(files_to_convert)

    def validate(self):
        assert self.dataset[
            "discover"
        ], "No discovery step found. Please run discover first."

    def get_files_to_convert(self, raw_files):
        # check for each file with type 'raw' if mzml exists
        mzml_file_set = set(raw_files[raw_files["type"].isin(["mzml"])]["file"].values)
        raw_file_set = set(raw_files[raw_files["type"].isin(["raw"])]["file"].values)

        files_to_convert = list(raw_file_set - mzml_file_set)

        return raw_files[raw_files["file"].isin(files_to_convert)]

    def convert_files(self, files_to_convert):
        logging.info(f"Converting {len(files_to_convert)} files.")

        # check if executable is present
        executable = constants.RAW_FILE_PARSER_PATH
        if not os.path.exists(executable):
            raise FileNotFoundError(f"File {executable} not found.")

        # use multiprocessing to convert files
        with Pool(self.processes) as p:
            list(
                tqdm(
                    p.imap(convert_file, files_to_convert["path"].values),
                    total=len(files_to_convert),
                )
            )


def convert_file(path):
    executable = constants.RAW_FILE_PARSER_PATH
    command = f"{executable} -i {path}"

    status = subprocess.call(command, shell=True)
    if status != 0:
        logging.error(f"Error converting {path}")
