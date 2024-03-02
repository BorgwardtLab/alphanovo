from alphapeptseq.step import base
from alphapeptseq import constants


import os
import logging
import json

import subprocess
from alphapeptseq.dataset.base import MetaPTCMDataset


class Sage(base.Step):
    def __init__(
        self,
        dataset: MetaPTCMDataset,
        config_path: str = None,
        threads: int = 2,
        batch_size: int = 0,
    ):
        super().__init__(dataset)

        self.config_path = config_path
        self.threads = threads
        self.batch_size = batch_size

    def run(self):
        logging.info("Running Sage search.")

        # export RAYON_NUM_THREADS=2
        os.environ["RAYON_NUM_THREADS"] = str(self.threads)

        files_to_search = self.dataset["discover"].raw_files[
            self.dataset["discover"].raw_files["type"].isin(["mzml"])
        ]
        self.search_files(files_to_search)

    def validate(self):
        assert self.dataset[
            "discover"
        ], "No discovery step found. Please run discover first."

    def search_files(self, files_to_search):
        # check if config is json and exists
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"File {self.config_path} not found.")

        # check if executable is present
        executable = self.dataset["discover"].global_config["SAGE_PATH"]
        if not os.path.exists(executable):
            raise FileNotFoundError(f"File {executable} not found.")

        temp_config_path = self.update_and_save_config()

        batch_size = f"--batch-size {self.batch_size} " if self.batch_size > 0 else ""
        command = f"{executable} {batch_size}--parquet {temp_config_path}"

        status = subprocess.call(command, shell=True)
        if status != 0:
            logging.error("Error running Sage search.")

        else:
            logging.info("✅ Sage search finished.")

    def update_and_save_config(self) -> str:
        # read json config
        with open(self.config_path, "r") as f:
            config = json.load(f)

        if "mzml_paths" in config:
            if len(config["mzml_paths"]) > 0:
                logging.warning("Overwriting mzml paths in config.")

        mzml_paths = list(
            self.dataset["discover"].raw_files[
                self.dataset["discover"].raw_files["type"].isin(["mzml"])
            ]["path"]
        )
        n_files = len(mzml_paths)
        logging.info(f"Found {n_files} mzml files.")
        config["mzml_paths"] = mzml_paths

        output_path = os.path.join(self.dataset.directory, constants.OUTPUT)
        config["output_directory"] = output_path

        temp_config_path = os.path.join(self.dataset.directory, constants.SAGE_CONFIG)
        with open(temp_config_path, "w") as f:
            json.dump(config, f)

        return temp_config_path
