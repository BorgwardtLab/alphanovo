from alphapeptseq.step import base
from alphapeptseq import constants


import os
import pandas as pd
import logging
import json

from multiprocessing import Pool
from tqdm import tqdm
import subprocess

class Sage(base.Step):
    def __init__(self, dataset, config=None):
        super().__init__(dataset)

        self.config = config

    def run(self):
        logging.info(f"Running Sage search.")

        files_to_search = self.dataset['discover'].raw_files[self.dataset['discover'].raw_files['type'].isin(['mzml'])]
        self.search_files(files_to_search)

    def validate(self):
        assert self.dataset['discover'], "No discovery step found. Please run discover first."

    def search_files(self, files_to_search):
        # check if config is json and exists
        if not os.path.exists(self.config):
            raise FileNotFoundError(f"File {self.config} not found.")
        
        # check if executable is present
        executable = constants.SAGE_PATH
        if not os.path.exists(executable):
            raise FileNotFoundError(f"File {executable} not found.")
        
        temp_config_path = self.update_and_save_config(self.config, self.dataset)
        command = f"{executable} --parquet {temp_config_path}"

        status = subprocess.call(command, shell=True)
        if status != 0:
            logging.error(f"Error running Sage search.")

        else:
            logging.info(f"✅ Sage search finished.")


    def update_and_save_config(self, config, dataset):
        # read json config
        with open(config, 'r') as f:
            config = json.load(f)

        if 'mzml_paths' in config:
            if len(config['mzml_paths']) > 0:
                logging.warning("Overwriting mzml paths in config.")

        mzml_paths = list(dataset['discover'].raw_files[dataset['discover'].raw_files['type'].isin(['mzml'])]['path'])
        n_files = len(mzml_paths)
        logging.info(f"Found {n_files} mzml files.")
        config['mzml_paths'] = mzml_paths

        output_path = os.path.join(dataset.directory, constants.OUTPUT)
        config['output_directory'] = output_path

        temp_config_path = os.path.join(dataset.directory, constants.SAGE_CONFIG)
        with open(temp_config_path, 'w') as f:
            json.dump(config, f)

        return temp_config_path