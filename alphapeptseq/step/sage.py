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
        threads: int = 24,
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

        raw_file_df = self.dataset["discover"].raw_files
        annotation_df = self.dataset["annotate"].annotation_df

        logging.info(f"Found {len(annotation_df)} annotated files.")
        annotation_df = remove_files_with_no_sage_config(annotation_df)
        logging.info(f"Found {len(annotation_df)} annotated files with Sage config.")

        # build search groups

        for config_name, group_df in annotation_df.groupby("sageconfig"):

            config_name_stripped = config_name.split(".")[0]

            output_name = f"{config_name_stripped}.parquet"
            group_file_names = list(group_df["file"].values)
            raw_file_df = raw_file_df[(raw_file_df["file"].isin(group_file_names))&(raw_file_df["type"].isin(["mzml"]))]
            logging.info(f"Searching group {config_name_stripped} with {len(group_file_names)} files.")

            files_to_search = list(raw_file_df["path"].values)
            self.search_files(files_to_search, output_name, config_name)

    def validate(self):
        ready = True
        if not os.path.exists(self.dataset.directory):
            logging.error(f"Directory {self.dataset.directory} not found.")
            ready = False

        if not "discover" in self.dataset:
            logging.error("Discover step not found. Please run discover first.")
            ready = False
        
        if not "annotate" in self.dataset:
            logging.error("Annotate step not found. Please run annotate first.")
            ready = False
        return ready
    
    def search_files(self, files_to_search, output_name, config_name):

        config_path = os.path.join(self.dataset.directory, constants.CONFIG_FOLDER, 'sage',config_name)

        # check if config is json and exists
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"File {config_path} not found.")

        # check if executable is present
        executable = self.dataset["discover"].global_config["SAGE_PATH"]
        if not os.path.exists(executable):
            raise FileNotFoundError(f"File {executable} not found.")
        
        output_folder = os.path.join(self.dataset.directory, constants.OUTPUT, 'sage', output_name)
        # create output folder if not exists
        os.makedirs(output_folder, exist_ok=True)

        temp_config_path = self.update_and_save_config(output_folder, config_path, files_to_search)

        batch_size = f"--batch-size {self.batch_size} " if self.batch_size > 0 else ""
        command = f"{executable} {batch_size}--parquet {temp_config_path}"

        status = subprocess.call(command, shell=True)
        if status != 0:
            logging.error("❌ Sage search failed.")

        else:
            logging.info("✅ Sage search finished.")

    def update_and_save_config(self, output_folder, config_path, files_to_search) -> str:
        # read json config
        with open(config_path, "r") as f:
            config = json.load(f)

        if "mzml_paths" in config:
            if len(config["mzml_paths"]) > 0:
                logging.warning("Overwriting mzml paths in config.")

        config["mzml_paths"] = files_to_search
        config["output_directory"] = output_folder
        fasta_name = config["database"]["fasta"]
        fasta_path = os.path.join(os.path.basename(config_path), fasta_name)

        if not os.path.exists(fasta_path):
            raise FileNotFoundError(f"File {fasta_path} not found.")
        
        config["database"]["fasta"] = fasta_path

        temp_config_path = os.path.join(self.dataset.directory, constants.SAGE_CONFIG)
        with open(temp_config_path, "w") as f:
            json.dump(config, f)

        return temp_config_path

def remove_files_with_no_sage_config(annotation_df):
    # remove files with no sage config
    annotation_df.replace("none", "", inplace=True)
    annotation_df.replace(" ", "", inplace=True)
    annotation_df.dropna(subset=["sageconfig"], inplace=True)

    return annotation_df[annotation_df["sageconfig"] != ""]