from alphapeptseq.step import base
from alphapeptseq.step import dag
from alphapeptseq.step.registry import dag_registry
from alphapeptseq import constants

import os
import pandas as pd
import logging
import yaml

import socket

class RawDiscovery(dag.DAGStep):
    def __init__(self, args):
        """Raw file discovery.
        """
        super().__init__(args)

        self.raw_index = pd.DataFrame(columns=["path", "file", "type"])

    def validate(self, pipeline):
        ready = True

        raw_file_folder = os.path.join(pipeline.directory, constants.RAW_DATA)
        if not os.path.exists(raw_file_folder):
            logging.error(f"Folder {raw_file_folder} not found.")
            ready = False

        return ready
    
    def run(self, pipeline):
        logging.info(f"Discovering raw files in {pipeline.directory}")

        raw_file_folder = os.path.join(pipeline.directory, constants.RAW_DATA)

        # Check if the folder exists
        if not os.path.exists(raw_file_folder):
            raise FileNotFoundError(f"Folder {raw_file_folder} not found.")

        file_df = []

        # Walk through the folder
        for root, dirs, files in os.walk(raw_file_folder, topdown=True):
            for file in files:
                type = file.split(".")[-1].lower()
                file_name = os.path.splitext(file)[0]
                if type in constants.VALID_RAW_EXTENSIONS:
                    file_df.append(
                        {
                            "path": os.path.join(root, file),
                            "file": file_name,
                            "type": type,
                        }
                    )

        file_df = pd.DataFrame(file_df)
        n_unique_files = len(file_df["file"].unique())
        n_total_files = len(file_df)
        logging.info(
            f"✅ Found {n_total_files} files with {n_unique_files} unique MS runs."
        )
        self.raw_index = file_df



dag_registry.register(RawDiscovery)


class Discover(base.Step):
    def __init__(self, dataset):
        super().__init__(dataset)

        # create empty dataframe with all columns
        self.raw_files = pd.DataFrame(columns=["path", "file", "type"])
        self.global_config = {}

    def run(self):
        self.global_config_discovery()
        self.raw_file_discovery()

    def validate(self):
        ready = True
        if not os.path.exists(self.dataset.directory):
            logging.error(f"Directory {self.dataset.directory} not found.")
            ready = False
        return ready

    def raw_file_discovery(self, max_depth=3):
        logging.info(f"Discovering raw files in {self.dataset.directory}")

        raw_file_folder = os.path.join(self.dataset.directory, constants.RAW_DATA)

        # Check if the folder exists
        if not os.path.exists(raw_file_folder):
            raise FileNotFoundError(f"Folder {raw_file_folder} not found.")

        file_df = []

        # Walk through the folder
        for root, dirs, files in os.walk(raw_file_folder, topdown=True):
            level = root.replace(raw_file_folder, "").count(os.sep)
            if level > max_depth:
                del dirs[:]
            for file in files:
                type = file.split(".")[-1].lower()
                file_name = os.path.splitext(file)[0]
                if type in constants.VALID_RAW_EXTENSIONS:
                    file_df.append(
                        {
                            "path": os.path.join(root, file),
                            "file": file_name,
                            "type": type,
                        }
                    )

        file_df = pd.DataFrame(file_df)
        n_unique_files = len(file_df["file"].unique())
        n_total_files = len(file_df)
        logging.info(
            f"✅ Found {n_total_files} files with {n_unique_files} unique MS runs."
        )
        self.raw_files = file_df

    def global_config_discovery(self):
        config_folder = os.path.join(self.dataset.directory, "../")
        config_file = os.path.join(config_folder, constants.GLOBAL_CONFIG_NAME)

        if os.path.exists(config_file):
            logging.info(f"Found global config in {config_folder}")
            # load yaml file
            hostname = socket.gethostname()
            logging.info(f"Using hostname {hostname}")
            with open(config_file, "r") as file:
                global_config = yaml.safe_load(file)
                if hostname in global_config:
                    self.global_config = global_config[hostname]
                    logging.info(f"✅ Loaded global config for {hostname}")
                else:
                    logging.warning(f"❌ Hostname {hostname} not found in global config.")

        else:
            logging.warning(f"Global config not found in {config_folder}")
