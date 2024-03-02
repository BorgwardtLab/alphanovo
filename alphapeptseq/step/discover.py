from alphapeptseq.step import base
from alphapeptseq import constants

import os
import pandas as pd
import logging


class Discover(base.Step):
    def __init__(self, dataset):
        super().__init__(dataset)

        # create empty dataframe with all columns
        self.raw_files = pd.DataFrame(columns=["path", "file", "type"])

    def run(self):
        self.raw_file_discovery()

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
