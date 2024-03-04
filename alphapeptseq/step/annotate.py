from alphapeptseq.step import base
from alphapeptseq import constants

import os
import pandas as pd
import logging
import yaml


class Annotate(base.Step):
    def __init__(self, dataset, force=False):
        super().__init__(dataset)

        # create empty dataframe with all columns
        self.annotation_df = pd.DataFrame(columns=["file", "metadata","sageconfig"])
        self.force = force

    def run(self):
        if self.has_annotation():
            self.load_annotation()
        else:
            logging.info("No annotation found. Creating new annotation.")
            self.init_empty_annotation()
            self.save_annotation()
            
    def validate(self):
        ready = True
        if "discover" not in self.dataset:
            logging.error("Discover step not found. Please run discover first.")
            ready = False
        
        return ready
            
    def has_annotation(self):
        annotation_path = os.path.join(self.dataset.directory, constants.ANNOTATION_NAME)
        return os.path.exists(annotation_path)
    
    def init_empty_annotation(self):
        annotation_path = os.path.join(self.dataset.directory, constants.ANNOTATION_NAME)
        
        raw_files = self.dataset["discover"].raw_files
        unique_files = raw_files["file"].unique()

        logging.info(f"✅ Created default annotation with {len(unique_files)} files.")

        self.annotation_df["file"] = unique_files
        self.annotation_df["metadata"] = 'default'
        self.annotation_df["sageconfig"] = 'none'

    def save_annotation(self):
        annotation_path = os.path.join(self.dataset.directory, constants.ANNOTATION_NAME)
        self.annotation_df.to_csv(annotation_path, index=False, sep='\t')

    def load_annotation(self):
        annotation_path = os.path.join(self.dataset.directory, constants.ANNOTATION_NAME)
        self.annotation_df = pd.read_csv(annotation_path, sep='\t')
        logging.info(f"✅ Loaded annotation with {len(self.annotation_df)} files.")