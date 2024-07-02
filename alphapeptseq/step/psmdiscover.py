from alphapeptseq.step import dag
from alphapeptseq.step.registry import dag_registry
from alphapeptseq import constants
from alphapeptseq.constants.directory import OUTPUT_FOLDER

import os
import pandas as pd
import logging
import yaml


class BaseDiscovery(dag.DAGStep):
    def __init__(self, args):
        """ Base class for performing PSM discovery.
        """
        super().__init__(args)

        self.name = 'search_engine'
        self.psm_index = None

    def run(self, pipeline):
        self.psm_index = self.discover(pipeline)
        logging.info(f"PSM discovery completed with {len(self.psm_index)} PSM files.")

    def discover(self):
        raise NotImplementedError("Discover method not implemented.")
    
    def validate(self, pipeline):
        root_folder = pipeline.directory
        output_folder = os.path.join(root_folder, OUTPUT_FOLDER)
        search_folder = os.path.join(output_folder, self.name)

        valid = True

        if not os.path.exists(output_folder):
            logging.error(f"Output folder {output_folder} not found. Please run search first.")
            valid = False

        if not os.path.exists(search_folder):
            logging.error(f"Search output folder {search_folder} not found. Please run search first.")
            valid = False

        return valid

class MaxQuantDiscovery(BaseDiscovery):
    def __init__(self, args):
        """ Class for performing PSM discovery with MaxQuant.
        """
        super().__init__(args)

        self.name = 'maxquant'

    def discover(self, pipeline):
        output_folder = os.path.join(pipeline.directory, OUTPUT_FOLDER)
        search_folder = os.path.join(output_folder, self.name)

        pattern = "evidence.txt"

        psm_df = []
        for root, _, files in os.walk(search_folder):
            for file in files:
                if pattern == file:
                    path = os.path.join(root, file)
                    logging.info(f"Found MaxQuant evidence file at {path}.")
                    psm_df.append({'path': path, 'file': file, 'root': root, 'type': 'maxquant'})

        return pd.DataFrame(psm_df)
    
class SageDiscovery(BaseDiscovery):
    def __init__(self, args):
        """ Class for performing PSM discovery with SAGE.
        """
        super().__init__(args)
        self.name = 'sage'

    def discover(self, pipeline):
        output_folder = os.path.join(pipeline.directory, OUTPUT_FOLDER)
        search_folder = os.path.join(output_folder, self.name)

        pattern = "results.sage.parquet"

        psm_df = []
        for root, _, files in os.walk(search_folder):
            for file in files:
                if pattern == file:
                    path = os.path.join(root, file)
                    logging.info(f"Found SAGE PSM file at {path}.")
                    psm_df.append({'path': path, 'file': file, 'root': root, 'type': 'sage'})

        return pd.DataFrame(psm_df)

dag_registry.register(MaxQuantDiscovery)
dag_registry.register(SageDiscovery)