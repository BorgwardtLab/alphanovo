from alphapeptseq.step import dag
from alphapeptseq.step.registry import dag_registry
from alphapeptseq import constants

import os
import pandas as pd
import logging
import yaml


class SageLib(dag.DAGStep):
    def __init__(self, args):
        """ Base class for performing PSM discovery.
        """
        super().__init__(args)

        self.required_steps = ['SageDiscovery', 'RawDiscovery']

    def run(self, pipeline):
        print(pipeline.get_step('SageDiscovery').psm_index)
        print(pipeline.get_step('RawDiscovery').raw_index)
        pass
    
    def validate(self, pipeline):
        return True

dag_registry.register(SageLib)