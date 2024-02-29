import logging
import os
import pickle

from alphapeptseq import constants


class MetaPTCMDataset():

    def __init__(self, directory, load=True):
        self.directory = os.path.abspath(directory)
        self.steps = {}
        if load:
            self.load_from_file()

    def __getitem__(self, key):
        if key in self.steps:
            return self.steps[key]
        else:
            raise KeyError(f"Step {key} not found in dataset.")
        
    def __setitem__(self, key, value):
        self.steps[key] = value

    def load_from_file(self):
        pickle_file = os.path.join(self.directory, constants.STATE_PICKLE)
        if os.path.exists(pickle_file):
            logging.info(f"Loading state from {pickle_file}")
            with open(pickle_file, 'rb') as f:
                self.steps = pickle.load(f)
        else:
            logging.info(f"No state found in {pickle_file}")

    def save_to_file(self):
        pickle_file = os.path.join(self.directory, constants.STATE_PICKLE)
        logging.info(f"Saving state to {pickle_file}")
        with open(pickle_file, 'wb') as f:
            pickle.dump(self.steps, f)