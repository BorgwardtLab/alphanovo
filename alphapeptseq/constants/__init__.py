import os

import yaml

VOCABULARY = {}
# Load the vocabulary
vocabulary_path = os.path.join(os.path.dirname(__file__), "vocabulary.yaml")
with open(vocabulary_path, "r") as file:
    VOCABULARY = yaml.safe_load(file)
