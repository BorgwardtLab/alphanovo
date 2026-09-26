"""Build indices only when explicitly imported by the dedicated forkserver."""

from experiments.metaproteomics_explorations.package_mapping_shared_state import preload

preload()
