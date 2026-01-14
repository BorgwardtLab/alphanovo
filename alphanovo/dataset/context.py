"""Instrument context vector lookup for conditioning the model."""

import json
from pathlib import Path

import numpy as np


class ContextLookup:
    """Load and lookup instrument context vectors by run identifier.

    Context vectors are pre-computed 16-dimensional float vectors that capture
    instrument/batch-specific information from PeptDeep fine-tuning.

    Parameters
    ----------
    context_path : str | Path | None
        Path to JSON file containing context vectors. If None, lookup will
        always return None.
    context_dim : int
        Expected dimensionality of context vectors. Used for runtime dim validation.

    Examples
    --------
    >>> lookup = ContextLookup("tests/test_data/contexts.json")
    >>> context = lookup.get_context("project1", "partition1", "run001")
    >>> context.shape
    (16,)
    """

    def __init__(self, context_path: str | Path | None = None, context_dim: int = 16) -> None:
        self.context_dim = context_dim
        self._contexts: dict[str, np.ndarray] = {}
        if context_path is None:
            return

        with open(context_path) as f:
            raw = json.load(f)

        for key, values in raw.items():
            arr = np.array(values, dtype=np.float32)
            if arr.shape != (context_dim,):
                raise ValueError(f"Context '{key}' has shape {arr.shape}, expected ({context_dim},)")
            self._contexts[key] = arr * 6

    def get_context(self, project: str, partition: str, raw_name: str) -> np.ndarray | None:
        """Look up context vector by metadata fields.

        Parameters
        ----------
        project : str
            Project name (metadata_project_name column).
        partition : str
            Partition name (metadata_partition_name column).
        raw_name : str
            Raw file name (metadata_raw_name column).

        Returns
        -------
        np.ndarray | None
            Context vector of shape (context_dim,), or None if not found.
        """
        return self._contexts.get(f"{project}/{partition}/{raw_name}")
