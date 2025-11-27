import json
from pathlib import Path

import torch
from loguru import logger


class JsonContextMapper:
    """
    A class to load context vectors from JSON files.
    
    Parameters
    ----------
    context_paths : str | Path | list[str] | list[Path]
        The paths to the context files or directories containing them.
    """
    def __init__(self, context_paths: str | Path | list[str] | list[Path]):
        if isinstance(context_paths, (str, Path)):
            context_paths = [context_paths]
        self.context_paths = context_paths

    def load(self) -> dict[str, torch.Tensor]:
        """
        Load and merge context vectors from all found JSON files.

        Returns
        -------
        dict[str, torch.Tensor]
            A dictionary mapping identifiers (filenames) to context tensors.
        """
        logger.info(f"Loading context vectors from {self.context_paths}")

        list_of_paths = self._gather_files()

        if not list_of_paths:
            raise ValueError("No context json files found in the context paths")

        context_map = {}
        for path in list_of_paths:
            context_map.update(self._parse_json_context(path))

        return context_map

    def _gather_files(self) -> list[Path]:
        list_of_paths = []
        for p in self.context_paths:
            path = Path(p)
            if path.is_dir():
                # Search for all JSON files in directory
                list_of_paths.extend(sorted(path.glob("*.json")))
            elif path.is_file() and path.suffix == ".json":
                list_of_paths.append(path)
            elif not path.exists():
                 logger.warning(f"Context path does not exist: {path}")
        return list_of_paths

    def _parse_json_context(self, path: Path) -> dict[str, torch.Tensor]:
        """
        Parse a json file and return a dictionary of context vectors.
        """
        try:
            with open(path) as f:
                data = json.load(f)

            return {k: torch.tensor(v) for k, v in data.items()}
        except Exception as e:
            logger.error(f"Failed to parse context file {path}: {e}")
            raise e

