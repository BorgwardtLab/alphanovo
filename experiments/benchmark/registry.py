"""Configured model selections for benchmark figures."""

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

CFG = Path(os.environ.get("BENCHMARK_CONFIG_ROOT", Path(__file__).parent / "config"))
DEFAULT_RUNTAG = "benchmark"


@dataclass(frozen=True)
class ModelSpec:
    """Model identity and the benchmark populations where it is applicable."""

    name: str
    applicable_cells: tuple[str, ...] | None = None

    def applies_to(self, benchmark: str) -> bool:
        """Return whether the model is selected for this benchmark."""
        return self.applicable_cells is None or benchmark in self.applicable_cells


def resolve_path(value: str, base: Path) -> Path:
    """Resolve a configured path against its explicitly selected base directory."""
    if not isinstance(value, str) or not value:
        raise ValueError("configured paths must be nonempty strings")
    path = Path(value).expanduser()
    return (base / path).resolve()


def load_models(path: Path) -> dict[str, ModelSpec]:
    """Load model names and optional population selections without native adapters."""
    document = yaml.safe_load(path.read_text())
    models = {}
    for name, entry in document["models"].items():
        selection = entry.get("applicable_cells")
        if selection is not None and (
            not isinstance(selection, list)
            or not selection
            or any(not isinstance(benchmark, str) or not benchmark for benchmark in selection)
            or len(set(selection)) != len(selection)
        ):
            raise ValueError(f"model {name!r} requires distinct benchmark names")
        models[name] = ModelSpec(name, None if selection is None else tuple(selection))
    if not models:
        raise ValueError("at least one model must be configured")
    return models
