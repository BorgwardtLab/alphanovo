"""Configured curated populations and model selections for benchmark figures."""

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

CFG = Path(os.environ.get("BENCHMARK_CONFIG_ROOT", Path(__file__).parent / "config"))
DEFAULT_RUNTAG = "benchmark"


@dataclass(frozen=True)
class DatasetCell:
    """Curated reference paths for one benchmark population."""

    key: str
    species_set: str
    hdf_dir: Path | None
    mgf_dir: Path

    @property
    def is_deleaked(self) -> bool:
        """Whether the selected population excludes reference-overlapping peptides."""
        return self.key.endswith("_deleaked")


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


def load_datasets(path: Path) -> dict[str, DatasetCell]:
    """Load curated reference paths, resolving the root against the YAML file."""
    path = path.resolve()
    document = yaml.safe_load(path.read_text())
    root = resolve_path(document["root"], path.parent)
    benchmarks = {}
    for name, entry in document["cells"].items():
        hdf = entry["hdf_dir"]
        benchmarks[name] = DatasetCell(
            key=name,
            species_set=entry["species_set"],
            hdf_dir=None if hdf is None else resolve_path(hdf, root),
            mgf_dir=resolve_path(entry["mgf_dir"], root),
        )
    if not benchmarks:
        raise ValueError("at least one curated benchmark must be configured")
    return benchmarks


def load_models(path: Path) -> dict[str, ModelSpec]:
    """Load model names and optional population selections without native adapters."""
    document = yaml.safe_load(path.read_text())
    models = {}
    for name, entry in document["models"].items():
        if not isinstance(name, str) or not name:
            raise ValueError("model names must be nonempty strings")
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
