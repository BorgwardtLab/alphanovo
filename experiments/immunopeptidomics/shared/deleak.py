"""Configured full and held-out HLA benchmark populations."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from alphanovo.utils.figures.baselines import validate_model_names
from experiments.immunopeptidomics.shared.input_evidence import load_cohort, spectrum_keys


@dataclass(frozen=True)
class Benchmark:
    """Reference, standardized predictions and binding annotations for one HLA benchmark."""

    hla_class: str
    gt: str
    gt_deleaked: str
    eval_dir: str
    pred_dirs: dict[str, str]
    cohort_path: str
    input_spectra_paths: dict[str, str]
    binding_annotations: str

    def __post_init__(self) -> None:
        models = set(self.pred_dirs)
        if not models:
            raise ValueError("configure at least one HLA model prediction input")
        validate_model_names(models)
        if set(self.input_spectra_paths) != models:
            raise ValueError("HLA prediction and inference-population inputs must name the same models")

    @property
    def eval_dir_deleaked(self) -> str:
        """Directory containing held-out scored products."""
        return str(Path(self.eval_dir) / "deleaked")

    def input_spectra(self, model: str, gt: str) -> pd.DataFrame:
        """Read the explicitly exported inference population for motif denominators."""
        spectra = pd.read_parquet(self.input_spectra_paths[model])
        if len(spectrum_keys(spectra)) != len(spectra):
            raise ValueError("inference population repeats a spectrum")
        labels = pd.read_parquet(gt)
        if spectrum_keys(labels) - spectrum_keys(spectra):
            raise ValueError("labelled reference spectra are absent from the inference population")
        return spectra


def _configured_benchmarks() -> dict[str, Benchmark]:
    path = Path(os.environ.get("HLA_CAMPAIGN_CONFIG", Path(__file__).parents[2] / "benchmark/config/hla.json"))
    configuration = json.loads(path.read_text())
    result = {}

    def resolve(value: str) -> str:
        selected = Path(value).expanduser()
        return str((selected if selected.is_absolute() else path.parent / selected).resolve())

    for key, entry in configuration.items():
        result[key] = Benchmark(
            hla_class=entry["hla_class"],
            gt=resolve(entry["gt"]),
            gt_deleaked=resolve(entry["gt_deleaked"]),
            eval_dir=resolve(entry["eval_dir"]),
            pred_dirs={model: resolve(value) for model, value in entry["pred_dirs"].items()},
            cohort_path=resolve(entry["cohort_path"]),
            input_spectra_paths={model: resolve(value) for model, value in entry["input_spectra"].items()},
            binding_annotations=resolve(entry["binding_annotations"]),
        )
    return result


BENCHMARKS = _configured_benchmarks()


def variant(dataset: str, *, deleaked: bool) -> tuple[str, str, str]:
    """Select the configured reference and result paths for one population."""
    benchmark = BENCHMARKS[dataset]
    if deleaked:
        return benchmark.gt_deleaked, benchmark.eval_dir_deleaked, "_deleaked"
    return benchmark.gt, benchmark.eval_dir, ""


def shared_rawbases(benchmark: Benchmark) -> set[str]:
    """Return the declared acquisition runs independently of prediction availability."""
    return set(load_cohort(benchmark.cohort_path)["runs"])
