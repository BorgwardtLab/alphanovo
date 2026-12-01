"""Configured full and held-out HLA benchmark populations."""

import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Benchmark:
    """Reference, standardized predictions and binding annotations for one HLA benchmark."""

    gt: str
    gt_deleaked: str
    eval_dir: str
    pred_dirs: dict[str, str]
    cohort_path: str
    binding_annotations: str

    def __post_init__(self) -> None:
        if not self.pred_dirs:
            raise ValueError("configure at least one HLA model prediction input")

    @property
    def eval_dir_deleaked(self) -> str:
        """Directory containing held-out scored products."""
        return str(Path(self.eval_dir) / "deleaked")


def _configured_benchmarks() -> dict[str, Benchmark]:
    path = Path(os.environ.get("HLA_CAMPAIGN_CONFIG", Path(__file__).parents[2] / "benchmark/config/hla.json"))
    configuration = json.loads(path.read_text())
    result = {}

    def resolve(value: str) -> str:
        selected = Path(value).expanduser()
        return str((selected if selected.is_absolute() else path.parent / selected).resolve())

    for key, entry in configuration.items():
        result[key] = Benchmark(
            gt=resolve(entry["gt"]),
            gt_deleaked=resolve(entry["gt_deleaked"]),
            eval_dir=resolve(entry["eval_dir"]),
            pred_dirs={model: resolve(value) for model, value in entry["pred_dirs"].items()},
            cohort_path=resolve(entry["cohort_path"]),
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
