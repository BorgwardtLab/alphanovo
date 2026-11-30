"""Single-page PTM recall exports preserve populations and model-scope contracts."""

from pathlib import Path

import pandas as pd
import pytest

from experiments.benchmark import ptm_holdout_composite as composite
from experiments.benchmark import ptm_holdout_panels as panels
from experiments.benchmark import ptm_holdout_rows as rows


@pytest.fixture
def ptm_suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    head_mods = sorted(panels.HEAD_TO_HEAD)
    cap_mods = [f"CustomMod{index:02d}@K" for index in range(62)]
    all_mods = head_mods + cap_mods
    models = ["AlphaNovo", "RNoVA", "Casanovo"]

    manifest_rows = []
    master_rows = []
    interval_rows = []
    for index, mod in enumerate(all_mods):
        stratum = f"stratum_{index:02d}"
        n_psms = 5000 - index * 50
        n_backbones = max(10, 500 - index * 5)
        manifest_rows.append(
            {
                "stratum": stratum,
                "modification": mod,
                "psms_emitted": n_psms,
                "built": True,
            }
        )
        for model in models:
            if model == "AlphaNovo":
                recall = 0.75
            elif model == "RNoVA":
                recall = 0.35 if index % 7 == 0 else 0.0
            else:
                recall = 0.5 if mod in panels.HEAD_TO_HEAD else 0.0
            estimable = recall > 0.0
            master_rows.extend(
                {
                    "dataset": panels.CELL,
                    "species": stratum,
                    "model": model,
                    "metric": f"test/mass_precision_recall_batched_{metric_name}",
                    "value": recall,
                }
                for metric_name in ("pep_recall", "pep_precision")
            )
            interval_rows.append(
                {
                    "model": model,
                    "stratum": stratum,
                    "n_psms": n_psms,
                    "n_spectra": n_psms,
                    "n_backbones": n_backbones,
                    "num_replicates": 32,
                    "seed": 7,
                    "resampling_unit": "backbone",
                    "estimand": "psm_weighted",
                    "inference_scope": "cluster_bootstrap",
                    "interval_status": "estimable" if estimable else "degenerate",
                    "pep_recall": recall,
                    "pep_recall_lo": max(0.0, recall - 0.05) if estimable else float("nan"),
                    "pep_recall_hi": min(1.0, recall + 0.05) if estimable else float("nan"),
                    "pep_recall_backbone_balanced": recall,
                    "pep_recall_interval_status": "estimable" if estimable else "degenerate",
                    "pep_precision": recall,
                    "pep_precision_lo": max(0.0, recall - 0.05) if estimable else float("nan"),
                    "pep_precision_hi": min(1.0, recall + 0.05) if estimable else float("nan"),
                    "pep_precision_backbone_balanced": recall,
                    "pep_precision_interval_status": "estimable" if estimable else "degenerate",
                }
            )

    suite_root = tmp_path / "scored"
    (suite_root / "metrics").mkdir(parents=True)
    pd.DataFrame(master_rows).to_csv(suite_root / "master_table.csv", index=False)
    pd.DataFrame(interval_rows).to_parquet(suite_root / "metrics" / "ptm_holdout_bootstrap.parquet", index=False)

    cell_root = tmp_path / "prepared"
    cell_root.mkdir(parents=True)
    pd.DataFrame(manifest_rows).to_csv(cell_root / "manifest.csv", index=False)

    monkeypatch.setenv("BENCHMARK_SUITE_ROOT", str(suite_root))
    return cell_root


@pytest.mark.parametrize("family", ["head_to_head", "capability"])
def test_rows_recall_exports_single_page_for_full_family(ptm_suite: Path, tmp_path: Path, family: str) -> None:
    out_dir = tmp_path / f"rows_{family}"
    rows.rows(runtag="test", cell_root=ptm_suite, family=family, metric="pep_recall", out_dir=out_dir, min_psms=0)

    stem = f"ptm_holdout_v083_rows_pep_recall_{family}"
    assert (out_dir / f"{stem}.pdf").read_bytes().startswith(b"%PDF")
    assert (out_dir / f"{stem}.png").read_bytes().startswith(b"\x89PNG")
    assert (out_dir / f"{stem}_legend.pdf").read_bytes().startswith(b"%PDF")
    assert not (out_dir / f"{stem}_part1.pdf").exists()
    availability = pd.read_csv(out_dir / "ptm_population_availability.csv")
    assert availability.stratum.nunique() == len(panels.HEAD_TO_HEAD) + 62
    assert set(availability.model.unique()) == {"AlphaNovo", "RNoVA", "Casanovo"}


def test_composite_recall_exports_single_page_for_62_capability_strata(ptm_suite: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "composite_capability"
    composite.composite(
        runtag="test",
        cell_root=ptm_suite,
        metric="pep_recall",
        family="capability",
        out_dir=out_dir,
        min_psms=0,
    )

    stem = "ptm_holdout_v083_composite_pep_recall_capability"
    assert (out_dir / f"{stem}.pdf").read_bytes().startswith(b"%PDF")
    assert (out_dir / f"{stem}.png").read_bytes().startswith(b"\x89PNG")
    assert not (out_dir / f"{stem}_part1.pdf").exists()


@pytest.mark.parametrize(
    ("family", "metric", "match"),
    [("invalid", "pep_recall", "unknown family"), ("head_to_head", "bad_metric", "unknown metric")],
)
def test_rows_rejects_invalid_family_or_metric(
    ptm_suite: Path, tmp_path: Path, family: str, metric: str, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        rows.rows(runtag="test", cell_root=ptm_suite, family=family, metric=metric, out_dir=tmp_path)


def test_capability_model_handles_rejects_partial_fixed_model() -> None:
    handles = panels.capability_model_handles(["AlphaNovo", "RNoVA"])
    assert [handle.get_marker() for handle in handles] == ["o", "D"]
    with pytest.raises(ValueError, match="full-fixed or open-discovery"):
        panels.capability_model_handles(["Casanovo"])


def test_coverage_labels_omit_ci_unavailable_and_flag_partial_strata() -> None:
    frame = pd.DataFrame(
        {
            "model": ["AlphaNovo", "AlphaNovo", "RNoVA", "RNoVA"],
            "stratum": ["mod_a", "mod_b", "mod_a", "mod_b"],
            "value": [0.8, 0.7, 0.3, float("nan")],
        }
    )
    assert panels.coverage_labels(frame, ["AlphaNovo", "RNoVA"], total_strata=2) == [
        "AlphaNovo",
        "RNoVA (1/2 strata)",
    ]
