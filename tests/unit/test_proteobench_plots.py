"""Preserve native comparison metrics and bind their actual input identities."""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from experiments.proteobench import plots


@pytest.fixture
def dda_comparison_inputs(tmp_path):
    public = tmp_path / "references/comparison_dda"
    public.mkdir(parents=True)
    mass = {
        "precision": 0.8,
        "recall": 0.8,
        "coverage": 0.8,
        "auc": 0.96,
        "curve": {"coverage": [0.2, 0.8], "precision": [1.0, 0.1]},
    }
    paths = []
    for index, tool in enumerate(plots._SOFTWARE_KEYS):
        path = public / f"{index:040x}.json"
        path.write_text(
            json.dumps(
                {
                    "id": tool,
                    "software_name": tool,
                    "software_version": "1.0",
                    "results": {"peptide": {"mass": mass}},
                }
            )
        )
        paths.append(path)
    path = tmp_path / "results/dda/metrics.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "spectra": 779879,
                "peptide": {"mass": mass | {"recall": 0.7711, "auc": 0.9404}},
            }
        )
    )
    return tmp_path, [*paths, path]


@pytest.mark.parametrize("metrics_location", ["default", "relative", "absolute"])
def test_comparison_preserves_native_auc_coverage_and_input_digests(
    dda_comparison_inputs, monkeypatch, metrics_location
):
    root, paths = dda_comparison_inputs
    metrics = Path("results/dda/metrics.json")
    if metrics_location != "default":
        original = root / metrics
        selected = root / "selected/metrics.json"
        selected.parent.mkdir()
        selected.write_bytes(original.read_bytes())
        alternative = json.loads(original.read_text())
        alternative["peptide"]["mass"].update(recall=0.99, auc=0.999)
        original.write_text(json.dumps(alternative))
        paths = [path for path in paths if path != original] + [selected]
        metrics = selected.relative_to(root) if metrics_location == "relative" else selected
    figures = {}

    def save_tile(fig, path):
        figures[path.stem] = fig
        plt.close(fig)

    monkeypatch.setattr(plots, "apply_panel_style", lambda: None)
    monkeypatch.setattr(plots, "_save_tile", save_tile)
    for name in ("_legend", "_comparison"):
        monkeypatch.setattr(plots, name, lambda *args: None)
    output = root / "comparison"
    plots.main(root=root, output=output, metrics=metrics)
    table = pd.read_csv(output / "denovo.csv").set_index("key")
    assert len(table) == 8
    assert table.index.is_unique
    assert table.loc["alphanovo", ["recall", "auc", "coverage"]].tolist() == [0.7711, 0.9404, 0.8]
    assert table.loc["alphanovo", "source"] == str(root / metrics)
    assert table.loc["casanovo", ["recall", "auc"]].tolist() == [0.8, 0.96]
    lines = figures["denovo_precision_coverage"].axes[0].lines
    assert len(lines) == 8
    assert all(line.get_xdata().tolist() == [20.0, 80.0] for line in lines)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["input_sha256"] == {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
