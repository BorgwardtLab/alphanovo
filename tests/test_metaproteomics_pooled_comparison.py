"""Scientific equivalence and truthful lineage for reused pooled controls."""

import json
from pathlib import Path

import pytest

from experiments.metaproteomics_explorations import pooled_comparison as pooled


def _file(path: Path, text: str) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return pooled.dda._file_identity(path)


def _completed_search(
    root: Path,
    tools: Path,
    *,
    augmented: bool,
    basis: str = ">catalogue\nPEPTIDEK\n",
    mzml: str = "<mzML/>\n",
    runs: tuple[str, ...] = ("RUN_A", "RUN_B"),
    workflow: str = "search.psm-fdr=0.01\n",
) -> None:
    tools.mkdir(parents=True, exist_ok=True)
    preflight = root / "preflight" / "COMPLETE.json"
    if not preflight.exists():
        inputs = {
            "runs": list(runs),
            "basis": _file(root / "basis.faa", basis),
            "mzml": [_file(root / "mzml" / f"{run}.mzML", mzml) for run in runs],
            "source_snapshot": _file(root / "SOURCE.json", json.dumps({"generation": root.name})),
        }
        for key in ("fragpipe", "philosopher", "workflow_template"):
            inputs[key] = _file(root / key, key)
        _file(preflight, json.dumps(inputs))
    inputs = json.loads(preflight.read_text())
    side = root / ("augmented" if augmented else "standard")
    fasta = _file(side / "search.faa", basis + (">prediction\nNOVELPEPK\n" if augmented else ""))
    decoys = _file(side / "decoys.faa", ">rev_catalogue\nKEDITPEP\n")
    manifest = ""
    for run in runs:
        copied = _file(side / "inputs" / f"{run}.mzML", mzml)
        manifest += f"{copied['path']}\tpooled\t\tDDA\n"
    psm = "Spectrum\tPeptide\tProtein\tMapped Proteins\tProbability\nRUN_A.1.1.2\tPEPTIDEK\tcatalogue\t\t1.0\n"
    if augmented:
        psm += f"RUN_A.2.2.2\tNOVELPEPK\t{pooled.dda.PREDICTION_TAG}1\t\t0.99\n"
    completion = {
        "augmented": augmented,
        "inputs": pooled.dda._file_identity(preflight),
        "screen": _file(side / "screen.tsv", "screen\n") if augmented else None,
        "search_fasta": fasta,
        "target_decoy_fasta": decoys,
        "workflow": _file(side / "search.workflow", f"database.db-path={decoys['path']}\n{workflow}"),
        "manifest": _file(side / "search.fp-manifest", manifest),
        "psm": _file(side / "psm.tsv", psm),
        "filter_log": _file(side / "filter.log", "accepted\n"),
        "command": [inputs["fragpipe"]["path"], "--config-tools-folder", str(tools)],
    }
    _file(side / "COMPLETE.json", json.dumps(completion))


@pytest.mark.parametrize("reuse", [False, True], ids=["same-root", "previous-generation"])
def test_compare_preserves_control_lineage_and_counts(tmp_path: Path, *, reuse: bool) -> None:
    root = tmp_path / "new"
    standard_root = tmp_path / "old" if reuse else root
    tools = tmp_path / "tools"
    _completed_search(standard_root, tools, augmented=False)
    _completed_search(root, tools, augmented=True, runs=("RUN_B", "RUN_A"))
    old_files = [standard_root / "standard" / "COMPLETE.json", standard_root / "preflight" / "COMPLETE.json"]
    old_identities = [pooled.dda._file_identity(path) for path in old_files]

    pooled.compare(root, standard_root=standard_root if reuse else None)

    result = json.loads((root / "comparison" / "COMPLETE.json").read_text())
    assert result["searches"]["standard"] == old_identities[0]
    assert [pooled.dda._file_identity(path) for path in old_files] == old_identities
    assert result["counts"]["run_count"] == 2
    assert result["counts"]["distinct_peptides"] == {
        "standard": 1,
        "augmented": 2,
        "shared": 1,
        "standard_only": 0,
        "augmented_only": 1,
    }
    assert result["counts"]["spectra"] == result["counts"]["distinct_peptides"]
    assert result["acceptance"] == pooled.REPORTED_PSM_ACCEPTANCE
    assert result["probability_filter"] == pooled.dda._file_identity(
        Path(pooled.passes_percolator_probability.__code__.co_filename)
    )


def test_population_applies_probability_gate_before_source_membership_and_deduplication(tmp_path: Path) -> None:
    path = tmp_path / "psm.tsv"
    path.write_text(
        "Probability\tSpectrum\tProtein\tPeptide\tMapped Proteins\n"
        f"0.989\tRUN_A.1.1.2\t{pooled.dda.PREDICTION_TAG}low\tPEPTIDEK\t\n"
        "0.99\tRUN_A.1.1.2\tcatalogue\tPEPTIDEK\t\n"
        f"0.99\tRUN_A.2.2.2\t{pooled.dda.PREDICTION_TAG}high\tNOVELILK\t\n"
        f"1.0\tRUN_A.3.3.2\t{pooled.dda.DECOY_PREFIX}decoy\tDECOYPEPK\t\n"
    )
    spectra, peptides, appended, count = pooled._population(path, {"RUN_A"})
    assert spectra == {"RUN_A.1", "RUN_A.2"}
    assert peptides == {"PEPTIDEK", "NOVEIIIK"}
    assert appended == {"NOVEIIIK"}
    assert count == 2


@pytest.mark.parametrize(
    ("change", "difference"),
    [
        ({"basis": ">catalogue\nDIFFERENTK\n"}, "basis"),
        ({"mzml": "<mzML>changed peaks</mzML>\n"}, "mzml"),
        ({"runs": ("RUN_A",)}, "runs"),
        ({"workflow": "search.psm-fdr=0.05\n"}, "workflow"),
    ],
)
def test_compare_rejects_changed_search_inputs(tmp_path: Path, change: dict, difference: str) -> None:
    old, new, tools = tmp_path / "old", tmp_path / "new", tmp_path / "tools"
    _completed_search(old, tools, augmented=False)
    _completed_search(new, tools, augmented=True, **change)

    with pytest.raises(ValueError, match=f"scientific inputs/settings: {difference}"):
        pooled.compare(new, standard_root=old)
    assert not (new / "comparison").exists()


@pytest.mark.parametrize("artifact", ["preflight/COMPLETE.json", "standard/psm.tsv"])
def test_compare_rejects_stale_reused_artifacts(tmp_path: Path, artifact: str) -> None:
    old, new, tools = tmp_path / "old", tmp_path / "new", tmp_path / "tools"
    _completed_search(old, tools, augmented=False)
    _completed_search(new, tools, augmented=True)
    path = old / artifact
    path.write_text(path.read_text() + "\n")

    with pytest.raises(ValueError, match="identity changed"):
        pooled.compare(new, standard_root=old)
    assert not (new / "comparison").exists()
