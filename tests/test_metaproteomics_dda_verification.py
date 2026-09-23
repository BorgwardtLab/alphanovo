"""Fail-closed provenance tests for per-run DDA searches."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from alphanovo.cli.extend_fasta import FilterOptions, filter_novel_peptides
from experiments.metaproteomics_explorations import cli
from experiments.metaproteomics_explorations import dda_verification as dda


def _write_analysis_provenance(root: Path, samples: list[str]) -> None:
    summary = root / "summary"
    summary.mkdir(parents=True)
    analysis_path = summary / "analysis_runs.csv"
    pd.DataFrame({"sample": samples, "total": [1] * len(samples)}).to_csv(analysis_path, index=False)
    operating_point = {"layer": "exact", "min_anchor": None}
    provenance = {
        "schema": "metaproteomics_root_provenance/v1",
        "producer_digest": cli._sha256(Path(cli.__file__)),
        "selected_operating_point": operating_point,
        "current_operating_point": operating_point,
        "summary_outputs": {"analysis_runs": cli._file_identity(analysis_path)},
        "cohort": {
            "run_count": len(samples),
            "filtered_prediction_rows": len(samples),
            "samples": samples,
        },
    }
    (root / "PROVENANCE.json").write_text(json.dumps(provenance))


def _install_fake_tools(monkeypatch: pytest.MonkeyPatch, root: Path) -> tuple[Path, Path]:
    fragpipe_root = root / "tools" / "FragPipe-22.0"
    fragpipe_bin = fragpipe_root / "bin" / "fragpipe"
    philosopher = fragpipe_root / "tools" / "Philosopher" / "philosopher-v5.1.1"
    workflow = fragpipe_root / "workflows" / "Default.workflow"
    for path in (fragpipe_bin, philosopher, workflow):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("tool\n")
    monkeypatch.setattr(dda, "FRAGPIPE_ROOT", fragpipe_root)
    monkeypatch.setattr(dda, "FRAGPIPE_BIN", fragpipe_bin)
    monkeypatch.setattr(dda, "PHILOSOPHER_BIN", philosopher)
    monkeypatch.setattr(dda, "WORKFLOW_TEMPLATE", workflow)
    return fragpipe_bin, philosopher


def _write_prediction_file(path: Path, peptide: str) -> None:
    pd.DataFrame(
        {
            "spec_idx": [0],
            "beam_rank": [0],
            "score": [0.99],
            "peptide_prediction_detokenized_unmodified": [peptide],
            "peptide_prediction_detokenized": [peptide],
            "sequence_with_bags": [peptide],
        }
    ).to_csv(path, index=False)


def _write_run_inputs(root: Path, predictions_dir: Path, mzml_dir: Path, run: str) -> None:
    background = root / "reference" / "contaminant.faa"
    background.parent.mkdir(parents=True, exist_ok=True)
    background.write_text(">sp|CRAP\nPEPTIDEK\n")
    predictions_dir.mkdir(parents=True, exist_ok=True)
    _write_prediction_file(predictions_dir / f"{run}_predictions.csv", "PEPTIDEK")
    mzml_dir.mkdir(parents=True, exist_ok=True)
    (mzml_dir / f"{run}.mzML").write_text("<mzML/>\n")


def _fake_search_runner(fragpipe_bin: Path, *, fail_fragpipe: bool = False):
    calls = {"fragpipe": 0}

    def run(command: list[str], *, cwd: Path, check: bool, env: dict | None = None):
        del check, env
        cwd = Path(cwd)
        if Path(command[0]) == fragpipe_bin:
            calls["fragpipe"] += 1
            if fail_fragpipe:
                raise subprocess.CalledProcessError(1, command)
            result = cwd / dda.EXPERIMENT_NAME
            result.mkdir()
            pd.DataFrame(
                {
                    "Spectrum File": [f"interact-{cwd.name}.pep.xml"],
                    "Peptide": ["PEPTIDEK"],
                    "Protein": ["a|alphanovo_1"],
                }
            ).to_csv(result / "psm.tsv", sep="\t", index=False)
            (result / "filter.log").write_text(
                'msg="Database search results" psms=10\nmsg="2+ Charge profile" decoy=1 target=9\n'
            )
        elif len(command) > 1 and command[1] == "database":
            arm = Path(command[3]).stem
            (cwd / f"generated_decoys_{arm}.fas").write_text(">rev_x\nKEDITPEP\n")
        return SimpleNamespace(returncode=0)

    return calls, run


def _fake_extend(predictions, backgrounds, output, options, prefix):
    del predictions, options, prefix
    output.write_bytes(b"".join(path.read_bytes() for path in backgrounds))
    stats = SimpleNamespace(
        rows_total=1,
        rows_passed_score=1,
        peptide_count_unique=1,
        match_exact=0,
        match_mass_equiv=0,
        appended=1,
    )
    return SimpleNamespace(stats=stats)


def test_extend_analysis_predictions_filters_before_fasta_extension(tmp_path: Path) -> None:
    predictions = tmp_path / "predictions" / "RUN_A_predictions.csv"
    predictions.parent.mkdir()
    pd.DataFrame(
        {
            "spec_idx": [1, 1, 2, 3],
            "beam_rank": [0, 1, 0, 0],
            "score": [0.99, 0.99, 0.99, 0.99],
            "peptide_prediction_detokenized_unmodified": [
                "ACDEFGHIK",
                "LOWBEAMKK",
                "SHORT",
                "VHSTATTQK",
            ],
            "peptide_prediction_detokenized": ["ACDEFGHIK", "LOWBEAMKK", "SHORT", "VHSTATTQK"],
            "sequence_with_bags": ["ACDEFGHIK", "LOWBEAMKK", "SHORT", "VHST[AT]TQK"],
        }
    ).to_csv(predictions, index=False)
    background = tmp_path / "background.faa"
    background.write_text(">BACKGROUND\nBACKGROUNDK\n")
    output = tmp_path / "output" / "extended.faa"
    output.parent.mkdir()

    result = dda._extend_analysis_predictions(
        [predictions],
        background,
        output,
        dda._AnalysisFilters(min_score=0.9, min_length=9, min_resolved=9, mass_equiv=False),
    )

    fasta = output.read_text()
    assert "ACDEFGHIK" in fasta
    assert "IOWBEAMKK" in fasta
    assert "SHORT" not in fasta
    assert "VHSTATTQK" not in fasta
    assert result.stats.appended == 2


def test_build_reference_failure_leaves_no_partial_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "human.faa").write_text(">human\nPEPTIDEK\n")
    (reference / "contaminant.faa").write_text(">contaminant\nCONTAMK\n")
    for arm in ("human", "human_standard"):
        completion = tmp_path / "verification" / "perrun" / arm / "RUN_A" / "COMPLETE.json"
        completion.parent.mkdir(parents=True)
        completion.write_text("{}")
    pooled_manifest = tmp_path / "verification" / "search" / "human" / "human.fp-manifest"
    pooled_manifest.parent.mkdir(parents=True)
    pooled_manifest.write_text("stale\n")

    def fail_after_partial_copy(source, destination) -> None:
        destination.write(source.read(4))
        raise OSError("injected copy failure")

    monkeypatch.setattr(dda.shutil, "copyfileobj", fail_after_partial_copy)
    with pytest.raises(OSError, match="injected copy failure"):
        dda.build_reference(basis="human", output_root=tmp_path)

    verification = tmp_path / "verification"
    assert not (verification / "reference_human.faa").exists()
    assert not any(verification.glob(".reference_human.faa.*.tmp"))
    assert not pooled_manifest.exists()
    for arm in ("human", "human_standard"):
        assert not (verification / "perrun" / arm / "RUN_A" / "COMPLETE.json").exists()


def _run_successful_cohort(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    runs: list[str],
) -> tuple[Path, Path, dict]:
    predictions_dir = root / "predictions"
    mzml_dir = root / "mzml"
    _write_analysis_provenance(root, runs)
    for run in runs:
        _write_run_inputs(root, predictions_dir, mzml_dir, run)
    fragpipe_bin, _ = _install_fake_tools(monkeypatch, root)
    calls, runner = _fake_search_runner(fragpipe_bin)
    monkeypatch.setattr(dda, "extend_fasta", _fake_extend)
    monkeypatch.setattr(dda.subprocess, "run", runner)
    for run in runs:
        dda.per_run(
            run=run,
            space="preds",
            output_root=root,
            predictions_dir=predictions_dir,
            mzml_dir=mzml_dir,
            augmented=True,
            threads=2,
            ram_gb=1,
        )
    return predictions_dir, mzml_dir, calls


def _run_successful_search(monkeypatch: pytest.MonkeyPatch, root: Path) -> tuple[Path, Path, dict]:
    return _run_successful_cohort(monkeypatch, root, ["RUN_A"])


def test_per_run_completes_standard_and_augmented_human_arms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = "RUN_A"
    predictions_dir = tmp_path / "predictions"
    mzml_dir = tmp_path / "mzml"
    _write_analysis_provenance(tmp_path, [run])
    _write_run_inputs(tmp_path, predictions_dir, mzml_dir, run)
    human_basis = tmp_path / "verification" / "reference_human.faa"
    human_basis.parent.mkdir(parents=True, exist_ok=True)
    human_basis.write_text(">sp|HUMAN\nHOSTPEPK\n")
    fragpipe_bin, _ = _install_fake_tools(monkeypatch, tmp_path)
    calls, runner = _fake_search_runner(fragpipe_bin)
    extend_calls = 0

    def counted_extend(*args, **kwargs):
        nonlocal extend_calls
        extend_calls += 1
        return _fake_extend(*args, **kwargs)

    monkeypatch.setattr(dda, "extend_fasta", counted_extend)
    monkeypatch.setattr(dda.subprocess, "run", runner)
    for augmented in (False, True):
        dda.per_run(
            run=run,
            space="human",
            output_root=tmp_path,
            predictions_dir=predictions_dir,
            mzml_dir=mzml_dir,
            augmented=augmented,
            threads=2,
            ram_gb=1,
        )

    standard = tmp_path / "verification" / "perrun" / "human_standard" / run / "COMPLETE.json"
    augmented_completion = tmp_path / "verification" / "perrun" / "human" / run / "COMPLETE.json"
    assert json.loads(standard.read_text())["arm"] == "human_standard"
    assert json.loads(augmented_completion.read_text())["arm"] == "human"
    assert calls["fragpipe"] == 2
    assert extend_calls == 1


def test_per_run_slices_the_uhgp90_basis_and_searches_the_human_basis_whole(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = "RUN_A"
    predictions_dir = tmp_path / "predictions"
    mzml_dir = tmp_path / "mzml"
    _write_analysis_provenance(tmp_path, [run])
    _write_run_inputs(tmp_path, predictions_dir, mzml_dir, run)
    verification = tmp_path / "verification"
    verification.mkdir()
    (verification / "reference_uhgp90.faa").write_text(">MGYG-HGC\nGUTPEPTIDEK\n>sp|HUMAN\nHOSTPEPK\n")
    (verification / "reference_human.faa").write_text(">sp|HUMAN\nHOSTPEPK\n")
    fragpipe_bin, _ = _install_fake_tools(monkeypatch, tmp_path)
    _, runner = _fake_search_runner(fragpipe_bin)
    fragpipe_commands: list[list[str]] = []

    def recording_runner(command: list[str], **kwargs):
        if Path(command[0]) == fragpipe_bin:
            fragpipe_commands.append(command)
        return runner(command, **kwargs)

    monkeypatch.setattr(dda, "extend_fasta", _fake_extend)
    monkeypatch.setattr(dda.subprocess, "run", recording_runner)
    for space in ("uhgp90", "human"):
        dda.per_run(
            run=run,
            space=space,
            output_root=tmp_path,
            predictions_dir=predictions_dir,
            mzml_dir=mzml_dir,
            augmented=False,
            threads=2,
            ram_gb=1,
        )

    uhgp90_workflow = (verification / "perrun" / "uhgp90_standard" / run / "uhgp90_standard.workflow").read_text()
    human_workflow = (verification / "perrun" / "human_standard" / run / "human_standard.workflow").read_text()
    assert f"msfragger.misc.slice-db={dda.SEARCH_SPACES['uhgp90']['slices']}" in uhgp90_workflow
    assert "msfragger.misc.slice-db=1" in human_workflow
    assert uhgp90_workflow.count("msfragger.misc.slice-db=") == 1
    assert "protein-prophet.run-protein-prophet=false" in uhgp90_workflow
    assert f"phi-report.filter={dda.PEPTIDE_LEVEL_FILTER}" in uhgp90_workflow
    assert "protein-prophet.run-protein-prophet=false" not in human_workflow
    assert "phi-report.filter=" not in human_workflow
    uhgp90_command, human_command = fragpipe_commands
    assert uhgp90_command[uhgp90_command.index("--config-python") + 1] == dda.sys.executable
    assert "--config-python" not in human_command


def test_summarize_rejects_an_incomplete_run_cohort(tmp_path: Path) -> None:
    _write_analysis_provenance(tmp_path, ["RUN_A", "RUN_B"])
    (tmp_path / "verification" / "perrun" / "preds" / "RUN_A").mkdir(parents=True)

    with pytest.raises(ValueError, match=r"missing=.*RUN_B"):
        dda.summarize(space="preds", output_root=tmp_path, per_run=True)


def test_per_run_does_not_publish_completion_after_subprocess_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = "RUN_A"
    predictions_dir = tmp_path / "predictions"
    mzml_dir = tmp_path / "mzml"
    _write_analysis_provenance(tmp_path, [run])
    _write_run_inputs(tmp_path, predictions_dir, mzml_dir, run)
    fragpipe_bin, _ = _install_fake_tools(monkeypatch, tmp_path)
    _, runner = _fake_search_runner(fragpipe_bin, fail_fragpipe=True)
    monkeypatch.setattr(dda, "extend_fasta", _fake_extend)
    monkeypatch.setattr(dda.subprocess, "run", runner)

    with pytest.raises(subprocess.CalledProcessError):
        dda.per_run(
            run=run,
            space="preds",
            output_root=tmp_path,
            predictions_dir=predictions_dir,
            mzml_dir=mzml_dir,
            augmented=True,
            threads=2,
            ram_gb=1,
        )

    run_dir = tmp_path / "verification" / "perrun" / "preds" / run
    assert not (run_dir / "COMPLETE.json").exists()
    assert not dda._run_lock_path(run_dir).exists()


def test_summarize_requires_an_atomic_completion_manifest(tmp_path: Path) -> None:
    _write_analysis_provenance(tmp_path, ["RUN_A"])
    (tmp_path / "verification" / "perrun" / "preds" / "RUN_A").mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="atomic DDA completion"):
        dda.summarize(space="preds", output_root=tmp_path, per_run=True)


def test_per_run_rebuilds_a_stale_output_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    predictions_dir, mzml_dir, calls = _run_successful_search(monkeypatch, tmp_path)
    completion_path = tmp_path / "verification" / "perrun" / "preds" / "RUN_A" / "COMPLETE.json"
    first_digest = json.loads(completion_path.read_text())["input_digest"]
    _write_prediction_file(predictions_dir / "RUN_A_predictions.csv", "DIFFERENTK")

    dda.per_run(
        run="RUN_A",
        space="preds",
        output_root=tmp_path,
        predictions_dir=predictions_dir,
        mzml_dir=mzml_dir,
        augmented=True,
        threads=2,
        ram_gb=1,
    )

    assert calls["fragpipe"] == 2
    assert json.loads(completion_path.read_text())["input_digest"] != first_digest


def test_per_run_lock_contention_preserves_active_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = "RUN_A"
    predictions_dir = tmp_path / "predictions"
    mzml_dir = tmp_path / "mzml"
    _write_analysis_provenance(tmp_path, [run])
    _write_run_inputs(tmp_path, predictions_dir, mzml_dir, run)
    _install_fake_tools(monkeypatch, tmp_path)
    run_dir = tmp_path / "verification" / "perrun" / "preds" / run
    run_dir.mkdir(parents=True)
    sentinel = run_dir / "active-workspace"
    sentinel.write_text("owned by first invocation\n")
    lock_dir = dda._run_lock_path(run_dir)
    lock_dir.parent.mkdir(parents=True)
    lock_dir.mkdir()

    with pytest.raises(RuntimeError, match="workspace lock is already held"):
        dda.per_run(
            run=run,
            space="preds",
            output_root=tmp_path,
            predictions_dir=predictions_dir,
            mzml_dir=mzml_dir,
            augmented=True,
            threads=2,
            ram_gb=1,
        )

    assert sentinel.read_text() == "owned by first invocation\n"
    assert lock_dir.is_dir()


def test_reader_rejects_a_changed_dda_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, mzml_dir, _ = _run_successful_search(monkeypatch, tmp_path)
    (mzml_dir / "RUN_A.mzML").write_text("<changed/>\n")

    with pytest.raises(ValueError, match="mzml identity changed"):
        dda.summarize(space="preds", output_root=tmp_path, per_run=True)


def test_summary_labels_run_level_peptide_support_and_all_search_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_successful_search(monkeypatch, tmp_path)

    dda.summarize(space="preds", output_root=tmp_path, per_run=True)

    table = pd.read_csv(tmp_path / "verification" / "summary_preds_perrun.csv")
    assert table.loc[0, "support_unit"] == "run-level normalized-peptide support"
    assert table.loc[0, "retained_rows"] == "all same normalized-peptide prediction rows in run"
    assert "all_search_decoy_fraction" in table
    assert not any("fdr" in column.lower() or "false" in column.lower() for column in table.columns)


def test_public_reader_exposes_only_validated_complete_run_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _run_successful_search(monkeypatch, tmp_path)

    searches = dda.validated_run_searches(tmp_path, "preds")

    assert set(searches) == {"RUN_A"}
    assert searches["RUN_A"].psm_path.name == "psm.tsv"
    assert searches["RUN_A"].search_fasta_path.name == "preds.faa"
    searches["RUN_A"].psm_path.write_text("changed\n")
    with pytest.raises(ValueError, match="DDA output psm identity changed"):
        dda.validated_run_searches(tmp_path, "preds")


def test_multi_run_reader_validates_root_identity_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _run_successful_cohort(monkeypatch, tmp_path, ["RUN_A", "RUN_B"])
    validate_identity = dda.validated_analysis_identity
    validation_calls = 0

    def counted_validation(output_root: Path, *, require_current_producer: bool = True) -> dict:
        nonlocal validation_calls
        validation_calls += 1
        return validate_identity(output_root, require_current_producer=require_current_producer)

    monkeypatch.setattr(dda, "validated_analysis_identity", counted_validation)
    searches = dda.validated_run_searches(tmp_path, "preds")

    assert set(searches) == {"RUN_A", "RUN_B"}
    assert validation_calls == 1


def test_supplied_analysis_identity_keeps_nested_completion_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _run_successful_search(monkeypatch, tmp_path)
    analysis_identity = dda.validated_analysis_identity(tmp_path)
    completion_path = tmp_path / "verification" / "perrun" / "preds" / "RUN_A" / "COMPLETE.json"
    completion_text = completion_path.read_text()
    completion = json.loads(completion_text)

    searches = dda.validated_run_searches(tmp_path, "preds", analysis_identity=analysis_identity)
    assert searches["RUN_A"].completion == completion

    completion["validated_counts"]["psms"] += 1
    completion_path.write_text(json.dumps(completion))
    with pytest.raises(ValueError, match="validated PSM counts changed"):
        dda.validated_run_searches(tmp_path, "preds", analysis_identity=analysis_identity)

    completion_path.write_text(completion_text)
    searches["RUN_A"].search_fasta_path.write_text("changed\n")
    with pytest.raises(ValueError, match="generated search_fasta identity changed"):
        dda.validated_run_searches(tmp_path, "preds", analysis_identity=analysis_identity)


def test_public_reader_accepts_a_frozen_producer_only_when_explicit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _run_successful_search(monkeypatch, tmp_path)
    completion_path = tmp_path / "verification" / "perrun" / "preds" / "RUN_A" / "COMPLETE.json"
    completion = json.loads(completion_path.read_text())
    completion["producer_digest"] = "0" * 64
    completion_path.write_text(json.dumps(completion))

    with pytest.raises(ValueError, match="DDA producer code changed"):
        dda.validated_run_searches(tmp_path, "preds")
    searches = dda.validated_run_searches(tmp_path, "preds", require_current_producer=False)
    assert set(searches) == {"RUN_A"}


def test_per_run_requires_explicit_opt_in_for_frozen_analysis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = "RUN_A"
    predictions_dir = tmp_path / "predictions"
    mzml_dir = tmp_path / "mzml"
    _write_analysis_provenance(tmp_path, [run])
    provenance_path = tmp_path / "PROVENANCE.json"
    provenance = json.loads(provenance_path.read_text())
    provenance["producer_digest"] = "0" * 64
    provenance_path.write_text(json.dumps(provenance))
    _write_run_inputs(tmp_path, predictions_dir, mzml_dir, run)
    fragpipe_bin, _ = _install_fake_tools(monkeypatch, tmp_path)
    _, runner = _fake_search_runner(fragpipe_bin)
    monkeypatch.setattr(dda, "extend_fasta", _fake_extend)
    monkeypatch.setattr(dda.subprocess, "run", runner)

    with pytest.raises(ValueError, match="summary producer code changed"):
        dda.per_run(
            run=run,
            space="preds",
            output_root=tmp_path,
            predictions_dir=predictions_dir,
            mzml_dir=mzml_dir,
            augmented=True,
            frozen_analysis=False,
            threads=2,
            ram_gb=1,
        )

    dda.per_run(
        run=run,
        space="preds",
        output_root=tmp_path,
        predictions_dir=predictions_dir,
        mzml_dir=mzml_dir,
        augmented=True,
        frozen_analysis=True,
        threads=2,
        ram_gb=1,
    )

    completion = tmp_path / "verification" / "perrun" / "preds" / run / "COMPLETE.json"
    assert completion.is_file()


def test_staged_filter_retains_upstream_depth_two_peptides(tmp_path: Path) -> None:
    # Separate contexts distinguish directional reversions, composed swaps, and CAM's
    # independent expansion. CAM variants must not themselves undergo swap-table search.
    references = {
        "deamidated_n": "WWNWWWWK",
        "deamidated_q": "WWWQWWWK",
        "not_reverse_n": "PDPPPPPK",
        "not_reverse_q": "HEHHHHHK",
        "two_mass_swaps": "AANAANK",
        "two_deamidations": "WWNWQWWK",
        "deamidation_and_mass_swap": "WWNNWWK",
        "three_deamidations": "WNNWNWWK",
        "two_cam_sites": "WWCGGCWWWK",
        "cam_plus_deamidation": "WWCGNWWWK",
    }
    peptides = [
        "WWDWWWWK",
        "WWWEWWWK",
        "PNPPPPPK",
        "HQHHHHHK",
        "AAGGAAGGK",
        "WWDWEWWK",
        "WWDGGWWK",
        "WDDWDWWK",
        "WWCCWWWK",
        "WWCDWWWK",
    ]
    modified = {
        "WWCCWWWK": "WW[Carbamidomethyl@C][Carbamidomethyl@C]WWWK",
        "WWCDWWWK": "WW[Carbamidomethyl@C]DWWWK",
    }
    predictions = tmp_path / "RUN_A_predictions.csv"
    pd.DataFrame(
        {
            "spec_idx": range(len(peptides)),
            "beam_rank": 0,
            "score": 0.99,
            "peptide_prediction_detokenized_unmodified": peptides,
            "peptide_prediction_detokenized": [modified.get(peptide, peptide) for peptide in peptides],
            "sequence_with_bags": peptides,
        }
    ).to_csv(predictions, index=False)
    background = tmp_path / "background.faa"
    background.write_text("".join(f">{header}\n{sequence}\n" for header, sequence in references.items()))
    fasta = tmp_path / "staged.faa"

    dda._extend_analysis_predictions(
        [predictions],
        background,
        fasta,
        dda._AnalysisFilters(min_score=0.9, min_length=1, min_resolved=0, mass_equiv=True),
    )

    candidates = dda._appended_peptides(fasta)
    assert set(candidates) == set(peptides) - {"WWDWWWWK", "WWWEWWWK", "WWCCWWWK"}
    screen = dda._screen_peptides(candidates, background)
    dda._apply_depth2_screen(fasta, screen, background)
    upstream = filter_novel_peptides(
        [predictions],
        references,
        FilterOptions(score_min=0.9, use_anchor_bags=False, use_mass_equiv=True, mass_equiv_max_substitutions=2),
    )

    assert (
        set(dda._appended_peptides(fasta))
        == set(upstream.novel_peptides)
        == {
            "PNPPPPPK",
            "HQHHHHHK",
            "WDDWDWWK",
            "WWCDWWWK",
        }
    )


def test_depth2_screen_reaches_two_substitutions_and_drops_only_reached_entries(tmp_path: Path) -> None:
    # N and GG share a mass, so AAGGAAGGK reaches AANAANK only after two substitutions.
    background = tmp_path / "background.faa"
    background.write_text(">MGYG-A gut protein\nMKAANAANKR\n>sp|HUMAN\nHOSTPEPK\n")
    fasta = tmp_path / "uhgp90.faa"
    fasta.write_text(
        f">MGYG-A gut protein\nMKAANAANKR\n>{dda.PREDICTION_TAG}_1|x\nAAGGAAGGK\n>{dda.PREDICTION_TAG}_2|x\nWWWWWWK\n"
    )

    screen = dda._screen_peptides(dda._appended_peptides(fasta), background)

    assert screen.set_index("peptide").loc["AAGGAAGGK", ["hit", "depth", "example"]].tolist() == [True, 2, "MGYG-A"]
    assert not screen.set_index("peptide").loc["WWWWWWK", "hit"]

    kept, dropped = dda._apply_depth2_screen(fasta, screen, background)

    assert (kept, dropped) == (1, 1)
    entries = dict(dda._read_fasta_entries(fasta))
    assert set(entries.values()) == {"MKAANAANKR", "WWWWWWK"}

    # An entry outside the pooled screen is screened against the background on the spot.
    per_run = tmp_path / "per_run.faa"
    per_run.write_text(f">{dda.PREDICTION_TAG}_3|x\nHOSTPEPK\n>{dda.PREDICTION_TAG}_4|x\nQQQQQQK\n")
    assert dda._apply_depth2_screen(per_run, screen, background) == (1, 1)
    extra = pd.read_parquet(per_run.with_suffix(".depth2_screen_extra.parquet")).set_index("peptide")
    assert extra["hit"].to_dict() == {"HOSTPEPK": True, "QQQQQQK": False}
