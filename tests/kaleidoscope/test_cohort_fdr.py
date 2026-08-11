import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from alphanovo.utils.prediction_provenance import canonical_json_digest
from kaleidoscope.cli import app
from kaleidoscope.cohort_fdr import (
    ACCEPTANCE_RULE,
    AIRR_NULL_IS_PER_DONOR,
    COHORT_CONTRACT_KEY,
    COHORT_PSM_FILE,
    COHORT_SUMMARY_FILE,
    apply_acceptance_rule,
    calibrate_cohort,
    read_run_manifest,
    run_cohort_fdr,
)
from kaleidoscope.competition import (
    calibrate_competition_table,
    cast_psm_result_schema,
    statistical_control_contract,
)
from kaleidoscope.result_io import RUN_CONTRACT_KEY, read_parquet_contract, write_parquet
from kaleidoscope.run_contract import RUN_CSV_FILES, RUN_PARQUET_FILES, RUN_RESULT_FILES, artifact_identity

Q_CUTOFF = 0.01

# Rows are drawn from the two-component mixture the estimator assumes: a true-target component at
# 0.8 and a decoy component at the stratum's own decoy centre. The anchor annotation gets one
# decoy-distributed row per decoy, which is exactly the false content the estimator subtracts out,
# and the non-coding annotation is an even blend. Drawing from anything else exercises the
# goodness-of-fit gate instead of the estimator. The counts clear the 100-target and 100-decoy
# gates in a single run, so a run calibrates on its own and its Q-values can be compared with the
# cohort's.
#
# Two peptide lengths, whose decoy scores sit far enough apart that the calibrator keeps them as
# separate strata. ``_thin_results`` builds the opposite case, one stratum too sparse to calibrate.
_STRATA = ((10, -0.2), (9, -1.5))
_ANCHOR_TARGETS = 300
_DARK_TARGETS = 100
_DECOYS = 200


def _psm_results(
    sample: str,
    seed: int,
    *,
    strata: tuple[tuple[int, float], ...] = _STRATA,
    decoys: int = _DECOYS,
    airr: bool = False,
) -> pd.DataFrame:
    """Build one run's published PSM table, calibrated exactly as the pipeline calibrates it."""
    rng = np.random.default_rng(seed)
    blocks = []
    for length, decoy_centre in strata:
        sequence = "P" * length
        anchor = np.concatenate([rng.normal(0.8, 0.08, _ANCHOR_TARGETS), rng.normal(decoy_centre, 0.08, decoys)])
        dark = np.concatenate([rng.normal(0.8, 0.08, _DARK_TARGETS), rng.normal(decoy_centre, 0.08, _DARK_TARGETS)])
        blocks.append(("CDS", "T", "target", "genomic", sequence, anchor))
        blocks.append(("CDS", "D", "decoy", "genomic", sequence, rng.normal(decoy_centre, 0.08, decoys)))
        blocks.append(("intronic", "T", "target", "genomic", sequence, dark))
    blocks.append(("unmapped", "T", "unmapped", "genomic", "P" * 11, rng.normal(0.0, 0.1, 10)))
    if airr:
        blocks.append(("IG", "T", "target", "airr", "P" * 12, rng.normal(0.7, 0.1, 5)))
    frame = pd.DataFrame(
        [
            (annotation, label, state, pool, sequence, float(score))
            for annotation, label, state, pool, sequence, scores in blocks
            for score in scores
        ],
        columns=["Annotation", "Decoy", "competition_state", "calibration_pool", "Sequence", "Score"],
    )
    row_count = len(frame)
    frame["sample"] = sample
    frame["spec_idx"] = np.arange(row_count)
    frame["FragmentSequence"] = frame["Sequence"]
    frame["Pattern"] = "-"
    frame["candidate_set_id"] = [f"{sample}:{index}" for index in range(row_count)]
    for column in ("compatible_origins", "decoy_origins", "precursor_origins", "fragment_unresolved_origins"):
        frame[column] = "[]"
    frame["primary_origin"] = frame["Annotation"]
    frame["decoy_primary_origin"] = ""
    frame["primary_physical_locus_id"] = ""
    frame["has_target"] = frame["competition_state"].ne("decoy")
    frame["has_decoy"] = frame["competition_state"].eq("decoy")
    frame["n_target_realizations"] = frame["has_target"].astype(int)
    frame["n_decoy_realizations"] = frame["has_decoy"].astype(int)
    for column in ("n_target_mappings", "n_target_physical_loci", "n_primary_mappings", "n_primary_physical_loci"):
        frame[column] = 1
    for column in ("locus_ambiguous", "variant_compatible", "variant_dependent"):
        frame[column] = False
    return cast_psm_result_schema(calibrate_competition_table(frame, Q_CUTOFF))


def _prediction_generation() -> dict[str, object]:
    score_config = {"model": {"prediction_method": "greedy"}}
    implementation_files = [{"path": "scripts/inference.py", "sha256": "e" * 64, "size": 1}]
    return {
        "provenance_file": {"path": "predictions.provenance.json", "sha256": "1" * 64, "size": 1},
        "checkpoint": {"path": "model.ckpt", "sha256": "c" * 64, "size": 1},
        "score_generation_config": score_config,
        "score_generation_config_sha256": canonical_json_digest(score_config),
        "generation_implementation_manifest": {
            "sha256": canonical_json_digest(implementation_files),
            "files": implementation_files,
        },
        "source_input_sha256": ["2" * 64],
    }


def _run_contract(sample: str) -> dict[str, object]:
    return {
        "sample": sample,
        "search": {"min_len": 8, "max_len": 40, "source_sequence_search": "exact after I/L canonicalization"},
        "search_implementation": {"searcher": "kaleidoscope-test"},
        "inputs": {
            "ref_fasta": {"path": "reference.fa", "sha256": "a" * 64},
            "gtf": {"path": "annotation.gtf", "sha256": "b" * 64},
            "predictions": {"generation": _prediction_generation()},
        },
        "statistical_control": statistical_control_contract(Q_CUTOFF, score_population_complete=True),
    }


def _write_run(
    root: Path,
    sample: str,
    seed: int,
    *,
    directory: str | None = None,
    contract: dict[str, object] | None = None,
    table: pd.DataFrame | None = None,
) -> Path:
    run_dir = root / (directory or sample)
    run_dir.mkdir(parents=True, exist_ok=True)
    for filename in RUN_CSV_FILES:
        (run_dir / filename).write_text("fixture\n")
    completed_contract = {
        **(contract or _run_contract(sample)),
        "request_digest": "d" * 64,
        "search_summary": {},
        "execution": {},
        "artifacts": sorted(RUN_RESULT_FILES),
        "csv_artifacts": {filename: artifact_identity(run_dir / filename) for filename in RUN_CSV_FILES},
    }
    psm_results = _psm_results(sample, seed) if table is None else table
    for filename in RUN_PARQUET_FILES:
        write_parquet(
            psm_results if filename == "psm_results.parquet" else pd.DataFrame(),
            run_dir / filename,
            metadata_key=RUN_CONTRACT_KEY,
            contract=completed_contract,
        )
    return run_dir


def _thin_results(sample: str, seed: int) -> pd.DataFrame:
    """Build a run whose single stratum has too few decoys to calibrate alone.

    Sixty decoys is under the 100-decoy gate, so the run publishes no Q-value at all; the two runs
    pooled hold 120 and clear it. This is the effect cohort calibration exists for.
    """
    return _psm_results(sample, seed, strata=((10, -0.2),), decoys=60)


@pytest.fixture
def cohort(tmp_path: Path) -> list[Path]:
    return [_write_run(tmp_path, "sample_a", 0), _write_run(tmp_path, "sample_b", 1)]


def test_two_runs_pool_into_one_calibration(cohort):
    calibration = calibrate_cohort(cohort, q_cutoff=Q_CUTOFF)
    pooled = calibration.psms

    assert set(pooled["sample"]) == {"sample_a", "sample_b"}
    rows_per_stratum = (_ANCHOR_TARGETS + _DECOYS) + _DECOYS + 2 * _DARK_TARGETS
    assert len(pooled) == 2 * len(_STRATA) * rows_per_stratum
    # Only calibration-eligible rows are pooled.
    assert not pooled["competition_state"].eq("unmapped").any()
    # Every calibrated row was measured against both runs' decoys and anchor targets, not one
    # run's, and the two length strata stayed apart.
    calibrated = pooled.loc[pooled["cohort_calibration_valid"]]
    assert not calibrated.empty
    assert set(calibrated["cohort_calibration_n_decoys"]) == {2 * _DECOYS}
    assert set(calibrated["cohort_calibration_n_targets"]) == {2 * (_ANCHOR_TARGETS + _DECOYS)}


def test_pooling_calibrates_a_stratum_no_single_run_could(tmp_path):
    runs = [
        _write_run(tmp_path, "sample_a", 0, table=_thin_results("sample_a", 0)),
        _write_run(tmp_path, "sample_b", 1, table=_thin_results("sample_b", 1)),
    ]

    pooled = calibrate_cohort(runs, q_cutoff=Q_CUTOFF).psms
    targets = pooled.loc[pooled["competition_state"].eq("target")]

    assert not targets["sample_calibration_valid"].any()
    assert set(targets["sample_calibration_reason"]) == {"fewer_than_100_decoys"}
    assert targets["cohort_calibration_valid"].all()
    assert targets["cohort_Q"].notna().all()


def test_cohort_and_sample_q_values_both_appear_and_differ(cohort):
    pooled = calibrate_cohort(cohort, q_cutoff=Q_CUTOFF).psms

    both_valid = pooled.loc[pooled["sample_calibration_valid"] & pooled["cohort_calibration_valid"]]
    assert not both_valid.empty
    assert both_valid["sample_Q"].notna().all()
    assert both_valid["cohort_Q"].notna().all()
    assert not np.allclose(both_valid["sample_Q"], both_valid["cohort_Q"])


def test_cohort_acceptance_matches_the_published_predicate(cohort):
    calibration = calibrate_cohort(cohort, q_cutoff=Q_CUTOFF)
    pooled = calibration.psms

    published = statistical_control_contract(Q_CUTOFF, score_population_complete=True)["acceptance_rule"]
    assert published == ACCEPTANCE_RULE
    assert calibration.contract["acceptance_rule"] == published
    # The published columns are nullable-string backed, so the raw predicate lands in pandas'
    # nullable boolean dtype; compare values, not dtypes.
    expected = (
        pooled["competition_state"].eq("target") & pooled["cohort_calibration_valid"] & pooled["cohort_Q"].le(Q_CUTOFF)
    )
    assert np.array_equal(pooled["cohort_accepted"].to_numpy(), expected.to_numpy(dtype=bool))
    # The same predicate, applied to the runs' own columns, reproduces what they published.
    reproduced = apply_acceptance_rule(
        pooled["competition_state"],
        pooled["sample_calibration_valid"],
        pooled["sample_Q"],
        Q_CUTOFF,
    )
    assert np.array_equal(reproduced.to_numpy(dtype=bool), pooled["sample_accepted"].to_numpy())


def test_uncalibrated_row_is_never_accepted(cohort):
    pooled = calibrate_cohort(cohort, q_cutoff=1.0).psms

    assert not pooled.loc[~pooled["cohort_calibration_valid"], "cohort_accepted"].any()
    assert not pooled.loc[pooled["competition_state"].eq("decoy"), "cohort_accepted"].any()


def test_duplicate_sample_is_rejected(tmp_path):
    runs = [
        _write_run(tmp_path, "sample_a", 0, directory="first"),
        _write_run(tmp_path, "sample_a", 1, directory="second"),
    ]

    with pytest.raises(ValueError, match="appears twice"):
        calibrate_cohort(runs, q_cutoff=Q_CUTOFF)


def test_schema_mismatch_is_rejected(tmp_path):
    widened = _psm_results("sample_b", 1)
    widened["extra_column"] = 1
    runs = [_write_run(tmp_path, "sample_a", 0), _write_run(tmp_path, "sample_b", 1, table=widened)]

    with pytest.raises(ValueError, match="different psm_results schema"):
        calibrate_cohort(runs, q_cutoff=Q_CUTOFF)


def test_different_search_configuration_is_rejected(tmp_path):
    contract = _run_contract("sample_b")
    contract["search"] = {**contract["search"], "max_len": 30}
    runs = [_write_run(tmp_path, "sample_a", 0), _write_run(tmp_path, "sample_b", 1, contract=contract)]

    with pytest.raises(ValueError, match="was not searched like"):
        calibrate_cohort(runs, q_cutoff=Q_CUTOFF)


def test_different_reference_is_rejected(tmp_path):
    contract = _run_contract("sample_b")
    contract["inputs"] = {**contract["inputs"], "gtf": {"path": "annotation.gtf", "sha256": "c" * 64}}
    runs = [_write_run(tmp_path, "sample_a", 0), _write_run(tmp_path, "sample_b", 1, contract=contract)]

    with pytest.raises(ValueError, match="was not searched like"):
        calibrate_cohort(runs, q_cutoff=Q_CUTOFF)


@pytest.mark.parametrize("difference", ["checkpoint", "score_config"])
def test_different_prediction_generation_is_rejected(tmp_path, difference):
    contract = _run_contract("sample_b")
    generation = contract["inputs"]["predictions"]["generation"]
    if difference == "checkpoint":
        generation["checkpoint"] = {**generation["checkpoint"], "sha256": "f" * 64}
    else:
        score_config = {"model": {"prediction_method": "beam"}}
        generation["score_generation_config"] = score_config
        generation["score_generation_config_sha256"] = canonical_json_digest(score_config)
    runs = [_write_run(tmp_path, "sample_a", 0), _write_run(tmp_path, "sample_b", 1, contract=contract)]

    with pytest.raises(ValueError, match="was not searched like"):
        calibrate_cohort(runs, q_cutoff=Q_CUTOFF)


def test_incomplete_score_population_is_rejected(tmp_path):
    contract = _run_contract("sample_b")
    contract["statistical_control"] = statistical_control_contract(Q_CUTOFF, score_population_complete=False)
    runs = [_write_run(tmp_path, "sample_a", 0), _write_run(tmp_path, "sample_b", 1, contract=contract)]

    with pytest.raises(ValueError, match="incomplete score population"):
        calibrate_cohort(runs, q_cutoff=Q_CUTOFF)


def test_inconsistent_target_decoy_label_is_rejected(tmp_path):
    inconsistent = _psm_results("sample_b", 1)
    target_index = inconsistent.index[inconsistent["competition_state"].eq("target")][0]
    inconsistent.loc[target_index, "Decoy"] = "D"
    runs = [
        _write_run(tmp_path, "sample_a", 0),
        _write_run(tmp_path, "sample_b", 1, table=inconsistent),
    ]

    with pytest.raises(ValueError, match="target/decoy labels disagree"):
        calibrate_cohort(runs, q_cutoff=Q_CUTOFF)


def test_directory_without_psm_results_is_rejected(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    runs = [_write_run(tmp_path, "sample_a", 0), empty]

    with pytest.raises(ValueError, match=r"no psm_results\.parquet"):
        calibrate_cohort(runs, q_cutoff=Q_CUTOFF)


def test_incomplete_run_artifact_inventory_is_rejected(tmp_path: Path) -> None:
    runs = [_write_run(tmp_path, "sample_a", 0), _write_run(tmp_path, "sample_b", 1)]
    (runs[1] / "category_summary.csv").unlink()

    with pytest.raises(ValueError, match="unexpected artifacts"):
        calibrate_cohort(runs, q_cutoff=Q_CUTOFF)


def test_single_run_is_not_a_cohort(tmp_path):
    with pytest.raises(ValueError, match="at least two runs"):
        calibrate_cohort([_write_run(tmp_path, "sample_a", 0)], q_cutoff=Q_CUTOFF)


def test_q_cutoff_outside_the_unit_interval_is_rejected(cohort):
    with pytest.raises(ValueError, match="q_cutoff"):
        calibrate_cohort(cohort, q_cutoff=1.5)


def test_airr_rows_are_labelled_rather_than_dropped(tmp_path):
    runs = [
        _write_run(tmp_path, "sample_a", 0, table=_psm_results("sample_a", 0, airr=True)),
        _write_run(tmp_path, "sample_b", 1, table=_psm_results("sample_b", 1, airr=True)),
    ]

    pooled = calibrate_cohort(runs, q_cutoff=Q_CUTOFF).psms
    airr = pooled.loc[pooled["calibration_pool"].eq("airr")]

    assert len(airr) == 10
    assert set(airr["cohort_calibration_reason"]) == {AIRR_NULL_IS_PER_DONOR}
    assert airr["cohort_Q"].isna().all()
    assert not airr["cohort_accepted"].any()


def test_length_stratum_is_published_for_both_scopes(cohort):
    pooled = calibrate_cohort(cohort, q_cutoff=Q_CUTOFF).psms
    calibrated = pooled.loc[pooled["cohort_calibration_valid"]]

    assert calibrated["cohort_calibration_length_stratum"].notna().all()
    assert set(calibrated["cohort_calibration_length_stratum"]) == {"9", "10"}


def test_a_run_published_before_a_calibration_column_still_pools(tmp_path):
    """A finished run carries whatever its pipeline version wrote, and cohort columns are complete.

    Runs are read back months after they were written, so a column added since then is absent from
    the file and has no ``sample_`` twin. The cohort calibration still runs and publishes its own.
    """
    dropped = ["calibration_length_stratum"]
    runs = [
        _write_run(tmp_path, sample, seed, table=_psm_results(sample, seed).drop(columns=dropped))
        for sample, seed in (("sample_a", 0), ("sample_b", 1))
    ]

    pooled = calibrate_cohort(runs, q_cutoff=Q_CUTOFF).psms

    assert "sample_calibration_length_stratum" not in pooled.columns
    assert pooled.loc[pooled["cohort_calibration_valid"], "cohort_calibration_length_stratum"].notna().all()


def test_a_run_missing_a_column_cohort_calibration_reads_is_rejected(tmp_path):
    runs = [
        _write_run(tmp_path, sample, seed, table=_psm_results(sample, seed).drop(columns=["fdr_score"]))
        for sample, seed in (("sample_a", 0), ("sample_b", 1))
    ]

    with pytest.raises(ValueError, match="lacks columns cohort calibration reads"):
        calibrate_cohort(runs, q_cutoff=Q_CUTOFF)


def test_a_run_whose_published_sample_label_is_unpublishable_is_rejected(tmp_path):
    """A label carrying a path component or a spreadsheet formula prefix never reaches an output."""
    runs = [
        _write_run(tmp_path, "sample_a", 0),
        _write_run(tmp_path, "sample_b", 1, directory="unsafe", contract=_run_contract("=cmd|calc")),
    ]

    with pytest.raises(ValueError, match="no publishable sample identity"):
        calibrate_cohort(runs, q_cutoff=Q_CUTOFF)


def test_summary_counts_each_sample_and_the_cohort(cohort):
    calibration = calibrate_cohort(cohort, q_cutoff=Q_CUTOFF)
    summary = calibration.summary

    assert list(summary["scope"]) == ["sample", "sample", "cohort"]
    per_sample = summary.loc[summary["scope"].eq("sample")]
    assert list(per_sample["sample"]) == ["sample_a", "sample_b"]
    cohort_row = summary.iloc[-1]
    assert cohort_row["n_samples"] == 2
    assert cohort_row["n_rows"] == per_sample["n_rows"].sum()
    assert cohort_row["cohort_accepted"] == int(calibration.psms["cohort_accepted"].sum())


def test_written_result_carries_the_cohort_contract(tmp_path, cohort):
    out = run_cohort_fdr(cohort, tmp_path / "cohort", q_cutoff=Q_CUTOFF)

    contract = read_parquet_contract(out / COHORT_PSM_FILE, metadata_key=COHORT_CONTRACT_KEY)
    assert contract["scope"] == "cohort"
    assert contract["calibration_entry_point"] == "kaleidoscope.fdr.ecdf_fdr"
    assert contract["samples"] == ["sample_a", "sample_b"]
    assert contract["cohort_q_cutoff"] == Q_CUTOFF
    assert "not the per-sample q-value" in contract["inference"]
    implementation = contract["cohort_implementation"]
    assert set(implementation["modules"]) == {
        "kaleidoscope.cohort_fdr",
        "kaleidoscope.cohort_validation",
        "kaleidoscope.competition",
        "kaleidoscope.fdr",
        "kaleidoscope.result_io",
    }
    assert len(implementation["sha256"]) == 64
    for sample, run_dir in zip(("sample_a", "sample_b"), cohort, strict=True):
        path = run_dir / "psm_results.parquet"
        result_identity = contract["run_results"][sample]
        source_contract = read_parquet_contract(path, metadata_key=RUN_CONTRACT_KEY)
        assert result_identity == {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "run_contract_sha256": canonical_json_digest(source_contract),
        }
    summary_path = out / COHORT_SUMMARY_FILE
    assert contract["csv_artifacts"] == {
        COHORT_SUMMARY_FILE: {
            "sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
            "size": summary_path.stat().st_size,
        }
    }
    assert len(pd.read_parquet(out / COHORT_PSM_FILE)) == len(calibrate_cohort(cohort, q_cutoff=Q_CUTOFF).psms)


def test_manifest_skips_blanks_and_comments(tmp_path):
    manifest = tmp_path / "cohort.txt"
    manifest.write_text("# a cohort\n\n  runs/sample_a  \nruns/sample_b\n")

    assert read_run_manifest(manifest) == [Path("runs/sample_a"), Path("runs/sample_b")]


def test_empty_manifest_is_rejected(tmp_path):
    manifest = tmp_path / "cohort.txt"
    manifest.write_text("# nothing here\n")

    with pytest.raises(ValueError, match="lists no run directories"):
        read_run_manifest(manifest)


def test_cli_writes_a_cohort_result_from_run_directories(tmp_path, cohort):
    out = tmp_path / "cohort"

    result = CliRunner().invoke(
        app,
        ["cohort-fdr", "--run-dir", str(cohort[0]), "--run-dir", str(cohort[1]), "--out-dir", str(out)],
    )

    assert result.exit_code == 0, result.output
    assert (out / COHORT_PSM_FILE).is_file()
    assert (out / COHORT_SUMMARY_FILE).is_file()


def test_cli_accepts_a_manifest(tmp_path, cohort):
    manifest = tmp_path / "cohort.txt"
    manifest.write_text("".join(f"{run}\n" for run in cohort))
    out = tmp_path / "cohort"

    result = CliRunner().invoke(app, ["cohort-fdr", "--manifest", str(manifest), "--out-dir", str(out)])

    assert result.exit_code == 0, result.output
    assert (out / COHORT_PSM_FILE).is_file()


def test_cli_requires_exactly_one_input_source(tmp_path, cohort):
    out = tmp_path / "cohort"
    manifest = tmp_path / "cohort.txt"
    manifest.write_text(f"{cohort[0]}\n{cohort[1]}\n")

    neither = CliRunner().invoke(app, ["cohort-fdr", "--out-dir", str(out)])
    both = CliRunner().invoke(
        app,
        ["cohort-fdr", "--run-dir", str(cohort[0]), "--manifest", str(manifest), "--out-dir", str(out)],
    )

    assert neither.exit_code != 0
    assert both.exit_code != 0
    assert not out.exists()
