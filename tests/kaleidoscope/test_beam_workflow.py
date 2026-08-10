import json
import os
import subprocess
from pathlib import Path

import pandas as pd
import pytest

import experiments.kaleidoscope.measure_beam_competition as measurement
from alphanovo.utils.prediction_provenance import (
    PREDICTION_PROVENANCE_SCHEMA,
    canonical_json_digest,
    content_file_identity,
    prediction_provenance_path,
    publish_prediction_csv,
)
from experiments.kaleidoscope.split_beam_predictions import (
    _rank_target,
    _validate_stem,
    split_predictions,
)
from kaleidoscope.prediction_validation import validate_prediction_provenance


def _source_prediction(tmp_path: Path) -> tuple[Path, Path, dict[str, object]]:
    spectrum_hdf = tmp_path / "spectra.hdf"
    spectrum_hdf.write_bytes(b"spectra")
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"checkpoint")
    implementation = tmp_path / "inference.py"
    implementation.write_text("print('inference')\n")
    implementation_identity = content_file_identity(implementation)
    implementation_file = {
        "path": "scripts/inference.py",
        "sha256": implementation_identity["sha256"],
        "size": implementation_identity["size"],
    }
    implementation_files = [implementation_file]
    score_config = {"model": {"n_beams": 2, "num_return_sequences": 2}}
    provenance = {
        "schema": PREDICTION_PROVENANCE_SCHEMA,
        "checkpoint": content_file_identity(checkpoint),
        "resolved_config": {"model": score_config["model"]},
        "score_generation_config": score_config,
        "score_generation_config_sha256": canonical_json_digest(score_config),
        "source_inputs": [content_file_identity(spectrum_hdf)],
        "generation_implementation_manifest": {
            "sha256": canonical_json_digest(implementation_files),
            "files": implementation_files,
        },
    }
    predictions = tmp_path / "source_predictions.csv"
    table = pd.DataFrame(
        {
            "spec_idx": [0, 0, 1, 1],
            "beam_rank": [0, 1, 0, 1],
            "peptide_prediction_detokenized_unmodified": ["PEPTIDE", "PEPTIDK", "ABCDEFG", "ABCDEFK"],
            "score": [0.9, 0.8, 0.7, 0.6],
        }
    )
    publish_prediction_csv(table, predictions, provenance)
    return predictions, spectrum_hdf, provenance


@pytest.mark.parametrize(
    "stem",
    [
        "",
        ".",
        "..",
        "/absolute",
        "nested/name",
        "nested\\name",
        "C:\\absolute",
        "=SUM(A1)",
        "+cmd",
        "-cmd",
        "@cmd",
        "\tcmd",
        "\rcmd",
    ],
)
def test_split_stem_rejects_paths_and_formula_prefixes(stem: str) -> None:
    with pytest.raises(ValueError, match="stem"):
        _validate_stem(stem)


def test_rank_target_rejects_a_symlinked_rank_directory(tmp_path: Path) -> None:
    split_root = tmp_path / "split"
    outside = tmp_path / "outside"
    split_root.mkdir()
    outside.mkdir()
    (split_root / "rank00").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="symbolic link"):
        _rank_target(split_root, 0, "sample")


def test_split_slices_preserve_generation_and_validate_against_source_hdf(tmp_path: Path) -> None:
    predictions, spectrum_hdf, source_provenance = _source_prediction(tmp_path)
    split_root = tmp_path / "split"

    outputs = split_predictions(predictions, spectrum_hdf, split_root, "sample")

    assert [path.parent.name for path in outputs] == ["rank00", "rank01"]
    source_identity = content_file_identity(predictions)
    for rank, output in enumerate(outputs):
        assert output.parent.resolve() == (split_root.resolve() / f"rank{rank:02d}").resolve()
        validate_prediction_provenance(
            output,
            content_file_identity(output),
            content_file_identity(spectrum_hdf),
        )
        payload = json.loads(prediction_provenance_path(output).read_text())
        for key in (
            "checkpoint",
            "resolved_config",
            "score_generation_config",
            "score_generation_config_sha256",
            "source_inputs",
            "generation_implementation_manifest",
        ):
            assert payload[key] == source_provenance[key]
        assert payload["derivation"]["source_prediction_csv"] == source_identity
        assert payload["derivation"]["source_beam_rank"] == rank
        assert (
            payload["derivation"]["split_implementation"]["sha256"]
            == content_file_identity(Path(split_predictions.__code__.co_filename))["sha256"]
        )
        slice_frame = pd.read_csv(output)
        assert slice_frame["beam_rank"].eq(0).all()
        assert slice_frame["source_beam_rank"].eq(rank).all()


def test_split_rejects_a_stale_source_provenance_before_creating_outputs(tmp_path: Path) -> None:
    predictions, spectrum_hdf, _ = _source_prediction(tmp_path)
    predictions.write_text(predictions.read_text() + "2,0,STALE,0.1\n")
    split_root = tmp_path / "split"

    with pytest.raises(ValueError, match="does not identify"):
        split_predictions(predictions, spectrum_hdf, split_root, "sample")
    assert not split_root.exists()


def _rank_directories(run_root: Path) -> None:
    for rank_name in measurement.RANK_DIR_NAMES:
        (run_root / rank_name).mkdir()


def _candidate_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "spec_idx": [0],
            "Sequence": ["PEPTIDE"],
            "Score": [0.9],
            "Annotation": ["target"],
            "has_target": [True],
            "has_decoy": [False],
            "competition_state": ["target_only"],
            "accepted": [True],
            "Q": [0.001],
        }
    )


def _beam_contract(sample: str, rank: int, *, checkpoint_sha256: str = "c" * 64) -> dict[str, object]:
    score_config = {"model": {"n_beams": 10, "num_return_sequences": 10}}
    implementation_files = [{"path": "scripts/inference.py", "sha256": "e" * 64, "size": 1}]
    return {
        "sample": sample,
        "inputs": {
            "spectrum_hdf": {"path": "/spectra.hdf", "sha256": "a" * 64, "size": 1},
            "predictions": {
                "generation": {
                    "provenance_file": {
                        "path": f"/rank{rank:02d}.provenance.json",
                        "sha256": f"{rank:064x}",
                        "size": 1,
                    },
                    "checkpoint": {"path": "/model.ckpt", "sha256": checkpoint_sha256, "size": 1},
                    "score_generation_config": score_config,
                    "score_generation_config_sha256": canonical_json_digest(score_config),
                    "generation_implementation_manifest": {
                        "sha256": canonical_json_digest(implementation_files),
                        "files": implementation_files,
                    },
                    "source_input_sha256": ["a" * 64],
                    "derivation": {
                        "source_prediction_csv": {
                            "path": "/source_predictions.csv",
                            "sha256": "b" * 64,
                            "size": 1,
                        },
                        "source_beam_rank": rank,
                        "split_implementation": {
                            "path": "/split_beam_predictions.py",
                            "sha256": "d" * 64,
                            "size": 1,
                        },
                    },
                }
            },
        },
    }


def test_load_ranks_requires_exactly_rank00_through_rank09(tmp_path: Path) -> None:
    run_root = tmp_path / "sample"
    run_root.mkdir()
    _rank_directories(run_root)
    (run_root / "rank09").rmdir()
    (run_root / "rank10").mkdir()

    with pytest.raises(ValueError, match=r"missing=\['rank09'\].*extra=\['rank10'\]"):
        measurement.load_ranks(run_root)


def test_load_ranks_validates_every_complete_run_before_accepting(tmp_path: Path, monkeypatch) -> None:
    run_root = tmp_path / "sample"
    run_root.mkdir()
    _rank_directories(run_root)
    validated = []

    def validate(sample: str, rank_dir: Path) -> dict[str, object]:
        assert sample == "sample"
        validated.append(rank_dir.name)
        if rank_dir.name == "rank05":
            raise ValueError("rank05: embedded run contract is invalid")
        return _beam_contract(sample, int(rank_dir.name.removeprefix("rank")))

    monkeypatch.setattr(measurement, "load_run_contract", validate)
    monkeypatch.setattr(pd, "read_parquet", lambda path, *, columns: _candidate_frame()[columns])

    with pytest.raises(ValueError, match="embedded run contract is invalid"):
        measurement.load_ranks(run_root)
    assert validated == list(measurement.RANK_DIR_NAMES[:6])


def test_load_ranks_accepts_only_after_validating_all_ten_runs(tmp_path: Path, monkeypatch) -> None:
    run_root = tmp_path / "sample"
    run_root.mkdir()
    _rank_directories(run_root)
    validated = []

    def validate(sample: str, rank_dir: Path) -> dict[str, object]:
        validated.append((sample, rank_dir.name))
        return _beam_contract(sample, int(rank_dir.name.removeprefix("rank")))

    monkeypatch.setattr(measurement, "load_run_contract", validate)
    monkeypatch.setattr(pd, "read_parquet", lambda path, *, columns: _candidate_frame()[columns])

    candidates = measurement.load_ranks(run_root)

    assert validated == [("sample", rank_name) for rank_name in measurement.RANK_DIR_NAMES]
    assert candidates["beam_rank"].tolist() == list(range(10))


def test_load_ranks_rejects_a_source_rank_that_disagrees_with_its_directory(tmp_path: Path, monkeypatch) -> None:
    run_root = tmp_path / "sample"
    run_root.mkdir()
    _rank_directories(run_root)

    def validate(sample: str, rank_dir: Path) -> dict[str, object]:
        rank = int(rank_dir.name.removeprefix("rank"))
        return _beam_contract(sample, 4 if rank == 5 else rank)

    monkeypatch.setattr(measurement, "load_run_contract", validate)
    monkeypatch.setattr(pd, "read_parquet", lambda path, *, columns: _candidate_frame()[columns])

    with pytest.raises(ValueError, match="source beam rank"):
        measurement.load_ranks(run_root)


def test_load_ranks_rejects_mixed_prediction_generations(tmp_path: Path, monkeypatch) -> None:
    run_root = tmp_path / "sample"
    run_root.mkdir()
    _rank_directories(run_root)

    def validate(sample: str, rank_dir: Path) -> dict[str, object]:
        rank = int(rank_dir.name.removeprefix("rank"))
        checkpoint = "f" * 64 if rank == 5 else "c" * 64
        return _beam_contract(sample, rank, checkpoint_sha256=checkpoint)

    monkeypatch.setattr(measurement, "load_run_contract", validate)
    monkeypatch.setattr(pd, "read_parquet", lambda path, *, columns: _candidate_frame()[columns])

    with pytest.raises(ValueError, match="does not match the other beam ranks"):
        measurement.load_ranks(run_root)


def test_search_launcher_passes_an_absent_immutable_result_leaf(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    launcher = repo_root / "experiments" / "kaleidoscope" / "run_beam_competition_search.sbatch"
    stem = "sample"
    split_root = tmp_path / "split"
    prediction = split_root / "rank00" / f"{stem}_predictions.csv"
    prediction.parent.mkdir(parents=True)
    prediction.write_text("spec_idx,beam_rank\n0,0\n")
    spectrum_hdf = tmp_path / "sample.hdf"
    spectrum_hdf.write_bytes(b"spectra")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    capture = tmp_path / "out-dir.txt"
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        "#!/bin/bash\n"
        "set -euo pipefail\n"
        "while (( $# )); do\n"
        "  if [[ $1 == --out-dir ]]; then\n"
        "    shift\n"
        "    [[ ! -e $1 ]] || exit 91\n"
        '    printf \'%s\' "$1" > "$CAPTURE"\n'
        "    exit 0\n"
        "  fi\n"
        "  shift\n"
        "done\n"
        "exit 92\n"
    )
    fake_uv.chmod(0o755)
    environment = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "CAPTURE": str(capture),
        "SLURM_ARRAY_TASK_ID": "0",
        "SLURM_CPUS_PER_TASK": "1",
        "STEM": stem,
        "SPLIT_ROOT": str(split_root),
        "SPECTRUM_HDF": str(spectrum_hdf),
    }

    # The fixed interpreter executes a repository-owned launcher directly without shell expansion.
    completed = subprocess.run(  # noqa: S603
        ["/bin/bash", str(launcher)],
        cwd=tmp_path,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    out_dir = Path(capture.read_text())
    assert not out_dir.exists()
    assert out_dir.parent.is_dir()
