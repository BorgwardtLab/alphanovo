import csv
import hashlib
import json
from pathlib import Path

import h5py
import pytest

from experiments.benchmark import rnova_pool_scatter
from experiments.benchmark.rnova_cache import _output_value, _pin_value, _write_json_atomic
from experiments.benchmark.rnova_discovery_pool import IDENTITY_FIELDS, build_pool
from experiments.benchmark.rnova_pool_scatter import scatter_pool


def _write_hdf(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w") as handle:
        group = handle.create_group("library/precursor_df")
        for field in (*IDENTITY_FIELDS, "spec_idx", "_spec_idx", "precursor_mz", "charge"):
            if field in {"spec_idx", "_spec_idx"}:
                values = list(range(len(rows)))
            elif field == "precursor_mz":
                values = [row.get(field, 500.25) for row in rows]
            elif field == "charge":
                values = [row.get(field, 2) for row in rows]
            else:
                values = [row[field] for row in rows]
            group.create_dataset(field, data=values, dtype=text if isinstance(values[0], str) else None)


def _mgf_block(row_index: int, source: str, sequence: str, *, precursor_mz: float = 500.25) -> str:
    return (
        "BEGIN IONS\n"
        f"TITLE=Index={row_index},SourceFile={source}\n"
        f"SCANS={row_index}\n"
        f"PEPMASS={precursor_mz!r}\n"
        "CHARGE=2+\n"
        "RTINSECONDS=10.0\n"
        f"SEQ={sequence}\n"
        "100.0 10.0\n"
        "200.0 20.0\n"
        "END IONS\n\n"
    )


def _identity(raw: str, observed_mz: float = 500.2) -> dict[str, object]:
    return {
        "metadata_project_name": "project",
        "metadata_partition_name": "partition",
        "metadata_raw_name": raw,
        "rt": 10.0,
        "precursor_mz_observed": observed_mz,
    }


def _write_cell(root: Path) -> None:
    shared = _identity("shared")
    unique = _identity("unique")
    strata = {
        "alpha": (
            [shared, unique],
            [_mgf_block(0, "alpha", "LABEL_A"), _mgf_block(1, "alpha", "LABEL_B")],
        ),
        "beta": ([shared], [_mgf_block(0, "beta", "OTHER_LABEL")]),
    }
    manifest = []
    for stratum, (rows, blocks) in strata.items():
        _write_hdf(root / "hdf" / f"{stratum}.hdf", rows)
        mgf = root / "mgf" / f"{stratum}.mgf"
        mgf.parent.mkdir(parents=True, exist_ok=True)
        mgf.write_text("".join(blocks))
        manifest.append({"stratum": stratum, "built": True, "psms_emitted": len(rows)})
    (root / "metadata.json").write_text(json.dumps({"schema_version": 1, "manifest": manifest}))


def _write_prediction_provenance(
    tmp_path: Path, pool: Path, predictions: Path
) -> tuple[Path, Path, Path, Path, Path, Path]:
    runtime = tmp_path / "runtime.json"
    runtime.write_text('{"runtime":"exact"}\n')
    native_pin_runner = tmp_path / "native_runner.sh"
    native_pin_runner.write_text("batch_size=1\n")
    output_runner = tmp_path / "rnova_packed.py"
    output_runner.write_text("packed stage five\n")
    pin = tmp_path / "pin"
    pin.mkdir()
    candidate = pin / "candidate.txt"
    candidate.write_text("A;C|UniMod:4;M|UniMod:35\n")
    (pin / "filled_peptides.csv").write_text("filled_sequence\nAM|UniMod:35K\n")
    (pin / "candidate_evidence.json").write_text('{"added_candidates":["M|UniMod:35"]}\n')
    pin_manifest = pin / "manifest.json"
    source = pool / "discovery_pool.mgf"
    _write_json_atomic(pin_manifest, _pin_value(source, source, candidate, runtime, native_pin_runner))
    prediction_manifest = predictions.with_suffix(predictions.suffix + ".manifest.json")
    _write_json_atomic(
        prediction_manifest,
        _output_value(source, predictions, runtime, output_runner, candidate, pin_manifest),
    )
    return prediction_manifest, candidate, pin_manifest, runtime, output_runner, native_pin_runner


def _fixture(tmp_path: Path) -> dict[str, Path]:
    cell = tmp_path / "cell"
    _write_cell(cell)
    pool = tmp_path / "pool"
    build_pool(cell, pool)
    predictions = tmp_path / "pooled.csv"
    predictions.write_text('title,sequence,score\n1,"",\n0,"AM,PTM","1.0000,-0.5000"\n')
    prediction_manifest, candidate, pin_manifest, runtime, output_runner, native_pin_runner = (
        _write_prediction_provenance(tmp_path, pool, predictions)
    )
    return {
        "cell": cell,
        "pool": pool,
        "predictions": predictions,
        "prediction_manifest": prediction_manifest,
        "candidate": candidate,
        "pin_manifest": pin_manifest,
        "runtime": runtime,
        "output_runner": output_runner,
        "native_pin_runner": native_pin_runner,
    }


def _scatter(paths: dict[str, Path], output: Path) -> None:
    scatter_pool(
        pool_dir=paths["pool"],
        predictions=paths["predictions"],
        prediction_manifest=paths["prediction_manifest"],
        candidate=paths["candidate"],
        pin_manifest=paths["pin_manifest"],
        runtime_manifest=paths["runtime"],
        output_runner=paths["output_runner"],
        native_pin_runner=paths["native_pin_runner"],
        curated_root=paths["cell"],
        output_dir=output,
    )


def _refresh_prediction_manifest(paths: dict[str, Path]) -> None:
    source = paths["pool"] / "discovery_pool.mgf"
    _write_json_atomic(
        paths["prediction_manifest"],
        _output_value(
            source,
            paths["predictions"],
            paths["runtime"],
            paths["output_runner"],
            paths["candidate"],
            paths["pin_manifest"],
        ),
    )


def _rehash_pool_output(paths: dict[str, Path], name: str) -> None:
    manifest_path = paths["pool"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["outputs"][name] = hashlib.sha256((paths["pool"] / name).read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))


def test_scatter_restores_original_titles_and_rows_without_filtering(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    output = tmp_path / "scattered"

    _scatter(paths, output)

    with (output / "alpha.csv").open(newline="") as handle:
        alpha = list(csv.reader(handle))
    with (output / "beta.csv").open(newline="") as handle:
        beta = list(csv.reader(handle))
    assert alpha == [
        ["title", "sequence", "score"],
        ["0", "AM,PTM", "1.0000,-0.5000"],
        ["1", "", ""],
    ]
    assert beta == [
        ["title", "sequence", "score"],
        ["0", "AM,PTM", "1.0000,-0.5000"],
    ]

    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["policy"] == {
        "candidate_scope": "pooled_discovery_transfer",
        "fdr_filter": "none",
        "prediction_rows": "complete_raw_stage_five",
    }
    assert manifest["counts"] == {
        "blank_prediction_pool_rows": 1,
        "effective_pool_rows": 2,
        "mapped_output_rows": 3,
        "nonblank_prediction_pool_rows": 1,
        "strata": 2,
    }
    assert manifest["per_stratum"] == {
        "alpha": {"blank_predictions": 1, "rows": 2},
        "beta": {"blank_predictions": 0, "rows": 1},
    }
    assert set(manifest["outputs"]) == {"alpha.csv", "beta.csv"}


def test_scatter_rejects_pool_manifest_count_that_disagrees_with_mapping(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    manifest_path = paths["pool"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["mapped_rows"] = 99
    manifest_path.write_text(json.dumps(manifest))

    output = tmp_path / "scattered"
    with pytest.raises(ValueError, match="counts"):
        _scatter(paths, output)
    assert not output.exists()
    assert not output.with_name(output.name + ".building").exists()


def test_scatter_preserves_alternative_precursor_hypotheses(tmp_path: Path) -> None:
    cell = tmp_path / "cell"
    shared = _identity("shared")
    rows = [
        {**shared, "precursor_mz": 500.25},
        {**shared, "precursor_mz": 500.3},
    ]
    _write_hdf(cell / "hdf" / "hypotheses.hdf", rows)
    mgf = cell / "mgf" / "hypotheses.mgf"
    mgf.parent.mkdir(parents=True)
    mgf.write_text(_mgf_block(0, "hypotheses", "FIRST") + _mgf_block(1, "hypotheses", "SECOND", precursor_mz=500.3))
    (cell / "metadata.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "manifest": [{"stratum": "hypotheses", "built": True, "psms_emitted": 2}],
            }
        )
    )
    pool = tmp_path / "pool"
    build_pool(cell, pool)
    predictions = tmp_path / "pooled.csv"
    predictions.write_text("title,sequence,score\n1,SECOND,2.0\n0,FIRST,1.0\n")
    prediction_manifest, candidate, pin_manifest, runtime, output_runner, native_pin_runner = (
        _write_prediction_provenance(tmp_path, pool, predictions)
    )
    paths = {
        "cell": cell,
        "pool": pool,
        "predictions": predictions,
        "prediction_manifest": prediction_manifest,
        "candidate": candidate,
        "pin_manifest": pin_manifest,
        "runtime": runtime,
        "output_runner": output_runner,
        "native_pin_runner": native_pin_runner,
    }

    output = tmp_path / "scattered"
    _scatter(paths, output)

    with (output / "hypotheses.csv").open(newline="") as handle:
        assert list(csv.reader(handle)) == [
            ["title", "sequence", "score"],
            ["0", "FIRST", "1.0"],
            ["1", "SECOND", "2.0"],
        ]


@pytest.mark.parametrize(
    "artifact",
    [
        "pool_mgf",
        "mapping",
        "source_mgf",
        "predictions",
        "candidate",
        "runtime",
        "output_runner",
        "native_pin_runner",
        "pin_manifest",
        "prediction_manifest",
    ],
)
def test_scatter_rejects_modified_provenance_artifact(tmp_path: Path, artifact: str) -> None:
    paths = _fixture(tmp_path)
    artifact_paths = {
        "pool_mgf": paths["pool"] / "discovery_pool.mgf",
        "mapping": paths["pool"] / "row_mapping.csv",
        "source_mgf": paths["cell"] / "mgf" / "alpha.mgf",
        "predictions": paths["predictions"],
        "candidate": paths["candidate"],
        "runtime": paths["runtime"],
        "output_runner": paths["output_runner"],
        "native_pin_runner": paths["native_pin_runner"],
        "pin_manifest": paths["pin_manifest"],
        "prediction_manifest": paths["prediction_manifest"],
    }
    with artifact_paths[artifact].open("a") as handle:
        handle.write("changed\n")

    output = tmp_path / "scattered"
    with pytest.raises((ValueError, json.JSONDecodeError)):
        _scatter(paths, output)
    assert not output.exists()
    assert not output.with_name(output.name + ".building").exists()


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("title,sequence,score\n0,PEP,1.0,EXTRA\n1,,\n", "three CSV fields"),
        ("title,sequence,score\n0,PEP,1.0\n0,,\n", "duplicate pooled title"),
        ("title,sequence,score\n0,PEP,1.0\n2,,\n", "complete and dense"),
    ],
)
def test_scatter_rejects_malformed_or_nonidentity_prediction_rows(tmp_path: Path, content: str, message: str) -> None:
    paths = _fixture(tmp_path)
    paths["predictions"].write_text(content)
    _refresh_prediction_manifest(paths)

    output = tmp_path / "scattered"
    with pytest.raises(ValueError, match=message):
        _scatter(paths, output)
    assert not output.exists()


@pytest.mark.parametrize("defect", ["missing", "duplicate", "out_of_range"])
def test_scatter_rejects_incomplete_or_invalid_mapping(tmp_path: Path, defect: str) -> None:
    paths = _fixture(tmp_path)
    mapping_path = paths["pool"] / "row_mapping.csv"
    with mapping_path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    if defect == "missing":
        rows.pop()
    elif defect == "duplicate":
        rows.append(rows[1])
    else:
        rows[1][2] = "2"
    with mapping_path.open("w", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows(rows)
    _rehash_pool_output(paths, "row_mapping.csv")

    output = tmp_path / "scattered"
    with pytest.raises(ValueError):
        _scatter(paths, output)
    assert not output.exists()
    assert not output.with_name(output.name + ".building").exists()


def test_scatter_rejects_valid_pool_index_permutation(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    mapping_path = paths["pool"] / "row_mapping.csv"
    with mapping_path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    rows[1][2], rows[2][2] = rows[2][2], rows[1][2]
    with mapping_path.open("w", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows(rows)
    _rehash_pool_output(paths, "row_mapping.csv")

    output = tmp_path / "scattered"
    with pytest.raises(ValueError, match="first-occurrence effective key"):
        _scatter(paths, output)
    assert not output.exists()
    assert not output.with_name(output.name + ".building").exists()


def test_scatter_rejects_non_dense_pool_identity(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    pool_mgf = paths["pool"] / "discovery_pool.mgf"
    pool_mgf.write_text(pool_mgf.read_text().replace("TITLE=Index=1,", "TITLE=Index=9,"))
    _rehash_pool_output(paths, "discovery_pool.mgf")
    _write_json_atomic(
        paths["pin_manifest"],
        _pin_value(
            pool_mgf,
            pool_mgf,
            paths["candidate"],
            paths["runtime"],
            paths["native_pin_runner"],
        ),
    )
    _refresh_prediction_manifest(paths)

    output = tmp_path / "scattered"
    with pytest.raises(ValueError, match="pooled TITLE"):
        _scatter(paths, output)
    assert not output.exists()


def test_scatter_removes_partial_destination_on_write_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = _fixture(tmp_path)
    real_write = rnova_pool_scatter._write_stratum

    def fail_second(path, scans, mapping, predictions):
        result = real_write(path, scans, mapping, predictions)
        if path.name == "beta.csv":
            raise OSError("controlled write failure")
        return result

    monkeypatch.setattr(rnova_pool_scatter, "_write_stratum", fail_second)
    output = tmp_path / "scattered"

    with pytest.raises(OSError, match="controlled write failure"):
        _scatter(paths, output)
    assert not output.exists()
    assert not output.with_name(output.name + ".building").exists()


def test_scatter_rejects_existing_destination(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    output = tmp_path / "scattered"
    output.mkdir()

    with pytest.raises(FileExistsError, match="already exists"):
        _scatter(paths, output)
