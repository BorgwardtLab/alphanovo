import json
import threading
from concurrent.futures import ThreadPoolExecutor

import h5py
import pandas as pd
import pytest

import experiments.kaleidoscope.certify_predictions as certification_module
from alphanovo.utils.data import prediction_completion_path
from experiments.kaleidoscope.certify_predictions import certify_predictions
from kaleidoscope.cli import load_psms


def _write_spectrum_hdf(path, spec_idx):
    with h5py.File(path, "w") as handle:
        handle.create_dataset("library/precursor_df/spec_idx", data=spec_idx)


def test_certifies_exact_legacy_spectrum_population(tmp_path):
    source = tmp_path / "sample_predictions.csv"
    pd.DataFrame(
        {
            "spec_idx": [7, 3],
            "peptide_prediction_detokenized_unmodified": ["ACDEFGHIK", "LMNPQRSTV"],
            "score": [0.8, -0.2],
        }
    ).to_csv(source, index=False)
    spectrum_hdf = tmp_path / "sample.hdf"
    _write_spectrum_hdf(spectrum_hdf, [3, 7])
    out_dir = tmp_path / "certified"

    output = certify_predictions(source, spectrum_hdf, out_dir)

    certified = pd.read_csv(output)
    assert certified["beam_rank"].tolist() == [0, 0]
    assert certified["score_population_complete"].tolist() == [True, True]
    completion_path = prediction_completion_path(output)
    completion = json.loads(completion_path.read_text())
    assert completion["row_count"] == 2
    assert completion["spec_idx_count"] == 2
    assert completion["score_population_complete"] is True
    assert load_psms(str(output), min_len=9, max_len=40).attrs["score_population_complete"] is True
    audit_path = output.parent / "sample_predictions.certification.json"
    audit = json.loads(audit_path.read_text())
    assert audit["version"] == 3
    assert audit["source_spectrum_hdf"]["spec_idx_count"] == 2
    assert audit["output_predictions"]["path"] == str(output)
    assert audit["output_predictions"]["completion_sidecar"] == str(completion_path)
    assert audit["publication"] == {
        "layout": "managed_directory_generation",
        "public_output_dir": str(out_dir),
        "generation_marker": str(audit_path),
    }
    assert ".staging-" not in json.dumps(audit)
    assert out_dir.is_symlink()
    generations = list(tmp_path.glob(".certified.generation-*"))
    assert len(generations) == 1
    artifact_names = {path.name for path in generations[0].iterdir()}
    assert {output.name, completion_path.name, audit_path.name} <= artifact_names
    assert not list(tmp_path.glob(".certified.staging-*"))


def test_rejects_incomplete_legacy_spectrum_population(tmp_path):
    source = tmp_path / "sample_predictions.csv"
    pd.DataFrame(
        {
            "spec_idx": [3],
            "peptide_prediction_detokenized_unmodified": ["ACDEFGHIK"],
            "score": [0.8],
        }
    ).to_csv(source, index=False)
    spectrum_hdf = tmp_path / "sample.hdf"
    _write_spectrum_hdf(spectrum_hdf, [3, 7])
    out_dir = tmp_path / "certified"

    with pytest.raises(ValueError, match="does not cover"):
        certify_predictions(source, spectrum_hdf, out_dir)

    assert not out_dir.exists()


def test_allows_only_malformed_prediction_rows_absent_from_spectrum_hdf(tmp_path):
    source = tmp_path / "sample_predictions.csv"
    pd.DataFrame(
        {
            "spec_idx": [3, 7],
            "peptide_prediction_detokenized_unmodified": ["ACDEFGHIK", "TLC<unk>"],
            "score": [0.8, 0.1],
        }
    ).to_csv(source, index=False)
    spectrum_hdf = tmp_path / "sample.hdf"
    _write_spectrum_hdf(spectrum_hdf, [3])

    output = certify_predictions(source, spectrum_hdf, tmp_path / "certified")

    completion = json.loads(prediction_completion_path(output).read_text())
    assert completion["expected_spec_idx_count"] == 2
    assert completion["score_population_complete"] is True
    audit = json.loads((output.parent / "sample_predictions.certification.json").read_text())
    assert audit["source_spectrum_hdf"]["prediction_only_unsearchable_spec_idx"] == [7]


def test_rejects_searchable_prediction_row_absent_from_spectrum_hdf(tmp_path):
    source = tmp_path / "sample_predictions.csv"
    pd.DataFrame(
        {
            "spec_idx": [3, 7],
            "peptide_prediction_detokenized_unmodified": ["ACDEFGHIK", "LMNPQRSTV"],
            "score": [0.8, 0.1],
        }
    ).to_csv(source, index=False)
    spectrum_hdf = tmp_path / "sample.hdf"
    _write_spectrum_hdf(spectrum_hdf, [3])

    with pytest.raises(ValueError, match="searchable prediction"):
        certify_predictions(source, spectrum_hdf, tmp_path / "certified")


@pytest.mark.parametrize("sequence", ["lmnpqrstv", " \tLMNPQRSTV \n"])
def test_rejects_runtime_normalized_prediction_only_sequence(tmp_path, sequence):
    source = tmp_path / "sample_predictions.csv"
    pd.DataFrame(
        {
            "spec_idx": [3, 7],
            "peptide_prediction_detokenized_unmodified": ["ACDEFGHIK", sequence],
            "score": [0.8, 0.1],
        }
    ).to_csv(source, index=False)
    spectrum_hdf = tmp_path / "sample.hdf"
    _write_spectrum_hdf(spectrum_hdf, [3])
    out_dir = tmp_path / "certified"

    with pytest.raises(ValueError, match="searchable prediction"):
        certify_predictions(source, spectrum_hdf, out_dir)

    assert not out_dir.exists()


def test_rejects_mismatched_acquisition_stems(tmp_path):
    source = tmp_path / "sample_predictions.csv"
    pd.DataFrame(
        {
            "spec_idx": [3],
            "peptide_prediction_detokenized_unmodified": ["ACDEFGHIK"],
            "score": [0.8],
        }
    ).to_csv(source, index=False)
    spectrum_hdf = tmp_path / "different.hdf"
    _write_spectrum_hdf(spectrum_hdf, [3])
    out_dir = tmp_path / "certified"

    with pytest.raises(ValueError, match="acquisition stems do not match"):
        certify_predictions(source, spectrum_hdf, out_dir)

    assert not out_dir.exists()


def test_rejects_output_alias_to_either_source_without_modifying_sources(tmp_path):
    source = tmp_path / "sample_predictions.csv"
    pd.DataFrame(
        {
            "spec_idx": [3],
            "peptide_prediction_detokenized_unmodified": ["ACDEFGHIK"],
            "score": [0.8],
        }
    ).to_csv(source, index=False)
    spectrum_hdf = tmp_path / "sample.hdf"
    _write_spectrum_hdf(spectrum_hdf, [3])
    source_before = source.read_bytes()
    hdf_before = spectrum_hdf.read_bytes()

    for index, target in enumerate((source, spectrum_hdf)):
        out_alias = tmp_path / f"certified-alias-{index}"
        out_alias.symlink_to(target)

        with pytest.raises(ValueError, match="overlaps source input"):
            certify_predictions(source, spectrum_hdf, out_alias)

        assert out_alias.is_symlink()
        assert source.read_bytes() == source_before
        assert spectrum_hdf.read_bytes() == hdf_before


@pytest.mark.parametrize("nested_source", ["prediction_csv", "spectrum_hdf"])
def test_rejects_output_directory_containing_either_source(tmp_path, nested_source):
    out_dir = tmp_path / "certified"
    out_dir.mkdir()
    source_parent = out_dir if nested_source == "prediction_csv" else tmp_path
    hdf_parent = out_dir if nested_source == "spectrum_hdf" else tmp_path
    source = source_parent / "sample_predictions.csv"
    pd.DataFrame(
        {
            "spec_idx": [3],
            "peptide_prediction_detokenized_unmodified": ["ACDEFGHIK"],
            "score": [0.8],
        }
    ).to_csv(source, index=False)
    spectrum_hdf = hdf_parent / "sample.hdf"
    _write_spectrum_hdf(spectrum_hdf, [3])
    source_before = source.read_bytes()
    hdf_before = spectrum_hdf.read_bytes()

    with pytest.raises(ValueError, match="overlaps source input"):
        certify_predictions(source, spectrum_hdf, out_dir)

    assert source.read_bytes() == source_before
    assert spectrum_hdf.read_bytes() == hdf_before
    assert not list(tmp_path.glob(".certified.staging-*"))
    assert not list(tmp_path.glob(".certified.generation-*"))


def test_concurrent_retry_publishes_one_internally_consistent_generation(tmp_path, monkeypatch):
    inputs = []
    expected_scores = {}
    expected_hdfs = {}
    for name, score in (("first", 0.2), ("second", 0.8)):
        input_dir = tmp_path / name
        input_dir.mkdir()
        source = input_dir / "sample_predictions.csv"
        pd.DataFrame(
            {
                "spec_idx": [3],
                "peptide_prediction_detokenized_unmodified": ["ACDEFGHIK"],
                "score": [score],
            }
        ).to_csv(source, index=False)
        spectrum_hdf = input_dir / "sample.hdf"
        _write_spectrum_hdf(spectrum_hdf, [3])
        inputs.append((source, spectrum_hdf))
        expected_scores[str(source.resolve())] = score
        expected_hdfs[str(source.resolve())] = str(spectrum_hdf.resolve())

    out_dir = tmp_path / "certified"
    certify_predictions(inputs[0][0], inputs[0][1], out_dir)
    barrier = threading.Barrier(2)
    real_publish = certification_module.publish_generation

    def synchronized_publish(*args, **kwargs):
        barrier.wait()
        real_publish(*args, **kwargs)

    monkeypatch.setattr(certification_module, "publish_generation", synchronized_publish)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(certify_predictions, source, spectrum_hdf, out_dir) for source, spectrum_hdf in inputs
        ]
        outputs = [future.result() for future in futures]

    output = out_dir / "sample_predictions.csv"
    assert outputs == [output, output]
    audit_path = out_dir / "sample_predictions.certification.json"
    completion_path = prediction_completion_path(output)
    audit = json.loads(audit_path.read_text())
    completion = json.loads(completion_path.read_text())
    certified = pd.read_csv(output)
    expected_score = expected_scores[audit["source_predictions"]["path"]]
    assert certified["score"].item() == pytest.approx(expected_score)
    source_path = audit["source_predictions"]["path"]
    assert audit["source_spectrum_hdf"]["path"] == expected_hdfs[source_path]
    hdf_identity = {field: audit["source_spectrum_hdf"][field] for field in ("path", "size", "mtime_ns", "sha256")}
    assert completion["source_files"] == [hdf_identity]
    assert completion["sha256"] == audit["output_predictions"]["sha256"]
    assert completion["size"] == audit["output_predictions"]["size"]
    assert audit["output_predictions"]["path"] == str(output)
    generations = list(tmp_path.glob(".certified.generation-*"))
    assert len(generations) == 1
    artifact_names = {path.name for path in generations[0].iterdir()}
    assert {output.name, completion_path.name, audit_path.name} <= artifact_names
    assert not list(tmp_path.glob(".certified.staging-*"))


def test_cleans_staging_directory_when_publication_fails(tmp_path, monkeypatch):
    source = tmp_path / "sample_predictions.csv"
    pd.DataFrame(
        {
            "spec_idx": [3],
            "peptide_prediction_detokenized_unmodified": ["ACDEFGHIK"],
            "score": [0.8],
        }
    ).to_csv(source, index=False)
    spectrum_hdf = tmp_path / "sample.hdf"
    _write_spectrum_hdf(spectrum_hdf, [3])
    out_dir = tmp_path / "certified"

    def fail_publication(*_args, **_kwargs):
        raise RuntimeError("publication failed")

    monkeypatch.setattr(certification_module, "publish_generation", fail_publication)

    with pytest.raises(RuntimeError, match="publication failed"):
        certify_predictions(source, spectrum_hdf, out_dir)

    assert not out_dir.exists()
    assert not list(tmp_path.glob(".certified.staging-*"))
