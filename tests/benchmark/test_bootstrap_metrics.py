import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from alphanovo.constants import AMINO_ACIDS, MODIFICATIONS, SMILES_EQUIVALENCES
from experiments.benchmark import bootstrap_metrics, gallery_data, ptm_holdout_bootstrap
from experiments.benchmark.registry import DatasetCell, ModelSpec
from external_model_evals import external_model_helpers


def _write_cache(
    path: Path,
    model: str,
    row_hash: str = "rows",
    confidence: np.ndarray | None = None,
) -> Path:
    if confidence is None:
        confidence = np.array([0.9, 0.4, 0.8])
    np.savez_compressed(
        path,
        pep_match=np.array([1, 0, 1], dtype=np.int8),
        pred_nonempty=np.ones(3, dtype=np.int8),
        aa_matches=np.array([2, 0, 1], dtype=np.int16),
        aa_predicted=np.array([2, 1, 2], dtype=np.int16),
        aa_target=np.array([2, 2, 1], dtype=np.int16),
        confidence=confidence,
        backbone_id=np.array(["A", "C", "D"]),
    )
    prediction_path = path.with_suffix(".predictions.csv")
    target_mgf = path.with_suffix(".targets.mgf")
    prediction_path.write_text(f"prediction-{model}\n")
    target_mgf.write_text("target\n")
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "cache_schema_version": bootstrap_metrics.CACHE_SCHEMA_VERSION,
                "backbone_identity": "source_reference_sequence_unmodified_I_to_L",
                "model_kind": "competitor",
                "model": model,
                "dataset": "cell",
                "species": "species",
                "n_spectra": 3,
                "prediction_path": str(prediction_path.resolve()),
                "target_mgf_path": str(target_mgf.resolve()),
                "target_hdf_path": None,
                "reference_repair_path": None,
                "reference_repair_inputs": [],
                "alphabet_contract_path": None,
                "target_row_sha256": row_hash,
                "confidence_available": True,
            }
        )
    )
    return path


def _write_default_alphabet_contract(path: Path) -> Path:
    alphabet = bootstrap_metrics.Alphabet()
    path.write_text(
        json.dumps(
            {
                "amino_acids": AMINO_ACIDS,
                "modifications": MODIFICATIONS,
                "smiles_equivalences": SMILES_EQUIVALENCES,
                "tokens": alphabet.tokens,
            }
        )
    )
    return path


def _write_target_hdf(
    path: Path,
    rows: list[tuple[str, float, int]],
    spec_idx: list[int],
    *,
    mods: list[str] | None = None,
    mod_sites: list[str] | None = None,
) -> None:
    assert len(spec_idx) == len(rows)
    mods = [""] * len(rows) if mods is None else mods
    mod_sites = [""] * len(rows) if mod_sites is None else mod_sites
    assert len(mods) == len(rows)
    assert len(mod_sites) == len(rows)
    with h5py.File(path, "w") as handle:
        precursor = handle.create_group("library/precursor_df")
        precursor.create_dataset("sequence", data=np.asarray([row[0].encode() for row in rows]))
        precursor.create_dataset("mods", data=np.asarray([value.encode() for value in mods]))
        precursor.create_dataset("mod_sites", data=np.asarray([value.encode() for value in mod_sites]))
        precursor.create_dataset("precursor_mz", data=np.asarray([row[1] for row in rows]))
        precursor.create_dataset("charge", data=np.asarray([row[2] for row in rows]))
        precursor.create_dataset("spec_idx", data=np.asarray(spec_idx))


def test_shared_spectrum_draws_are_exact_and_deterministic(tmp_path: Path):
    first = np.concatenate(list(bootstrap_metrics._weight_chunks(3, 4, 7, 2)))
    second = np.concatenate(list(bootstrap_metrics._weight_chunks(3, 4, 7, 2)))
    assert np.array_equal(first, second)
    assert np.all(first.sum(axis=1) == 3)

    caches = [_write_cache(tmp_path / "a.npz", "A"), _write_cache(tmp_path / "b.npz", "B")]
    bootstrap_metrics.bootstrap_group(caches, tmp_path / "first", num_replicates=4, seed=7)
    bootstrap_metrics.bootstrap_group(caches, tmp_path / "second", num_replicates=4, seed=7)
    with np.load(tmp_path / "first.npz") as left, np.load(tmp_path / "second.npz") as right:
        assert left.files == right.files
        assert all(np.array_equal(left[key], right[key]) for key in left.files)
        assert np.array_equal(left["A__pep_recall"], left["B__pep_recall"])


def test_registered_group_selects_manifest_caches(tmp_path: Path):
    caches = [_write_cache(tmp_path / "a.npz", "A"), _write_cache(tmp_path / "b.npz", "B")]
    group_manifest = tmp_path / "groups.csv"
    pd.DataFrame([{"dataset": "cell", "species": "species", "models": "A,B"}]).to_csv(group_manifest, index=False)
    model_manifest = tmp_path / "models.csv"
    pd.DataFrame(
        [
            {"model": model, "dataset": "cell", "species": "species", "output_path": cache}
            for model, cache in zip(("A", "B"), caches, strict=True)
        ]
    ).to_csv(model_manifest, index=False)

    output_root = tmp_path / "results"
    summary = bootstrap_metrics.bootstrap_registered_group(
        group_manifest,
        model_manifest,
        0,
        output_root,
        num_replicates=4,
        seed=7,
    )

    assert len(summary) == 8
    bootstrap_metrics.validate_outputs(output_root / "cell/species/bootstrap")


def test_registered_group_rejects_incomplete_model_manifest(tmp_path: Path):
    cache = _write_cache(tmp_path / "a.npz", "A")
    group_manifest = tmp_path / "groups.csv"
    pd.DataFrame([{"dataset": "cell", "species": "species", "models": "A,B"}]).to_csv(group_manifest, index=False)
    model_manifest = tmp_path / "models.csv"
    pd.DataFrame([{"model": "A", "dataset": "cell", "species": "species", "output_path": cache}]).to_csv(
        model_manifest, index=False
    )

    with pytest.raises(ValueError, match="model cache coverage differs"):
        bootstrap_metrics.bootstrap_registered_group(group_manifest, model_manifest, 0, tmp_path / "results")


def test_bootstrap_point_metrics_count_negative_confidence_predictions(tmp_path: Path):
    cache = _write_cache(
        tmp_path / "negative.npz",
        "A",
        confidence=np.array([0.9, 0.4, -0.8]),
    )

    summary = bootstrap_metrics.bootstrap_group(
        [cache],
        tmp_path / "negative_bootstrap",
        num_replicates=20,
        seed=42,
    ).set_index("metric")

    assert summary.loc["pep_recall", "point"] == pytest.approx(2 / 3)
    assert summary.loc["pep_precision", "point"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("entrypoint", ["group", "pooled", "macro"])
@pytest.mark.parametrize("model", ["A", "RNoVA"])
def test_bootstrap_outputs_peptide_and_amino_acid_rates(tmp_path: Path, entrypoint: str, model: str):
    cache = _write_cache(tmp_path / "cache.npz", model, confidence=np.array([np.nan, -0.4, 0.8]))
    output_prefix = tmp_path / "bootstrap"
    runners = {
        "group": lambda: bootstrap_metrics.bootstrap_group([cache], output_prefix, num_replicates=4, seed=12),
        "pooled": lambda: bootstrap_metrics.bootstrap_pooled_group(
            [cache], output_prefix, regime="pooled", species_order=["species"], num_replicates=4, seed=12
        ),
        "macro": lambda: bootstrap_metrics.bootstrap_macro_group([cache], output_prefix, replicates=4, seed=12),
    }

    summary = runners[entrypoint]().set_index("metric")
    expected = {"pep_recall": 2 / 3, "pep_precision": 2 / 3, "aa_recall": 3 / 5, "aa_precision": 3 / 5}

    assert summary["point"].to_dict() == pytest.approx(expected)
    with np.load(output_prefix.with_suffix(".npz")) as archive:
        assert set(archive.files) == {f"{model}__{metric}" for metric in expected}
        assert all(archive[key].shape == (4,) for key in archive.files)
    provenance = json.loads(output_prefix.with_suffix(".json").read_text())
    assert set(provenance["metric_order"]) == set(expected)


def test_competitor_cache_parses_target_mgf_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    prediction_path = tmp_path / "predictions.csv"
    prediction_path.write_text("unused\n")
    target_mgf = tmp_path / "targets.mgf"
    target_mgf.write_text("BEGIN IONS\nTITLE=scan=1\nPEPMASS=500.0\nCHARGE=2+\nSEQ=PEPTIDE\n100.0 10.0\nEND IONS\n")
    loaded = bootstrap_metrics.LoadedPredictions(
        sequences=["PEPTIDE"],
        mods=[""],
        mod_sites=[""],
        confidence=bootstrap_metrics.torch.tensor([0.9]),
        index_addressed=False,
    )
    original_prepare = external_model_helpers.prepare_ground_truth
    parse_calls = 0

    def counted_prepare(*args, **kwargs):
        nonlocal parse_calls
        parse_calls += 1
        return original_prepare(*args, **kwargs)

    monkeypatch.setattr(external_model_helpers, "prepare_ground_truth", counted_prepare)
    monkeypatch.setattr(bootstrap_metrics, "prepare_ground_truth", counted_prepare)
    monkeypatch.setattr(bootstrap_metrics, "_competitor_loader", lambda *_args: lambda _path: loaded)

    bootstrap_metrics.build_cache(
        prediction_path,
        target_mgf,
        tmp_path / "cache.npz",
        model="Competitor",
        dataset="cell",
        species="species",
        model_kind="competitor",
        score_sub="casanovo",
    )

    assert parse_calls == 1


def test_alphanovo_cache_requires_saved_alphabet_contract(tmp_path: Path):
    alphabet = bootstrap_metrics.Alphabet()
    tokens = alphabet.encode("A", "", "")
    prediction_path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "truth": [tokens],
            "peptide_prediction": [tokens],
            "score": [0.9],
            "spec_idx": [0],
            "beam_rank": [0],
        }
    ).to_csv(prediction_path, index=False)
    target_mgf = tmp_path / "targets.mgf"
    target_mgf.write_text("unused\n")
    target_hdf = tmp_path / "targets.hdf"
    _write_target_hdf(target_hdf, [("A", 100.0, 1)], [0])

    with pytest.raises(ValueError, match="saved alphabet contract"):
        bootstrap_metrics.build_cache(
            prediction_path,
            target_mgf,
            tmp_path / "cache.npz",
            model="AlphaNovo",
            dataset="cell",
            species="species",
            model_kind="alphanovo",
            target_hdf=target_hdf,
        )


def test_registered_caches_align_every_model_to_the_hdf_spectrum_subset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    alphabet = bootstrap_metrics.Alphabet()
    prediction_path = tmp_path / "alphanovo.csv"
    first = alphabet.encode("A", "", "")
    last = alphabet.encode("D", "", "")
    pd.DataFrame(
        {
            "truth": [first, last],
            "peptide_prediction": [first, last],
            "score": [0.9, 0.8],
            "spec_idx": [0, 1],
            "beam_rank": [0, 0],
        }
    ).to_csv(prediction_path, index=False)
    target_mgf = tmp_path / "targets.mgf"
    target_mgf.write_text(
        "BEGIN IONS\nTITLE=scan=0\nPEPMASS=100.0\nCHARGE=1+\nSEQ=A\n100.0 10.0\nEND IONS\n"
        "BEGIN IONS\nTITLE=scan=1\nPEPMASS=200.0\nCHARGE=2+\nSEQ=C\n100.0 10.0\nEND IONS\n"
        "BEGIN IONS\nTITLE=scan=2\nPEPMASS=300.0\nCHARGE=3+\nSEQ=D\n100.0 10.0\nEND IONS\n"
    )
    target_hdf = tmp_path / "targets.hdf"
    _write_target_hdf(target_hdf, [("A", 100.0, 1), ("D", 300.0, 3)], [0, 0])

    alphanovo_cache = tmp_path / "alphanovo.npz"
    bootstrap_metrics.build_cache(
        prediction_path,
        target_mgf,
        alphanovo_cache,
        model="AlphaNovo",
        dataset="cell",
        species="species",
        model_kind="alphanovo",
        alphabet_contract=_write_default_alphabet_contract(tmp_path / "alphabet.json"),
        target_hdf=target_hdf,
    )

    competitor_prediction = tmp_path / "competitor.csv"
    competitor_prediction.write_text("unused\n")
    loaded = bootstrap_metrics.LoadedPredictions(
        sequences=["A", "C", "D"],
        mods=["", "", ""],
        mod_sites=["", "", ""],
        confidence=bootstrap_metrics.torch.tensor([0.9, 0.1, 0.8]),
        index_addressed=True,
    )
    monkeypatch.setattr(bootstrap_metrics, "_competitor_loader", lambda *_args: lambda _path: loaded)
    competitor_cache = tmp_path / "competitor.npz"
    bootstrap_metrics.build_cache(
        competitor_prediction,
        target_mgf,
        competitor_cache,
        model="Competitor",
        dataset="cell",
        species="species",
        model_kind="competitor",
        score_sub="casanovo",
        target_hdf=target_hdf,
    )

    alphanovo_arrays, alphanovo_metadata = bootstrap_metrics._load_cache(alphanovo_cache)
    competitor_arrays, competitor_metadata = bootstrap_metrics._load_cache(competitor_cache)
    assert alphanovo_arrays["pep_match"].tolist() == [1, 1]
    assert competitor_arrays["pep_match"].tolist() == [1, 1]
    assert alphanovo_metadata["n_spectra"] == competitor_metadata["n_spectra"] == 2
    assert alphanovo_metadata["target_row_sha256"] == competitor_metadata["target_row_sha256"]


def test_hdf_alignment_rejects_ambiguous_dropped_duplicate(tmp_path: Path):
    key_a = ("A", "", "", 1, 100.0)
    key_b = ("B", "", "", 1, 200.0)

    with pytest.raises(ValueError, match="cannot be mapped unambiguously"):
        external_model_helpers._retained_hdf_indices(
            [key_a, key_a, key_b],
            [key_a, key_b],
            tmp_path / "targets.hdf",
        )


def test_hdf_alignment_rejects_out_of_order_target(tmp_path: Path):
    key_a = ("A", "", "", 1, 100.0)
    key_b = ("B", "", "", 1, 200.0)

    with pytest.raises(ValueError, match="absent from the parsed MGF row order"):
        external_model_helpers._retained_hdf_indices(
            [key_a, key_b],
            [key_b, key_a],
            tmp_path / "targets.hdf",
        )


def test_alphanovo_cache_uses_persisted_alphabet_for_targets(tmp_path: Path):
    alphabet = bootstrap_metrics.Alphabet(
        amino_acids=["C", "A"],
        modifications={},
        smiles_equivalences={},
    )
    contract = tmp_path / "alphabet.json"
    contract.write_text(
        json.dumps(
            {
                "amino_acids": ["C", "A"],
                "modifications": {},
                "smiles_equivalences": {},
                "tokens": alphabet.tokens,
            }
        )
    )
    tokens = alphabet.encode("A", "", "")
    prediction_path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "truth": [tokens],
            "peptide_prediction": [tokens],
            "score": [0.9],
            "spec_idx": [0],
            "beam_rank": [0],
        }
    ).to_csv(prediction_path, index=False)
    target_mgf = tmp_path / "targets.mgf"
    target_mgf.write_text("BEGIN IONS\nTITLE=scan=1\nPEPMASS=100.0\nCHARGE=1+\nSEQ=A\n100.0 10.0\nEND IONS\n")
    target_hdf = tmp_path / "targets.hdf"
    _write_target_hdf(target_hdf, [("A", 100.0, 1)], [0])
    output = tmp_path / "cache.npz"

    bootstrap_metrics.build_cache(
        prediction_path,
        target_mgf,
        output,
        model="AlphaNovo",
        dataset="cell",
        species="species",
        model_kind="alphanovo",
        alphabet_contract=contract,
        target_hdf=target_hdf,
    )

    arrays, _metadata = bootstrap_metrics._load_cache(output)
    assert arrays["pep_match"].tolist() == [1]


def test_alphanovo_cache_uses_hdf_row_order_for_nonmonotonic_spectrum_ids(tmp_path: Path):
    alphabet = bootstrap_metrics.Alphabet()
    target_mgf = tmp_path / "targets.mgf"
    target_mgf.write_text(
        "BEGIN IONS\nTITLE=scan=20\nPEPMASS=400.0\nCHARGE=2+\nSEQ=PEPTIDE\n100.0 10.0\nEND IONS\n"
        "BEGIN IONS\nTITLE=scan=10\nPEPMASS=500.0\nCHARGE=2+\nSEQ=MAPEILR\n100.0 10.0\nEND IONS\n"
    )
    prediction_path = tmp_path / "predictions.csv"
    second = alphabet.encode("MAPEILR", "", "")
    first = alphabet.encode("PEPTIDE", "", "")
    pd.DataFrame(
        {
            "truth": [second, first],
            "peptide_prediction": [second, first],
            "score": [0.8, 0.9],
            "spec_idx": [10, 20],
            "beam_rank": [0, 0],
        }
    ).to_csv(prediction_path, index=False)
    target_hdf = tmp_path / "targets.hdf"
    _write_target_hdf(
        target_hdf,
        [("PEPTIDE", 400.0, 2), ("MAPEILR", 500.0, 2)],
        [20, 10],
    )

    output = tmp_path / "cache.npz"
    bootstrap_metrics.build_cache(
        prediction_path,
        target_mgf,
        output,
        model="AlphaNovo",
        dataset="cell",
        species="species",
        model_kind="alphanovo",
        alphabet_contract=_write_default_alphabet_contract(tmp_path / "alphabet.json"),
        target_hdf=target_hdf,
    )

    arrays, metadata = bootstrap_metrics._load_cache(output)
    assert arrays["pep_match"].tolist() == [1, 1]
    assert metadata["n_spectra"] == 2


def test_alphanovo_cache_uses_positional_order_for_legacy_zero_hdf_indices(tmp_path: Path):
    alphabet = bootstrap_metrics.Alphabet()
    target_mgf = tmp_path / "targets.mgf"
    target_mgf.write_text(
        "BEGIN IONS\nTITLE=scan=0\nPEPMASS=400.0\nCHARGE=2+\nSEQ=PEPTIDE\n100.0 10.0\nEND IONS\n"
        "BEGIN IONS\nTITLE=scan=1\nPEPMASS=500.0\nCHARGE=2+\nSEQ=MAPEILR\n100.0 10.0\nEND IONS\n"
    )
    prediction_path = tmp_path / "predictions.csv"
    first = alphabet.encode("PEPTIDE", "", "")
    second = alphabet.encode("MAPEILR", "", "")
    pd.DataFrame(
        {
            "truth": [second, first],
            "peptide_prediction": [second, first],
            "score": [0.8, 0.9],
            "spec_idx": [1, 0],
            "beam_rank": [0, 0],
        }
    ).to_csv(prediction_path, index=False)
    target_hdf = tmp_path / "targets.hdf"
    _write_target_hdf(
        target_hdf,
        [("PEPTIDE", 400.0, 2), ("MAPEILR", 500.0, 2)],
        [0, 0],
    )

    output = tmp_path / "cache.npz"
    bootstrap_metrics.build_cache(
        prediction_path,
        target_mgf,
        output,
        model="AlphaNovo",
        dataset="cell",
        species="species",
        model_kind="alphanovo",
        alphabet_contract=_write_default_alphabet_contract(tmp_path / "alphabet.json"),
        target_hdf=target_hdf,
    )

    arrays, metadata = bootstrap_metrics._load_cache(output)
    assert arrays["pep_match"].tolist() == [1, 1]
    assert metadata["n_spectra"] == 2


def test_alphanovo_cache_rejects_nonpositional_legacy_zero_hdf_indices(tmp_path: Path):
    prediction_path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "truth": [[1], [1]],
            "peptide_prediction": [[1], [1]],
            "score": [0.8, 0.9],
            "spec_idx": [10, 20],
            "beam_rank": [0, 0],
        }
    ).to_csv(prediction_path, index=False)
    target_hdf = tmp_path / "targets.hdf"
    _write_target_hdf(target_hdf, [("A", 0.0, 1), ("B", 0.0, 1)], [0, 0])

    with pytest.raises(ValueError, match="predictions are not indexed as contiguous HDF rows"):
        bootstrap_metrics._alphanovo_inputs(prediction_path, target_hdf)


def test_alphanovo_cache_scores_hdf_reference_annotation_not_lossy_saved_truth(tmp_path: Path):
    alphabet = bootstrap_metrics.Alphabet()
    unmodified = alphabet.encode("A", "", "")
    prediction_path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "truth": [alphabet.encode("A", "Carbamyl@Any_N-term", "0")],
            "peptide_prediction": [unmodified],
            "score": [0.9],
            "spec_idx": [43],
            "beam_rank": [0],
        }
    ).to_csv(prediction_path, index=False)
    target_hdf = tmp_path / "targets.hdf"
    _write_target_hdf(
        target_hdf,
        [("A", 114.0, 1)],
        [43],
        mods=["Carbamyl@Any_N-term"],
        mod_sites=["0"],
    )
    target_mgf = tmp_path / "targets.mgf"
    target_mgf.write_text("BEGIN IONS\nPEPMASS=114.0\nCHARGE=1+\nSEQ=A\nEND IONS\n")

    output = tmp_path / "cache.npz"
    bootstrap_metrics.build_cache(
        prediction_path,
        target_mgf,
        output,
        model="AlphaNovo",
        dataset="cell",
        species="species",
        model_kind="alphanovo",
        alphabet_contract=_write_default_alphabet_contract(tmp_path / "alphabet.json"),
        target_hdf=target_hdf,
    )

    arrays, metadata = bootstrap_metrics._load_cache(output)
    assert arrays["pep_match"].tolist() == [0]
    assert arrays["aa_target"].tolist() == [1]
    assert metadata["n_spectra"] == 1


def test_alphanovo_cache_reloads_hdf_annotations_from_mgf_subset_preparation(tmp_path: Path):
    alphabet = bootstrap_metrics.Alphabet()
    unmodified = alphabet.encode("A", "", "")
    prediction_path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "truth": [alphabet.encode("A", "Carbamyl@Any_N-term", "0")],
            "peptide_prediction": [unmodified],
            "score": [0.9],
            "spec_idx": [43],
            "beam_rank": [0],
        }
    ).to_csv(prediction_path, index=False)
    target_hdf = tmp_path / "targets.hdf"
    _write_target_hdf(
        target_hdf,
        [("A", 114.0, 1)],
        [43],
        mods=["Carbamyl@Any_N-term"],
        mod_sites=["0"],
    )
    target_mgf = tmp_path / "targets.mgf"
    target_mgf.write_text("BEGIN IONS\nPEPMASS=114.0\nCHARGE=1+\nSEQ=A\nEND IONS\n")
    mgf_subset = external_model_helpers.PreparedGroundTruth(
        sequence=["A"],
        mods=[""],
        mod_sites=[""],
        charge=bootstrap_metrics.torch.tensor([1], dtype=bootstrap_metrics.torch.int32),
        precursor_mz=bootstrap_metrics.torch.tensor([114.0]),
        source_row_excluded=bootstrap_metrics.torch.tensor([True, False]),
        retained_source_rows=bootstrap_metrics.torch.tensor([1]),
    )

    output = tmp_path / "cache.npz"
    bootstrap_metrics.build_cache(
        prediction_path,
        target_mgf,
        output,
        model="AlphaNovo",
        dataset="cell",
        species="species",
        model_kind="alphanovo",
        alphabet_contract=_write_default_alphabet_contract(tmp_path / "alphabet.json"),
        target_hdf=target_hdf,
        prepared=mgf_subset,
    )

    arrays, metadata = bootstrap_metrics._load_cache(output)
    assert arrays["pep_match"].tolist() == [0]
    assert arrays["aa_target"].tolist() == [1]
    assert metadata["n_spectra"] == 1


def test_alphanovo_cache_aligns_wrong_empty_and_unknown_predictions_to_hdf_ids(tmp_path: Path):
    alphabet = bootstrap_metrics.Alphabet()
    wrong = alphabet.encode("E", "", "")
    unknown = [alphabet.cls_idx, alphabet.unk_idx, alphabet.eos_idx]
    prediction_path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "truth": [alphabet.encode("A", "", "")] * 3,
            "peptide_prediction": [wrong, [], unknown],
            "score": [0.3, 0.1, 0.2],
            "spec_idx": [30, 20, 10],
            "beam_rank": [0, 0, 0],
        }
    ).to_csv(prediction_path, index=False)
    target_hdf = tmp_path / "targets.hdf"
    _write_target_hdf(target_hdf, [("A", 100.0, 1)] * 3, [20, 10, 30])
    target_mgf = tmp_path / "targets.mgf"
    target_mgf.write_text("BEGIN IONS\nPEPMASS=100.0\nCHARGE=1+\nSEQ=A\nEND IONS\n" * 3)

    output = tmp_path / "cache.npz"
    bootstrap_metrics.build_cache(
        prediction_path,
        target_mgf,
        output,
        model="AlphaNovo",
        dataset="cell",
        species="species",
        model_kind="alphanovo",
        alphabet_contract=_write_default_alphabet_contract(tmp_path / "alphabet.json"),
        target_hdf=target_hdf,
    )

    arrays, _metadata = bootstrap_metrics._load_cache(output)
    assert arrays["pep_match"].tolist() == [0, 0, 0]
    assert arrays["pred_nonempty"].tolist() == [0, 1, 1]
    assert arrays["aa_predicted"].tolist() == [0, 1, 1]
    assert arrays["confidence"].tolist() == pytest.approx([0.1, 0.2, 0.3])


def test_alphanovo_cache_rejects_prediction_subset_of_hdf_denominator(tmp_path: Path):
    alphabet = bootstrap_metrics.Alphabet()
    tokens = alphabet.encode("A", "", "")
    prediction_path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "truth": [tokens],
            "peptide_prediction": [tokens],
            "score": [0.9],
            "spec_idx": [10],
            "beam_rank": [0],
        }
    ).to_csv(prediction_path, index=False)
    target_hdf = tmp_path / "targets.hdf"
    _write_target_hdf(target_hdf, [("A", 100.0, 1), ("A", 100.0, 1)], [10, 20])
    target_mgf = tmp_path / "targets.mgf"
    target_mgf.write_text("BEGIN IONS\nPEPMASS=100.0\nCHARGE=1+\nSEQ=A\nEND IONS\n" * 2)

    with pytest.raises(ValueError, match="one best-beam prediction per HDF spectrum"):
        bootstrap_metrics.build_cache(
            prediction_path,
            target_mgf,
            tmp_path / "cache.npz",
            model="AlphaNovo",
            dataset="cell",
            species="species",
            model_kind="alphanovo",
            alphabet_contract=_write_default_alphabet_contract(tmp_path / "alphabet.json"),
            target_hdf=target_hdf,
        )


def test_registered_repaired_caches_share_hdf_rows_across_model_kinds(tmp_path: Path, repaired_reference_pair):
    paths = repaired_reference_pair
    cell = DatasetCell("cell", "set", paths["hdf"].parent, paths["mgf"].parent, reference_repair=paths["manifest"])
    reference = external_model_helpers.prepare_hdf_ground_truth(paths["hdf"])
    alphabet = bootstrap_metrics.Alphabet()
    alpha_dir = tmp_path / "predictions/AlphaNovo/cell/repaired"
    alpha_dir.mkdir(parents=True)
    with h5py.File(paths["hdf"], "r") as handle:
        spec_idx = handle["library/precursor_df/spec_idx"][:]
    pd.DataFrame(
        {
            "truth": [
                alphabet.encode(sequence, mods, sites)
                for sequence, mods, sites in zip(reference.sequence, reference.mods, reference.mod_sites, strict=True)
            ],
            "peptide_prediction": [alphabet.encode(sequence, "", "") for sequence in reference.sequence],
            "score": [0.9, 0.8, 0.7],
            "beam_rank": [0, 0, 0],
            "spec_idx": spec_idx,
        }
    ).to_csv(alpha_dir / "repaired_predictions.csv", index=False)
    competitor_dir = tmp_path / "predictions/Competitor/cell"
    competitor_dir.mkdir(parents=True)
    pd.DataFrame({"transformer_predictions": reference.sequence, "score": [0.9, 0.8, 0.7]}).to_csv(
        competitor_dir / "repaired.csv", index=False
    )
    contract = _write_default_alphabet_contract(tmp_path / "alphabet.json")
    models = [
        ModelSpec(
            "AlphaNovo",
            "alphanovo",
            1,
            "alphanovo",
            None,
            None,
            "ck",
            alphabet_contract_overrides=(("cell", str(contract)),),
        ),
        ModelSpec(
            "Competitor",
            "competitor",
            1,
            "csv",
            "instanovo",
            "env",
            "ck",
            prediction_column="transformer_predictions",
        ),
    ]
    caches = bootstrap_metrics.build_registered_cache_group(models, cell, tmp_path, "repaired")
    loaded = [bootstrap_metrics._load_cache(path) for path in caches]
    assert [arrays["pep_match"].tolist() for arrays, _ in loaded] == [[0, 0, 1], [0, 0, 1]]
    assert loaded[0][1]["target_row_sha256"] == loaded[1][1]["target_row_sha256"]
    assert [metadata["n_spectra"] for _, metadata in loaded] == [3, 3]


def test_registered_alphanovo_cache_requires_saved_alphabet_contract(tmp_path: Path):
    mgf_dir = tmp_path / "mgf"
    hdf_dir = tmp_path / "hdf"
    mgf_dir.mkdir()
    hdf_dir.mkdir()
    (mgf_dir / "Species-A.mgf").touch()
    (hdf_dir / "Species-A.hdf").touch()
    prediction_dir = tmp_path / "predictions" / "AlphaNovo" / "cell" / "Species-A"
    prediction_dir.mkdir(parents=True)
    (prediction_dir / "Species-A_predictions.csv").touch()
    model = ModelSpec("AlphaNovo", "alphanovo", 1, "alphanovo", None, None, "/model.ckpt")
    cell = DatasetCell("cell", "set", hdf_dir, mgf_dir)

    with pytest.raises(ValueError, match="saved alphabet contract"):
        bootstrap_metrics.build_registered_cache(model, cell, tmp_path, "species_a")


def test_registered_cache_group_reuses_one_ground_truth_parse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    mgf_dir = tmp_path / "mgf"
    hdf_dir = tmp_path / "hdf"
    mgf_dir.mkdir()
    hdf_dir.mkdir()
    (mgf_dir / "Species-A.mgf").touch()
    (hdf_dir / "Species-A.hdf").touch()
    cell = DatasetCell("cell", "set", hdf_dir, mgf_dir)
    models = [ModelSpec(name, "competitor", 1, "csv", "instanovo", "env", "ck") for name in ("A", "B")]
    prepared = object()
    parse_calls = []
    cache_calls = []
    monkeypatch.setattr(
        bootstrap_metrics,
        "prepare_ground_truth",
        lambda *args, **kwargs: parse_calls.append((args, kwargs)) or prepared,
    )
    monkeypatch.setattr(
        bootstrap_metrics,
        "build_registered_cache",
        lambda model, _cell, root, species, *, prepared: (
            cache_calls.append((model.name, species, prepared)) or root / f"{model.name}.npz"
        ),
    )

    outputs = bootstrap_metrics.build_registered_cache_group(models, cell, tmp_path, "species_a")

    assert len(parse_calls) == 1
    assert cache_calls == [("A", "species_a", prepared), ("B", "species_a", prepared)]
    assert outputs == [tmp_path / "A.npz", tmp_path / "B.npz"]


def test_target_rows_compare_mass_equivalent_tokens():
    alphabet = bootstrap_metrics.Alphabet()
    cls, eos = alphabet.tok_to_idx["<cls>"], alphabet.tok_to_idx["<eos>"]
    # Both acetyl terminal tokens carry the bare +42.0106 delta, so a prediction that spells the
    # N-terminal acetylation either way must canonicalise to one token. [Acetyl@K] is NOT the pair
    # to assert here: it is a composite token worth K + acetyl = 170.1055, a whole residue heavier.
    any_term = alphabet.tok_to_idx["[Acetyl@Any_N-term]"]
    protein_term = alphabet.tok_to_idx["[Acetyl@Protein_N-term]"]
    rows = bootstrap_metrics._token_rows(alphabet, [[cls, any_term, eos], [cls, protein_term, eos]])
    assert bootstrap_metrics._canonical_rows(alphabet, rows) == [[any_term], [any_term]]


def test_target_row_hash_is_independent_of_alphabet_token_ids():
    first = bootstrap_metrics.Alphabet(amino_acids=["A", "C"], modifications={}, smiles_equivalences={})
    second = bootstrap_metrics.Alphabet(amino_acids=["C", "A"], modifications={}, smiles_equivalences={})
    first_rows = bootstrap_metrics._token_rows(first, [first.encode("AC", "", "")])
    second_rows = bootstrap_metrics._token_rows(second, [second.encode("AC", "", "")])

    assert bootstrap_metrics._row_hash(first, first_rows) == bootstrap_metrics._row_hash(second, second_rows)
    default = bootstrap_metrics.Alphabet()
    any_term = [[default.tok_to_idx["[Acetyl@Any_N-term]"]]]
    protein_term = [[default.tok_to_idx["[Acetyl@Protein_N-term]"]]]
    assert bootstrap_metrics._row_hash(default, any_term) == bootstrap_metrics._row_hash(default, protein_term)
    custom_first = bootstrap_metrics.Alphabet(
        amino_acids=["A"],
        modifications={"[Acetyl@Any_N-term]": 42.0106, "[Acetyl@Protein_N-term]": 42.0106},
        smiles_equivalences={},
    )
    custom_second = bootstrap_metrics.Alphabet(
        amino_acids=["A"],
        modifications={"[Acetyl@Protein_N-term]": 42.0106, "[Acetyl@Any_N-term]": 42.0106},
        smiles_equivalences={},
    )
    first_mod = [[custom_first.tok_to_idx["[Acetyl@Any_N-term]"]]]
    second_mod = [[custom_second.tok_to_idx["[Acetyl@Protein_N-term]"]]]
    assert bootstrap_metrics._row_hash(custom_first, first_mod) == bootstrap_metrics._row_hash(
        custom_second,
        second_mod,
    )


def test_unknown_predictions_remain_emitted_and_cannot_match_a_shortened_peptide():
    alphabet = bootstrap_metrics.Alphabet()
    alanine = alphabet.tok_to_idx["A"]
    arrays = bootstrap_metrics._cache_arrays(
        [[alphabet.mask_idx, alphabet.unk_idx, alanine]], [[alanine]], None, alphabet, ("A",)
    )
    assert arrays["pred_nonempty"].tolist() == [1]
    assert arrays["pep_match"].tolist() == [0]


def test_cache_schema_change_invalidates_old_cache(tmp_path: Path):
    cache = _write_cache(tmp_path / "old.npz", "A")
    metadata_path = cache.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text())
    metadata.pop("cache_schema_version")
    metadata_path.write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match="cache metadata is missing.*cache_schema_version"):
        bootstrap_metrics._load_cache(cache)


@pytest.mark.parametrize("entrypoint", ["group", "pooled", "macro"])
@pytest.mark.parametrize(
    "alias", ["same-prefix", "directory", "archive", "metadata", "cross-extension", "hardlink", "raw-input"]
)
def test_bootstrap_rejects_source_output_overlap_without_writing(tmp_path: Path, entrypoint: str, alias: str):
    source_dir = tmp_path / "sources"
    source_dir.mkdir()
    cache = _write_cache(source_dir / "cache.npz", "A")
    other_cache = _write_cache(source_dir / "other.npz", "B")
    caches = [other_cache, cache]
    metadata = cache.with_suffix(".json")
    output_prefix = tmp_path / "out"
    if alias == "same-prefix":
        output_prefix = cache.with_suffix("")
    elif alias == "directory":
        alias_dir = tmp_path / "alias"
        alias_dir.symlink_to(source_dir, target_is_directory=True)
        output_prefix = alias_dir / "cache"
    elif alias == "archive":
        output_prefix.with_suffix(".npz").symlink_to(cache)
    elif alias == "metadata":
        output_prefix.with_suffix(".json").symlink_to(metadata)
    elif alias == "cross-extension":
        output_prefix.with_suffix(".csv").symlink_to(metadata)
    elif alias == "hardlink":
        output_prefix.with_suffix(".json").hardlink_to(metadata)
    else:
        output_prefix = cache.with_suffix(".predictions.csv")
    source_paths = [
        path
        for source in caches
        for path in (source, source.with_suffix(".json"), source.with_suffix(".predictions.csv"))
    ]
    source_bytes = {path: path.read_bytes() for path in source_paths}
    output_paths = [output_prefix.with_suffix(suffix) for suffix in (".csv", ".npz", ".json")]
    output_bytes = {path: path.read_bytes() if path.exists() else None for path in output_paths}

    runners = {
        "group": lambda: bootstrap_metrics.bootstrap_group(caches, output_prefix, num_replicates=4, seed=1),
        "pooled": lambda: bootstrap_metrics.bootstrap_pooled_group(
            caches, output_prefix, regime="pooled", species_order=["species"], num_replicates=4, seed=1
        ),
        "macro": lambda: bootstrap_metrics.bootstrap_macro_group(caches, output_prefix, replicates=4, seed=1),
    }
    with pytest.raises(ValueError, match="overlaps source artifact"):
        runners[entrypoint]()

    assert {path: path.read_bytes() for path in source_bytes} == source_bytes
    assert {path: path.read_bytes() if path.exists() else None for path in output_paths} == output_bytes


@pytest.mark.parametrize("output_member", ["archive", "metadata"])
def test_cache_writer_rejects_raw_input_overlap_without_writing(tmp_path: Path, output_member: str):
    cache = _write_cache(tmp_path / "cache.npz", "A")
    arrays, metadata = bootstrap_metrics._load_cache(cache)
    prediction = Path(metadata["prediction_path"])
    output = prediction if output_member == "archive" else tmp_path / "out.npz"
    if output_member == "metadata":
        output.with_suffix(".json").symlink_to(prediction)
    paths = [cache, cache.with_suffix(".json"), prediction, output, output.with_suffix(".json")]
    original = {path: path.read_bytes() if path.exists() else None for path in paths}

    with pytest.raises(ValueError, match="overlaps source artifact"):
        bootstrap_metrics._write_cache(output, arrays, metadata)

    assert {path: path.read_bytes() if path.exists() else None for path in paths} == original


def test_bootstrap_rejects_misaligned_caches(tmp_path: Path):
    first = _write_cache(tmp_path / "a.npz", "A", row_hash="a")
    second = _write_cache(tmp_path / "b.npz", "B", row_hash="b")
    with pytest.raises(ValueError, match="cache alignment"):
        bootstrap_metrics.bootstrap_group([first, second], tmp_path / "out", num_replicates=2, seed=1)


def test_bootstrap_outputs_round_trip_into_gallery_evidence(tmp_path: Path):
    caches = [_write_cache(tmp_path / "a.npz", "A"), _write_cache(tmp_path / "b.npz", "B")]
    summary = bootstrap_metrics.bootstrap_group(caches, tmp_path / "out", num_replicates=20, seed=42)
    assert (tmp_path / "out.csv").exists()
    assert (tmp_path / "out.npz").exists()
    assert (tmp_path / "out.json").exists()
    evidence = gallery_data.load_bootstrap_evidence([tmp_path / "out"])
    pd.testing.assert_frame_equal(evidence.direct, summary, check_dtype=False)


def _write_species_cache(path: Path, model: str, species: str, pep_match: list[int]) -> Path:
    """Write a cache whose every prediction is a one-residue peptide against a one-residue target."""
    matches = np.array(pep_match, dtype=np.int8)
    np.savez_compressed(
        path,
        pep_match=matches,
        pred_nonempty=np.ones(len(matches), dtype=np.int8),
        aa_matches=matches.astype(np.int16),
        aa_predicted=np.ones(len(matches), dtype=np.int16),
        aa_target=np.ones(len(matches), dtype=np.int16),
        backbone_id=np.array(["A" * (index + 1) for index in range(len(matches))]),
    )
    prediction_path = path.with_suffix(".predictions.csv")
    target_mgf = path.with_suffix(".targets.mgf")
    prediction_path.write_text(f"prediction-{model}-{species}\n")
    target_mgf.write_text(f"target-{species}\n")
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "cache_schema_version": bootstrap_metrics.CACHE_SCHEMA_VERSION,
                "backbone_identity": "source_reference_sequence_unmodified_I_to_L",
                "model_kind": "competitor",
                "model": model,
                "dataset": "cell",
                "species": species,
                "n_spectra": len(matches),
                "prediction_path": str(prediction_path.resolve()),
                "target_mgf_path": str(target_mgf.resolve()),
                "target_hdf_path": None,
                "reference_repair_path": None,
                "reference_repair_inputs": [],
                "alphabet_contract_path": None,
                "target_row_sha256": f"rows-{species}",
                "confidence_available": False,
            }
        )
    )
    return path


def test_pooled_bootstrap_weights_species_by_spectrum_count(tmp_path: Path):
    """Pooling concatenates spectra, so a large species outweighs a small one."""
    caches = [
        _write_species_cache(tmp_path / "small.npz", "A", "small", [1, 1]),
        _write_species_cache(tmp_path / "large.npz", "A", "large", [0, 0, 0, 0, 0, 0]),
    ]

    summary = bootstrap_metrics.bootstrap_pooled_group(
        caches,
        tmp_path / "pooled",
        regime="regime",
        species_order=["small", "large"],
        num_replicates=50,
        seed=3,
    )

    recall = summary[summary["metric"].eq("pep_recall")].iloc[0]
    assert recall["species"] == "regime"
    assert recall["n_spectra"] == 8
    # Spectrum-pooled 2/8, not the unweighted species mean of (1.0 + 0.0) / 2.
    assert recall["point"] == pytest.approx(0.25)
    assert recall["ci_low"] < recall["point"] < recall["ci_high"]
    assert set(summary["metric"]) == set(bootstrap_metrics.RACE_METRICS)
    provenance = json.loads((tmp_path / "pooled.json").read_text())
    assert provenance["pooled"] is True
    assert provenance["species_order"] == ["small", "large"]
    assert provenance["species_n_spectra"] == {"small": 2, "large": 6}


def test_pooled_bootstrap_accepts_different_confidence_availability_across_species(tmp_path: Path):
    caches = [
        _write_cache(tmp_path / "scored.npz", "A"),
        _write_species_cache(tmp_path / "unscored.npz", "A", "other", [1, 0]),
    ]

    summary = bootstrap_metrics.bootstrap_pooled_group(
        caches,
        tmp_path / "pooled",
        regime="regime",
        species_order=["species", "other"],
        num_replicates=4,
        seed=1,
    ).set_index("metric")

    assert summary["point"].to_dict() == pytest.approx(
        {"pep_recall": 3 / 5, "pep_precision": 3 / 5, "aa_recall": 4 / 7, "aa_precision": 4 / 7}
    )
    assert summary["n_spectra"].eq(5).all()


def test_pooled_bootstrap_rejects_non_rectangular_group(tmp_path: Path):
    caches = [
        _write_species_cache(tmp_path / "a_small.npz", "A", "small", [1, 0]),
        _write_species_cache(tmp_path / "a_large.npz", "A", "large", [1, 0, 1]),
        _write_species_cache(tmp_path / "b_small.npz", "B", "small", [0, 0]),
    ]
    with pytest.raises(ValueError, match="not rectangular"):
        bootstrap_metrics.bootstrap_pooled_group(
            caches,
            tmp_path / "pooled",
            regime="regime",
            species_order=["small", "large"],
            num_replicates=4,
            seed=1,
        )


def _replace_cache_arrays(path, **updates):
    with np.load(path) as archive:
        arrays = {name: archive[name] for name in archive.files}
    metadata = json.loads(path.with_suffix(".json").read_text())
    bootstrap_metrics._write_cache(path, {**arrays, **updates}, metadata)


def test_cluster_draws_preserve_replicates_and_balanced_sensitivity(tmp_path):
    paths = [_write_species_cache(tmp_path / f"{model}.npz", model, "s", [1] * 99 + [0]) for model in ("A", "B")]
    for path in paths:
        _replace_cache_arrays(path, backbone_id=np.array(["A"] * 99 + ["C"]))
    summary = bootstrap_metrics.bootstrap_group(paths, tmp_path / "cluster", num_replicates=512, seed=5)
    recall = summary.query("model == 'A' and metric == 'pep_recall'").iloc[0]
    assert recall["point"] == pytest.approx(0.99)
    assert recall["point_backbone_balanced"] == pytest.approx(0.5)
    assert (recall["ci_low"], recall["ci_high"]) == (0, 1)
    with np.load(tmp_path / "cluster.npz") as archive:
        np.testing.assert_array_equal(archive["A__pep_recall"], archive["B__pep_recall"])
        assert set(archive["A__pep_recall"]) <= {0, 0.99, 1}


def test_macro_shared_backbones_preserve_cross_stratum_covariance(tmp_path):
    paths = [
        _write_species_cache(tmp_path / f"{model}_{stratum}.npz", model, stratum, [1, 0] if model == "A" else [0, 1])
        for model in ("A", "B")
        for stratum in ("x", "y")
    ]
    # Both strata have the same ordered reference backbones and outcomes.
    macro = bootstrap_metrics.bootstrap_macro_group(paths, tmp_path / "macro", replicates=512, seed=9)
    bootstrap_metrics.bootstrap_group(paths[:1], tmp_path / "single", num_replicates=512, seed=9)
    with np.load(tmp_path / "macro.npz") as joint, np.load(tmp_path / "single.npz") as single:
        np.testing.assert_array_equal(joint["A__pep_recall"], single["A__pep_recall"])
        np.testing.assert_allclose(joint["A__pep_recall"] + joint["B__pep_recall"], 1)
        # Independent stratum draws would yield 0.25 and 0.75 with nonzero probability.
        assert set(joint["A__pep_recall"]) == {0, 0.5, 1}
    assert macro["n_backbones"].eq(2).all()
    assert macro["point"].eq(0.5).all()


def test_macro_rejects_inconsistent_model_cohorts(tmp_path):
    paths = [
        _write_species_cache(tmp_path / f"{model}_{stratum}.npz", model, stratum, [1, 0])
        for model, stratum in (("A", "x"), ("A", "y"), ("B", "x"))
    ]
    with pytest.raises(ValueError, match="model cohorts differ"):
        bootstrap_metrics.bootstrap_macro_group(paths, tmp_path / "macro", replicates=16)


def test_degenerate_boundary_cache_does_not_report_certain_bounds(tmp_path):
    path = _write_species_cache(tmp_path / "boundary.npz", "A", "s", [1] * 7)
    summary = bootstrap_metrics.bootstrap_group([path], tmp_path / "out", num_replicates=64, seed=1)
    assert summary["point"].eq(1).all()
    assert summary["interval_status"].eq("degenerate").all()
    assert summary[["ci_low", "ci_high"]].isna().all().all()
    bootstrap_metrics.validate_outputs(tmp_path / "out")


def test_publication_rejects_source_metrics_that_no_longer_reconcile(tmp_path):
    path = _write_cache(tmp_path / "a.npz", "A")
    bootstrap_metrics.bootstrap_group([path], tmp_path / "out", num_replicates=16, seed=1)
    _replace_cache_arrays(path, pep_match=np.array([0, 0, 1], dtype=np.int8))
    with pytest.raises(ValueError, match="does not reconcile"):
        bootstrap_metrics.validate_outputs(tmp_path / "out")


def test_bootstrap_rejects_summary_point_drift(tmp_path):
    path = _write_cache(tmp_path / "a.npz", "A")
    bootstrap_metrics.bootstrap_group([path], tmp_path / "out", num_replicates=16, seed=1)
    frame = pd.read_csv(tmp_path / "out.csv")
    frame.loc[frame["metric"].eq("pep_recall"), "point"] = 0.123
    frame.to_csv(tmp_path / "out.csv", index=False)
    with pytest.raises(ValueError, match="does not reconcile"):
        bootstrap_metrics.validate_outputs(tmp_path / "out")


def test_partial_macro_support_is_not_conditioned_on_observed_strata(tmp_path):
    paths = [_write_species_cache(tmp_path / f"{stratum}.npz", "A", stratum, [1, 0]) for stratum in ("x", "y")]
    _replace_cache_arrays(paths[1], backbone_id=np.array(["C", "D"]))
    summary = bootstrap_metrics.bootstrap_macro_group(paths, tmp_path / "macro", replicates=256, seed=2)
    assert summary["point"].eq(0.5).all()
    assert summary["interval_status"].eq("incomplete_support").all()
    assert summary[["ci_low", "ci_high"]].isna().all().all()
    with np.load(tmp_path / "macro.npz") as archive:
        assert np.isnan(archive["A__pep_recall"]).any()
        assert np.isfinite(archive["A__pep_recall"]).any()


def test_zero_width_percentiles_do_not_claim_certainty_from_rare_tail_draws():
    low, high, status = bootstrap_metrics._interval(np.r_[np.zeros(99), 1.0], 0.001, 100)
    assert status == "degenerate"
    assert np.isnan(low)
    assert np.isnan(high)


def test_il_equivalent_reference_rows_are_one_independent_backbone():
    alphabet = bootstrap_metrics.Alphabet()
    isoleucine, leucine, alanine = (alphabet.tok_to_idx[letter] for letter in "ILA")
    arrays = bootstrap_metrics._cache_arrays(
        [[isoleucine], [alanine]], [[isoleucine], [leucine]], None, alphabet, ("L", "L")
    )
    summary, _, _ = bootstrap_metrics._bootstrap_replicates(
        {"A": (arrays, {})},
        dataset="cell",
        species="s",
        n_spectra=2,
        num_replicates=64,
        seed=1,
        chunk_size=32,
    )
    recall = summary.loc[summary["metric"].eq("pep_recall")].iloc[0]
    assert recall["point"] == 0.5
    assert recall["n_backbones"] == 1
    assert recall["interval_status"] == "insufficient_units"
    assert np.isnan(recall["ci_low"])
    assert np.isnan(recall["ci_high"])


@pytest.fixture
def source_backbone_references(tmp_path):
    sequences = ["NAA", "NAA", "DAA", "QAA", "QAA", "EAA", "IAA", "LAA"]
    mods = ["Deamidated@N", "", "", "Deamidated@Q", "", "", "", ""]
    sites = ["1" if annotation else "" for annotation in mods]
    hdf = tmp_path / "references.hdf"
    _write_target_hdf(
        hdf, [(sequence, 500.0, 2) for sequence in sequences], list(range(len(sequences))), mods=mods, mod_sites=sites
    )
    prepared = external_model_helpers.prepare_hdf_ground_truth(hdf)
    loaded = bootstrap_metrics.LoadedPredictions(
        sequences=["NAA", "AAA", "DAA", "QAA", "AAA", "EAA", "IAA", "AAA"],
        mods=mods,
        mod_sites=sites,
        confidence=bootstrap_metrics.torch.full((len(sequences),), 0.9),
        index_addressed=True,
    )
    return hdf, prepared, loaded


@pytest.mark.parametrize("model_kind", ["alphanovo", "competitor"])
def test_original_source_backbones_survive_psm_cache_and_paired_statistics(
    tmp_path, monkeypatch, source_backbone_references, model_kind
):
    hdf, prepared, loaded = source_backbone_references
    prediction = tmp_path / "predictions.csv"
    mgf = tmp_path / "references.mgf"
    mgf.write_text("unused: prepared HDF annotations supply the aligned source references\n")
    contract = _write_default_alphabet_contract(tmp_path / "alphabet.json")
    alphabet = bootstrap_metrics.Alphabet()
    token_rows = [
        alphabet.encode(*values) for values in zip(loaded.sequences, loaded.mods, loaded.mod_sites, strict=True)
    ]
    pd.DataFrame(
        {"peptide_prediction": token_rows, "spec_idx": range(len(token_rows)), "beam_rank": 0, "score": 0.9}
    ).to_csv(prediction, index=False)
    monkeypatch.setattr(bootstrap_metrics, "_competitor_loader", lambda *_args: lambda _path: loaded)
    if model_kind == "alphanovo":
        pair = bootstrap_metrics.prepare_alphanovo_pair(prediction, hdf, alphabet, prepared)
    else:
        pair = external_model_helpers.prepare_file_pair(
            str(prediction), str(mgf), lambda _path: loaded, prepared=prepared
        )
    expected = ("NAA", "NAA", "DAA", "QAA", "QAA", "EAA", "LAA", "LAA")
    assert pair.backbone_ids == expected
    target_rows = bootstrap_metrics._token_rows(pair.alphabet, pair.targets)
    assert target_rows[0] == target_rows[2]
    assert target_rows[3] == target_rows[5]
    assert pair.alphabet.get_residue_masses(target_rows[6]) == pair.alphabet.get_residue_masses(target_rows[7])
    exported = pd.DataFrame(
        external_model_helpers.psm_rows(
            "s", pair.predictions, pair.targets, pair.confidence, pair.alphabet, pair.backbone_ids
        )
    )
    assert exported["backbone_id"].tolist() == list(expected)
    psm_dir = tmp_path / "psm"
    psm_dir.mkdir()
    paths = []
    for model in ("A", "B"):
        exported.to_csv(psm_dir / f"{model}_ptm.csv", index=False)
        cache = tmp_path / f"{model}.npz"
        bootstrap_metrics.build_cache(
            prediction,
            mgf,
            cache,
            model=model,
            dataset="ptm",
            species="s",
            model_kind=model_kind,
            score_sub="instanovo" if model_kind == "competitor" else None,
            alphabet_contract=contract if model_kind == "alphanovo" else None,
            target_hdf=hdf,
            prepared=prepared,
        )
        arrays, metadata = bootstrap_metrics._load_cache(cache)
        assert arrays["backbone_id"].tolist() == list(expected)
        assert arrays["pep_match"].tolist() == [1, 0, 1, 1, 0, 1, 1, 0]
        assert metadata["backbone_identity"] == "source_reference_sequence_unmodified_I_to_L"
        paths.append(cache)
    summary = bootstrap_metrics.bootstrap_group(paths, tmp_path / "paired", num_replicates=64, seed=11)
    recall = summary.query("metric == 'pep_recall'")
    assert recall["n_backbones"].eq(5).all()
    np.testing.assert_allclose(recall["point"], 5 / 8)
    np.testing.assert_allclose(recall["point_backbone_balanced"], 0.7)
    with np.load(tmp_path / "paired.npz") as replicates:
        np.testing.assert_array_equal(replicates["A__pep_recall"], replicates["B__pep_recall"])
    groups, _ = ptm_holdout_bootstrap._load_groups(psm_dir, "ptm")
    psm_summary = ptm_holdout_bootstrap._bootstrap_groups(groups, 64, np.random.default_rng(11), "backbone")
    assert psm_summary["n_backbones"].eq(5).all()
    np.testing.assert_allclose(psm_summary["pep_recall"], 5 / 8)
    np.testing.assert_allclose(psm_summary["pep_recall_backbone_balanced"], 0.7)


def test_token_derived_cache_generation_is_rejected(tmp_path):
    path = _write_cache(tmp_path / "old.npz", "A")
    metadata = json.loads(path.with_suffix(".json").read_text())
    metadata["cache_schema_version"] = 9
    metadata["backbone_identity"] = "aligned_reference_unmodified_I_to_L"
    path.with_suffix(".json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="cache schema version 9"):
        bootstrap_metrics._load_cache(path)
