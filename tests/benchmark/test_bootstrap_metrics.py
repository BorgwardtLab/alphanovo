import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from experiments.benchmark import bootstrap_metrics, gallery_data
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
    )
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "cache_schema_version": bootstrap_metrics.CACHE_SCHEMA_VERSION,
                "model": model,
                "dataset": "cell",
                "species": "species",
                "n_spectra": 3,
                "prediction_sha256": f"prediction-{model}",
                "target_sha256": "target",
                "target_row_sha256": row_hash,
                "cache_npz_sha256": bootstrap_metrics._sha256(path),
                "confidence_available": True,
            }
        )
    )
    return path


def _write_target_hdf(
    path: Path,
    rows: list[tuple[str, float, int]],
    spec_idx: list[int],
) -> None:
    assert len(spec_idx) == len(rows)
    with h5py.File(path, "w") as handle:
        precursor = handle.create_group("library/precursor_df")
        precursor.create_dataset("sequence", data=np.asarray([row[0].encode() for row in rows]))
        precursor.create_dataset("mods", data=np.asarray([b""] * len(rows)))
        precursor.create_dataset("mod_sites", data=np.asarray([b""] * len(rows)))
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

    assert len(summary) == 10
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
        tmp_path / "negative",
        num_replicates=20,
        seed=42,
    ).set_index("metric")

    assert summary.loc["pep_recall", "point"] == pytest.approx(2 / 3)
    assert summary.loc["pep_precision", "point"] == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    ("matches", "confidence", "weights", "fdr", "expected"),
    [
        pytest.param([1, 0, 1, 1], [4.0, 3.0, 2.0, 1.0], [1, 1, 1, 1], 0.25, 0.75, id="recovery"),
        pytest.param([1, 0], [1.0, 1.0], [1, 1], 0.25, 0.0, id="confidence-tie"),
        pytest.param([1, 0, 1], [0.9, 0.8, 0.7], [2, 1, 1], 0.25, 0.75, id="weighted-rows"),
        pytest.param([1, 1], [np.nan, 0.9], [2, 0], 0.05, 0.0, id="empty-valid-ranking"),
    ],
)
def test_bootstrap_fdr_recall_uses_direct_selector(
    matches: list[int],
    confidence: list[float],
    weights: list[int],
    fdr: float,
    expected: float,
):
    arrays = {
        "pep_match": np.asarray(matches, dtype=np.int8),
        "confidence": np.asarray(confidence, dtype=np.float64),
    }

    recall = bootstrap_metrics._fdr_recall(arrays, np.asarray(weights, dtype=np.int64), fdr=fdr)

    assert recall == pytest.approx(expected)


def test_bootstrap_fdr_point_and_replicates_match_direct_selector(tmp_path: Path):
    confidence = np.array([0.9, 0.8, 0.7])
    cache = _write_cache(tmp_path / "fdr.npz", "A", confidence=confidence)
    seed = 12
    num_replicates = 4

    summary = bootstrap_metrics.bootstrap_group(
        [cache],
        tmp_path / "fdr",
        num_replicates=num_replicates,
        seed=seed,
    ).set_index("metric")
    draws = np.concatenate(list(bootstrap_metrics._weight_chunks(3, num_replicates, seed, 32)))
    matches = np.array([1, 0, 1], dtype=np.int8)
    expected_point, _ = bootstrap_metrics.recall_at_fdr(matches, confidence, denominator=3)
    expected_replicates = np.array(
        [
            bootstrap_metrics.recall_at_fdr(
                matches,
                confidence,
                weights=weights,
                denominator=float(weights.sum()),
            )[0]
            for weights in draws
        ]
    )

    assert summary.loc["fdr_recall", "point"] == pytest.approx(expected_point)
    with np.load(tmp_path / "fdr.npz") as archive:
        assert archive["A__fdr_recall"] == pytest.approx(expected_replicates)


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
                "schema_version": 1,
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

    _arrays, metadata = bootstrap_metrics._load_cache(output)
    assert metadata["alphabet_contract_sha256"] == bootstrap_metrics._sha256(contract)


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


def test_registered_cache_resolves_prediction_mgf_and_alphabet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    mgf = mgf_dir / "Species-A.mgf"
    mgf.touch()
    hdf_dir = tmp_path / "hdf"
    hdf_dir.mkdir()
    hdf = hdf_dir / "Species-A.hdf"
    hdf.touch()
    prediction_dir = tmp_path / "predictions" / "AlphaNovo" / "cell" / "Species-A"
    prediction_dir.mkdir(parents=True)
    prediction = prediction_dir / "Species-A_predictions.csv"
    prediction.touch()
    model = ModelSpec(
        name="AlphaNovo",
        kind="alphanovo",
        tier=1,
        output_format="alphanovo",
        score_sub=None,
        env=None,
        checkpoint="/model.ckpt",
        alphabet_contract_overrides=(("cell", "/alphabet.json"),),
    )
    cell = DatasetCell("cell", "set", None, mgf_dir)
    calls = []
    monkeypatch.setattr(bootstrap_metrics, "build_cache", lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr(bootstrap_metrics, "hdf_keeps_all_spectra", lambda _cell: False)
    cell = DatasetCell("cell", "set", hdf_dir, mgf_dir)
    output = bootstrap_metrics.build_registered_cache(model, cell, tmp_path, "species_a")

    assert output == tmp_path / "bootstrap/cache/model_stats/AlphaNovo/cell/species_a.npz"
    assert calls == [
        (
            (prediction, mgf, output),
            {
                "model": "AlphaNovo",
                "dataset": "cell",
                "species": "species_a",
                "model_kind": "alphanovo",
                "score_sub": None,
                "prediction_column": None,
                "accept_malformed_pyroglu": False,
                "alphabet_contract": Path("/alphabet.json"),
                "target_hdf": hdf,
                "prepared": None,
            },
        )
    ]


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
    monkeypatch.setattr(bootstrap_metrics, "hdf_keeps_all_spectra", lambda _cell: False)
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


def test_token_rows_exclude_every_metric_special_token():
    alphabet = bootstrap_metrics.Alphabet()
    alanine = alphabet.tok_to_idx["A"]
    rows = bootstrap_metrics._token_rows(
        alphabet,
        [[alphabet.mask_idx, alphabet.unk_idx, alanine]],
    )

    assert rows == [[alanine]]


def test_cache_schema_change_invalidates_old_cache(tmp_path: Path):
    cache = _write_cache(tmp_path / "old.npz", "A")
    metadata_path = cache.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text())
    metadata.pop("cache_schema_version")
    metadata_path.write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match="cache metadata is missing.*cache_schema_version"):
        bootstrap_metrics._load_cache(cache)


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


def test_bootstrap_outputs_reject_mixed_generation(tmp_path: Path):
    cache = _write_cache(tmp_path / "a.npz", "A")
    bootstrap_metrics.bootstrap_group([cache], tmp_path / "out", num_replicates=4, seed=7)
    (tmp_path / "out.csv").write_text((tmp_path / "out.csv").read_text() + "\n")

    with pytest.raises(ValueError, match="CSV digest"):
        bootstrap_metrics.validate_outputs(tmp_path / "out")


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
    )
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "cache_schema_version": bootstrap_metrics.CACHE_SCHEMA_VERSION,
                "model": model,
                "dataset": "cell",
                "species": species,
                "n_spectra": len(matches),
                "prediction_sha256": f"prediction-{model}-{species}",
                "target_sha256": f"target-{species}",
                "target_row_sha256": f"rows-{species}",
                "cache_npz_sha256": bootstrap_metrics._sha256(path),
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
    # No model carries confidence, so recall at FDR is absent rather than invented.
    assert set(summary["metric"]) == set(bootstrap_metrics.RACE_METRICS) - {"fdr_recall"}
    provenance = json.loads((tmp_path / "pooled.json").read_text())
    assert provenance["pooled"] is True
    assert provenance["species_order"] == ["small", "large"]
    assert provenance["species_n_spectra"] == {"small": 2, "large": 6}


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
