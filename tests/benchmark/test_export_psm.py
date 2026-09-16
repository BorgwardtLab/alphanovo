import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from alphanovo.tokenizers.tokenizers import Alphabet
from experiments.benchmark import export_psm
from experiments.benchmark.registry import DatasetCell, ModelSpec


def _model() -> ModelSpec:
    return ModelSpec(
        name="Model",
        kind="competitor",
        tier=1,
        output_format="csv",
        score_sub="model",
        env=None,
        checkpoint=None,
    )


def _cell(tmp_path: Path) -> DatasetCell:
    return DatasetCell(key="cell", species_set="set", hdf_dir=None, mgf_dir=tmp_path / "mgf")


def _patch_main_inputs(monkeypatch, tmp_path: Path) -> None:
    model = _model()
    cell = _cell(tmp_path)
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    pd.DataFrame({"sequence": ["PEPTIDE"]}).to_csv(predictions / "Model.csv", index=False)
    monkeypatch.setattr(export_psm, "load_models", lambda _path: {model.name: model})
    monkeypatch.setattr(export_psm, "load_datasets", lambda _path: {cell.key: cell})
    monkeypatch.setattr(export_psm, "bench_root", lambda _runtag: tmp_path)
    monkeypatch.setattr(export_psm, "prediction_dir", lambda *_args: predictions)


def _tokens(alphabet: Alphabet, sequence: str, mods: str = "", mod_sites: str = "") -> list[int]:
    return alphabet.encode(sequence, mods, mod_sites)


def _write_hdf(
    path: Path,
    sequences: list[str],
    spec_idx: list[int],
    *,
    mods: list[str] | None = None,
    mod_sites: list[str] | None = None,
) -> None:
    mods = [""] * len(sequences) if mods is None else mods
    mod_sites = [""] * len(sequences) if mod_sites is None else mod_sites
    assert len(sequences) == len(spec_idx)
    assert len(sequences) == len(mods)
    assert len(sequences) == len(mod_sites)
    with h5py.File(path, "w") as handle:
        precursor = handle.create_group("library/precursor_df")
        precursor.create_dataset("sequence", data=np.asarray([value.encode() for value in sequences]))
        precursor.create_dataset("mods", data=np.asarray([value.encode() for value in mods]))
        precursor.create_dataset("mod_sites", data=np.asarray([value.encode() for value in mod_sites]))
        precursor.create_dataset("precursor_mz", data=np.asarray([100.0] * len(sequences)))
        precursor.create_dataset("charge", data=np.asarray([1] * len(sequences)))
        precursor.create_dataset("spec_idx", data=np.asarray(spec_idx))


def test_export_alphanovo_uses_headline_mass_matching_semantics(tmp_path):
    alphabet = Alphabet()
    oxidized_m = _tokens(alphabet, "M", "Oxidation@M", "1")
    rows = [
        (_tokens(alphabet, "PEPTIDE"), _tokens(alphabet, "PEPTIDE"), True),
        (_tokens(alphabet, "IL"), _tokens(alphabet, "LI"), True),
        (_tokens(alphabet, "Q"), _tokens(alphabet, "K"), True),
        (oxidized_m, oxidized_m, True),
        (oxidized_m, _tokens(alphabet, "M"), False),
        (_tokens(alphabet, "PEPTIDE"), [], False),
    ]
    species_dir = tmp_path / "predictions" / "Species-A"
    species_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "truth": [truth for truth, _prediction, _expected in rows],
            "peptide_prediction": [prediction for _truth, prediction, _expected in rows],
            "score": [0.9] * len(rows),
            "spec_idx": list(range(len(rows))),
            "beam_rank": [0] * len(rows),
        }
    ).to_csv(species_dir / "Species-A_predictions.csv", index=False)
    hdf_dir = tmp_path / "hdf"
    hdf_dir.mkdir()
    annotations = [alphabet.tokens_to_mod_annotations(truth) for truth, _prediction, _expected in rows]
    _write_hdf(
        hdf_dir / "Species-A.hdf",
        [row[0] for row in annotations],
        list(range(len(rows))),
        mods=[row[1] for row in annotations],
        mod_sites=[row[2] for row in annotations],
    )

    output = tmp_path / "psm.csv"
    export_psm.export_alphanovo(species_dir.parent, hdf_dir, output, alphabet)

    exported = pd.read_csv(output)
    assert exported["species"].tolist() == ["species_a"] * len(rows)
    assert exported["is_correct"].tolist() == [expected for _truth, _prediction, expected in rows]


def test_export_alphanovo_uses_checkpoint_alphabet_for_token_ids(tmp_path):
    modifications = {f"[Custom{i}@Any_N-term]": float(i) for i in range(100)}
    alphabet = Alphabet(amino_acids=["A"], modifications=modifications, smiles_equivalences={})
    sequence = [
        alphabet.cls_idx,
        alphabet.tok_to_idx["[Custom99@Any_N-term]"],
        alphabet.tok_to_idx["A"],
        alphabet.eos_idx,
    ]
    species_dir = tmp_path / "predictions" / "Species-A"
    species_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "truth": [alphabet.encode("A", "MassShift:+99.000000@Any_N-term", "0")],
            "peptide_prediction": [sequence],
            "score": [0.9],
            "spec_idx": [0],
            "beam_rank": [0],
        }
    ).to_csv(species_dir / "Species-A_predictions.csv", index=False)
    hdf_dir = tmp_path / "hdf"
    hdf_dir.mkdir()
    _write_hdf(
        hdf_dir / "Species-A.hdf",
        ["A"],
        [0],
        mods=["MassShift:+99.000000@Any_N-term"],
        mod_sites=["0"],
    )

    output = tmp_path / "psm.csv"
    export_psm.export_alphanovo(species_dir.parent, hdf_dir, output, alphabet)

    exported = pd.read_csv(output)
    assert exported["is_correct"].tolist() == [True]


def test_export_alphanovo_uses_hdf_references_and_hdf_row_order(tmp_path):
    alphabet = Alphabet()
    species_dir = tmp_path / "predictions" / "Species-A"
    species_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "truth": [_tokens(alphabet, "A"), _tokens(alphabet, "A", "Carbamyl@Any_N-term", "0")],
            "peptide_prediction": [_tokens(alphabet, "D"), _tokens(alphabet, "A")],
            "score": [0.2, 0.9],
            "spec_idx": [10, 43],
            "beam_rank": [0, 0],
        }
    ).to_csv(species_dir / "Species-A_predictions.csv", index=False)
    hdf_dir = tmp_path / "hdf"
    hdf_dir.mkdir()
    _write_hdf(
        hdf_dir / "Species-A.hdf",
        ["A", "A"],
        [43, 10],
        mods=["Carbamyl@Any_N-term", ""],
        mod_sites=["0", ""],
    )

    output = tmp_path / "psm.csv"
    export_psm.export_alphanovo(species_dir.parent, hdf_dir, output, alphabet)

    exported = pd.read_csv(output)
    assert exported["species"].tolist() == ["species_a", "species_a"]
    assert exported["is_correct"].tolist() == [False, False]
    assert exported["score"].tolist() == pytest.approx([0.9, 0.2])


def test_alphanovo_psm_export_requires_saved_alphabet_contract(tmp_path):
    model = ModelSpec("AlphaNovo", "alphanovo", 1, "alphanovo", None, None, "/model.ckpt")
    cell = DatasetCell("cell", "set", tmp_path / "hdf", tmp_path / "mgf")
    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir()

    with pytest.raises(ValueError, match="saved alphabet contract"):
        export_psm.psm_inputs(model, cell, pred_dir)


def test_main_writes_unsweepable_status_when_competitor_has_no_confidence(monkeypatch, tmp_path):
    _patch_main_inputs(monkeypatch, tmp_path)
    monkeypatch.setattr(export_psm, "export_competitor", lambda *_args: "unsweepable")
    stale_csv = export_psm.psm_path(tmp_path, "Model", "cell")
    export_psm._write_psm(
        pd.DataFrame({"species": ["species_a"], "is_correct": [True], "score": [0.9]}),
        stale_csv,
    )

    export_psm.main("Model", "cell")
    status_path = export_psm.psm_status_path(tmp_path, "Model", "cell")

    status = json.loads(status_path.read_text())
    assert status["status"] == "unsweepable"
    assert status["model"] == "Model"
    assert status["cell"] == "cell"
    assert status["detail"] == "no peptide-level confidence"
    assert status["artifact"] is None
    assert status["inputs"]["scoring_inputs"]["prediction_files"][0]["sha256"]
    assert export_psm.psm_artifact_status(tmp_path, _model(), _cell(tmp_path), tmp_path / "predictions")[0]
    assert not list(status_path.parent.glob("*.tmp"))
    assert not stale_csv.exists()


def test_main_writes_observed_status_after_successful_export(monkeypatch, tmp_path):
    _patch_main_inputs(monkeypatch, tmp_path)

    def export(_model, _cell, _pred_dir, out_csv):
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"species": ["species_a"], "is_correct": [True], "score": [0.9]}).to_csv(out_csv, index=False)
        return "observed"

    monkeypatch.setattr(export_psm, "export_competitor", export)

    export_psm.main("Model", "cell")
    status_path = export_psm.psm_status_path(tmp_path, "Model", "cell")

    status = json.loads(status_path.read_text())
    assert status["status"] == "observed"
    assert status["model"] == "Model"
    assert status["cell"] == "cell"
    assert status["detail"] == "per-PSM confidence export written"
    assert status["artifact"]["sha256"]
    assert export_psm.psm_artifact_status(tmp_path, _model(), _cell(tmp_path), tmp_path / "predictions")[0]
    assert not list(status_path.parent.glob("*.tmp"))


def test_main_publishes_correctness_only_table_when_competitor_has_no_confidence(monkeypatch, tmp_path):
    """A model with no peptide confidence still publishes the rows an interval needs.

    It cannot be swept to an FDR threshold, so it carries no PR curve, but ``emitted`` names
    the precision denominator per spectrum. Without this the model is drawn as a bare point
    beside models with whiskers, which reads as a precise estimate rather than an absent one.
    """
    _patch_main_inputs(monkeypatch, tmp_path)

    def export(_model, _cell, _pred_dir, out_csv):
        export_psm._write_psm(
            pd.DataFrame(
                {"species": ["species_a", "species_a"], "is_correct": [True, False], "emitted": [True, False]}
            ),
            out_csv,
            export_psm.PSM_CORRECTNESS_COLS,
        )
        return "correctness_only"

    monkeypatch.setattr(export_psm, "export_competitor", export)
    export_psm.main("Model", "cell")

    out_csv = export_psm.psm_path(tmp_path, "Model", "cell")
    status = json.loads(export_psm.psm_status_path(tmp_path, "Model", "cell").read_text())
    assert status["status"] == "correctness_only"
    assert status["artifact"]["sha256"]
    assert list(pd.read_csv(out_csv).columns) == export_psm.PSM_CORRECTNESS_COLS
    # The provenance gate must accept the artifact, or every downstream reader rejects it.
    assert export_psm.psm_artifact_status(tmp_path, _model(), _cell(tmp_path), tmp_path / "predictions")[0]


def test_unsweepable_status_still_forbids_an_artifact(monkeypatch, tmp_path):
    """``unsweepable`` keeps meaning "nothing was published"; only the new status may publish."""
    _patch_main_inputs(monkeypatch, tmp_path)
    monkeypatch.setattr(export_psm, "export_competitor", lambda *_args: "unsweepable")
    export_psm.main("Model", "cell")

    model, cell = _model(), _cell(tmp_path)
    inputs = export_psm.psm_inputs(model, cell, tmp_path / "predictions")
    out_csv = export_psm.psm_path(tmp_path, "Model", "cell")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_csv.write_text("species,is_correct,emitted\nspecies_a,True,True\n")
    export_psm._write_status(tmp_path, model, cell, "unsweepable", "no peptide-level confidence", inputs, None)

    valid, reason = export_psm.psm_artifact_status(tmp_path, model, cell, tmp_path / "predictions")
    assert not valid
    assert "unsweepable status has a PSM artifact" in reason


def test_main_regenerates_when_prediction_bytes_change(monkeypatch, tmp_path):
    _patch_main_inputs(monkeypatch, tmp_path)
    calls = []

    def export(_model, _cell, _pred_dir, out_csv):
        calls.append(True)
        export_psm._write_psm(
            pd.DataFrame({"species": ["species_a"], "is_correct": [True], "score": [len(calls)]}),
            out_csv,
        )
        return "observed"

    monkeypatch.setattr(export_psm, "export_competitor", export)
    export_psm.main("Model", "cell")
    status_path = export_psm.psm_status_path(tmp_path, "Model", "cell")
    first = json.loads(status_path.read_text())

    (tmp_path / "predictions" / "Model.csv").write_text("sequence\nCHANGED\n")
    valid, reason = export_psm.psm_artifact_status(
        tmp_path,
        _model(),
        _cell(tmp_path),
        tmp_path / "predictions",
    )
    assert not valid
    assert "stale input provenance" in reason
    export_psm.main("Model", "cell")
    second = json.loads(status_path.read_text())

    assert len(calls) == 2
    assert first["inputs"] != second["inputs"]
    assert pd.read_csv(export_psm.psm_path(tmp_path, "Model", "cell"))["score"].tolist() == [2]


def test_failed_rerun_removes_observed_status(monkeypatch, tmp_path):
    _patch_main_inputs(monkeypatch, tmp_path)

    def export(_model, _cell, _pred_dir, out_csv):
        export_psm._write_psm(
            pd.DataFrame({"species": ["species_a"], "is_correct": [True], "score": [0.9]}),
            out_csv,
        )
        return "observed"

    monkeypatch.setattr(export_psm, "export_competitor", export)
    export_psm.main("Model", "cell")
    status_path = export_psm.psm_status_path(tmp_path, "Model", "cell")
    assert status_path.exists()

    def fail_export(*_args):
        raise RuntimeError("failed")

    monkeypatch.setattr(export_psm, "export_competitor", fail_export)
    with pytest.raises(RuntimeError, match="failed"):
        export_psm.main("Model", "cell")

    assert not status_path.exists()
    assert export_psm.psm_path(tmp_path, "Model", "cell").exists()


def test_alphabet_contract_byte_change_invalidates_provenance(tmp_path):
    contract_path = tmp_path / "alphabet.json"
    alphabet = Alphabet(amino_acids=["A"], modifications={}, smiles_equivalences={})
    contract_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "amino_acids": ["A"],
                "modifications": {},
                "smiles_equivalences": {},
                "tokens": alphabet.tokens,
            }
        )
    )
    model = ModelSpec(
        name="AlphaNovo",
        kind="alphanovo",
        tier=1,
        output_format="alphanovo",
        score_sub=None,
        env=None,
        checkpoint=None,
        alphabet_contract_overrides=(("cell", str(contract_path)),),
    )
    cell = _cell(tmp_path)
    pred_dir = tmp_path / "predictions" / "AlphaNovo" / "cell"
    species_dir = pred_dir / "species_a"
    species_dir.mkdir(parents=True)
    pd.DataFrame({"truth": ["[]"], "peptide_prediction": ["[]"], "score": [0.1]}).to_csv(
        species_dir / "species_a_predictions.csv",
        index=False,
    )
    out_csv = export_psm.psm_path(tmp_path, model.name, cell.key)
    export_psm._write_psm(
        pd.DataFrame({"species": ["species_a"], "is_correct": [False], "score": [0.1]}),
        out_csv,
    )
    inputs = export_psm.psm_inputs(model, cell, pred_dir)
    export_psm._write_status(tmp_path, model, cell, "observed", "complete", inputs, out_csv)
    assert export_psm.psm_artifact_status(tmp_path, model, cell, pred_dir)[0]

    contract_path.write_text(contract_path.read_text() + "\n")

    valid, reason = export_psm.psm_artifact_status(tmp_path, model, cell, pred_dir)
    assert not valid
    assert "stale input provenance" in reason
