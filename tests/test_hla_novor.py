import json

import h5py
import numpy as np
import pandas as pd
import pytest

from alphanovo.constants import AMINO_ACIDS, MODIFICATIONS, SMILES_EQUIVALENCES
from alphanovo.tokenizers import Alphabet
from experiments.immunopeptidomics.shared import denovo_spectra as ds
from experiments.immunopeptidomics.shared import external_to_predictions as adapters
from experiments.immunopeptidomics.shared import novor
from experiments.immunopeptidomics.shared.deleak import Benchmark
from experiments.immunopeptidomics.shared.input_evidence import freeze_cohort
from experiments.immunopeptidomics.shared.PXD006939 import build_gt


@pytest.fixture
def mass_campaign(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    samples = source / "samples.csv"
    pd.DataFrame({"ms_run_name": ["run"], "hdf_file": ["run.hdf"], "hla_class": ["I"]}).to_csv(samples, index=False)
    sequences = ["AMPEPTLK", "AMPEPTLK", "APEPTLDK", "K" * 15, "AMPEPTLK", "AMPEPTLK", "AMPEPTLK", "PEPTLDEK"]
    mods = ["Oxidation@M", "Oxidation@M", "", "", "Oxidation@M", "Oxidation@M", "Oxidation@M", "Acetyl@Any_N-term"]
    sites = ["2", "2", "", "", "2", "2", "2", "0"]
    with h5py.File(source / "run.hdf", "w") as handle:
        precursor = handle.create_group("library/precursor_df")
        precursor.create_dataset("sequence", data=sequences, dtype=h5py.string_dtype())
        precursor.create_dataset("mods", data=mods, dtype=h5py.string_dtype())
        precursor.create_dataset("mod_sites", data=sites, dtype=h5py.string_dtype())
        precursor.create_dataset("spec_idx", data=np.arange(len(sequences)))
    gt = tmp_path / "reference.parquet"
    heldout = tmp_path / "reference_deleaked.parquet"
    labels = pd.DataFrame(
        {
            "rawbase": "run",
            "scan": np.arange(1, len(sequences) + 1),
            "peptide_unmod": sequences,
            "nAA": list(map(len, sequences)),
            "sample": "sample",
        }
    )
    labels.to_parquet(gt)
    labels.to_parquet(heldout)
    runs = tmp_path / "runs.txt"
    runs.write_text("run\n")
    cohort = tmp_path / "cohort.json"
    freeze_cohort(gt, runs, cohort)
    predictions = tmp_path / "external"
    predictions.mkdir()
    pd.DataFrame(
        {
            "spec_idx": [1, 2, 3, 4, 5, 6, 8],
            "score": 1.0,
            "prediction_raw": [
                "AMPEPTLK",
                "AM[Oxidation]PEPTLK",
                "APEPTLDQ",
                "Q" * 15,
                "A<MASK>",
                "",
                "[Acetyl]-PEPTIDEK",
            ],
        }
    ).to_csv(predictions / "run_predictions.csv", index=False)
    native = tmp_path / "native"
    native.mkdir()
    alphabet = Alphabet()
    alphabet_path = tmp_path / "alphabet.json"
    alphabet_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "amino_acids": AMINO_ACIDS,
                "modifications": MODIFICATIONS,
                "smiles_equivalences": SMILES_EQUIVALENCES,
                "tokens": alphabet.tokens,
            }
        )
    )
    pd.DataFrame(
        {
            "spec_idx": [1, 2, 8],
            "beam_rank": 0,
            "score": 1.0,
            "peptide_prediction": [
                str(alphabet.encode("AMPEPTLK", "", "")),
                str(alphabet.encode("AMPEPTLK", "Oxidation@M", "2")),
                str(alphabet.encode("PEPTIDEK", "Acetyl@Any_N-term", "0")),
            ],
            "peptide_prediction_detokenized_unmodified": "AAAAAAAA",
        }
    ).to_csv(native / "run_predictions.csv", index=False)
    benchmark = Benchmark(
        "I",
        str(gt),
        str(tmp_path / "eval"),
        {"external": str(predictions), "alphanovo": str(native)},
        heldout_source=str(source),
        heldout_rows=len(labels),
        cohort_path=str(cohort),
        alphabet_contracts={"alphanovo": str(alphabet_path)},
    )
    monkeypatch.setitem(novor.BENCHMARKS, "hla1_pxd6939", benchmark)
    monkeypatch.setattr(build_gt, "SAMPLES_CSV", samples)
    return str(heldout), source, labels


def test_ptm_aware_novor_preserves_chemistry_and_precision_denominators(mass_campaign):
    gt, _, _ = mass_campaign
    frame = novor.load_scored_frames("hla1_pxd6939", gt, ["external"])["external"].set_index("scan")
    assert frame["novor_match"].to_dict() == {
        1: False,
        2: True,
        3: True,
        4: False,
        5: False,
        6: False,
        7: False,
        8: True,
    }
    assert frame["emitted"].sum() == 6
    assert not frame.loc[[6, 7], "emitted"].any()


def test_native_ptm_mass_uses_saved_ids_not_display_strings(mass_campaign):
    gt, _, _ = mass_campaign
    frame = novor.load_scored_frames("hla1_pxd6939", gt, ["alphanovo"])["alphanovo"].set_index("scan")
    assert frame.loc[[1, 2, 8], "novor_match"].tolist() == [False, True, True]
    assert frame["emitted"].sum() == 3


def test_compound_hdf_reference_retains_modified_residues(mass_campaign):
    gt, source, _ = mass_campaign
    with h5py.File(source / "run.hdf", "a") as handle:
        precursor = handle["library/precursor_df"]
        records = np.empty(
            len(precursor["sequence"]),
            dtype=[("sequence", "S32"), ("mods", "S64"), ("mod_sites", "S16"), ("spec_idx", "i8")],
        )
        for column in records.dtype.names:
            records[column] = precursor[column][:]
        del handle["library/precursor_df"]
        handle.create_dataset("library/precursor_df", data=records)
    frame = novor.load_scored_frames("hla1_pxd6939", gt, ["external"])["external"].set_index("scan")
    assert frame.loc[[1, 2, 8], "novor_match"].tolist() == [False, True, True]


def test_missing_reference_modification_fields_never_become_unmodified(mass_campaign):
    gt, source, _ = mass_campaign
    with h5py.File(source / "run.hdf", "a") as handle:
        del handle["library/precursor_df/mods"]
    with pytest.raises((KeyError, ValueError), match="mods"):
        novor.load_scored_frames("hla1_pxd6939", gt, ["external"])


def test_current_novor_scores_finite_deltas_without_claiming_resolved_backbone(mass_campaign, tmp_path):
    gt, _, _ = mass_campaign
    raw = pd.DataFrame(
        {
            "spec_idx": [1, 2, 5, 6],
            "score": [0.9, 0.8, 0.7, 0.0],
            "pep": ["AM+16.045PEPTLK", "AM+16.2PEPTLK", "AM<MASK>PEPTLK", ""],
        }
    )
    adapted = adapters.prediction_frame(raw)
    adapted.to_csv(tmp_path / "external" / "run_predictions.csv", index=False)

    # Neither numeric delta names resolved chemistry, and a decoder symbol must
    # never turn into the shorter, potentially matchable AMPEPTLK backbone.
    backbone = ds._normalise_top_beam(adapted.assign(rawbase="run"))
    assert backbone["valid"].tolist() == [False, False, False, False]
    assert backbone["pep_pred"].tolist() == ["", "", "", ""]
    assert backbone["emitted"].tolist() == [True, True, True, False]

    scored = novor.load_scored_frames("hla1_pxd6939", gt, ["external"])["external"].set_index("scan")
    # The first delta is within 0.1 Da of oxidation; the second is outside.
    # Unresolved chemical identity is not itself a Novor mass mismatch.
    assert scored.loc[[1, 2, 5, 6], "novor_match"].tolist() == [True, False, False, False]
    assert scored["emitted"].sum() == 3
    assert not scored.loc[[3, 4, 6, 7, 8], "emitted"].any()
    summary = novor.summarize(scored)
    assert summary["n_invalid_emitted"] == 1
    assert summary["n_unresolved_backbone_emitted"] == 3


def test_explicit_reference_chemistry_localization_and_micro_denominators(tmp_path):
    gt = tmp_path / "reference.parquet"
    pd.DataFrame(
        {
            "rawbase": "run",
            "scan": [1, 2, 3, 4],
            "sequence": ["AMMA", "AMMA", "AA", "AAAAAA"],
            "peptide_unmod": ["AMMA", "AMMA", "AA", "AAAAAA"],
            "mods": ["Oxidation@M", "Oxidation@M", "", ""],
            "mod_sites": ["2", "2", "", ""],
            "sample": "sample",
        }
    ).to_parquet(gt)
    runs = tmp_path / "runs.txt"
    runs.write_text("run\n")
    cohort = tmp_path / "cohort.json"
    freeze_cohort(gt, runs, cohort)
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    pd.DataFrame(
        {
            "spec_idx": [1, 2, 3],
            "prediction_raw": ["AMMA", "AMM[Oxidation]A", "AA"],
            "score": [0.8, 0.7, 0.6],
        }
    ).to_csv(predictions / "run_predictions.csv", index=False)
    scored = novor.score_predictions(str(predictions), str(gt), str(cohort)).set_index("scan")
    assert scored["novor_match"].tolist() == [False, False, True, False]
    assert scored["n_match_aa"].tolist() == [1, 2, 2, 0]
    assert scored["pep_pred"].tolist() == ["AMMA", "AMMA", "AA", ""]
    assert scored["sample"].tolist() == ["sample"] * 4
    summary = novor.summarize(scored)
    assert summary["peptide_recall"] == 1 / 4
    assert summary["peptide_precision"] == 1 / 3
    assert summary["aa_recall"] == 5 / 16
    assert summary["aa_precision"] == 5 / 10
    by_length = novor.per_length(scored, [2, 4, 6, 8]).set_index("nAA")
    assert by_length.loc[6, "recall"] == 0
    assert by_length.loc[6, "precision"] == 1
    assert pd.isna(by_length.loc[8, "recall"])
    assert pd.isna(by_length.loc[8, "precision"])

    pd.read_parquet(gt).drop(columns="mods").to_parquet(gt)
    with pytest.raises(ValueError, match="reference chemistry columns.*mods"):
        novor.score_predictions(str(predictions), str(gt), str(cohort))


@pytest.mark.parametrize("unresolved", ["<unk>", "<mask>"])
def test_native_unresolved_residue_preserves_aa_denominator_and_eos(mass_campaign, tmp_path, unresolved):
    gt, _, _ = mass_campaign
    alphabet = Alphabet()
    tokens = [
        alphabet.cls_idx,
        alphabet.tok_to_idx["A"],
        alphabet.tok_to_idx[unresolved],
        alphabet.tok_to_idx["P"],
        alphabet.eos_idx,
        alphabet.tok_to_idx["A"],
    ]
    pd.DataFrame({"spec_idx": [1], "peptide_prediction": [str(tokens)], "score": [1.0]}).to_csv(
        tmp_path / "native" / "run_predictions.csv", index=False
    )
    scored = novor.load_scored_frames("hla1_pxd6939", gt, ["alphanovo"])["alphanovo"].set_index("scan")
    assert scored.loc[1, "n_pred_aa"] == 3
    assert scored.loc[1, "n_match_aa"] == 1
    assert not scored.loc[1, "novor_match"]
    assert not scored.loc[1, "mass_valid"]
    assert novor.summarize(scored)["n_invalid_emitted"] == 1
