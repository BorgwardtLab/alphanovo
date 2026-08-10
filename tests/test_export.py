import re
from pathlib import Path

import pandas as pd
import pytest
import torch
from alphabase.constants.modification import MOD_MASS
from alphabase.peptide.precursor import update_precursor_mz
from alphabase.spectral_library.flat import SpecLibFlat

from alphanovo.constants import METAPTCM_MODIFICATIONS
from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.utils.data import Results
from alphanovo.utils.prediction_speclib_writer import (
    _alphabase_mod_names,
    export_predictions_as_speclib,
)
from alphanovo.utils.spectral_evidence import FragmentConfig, build_enriched_library


@pytest.fixture
def encode_tokens(alphabet):
    """Fixture that provides a token encoder bound to the alphabet fixture."""

    def _encode(sequence: str, mods: str = "", mod_sites: str = "") -> list[int]:
        return alphabet.encode(sequence, mods, mod_sites)

    return _encode


def test_tokens_to_mod_annotations_basic(alphabet, encode_tokens):
    sequence = "ACDM"
    mods = "Oxidation@M"
    mod_sites = "4"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])
    seq_out, mods_out, mod_sites_out = alphabet.tokens_to_mod_annotations(tokens)
    assert seq_out == sequence
    assert mods_out == mods
    assert mod_sites_out == mod_sites


def test_prediction_annotations_derive_both_sequences_and_mod_fields_in_one_call(alphabet, encode_tokens):
    sequence = "ACDM"
    mods = "Oxidation@M"
    mod_sites = "4"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])

    modified, bare, mods_out, mod_sites_out = alphabet.tokens_to_prediction_annotations(tokens)

    assert modified == alphabet.decode(tokens, remove_special_tokens=True)
    assert bare == sequence
    assert mods_out == mods
    assert mod_sites_out == mod_sites


def test_tokens_to_mod_annotations_terminal_mods(alphabet, encode_tokens):
    sequence = "PEPTIDE"
    mods = "Acetyl@Protein_N-term;Amidated@Any_C-term"
    mod_sites = "0;-1"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])
    seq_out, mods_out, mod_sites_out = alphabet.tokens_to_mod_annotations(tokens)
    assert seq_out == sequence
    assert mods_out.split(";") == ["Acetyl@Protein_N-term", "Amidated@Any_C-term"]
    assert mod_sites_out.split(";") == ["0", "-1"]


def test_tokens_to_mod_annotations_residue_specific_nterm_mod(alphabet, encode_tokens):
    sequence = "QPEPTIDE"
    mods = "Gln->pyro-Glu@Q^Any_N-term"
    mod_sites = "1"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])
    seq_out, mods_out, mod_sites_out = alphabet.tokens_to_mod_annotations(tokens)
    assert seq_out == sequence
    assert mods_out == mods
    assert mod_sites_out == mod_sites


def test_tokens_to_mod_annotations_no_mods(alphabet, encode_tokens):
    sequence = "TEST"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence), alphabet.eos_idx])
    seq_out, mods_out, mod_sites_out = alphabet.tokens_to_mod_annotations(tokens)
    assert seq_out == sequence
    assert mods_out == ""
    assert mod_sites_out == ""


def test_tokens_to_mod_annotations_multiple_internal_mods(alphabet, encode_tokens):
    """Multiple internal modifications maintain correct 1-based positions without offset drift."""
    sequence = "ACMSDK"  # M at pos 3, S at pos 4 (1-based)
    mods = "Oxidation@M;Phospho@S"
    mod_sites = "3;4"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])
    seq_out, mods_out, mod_sites_out = alphabet.tokens_to_mod_annotations(tokens)
    assert seq_out == sequence
    assert mods_out == mods
    assert mod_sites_out == mod_sites


def test_tokens_to_mod_annotations_non_adjacent_mods(alphabet, encode_tokens):
    """Non-adjacent modifications at different positions."""
    sequence = "PEPTMIDEK"  # M at pos 5, K at pos 9 (1-based)
    mods = "Oxidation@M;Acetyl@K"
    mod_sites = "5;9"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])
    seq_out, mods_out, mod_sites_out = alphabet.tokens_to_mod_annotations(tokens)
    assert seq_out == sequence
    assert mods_out == mods
    assert mod_sites_out == mod_sites


def test_tokens_to_mod_annotations_nterm_plus_internal(alphabet, encode_tokens):
    """N-terminal modification combined with internal modification."""
    sequence = "PEPTMIDE"  # M at pos 5 (1-based)
    mods = "Acetyl@Protein_N-term;Oxidation@M"
    mod_sites = "0;5"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])
    seq_out, mods_out, mod_sites_out = alphabet.tokens_to_mod_annotations(tokens)
    assert seq_out == sequence
    assert set(mods_out.split(";")) == {"Acetyl@Protein_N-term", "Oxidation@M"}
    assert set(mod_sites_out.split(";")) == {"0", "5"}


def test_tokens_to_mod_annotations_internal_plus_cterm(alphabet, encode_tokens):
    """Internal modification combined with C-terminal modification."""
    sequence = "PEPTMIDE"  # M at pos 5 (1-based)
    mods = "Oxidation@M;Amidated@Any_C-term"
    mod_sites = "5;-1"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])
    seq_out, mods_out, mod_sites_out = alphabet.tokens_to_mod_annotations(tokens)
    assert seq_out == sequence
    assert set(mods_out.split(";")) == {"Oxidation@M", "Amidated@Any_C-term"}
    assert set(mod_sites_out.split(";")) == {"5", "-1"}


def test_tokens_to_mod_annotations_all_three_positions(alphabet, encode_tokens):
    """N-terminal, internal, and C-terminal modifications together."""
    sequence = "PEPTMIDE"  # M at pos 5 (1-based)
    mods = "Acetyl@Protein_N-term;Oxidation@M;Amidated@Any_C-term"
    mod_sites = "0;5;-1"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])
    seq_out, mods_out, mod_sites_out = alphabet.tokens_to_mod_annotations(tokens)
    assert seq_out == sequence
    assert set(mods_out.split(";")) == {"Acetyl@Protein_N-term", "Oxidation@M", "Amidated@Any_C-term"}
    assert set(mod_sites_out.split(";")) == {"0", "5", "-1"}


def test_tokens_to_mod_annotations_three_internal_mods(alphabet, encode_tokens):
    """Three internal modifications to verify no cumulative position drift."""
    sequence = "ACMSDMKM"  # M at pos 3, M at pos 6, M at pos 8 (1-based)
    mods = "Oxidation@M;Oxidation@M;Oxidation@M"
    mod_sites = "3;6;8"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])
    seq_out, mods_out, mod_sites_out = alphabet.tokens_to_mod_annotations(tokens)
    assert seq_out == sequence
    # All three oxidations should be present
    assert mods_out.count("Oxidation@M") == 3
    # Positions should be exactly 3, 6, 8 - no drift
    assert mod_sites_out.split(";") == ["3", "6", "8"]


def test_export_predictions_as_speclib(tmp_path, alphabet, encode_tokens):
    data_dir = Path(__file__).resolve().parent / "test_data"
    dataset_path = data_dir / "Apis_mellifera.hdf"
    dataset = InMemoryDataset(str(dataset_path))

    precursor = dataset.speclib_flat.precursor_df.iloc[0]
    spec_idx = int(precursor["spec_idx"])
    base_sequence = precursor["sequence"]
    mods = precursor.get("mods", "")
    mod_sites = precursor.get("mod_sites", "")
    observed_precursor_mz = float(precursor["precursor_mz"]) + 0.001

    token_sequence = encode_tokens(base_sequence, mods, mod_sites)
    scores = [0.9] * max(1, len(token_sequence))

    predictions_df = pd.DataFrame(
        {
            "spec_idx": [spec_idx],
            "peptide_prediction": [token_sequence],
            "score": [0.95],
            "aa_scores": [scores],
            "prec_charge": [int(precursor["charge"])],
            "prec_mz": [observed_precursor_mz],
            "predicted_mz": [float(precursor["precursor_mz"])],
        }
    )
    results = Results(metrics=None, predictions=predictions_df, name="test_export")

    output_path = tmp_path / "test_export.hdf"
    _, enriched = export_predictions_as_speclib(
        results=results,
        alphabet=alphabet,
        dataset=dataset,
        output_path=output_path,
    )

    exported = SpecLibFlat()
    exported.load_hdf(str(output_path), load_mod_seq=True)

    prec_df = exported.precursor_df
    assert len(prec_df) == 1
    assert prec_df.iloc[0]["sequence"] == base_sequence
    assert prec_df.iloc[0]["mods"] == (mods or "")
    assert prec_df.iloc[0]["mod_sites"] == (mod_sites or "")
    assert prec_df.iloc[0]["source_spec_idx"] == spec_idx
    assert prec_df.iloc[0]["precursor_mz"] == pytest.approx(observed_precursor_mz)
    assert "sequence_coverage" in prec_df.columns
    assert "sequence_gini" in prec_df.columns
    assert exported.fragment_df.shape[0] > 0
    assert enriched is not None
    assert {"sequence_with_bags", "fragment_resolved_sequence"} <= set(enriched.precursor_df.columns)
    assert output_path.exists()


@pytest.mark.parametrize(
    ("sequence", "mods", "mod_sites", "peaks", "fragment_types", "expected_pattern", "expected_resolved_sequence"),
    [
        ("ANK", "", "", [72.044388, 261.155731, 186.087311, 147.112808], ["b", "y"], "A[N]K", "ANK"),
        (
            "AR",
            "",
            "",
            [72.044388, 175.107712, 129.065857, 118.086258],
            ["b", "y"],
            "AR",
            "AR",
        ),
        (
            "ANK",
            "",
            "",
            [72.044388, 261.155731, 186.087311, 147.112808, 129.065857, 204.134262],
            ["b", "y"],
            "AGGK",
            "AGGK",
        ),
        (
            "QK",
            "Gln->pyro-Glu@Q^Any_N-term",
            "0",
            [129.065857, 147.112808, 72.044388, 204.134262],
            ["b", "y"],
            "QK",
            "QK",
        ),
        # ETD-style acquisition: a complete c/z ladder and not one b or y ion. Cleavage
        # coverage must come from the c and z series or the peptide stays one bag.
        (
            "PEPTIDE",
            "",
            "",
            [
                115.086586,
                132.041718,
                244.129181,
                247.068649,
                341.181946,
                360.15271,
                442.229614,
                461.200409,
                555.31366,
                558.253174,
                670.340637,
                687.295776,
            ],
            ["c", "z"],
            "PEPTIDE",
            "PEPTIDE",
        ),
    ],
)
def test_fragment_evidence_resolves_mass_equivalent_realizations(
    sequence,
    mods,
    mod_sites,
    peaks,
    fragment_types,
    expected_pattern,
    expected_resolved_sequence,
):
    precursor_df = pd.DataFrame(
        {
            "sequence": [sequence],
            "mods": [mods],
            "mod_sites": [mod_sites],
            "charge": [2],
            "spec_idx": [7],
            "nAA": [len(sequence)],
            "flat_frag_start_idx": [0],
            "flat_frag_stop_idx": [len(peaks)],
            "rt": [1.0],
        }
    )
    update_precursor_mz(precursor_df)
    fragment_df = pd.DataFrame({"mz": peaks, "intensity": [1.0] * len(peaks)})
    source = SpecLibFlat()
    source._protein_df = pd.DataFrame()

    enriched = build_enriched_library(
        precursor_df,
        fragment_df,
        source,
        FragmentConfig(base_fragment_types=fragment_types, max_fragment_charge=1),
    )

    result = enriched.precursor_df.iloc[0]
    assert result["sequence_with_bags"] == expected_pattern
    assert result["fragment_resolved_sequence"] == expected_resolved_sequence


@pytest.mark.parametrize(
    ("fragment_type", "peaks"),
    [
        ("a", [44.049477, 101.070938, 158.092407]),
        ("b", [72.044380, 129.065857, 186.087311]),
        ("c", [89.070938, 146.092407, 203.113861]),
        ("x", [173.092072, 230.113525, 287.135010]),
        ("y", [147.112823, 204.134262, 261.155731]),
        ("z", [131.094086, 188.115540, 245.137009]),
    ],
)
def test_each_canonical_ion_series_resolves_mass_equivalent_candidate(fragment_type, peaks):
    precursor_df = pd.DataFrame(
        {
            "sequence": ["ANK"],
            "mods": [""],
            "mod_sites": [""],
            "charge": [2],
            "spec_idx": [7],
            "nAA": [3],
            "flat_frag_start_idx": [0],
            "flat_frag_stop_idx": [len(peaks)],
            "rt": [1.0],
        }
    )
    update_precursor_mz(precursor_df)
    fragment_df = pd.DataFrame({"mz": peaks, "intensity": [1.0] * len(peaks)})
    source = SpecLibFlat()
    source._protein_df = pd.DataFrame()

    enriched = build_enriched_library(
        precursor_df,
        fragment_df,
        source,
        FragmentConfig(base_fragment_types=[fragment_type], max_fragment_charge=1),
    )

    result = enriched.precursor_df.iloc[0]
    assert result["sequence_with_bags"] == "AGGK"
    assert result["fragment_resolved_sequence"] == "AGGK"


def test_export_keeps_one_bag_per_beam_candidate(tmp_path, alphabet, encode_tokens):
    """Every beam candidate of a spectrum keeps a bag describing its own peptide.

    Keeping all ten decoded candidates is what gives a spectrum competing interpretations to score,
    so the export has to survive ten precursor rows sharing one observed spectrum. It reorders
    precursors by peptide length internally and then reads mods and mass-equivalent candidates back
    out of the caller's table, so the risk is a row silently inheriting another peptide's evidence.
    Bags partition the peptide they came from, so comparing residue multisets catches that.
    """
    beams = 10
    dataset = InMemoryDataset(str(Path(__file__).resolve().parent / "test_data" / "Apis_mellifera.hdf"))
    source = dataset.speclib_flat.precursor_df
    tail_residues = "ACDEFGHKLM"

    rows = []
    candidates: list[str] = []
    for source_position in range(len(source)):
        precursor = source.iloc[source_position]
        sequence = str(precursor["sequence"])
        for beam_rank in range(beams):
            # Vary both the length and the last residue. Length matters because the export groups
            # precursors by it, so equal-length candidates would never exercise the reordering this
            # test exists to catch; composition matters so a misaligned bag cannot pass unnoticed.
            trimmed = sequence[: len(sequence) - beam_rank % 3]
            candidate = trimmed[:-1] + tail_residues[beam_rank]
            candidates.append(candidate)
            rows.append(
                {
                    "spec_idx": int(precursor["spec_idx"]),
                    "beam_rank": beam_rank,
                    "peptide_prediction": encode_tokens(candidate),
                    "score": 1.0 - 0.01 * beam_rank,
                    "aa_scores": [0.9] * len(candidate),
                    "prec_charge": int(precursor["charge"]),
                    "prec_mz": float(precursor["precursor_mz"]),
                    "predicted_mz": float(precursor["precursor_mz"]),
                }
            )

    results = Results(metrics=None, predictions=pd.DataFrame(rows), name="beam_export")
    _, enriched = export_predictions_as_speclib(
        results=results,
        alphabet=alphabet,
        dataset=dataset,
        output_path=tmp_path / "beam_export.hdf",
    )

    assert enriched is not None
    exported = enriched.precursor_df.copy()
    for column in ("sequence", "sequence_with_bags"):
        exported[column] = exported[column].map(lambda v: v.decode() if isinstance(v, bytes) else v)

    assert len(set(candidates)) == len(candidates), "candidates must be distinct for the check below"
    assert len(exported) == len(source) * beams
    assert exported.groupby("source_spec_idx")["sequence"].nunique().eq(beams).all()
    # Prove the permutation actually happened, otherwise this passes for the wrong reason.
    assert exported["sequence"].tolist() != candidates

    for _, row in exported.iterrows():
        bagged = re.sub(r"[\[\]]", "", row["sequence_with_bags"])
        assert sorted(bagged) == sorted(row["sequence"]), (
            f"bag {row['sequence_with_bags']!r} does not partition {row['sequence']!r}"
        )


def test_export_preserves_identical_annotated_candidates_at_different_beam_ranks(tmp_path, alphabet, encode_tokens):
    dataset = InMemoryDataset(str(Path(__file__).resolve().parent / "test_data" / "Apis_mellifera.hdf"))
    precursor = dataset.speclib_flat.precursor_df.iloc[0]
    candidate = str(precursor["sequence"])
    rows = [
        {
            "spec_idx": int(precursor["spec_idx"]),
            "beam_rank": beam_rank,
            "peptide_prediction": encode_tokens(candidate),
            "score": 0.9 - beam_rank * 0.1,
            "aa_scores": [0.9] * len(candidate),
            "prec_charge": int(precursor["charge"]),
            "prec_mz": float(precursor["precursor_mz"]),
            "predicted_mz": float(precursor["precursor_mz"]),
        }
        for beam_rank in (0, 1)
    ]
    results = Results(metrics=None, predictions=pd.DataFrame(rows), name="duplicate_beams")

    _, enriched = export_predictions_as_speclib(
        results=results,
        alphabet=alphabet,
        dataset=dataset,
        output_path=tmp_path / "duplicate_beams.hdf",
    )

    assert enriched is not None
    assert set(enriched.precursor_df["beam_rank"]) == {0, 1}
    assert {value.decode() if isinstance(value, bytes) else value for value in enriched.precursor_df["sequence"]} == {
        candidate
    }
    assert enriched.precursor_df[["sequence_with_bags", "fragment_resolved_sequence"]].notna().all().all()


def test_every_vocabulary_modification_has_an_alphabase_mass():
    """Every modification the model can emit must be mass-computable by alphabase.

    The export hands ``mods`` to alphabase's fragment mass calculator, which raises ``KeyError`` on
    a name it does not know. A name only the model knows therefore kills a whole run, and only once
    decoding has finished and only for the spectra carrying it: the ubiquitination remnant is
    ``GlyGly@K`` in the model's vocabulary and ``GG@K`` in alphabase's, and it reaches the export
    only through lower-ranked candidates, so single-beam runs never surfaced it.
    """
    unknown = [mod for mod in METAPTCM_MODIFICATIONS if _alphabase_mod_names(mod) not in MOD_MASS]
    assert unknown == [], f"modifications alphabase cannot mass-calculate: {unknown}"
