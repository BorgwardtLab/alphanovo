import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from pyprojroot import here

from alphanovo.cli import tto as tto_cli
from alphanovo.dataset.collate import Collator
from alphanovo.fasta import FastaIndex, MatchCandidate, MatchResult, PeptideQuery, ProteinOccurrence
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.run_adapter import RunAdapter
from alphanovo.tokenizers import BatchConverter
from alphanovo.tto import optimization, workflow
from alphanovo.tto.fragments import annotate_projected_spectrum
from alphanovo.tto.matching import (
    ProjectedLabel,
    project_modifications,
)
from alphanovo.tto.metrics import partition_metrics
from alphanovo.tto.optimization import AdaptationConfig, adapt_run
from alphanovo.tto.support import SupportCandidate, select_support
from alphanovo.tto.workflow import (
    _build_adaptation_batches,
    _build_adaptation_examples,
    _load_prediction_speclib_baseline,
)


def test_fasta_matching_exact_il_and_ambiguity() -> None:
    exact = FastaIndex({"p1": "XXPEPTIDEXX"}).match([PeptideQuery("PEPTIDE")])[0].unique_candidate
    assert exact is not None
    assert exact.match_type == "exact"
    assert exact.occurrences[0].start == 2

    il_match = FastaIndex({"p1": "XXPEPTIDEXX"}).match([PeptideQuery("PEPTLDE")])[0].unique_candidate
    assert il_match is not None
    assert il_match.match_type == "il_normalized"
    assert il_match.reference == "PEPTIDE"

    ambiguous = FastaIndex({"p1": "ALLA", "p2": "ALIA"}).match([PeptideQuery("AILA")])[0]
    assert ambiguous.status == "ambiguous"
    assert ambiguous.unique_candidate is None


def test_length_changing_mass_equivalent_match() -> None:
    match = FastaIndex({"protein": "XXAGGCDYY"}).match([PeptideQuery("ANCD")])[0].unique_candidate
    assert match is not None
    assert match.match_type == "mass_equivalent"
    assert match.reference == "AGGCD"
    assert match.transformations[0].predicted_residues == "N"
    assert match.transformations[0].reference_residues == "GG"


def test_project_modifications_drops_substitution_and_shifts_downstream() -> None:
    candidate = MatchCandidate("mass_equivalent", "AGGCM", (), (0, None, 3, 4), ())
    projected = project_modifications(
        "ANCM",
        candidate,
        "Consumed@N;Carbamidomethyl@C;Oxidation@M",
        "2;3;4",
    )
    assert projected == ProjectedLabel(
        "AGGCM",
        "Carbamidomethyl@C;Oxidation@M",
        "4;5",
    )


def test_terminus_anchored_mod_survives_interior_substitution() -> None:
    # Amidated@Any_C-term attaches to the free C-terminus regardless of residue, so an
    # interior N->GG substitution must not drop it.
    candidate = MatchCandidate("mass_equivalent", "AGGCDK", (), (0, None, 3, 4, 5), ())
    projected = project_modifications(
        "ANCDK",
        candidate,
        "Amidated@Any_C-term",
        "-1",
    )
    assert projected == ProjectedLabel("AGGCDK", "Amidated@Any_C-term", "-1")


def test_residue_anchored_terminal_mod_follows_terminus_residue() -> None:
    # Gln->pyro-Glu@Q^Any_N-term is only valid on an N-terminal Q. It survives when the
    # N-terminus is unchanged and is dropped when a substitution changes that residue.
    kept = project_modifications(
        "QANCD",
        MatchCandidate("mass_equivalent", "QAGGCD", (), (0, 1, None, 4, 5), ()),
        "Gln->pyro-Glu@Q^Any_N-term",
        "0",
    )
    assert kept == ProjectedLabel("QAGGCD", "Gln->pyro-Glu@Q^Any_N-term", "0")

    dropped = project_modifications(
        "QPEP",
        MatchCandidate("mass_equivalent", "AGPEP", (), (None, 2, 3, 4), ()),
        "Gln->pyro-Glu@Q^Any_N-term",
        "0",
    )
    assert dropped == ProjectedLabel("AGPEP", "", "")


def _candidate(spec_idx: int, score: float, reference: str = "PEPTIDE") -> SupportCandidate:
    match = MatchCandidate(
        match_type="exact",
        reference=reference,
        occurrences=(ProteinOccurrence("p", 0, len(reference)),),
        position_map=tuple(range(len(reference))),
    )
    return SupportCandidate(spec_idx, score, match, ProjectedLabel(reference, "", ""))


def test_support_selection_is_deterministic_and_capped() -> None:
    candidates = [_candidate(index, 0.95 - index * 0.001) for index in reversed(range(7))]
    candidates.append(_candidate(0, 0.91, "OTHER"))
    selected = select_support(candidates)
    assert [candidate.spec_idx for candidate in selected] == [0, 1, 2, 3, 4]
    assert select_support([_candidate(1, 0.89)]) == []


def test_fragment_annotation_marks_unmatched_peaks() -> None:
    labels = annotate_projected_spectrum(
        np.array([1.0, 2.0], dtype=np.float32),
        "PEPTIDE",
        "",
        "",
        precursor_charge=2,
        mass_error_ppm=50.0,
    )
    assert labels["fragment_types"].shape == (2,)
    assert np.all(labels["fragment_types"] == 255)
    assert np.all(labels["fragment_charges"] == 255)


def test_tto_metrics_use_repository_metrics(alphabet) -> None:
    converter = BatchConverter(alphabet)
    _sequences, prediction_batch = converter(
        {
            "sequence": ["PEPTLDE", "AAAA"],
            "mods": ["", ""],
            "mod_sites": ["", ""],
        }
    )
    _sequences, target_batch = converter(
        {
            "sequence": ["PEPTIDE", "CCCC"],
            "mods": ["", ""],
            "mod_sites": ["", ""],
        }
    )
    rows = [
        {"spec_idx": 1, "score": 0.95},
        {"spec_idx": 2, "score": 0.50},
    ]
    predictions = {1: prediction_batch[0], 2: prediction_batch[1]}
    targets = {1: target_batch[0], 2: target_batch[1]}

    result = partition_metrics(rows, predictions, targets, set(), set(), alphabet)["full_run"]

    assert result["peptide_recovery"] == 0.0
    assert result["score_0.9_precision"] == 1.0
    assert result["score_0.9_recall"] == 0.5
    assert result["score_0.9_correct_count"] == 1.0


def test_build_adaptation_batches_honors_batch_size(alphabet) -> None:
    class Dataset:
        def __init__(self) -> None:
            self.items = [
                {
                    "sequence": "PEPTIDE",
                    "mods": "",
                    "mod_sites": "",
                    "charge": 2,
                    "model_precursor_mz": 400.0,
                    "spec_idx": index,
                    "nAA": 7,
                    "mzs": np.arange(1, peak_count + 1, dtype=np.float32),
                    "intensities": np.ones(peak_count, dtype=np.float32),
                }
                for index, peak_count in enumerate((3, 5, 4))
            ]
            self.speclib_flat = SimpleNamespace(
                precursor_df=pd.DataFrame({"spec_idx": [item["spec_idx"] for item in self.items]})
            )

        def __getitem__(self, index: int) -> dict:
            return self.items[index]

    model = SimpleNamespace(alphabet=alphabet, padding_idx=alphabet.padding_idx, device=torch.device("cpu"))
    support = [_candidate(index, 0.9 + index * 0.01) for index in range(3)]
    dataset = Dataset()
    examples = _build_adaptation_examples(support, dataset, tolerance=50.0)
    batches = _build_adaptation_batches(
        model,
        support,
        examples,
        Collator(alphabet),
        batch_size=2,
    )

    assert [batch["spectra"].shape[0] for batch, _confidence in batches] == [2, 1]
    assert batches[0][0]["spectra"].shape == (2, 5, 2)
    torch.testing.assert_close(batches[0][1], torch.tensor([0.9, 0.91]))
    torch.testing.assert_close(batches[1][1], torch.tensor([0.92]))


def _prediction_speclib_dataset(precursor_df: pd.DataFrame) -> SimpleNamespace:
    return SimpleNamespace(
        speclib_flat=SimpleNamespace(
            precursor_df=precursor_df,
            fragment_df=pd.DataFrame({"mz": [100.0, 200.0], "intensity": [1.0, 0.5]}),
        )
    )


def _write_prediction_metadata_hdf(path: Path, precursor_df: pd.DataFrame, fragment_count: int = 2) -> None:
    with h5py.File(path, "w") as hdf:
        precursor_group = hdf.create_group("library/precursor_df")
        hdf.create_group("library/fragment_df").create_dataset("mz", data=np.arange(fragment_count))
        for column in precursor_df:
            values = precursor_df[column].to_numpy()
            if values.dtype == object:
                values = values.astype("S")
            precursor_group.create_dataset(column, data=values)


def test_load_prediction_speclib_baseline(tmp_path, alphabet) -> None:
    precursor_df = pd.DataFrame(
        {
            "spec_idx": [9],
            "sequence": ["PEPTIDE"],
            "mods": [""],
            "mod_sites": [""],
            "score": [0.95],
            "sequence_with_bags": ["PEP[IL]DE"],
            "charge": [2],
            "precursor_mz": [400.0],
            "flat_frag_start_idx": [0],
            "flat_frag_stop_idx": [2],
        }
    )
    path = tmp_path / "predictions.hdf"
    _write_prediction_metadata_hdf(path, precursor_df)

    baseline, bags = _load_prediction_speclib_baseline(
        alphabet,
        path,
        _prediction_speclib_dataset(precursor_df),
    )

    assert baseline.rows == [{"spec_idx": 9, "sequence": "PEPTIDE", "mods": "", "mod_sites": "", "score": 0.95}]
    assert alphabet.tokens_to_mod_annotations(baseline.predictions[9]) == ("PEPTIDE", "", "")
    assert bags == {9: "PEP[IL]DE"}
    assert baseline.targets == {}
    assert baseline.spectrum_batches == {}


def test_load_prediction_speclib_baseline_uses_validated_score_override(tmp_path, alphabet) -> None:
    precursor_df = pd.DataFrame(
        {
            "spec_idx": [9],
            "sequence": ["PEPTIDE"],
            "mods": [""],
            "mod_sites": [""],
            "score": [np.nan],
            "sequence_with_bags": ["PEP[IL]DE"],
            "charge": [2],
            "precursor_mz": [400.0],
            "flat_frag_start_idx": [0],
            "flat_frag_stop_idx": [2],
        }
    )
    path = tmp_path / "predictions.hdf"
    scores_path = tmp_path / "adapted_predictions.csv"
    _write_prediction_metadata_hdf(path, precursor_df)
    pd.DataFrame({"spec_idx": [9], "score": [0.97]}).to_csv(scores_path, index=False)

    baseline, _bags = _load_prediction_speclib_baseline(
        alphabet,
        path,
        _prediction_speclib_dataset(precursor_df),
        score_override_path=scores_path,
    )

    assert baseline.rows[0]["score"] == 0.97


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda frame: frame.drop(columns="score"), "missing required precursor columns"),
        (lambda frame: pd.concat([frame, frame], ignore_index=True), "duplicate spec_idx"),
        (lambda frame: frame.assign(flat_frag_stop_idx=3), "invalid flat fragment index ranges"),
    ],
)
def test_load_prediction_speclib_baseline_validates_schema(tmp_path, alphabet, mutate, message: str) -> None:
    precursor_df = pd.DataFrame(
        {
            "spec_idx": [9],
            "sequence": ["PEPTIDE"],
            "mods": [""],
            "mod_sites": [""],
            "score": [0.95],
            "sequence_with_bags": ["PEP[IL]DE"],
            "charge": [2],
            "precursor_mz": [400.0],
            "flat_frag_start_idx": [0],
            "flat_frag_stop_idx": [2],
        }
    )
    invalid_df = mutate(precursor_df)
    path = tmp_path / "predictions.hdf"
    _write_prediction_metadata_hdf(path, invalid_df)

    with pytest.raises(ValueError, match=message):
        _load_prediction_speclib_baseline(
            alphabet,
            path,
            _prediction_speclib_dataset(invalid_df),
        )


def test_load_prediction_speclib_baseline_rejects_mismatched_spectra(tmp_path, alphabet) -> None:
    precursor_df = pd.DataFrame(
        {
            "spec_idx": [9],
            "sequence": ["PEPTIDE"],
            "mods": [""],
            "mod_sites": [""],
            "score": [0.95],
            "sequence_with_bags": ["PEP[IL]DE"],
            "charge": [2],
            "precursor_mz": [400.0],
            "flat_frag_start_idx": [0],
            "flat_frag_stop_idx": [2],
        }
    )
    path = tmp_path / "predictions.hdf"
    _write_prediction_metadata_hdf(path, precursor_df)
    spectra_df = precursor_df.assign(spec_idx=10)

    with pytest.raises(ValueError, match="do not match the spectra"):
        _load_prediction_speclib_baseline(
            alphabet,
            path,
            _prediction_speclib_dataset(spectra_df),
        )


def test_run_cli_requires_exactly_one_hdf_input(tmp_path) -> None:
    common = {
        "checkpoint": tmp_path / "model.ckpt",
        "fasta": tmp_path / "proteome.fasta",
        "output_dir": tmp_path / "output",
    }
    with pytest.raises(typer.BadParameter, match="exactly one"):
        tto_cli.run(**common, hdf=None, prediction_speclib=None)
    with pytest.raises(typer.BadParameter, match="exactly one"):
        tto_cli.run(
            **common,
            hdf=tmp_path / "raw.hdf",
            prediction_speclib=tmp_path / "predictions.hdf",
        )


def _write_prediction_speclib(source: Path, destination: Path) -> dict[int, str]:
    speclib = SpecLibFlat()
    speclib.load_hdf(str(source))
    precursor_df = speclib.precursor_df.copy()
    precursor_df["score"] = np.linspace(0.95, 0.5, len(precursor_df))
    precursor_df["sequence_with_bags"] = precursor_df["sequence"].map(lambda sequence: f"[{sequence}]")
    speclib._precursor_df = precursor_df
    speclib.save_hdf(str(destination))
    return precursor_df.set_index("spec_idx")["sequence_with_bags"].to_dict()


def test_run_workflow_from_prediction_speclib_without_ground_truth(tmp_path, monkeypatch) -> None:
    prediction_speclib = tmp_path / "predictions.hdf"
    expected_bags = _write_prediction_speclib(
        here() / "tests/test_data/Homo_sapiens.hdf",
        prediction_speclib,
    )
    observed_queries: list[PeptideQuery] = []

    class ControlledIndex:
        @classmethod
        def from_path(cls, _path):
            return cls()

        def match(self, queries, *, use_anchor_bags=True, mass_equiv=True):
            observed_queries.extend(queries)
            return [MatchResult(query, "not_found") for query in queries]

    decode_calls: list[tuple[bool, bool]] = []
    original_decode = workflow._decode_top_predictions

    def tracked_decode(*args, collect_targets=False, collect_spectra=True, **kwargs):
        decode_calls.append((collect_targets, collect_spectra))
        return original_decode(
            *args,
            collect_targets=collect_targets,
            collect_spectra=collect_spectra,
            **kwargs,
        )

    def unexpected_metrics(*_args, **_kwargs):
        raise AssertionError("Ground-truth metrics must not run for prediction spectral libraries.")

    monkeypatch.setattr(workflow, "FastaIndex", ControlledIndex)
    monkeypatch.setattr(workflow, "_decode_top_predictions", tracked_decode)
    monkeypatch.setattr(workflow, "partition_metrics", unexpected_metrics)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    output_dir = tmp_path / "tto"
    metrics = workflow.run_workflow(
        here() / "tests/test_data/tiny_alphanovo.ckpt",
        None,
        here() / "tests/test_data/toy_proteome.fasta",
        output_dir,
        overrides=[
            "data=test",
            "model=test",
            "preprocessing=test",
            "training=test",
            "inference=test",
            "logs=test",
            "loaders=test",
            "compute=test",
            "debug=test",
            "augmentation=none",
            "optimizer=adamw",
        ],
        adaptation_config=AdaptationConfig(steps=1, batch_size=2, loss_variant="ce_composition"),
        prediction_speclib=prediction_speclib,
    )

    assert decode_calls == [(False, False)]
    assert observed_queries
    assert {query.anchor_pattern for query in observed_queries} == set(expected_bags.values())
    assert metrics["ground_truth_evaluation"]["available"] is False
    assert "baseline" not in metrics
    assert "adapted" not in metrics
    assert len(pd.read_csv(output_dir / "baseline_predictions.csv")) == len(expected_bags)
    assert len(pd.read_csv(output_dir / "adapted_predictions.csv")) == len(expected_bags)


@pytest.mark.parametrize("mode", ["skip", "adapt"])
def test_run_workflow_end_to_end(tmp_path, monkeypatch, mode: str) -> None:
    with_support = mode == "adapt"

    class ControlledIndex:
        @classmethod
        def from_path(cls, _path):
            return cls()

        def match(self, queries, *, use_anchor_bags=True, mass_equiv=True):
            results = []
            for index, query in enumerate(queries):
                if with_support and index == 0:
                    candidate = MatchCandidate(
                        "exact",
                        query.sequence,
                        (ProteinOccurrence("TOY_PROT_GAMMA", 3, 3 + len(query.sequence)),),
                        tuple(range(len(query.sequence))),
                    )
                    results.append(MatchResult(query, "matched", (candidate,)))
                else:
                    results.append(MatchResult(query, "not_found"))
            return results

    def controlled_adaptation_loss(model, adapter, batch, confidence, config) -> torch.Tensor:
        assert batch["gt_tokens"].shape[0] == 1
        assert confidence.shape == (1,)
        assert config.batch_size == 2
        return (adapter.encoder_shift.mean() - 1).square() + (adapter.decoder_shift.mean() - 1).square()

    monkeypatch.setattr(workflow, "FastaIndex", ControlledIndex)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if with_support:
        monkeypatch.setattr(workflow, "validate_projected_label", lambda *_args, **_kwargs: True)
        monkeypatch.setattr(workflow, "select_support", lambda candidates: candidates[:1])
        monkeypatch.setattr(optimization, "_adaptation_loss", controlled_adaptation_loss)

    output_dir = tmp_path / ("adapted" if with_support else "skipped")
    metrics = workflow.run_workflow(
        here() / "tests/test_data/tiny_alphanovo.ckpt",
        here() / "tests/test_data/Homo_sapiens.hdf",
        here() / "tests/test_data/toy_proteome.fasta",
        output_dir,
        overrides=[
            "data=test",
            "model=test",
            "preprocessing=test",
            "training=test",
            "inference=test",
            "logs=test",
            "loaders=test",
            "compute=test",
            "debug=test",
            "augmentation=none",
            "optimizer=adamw",
        ],
        adaptation_config=AdaptationConfig(
            steps=1,
            batch_size=2,
            loss_variant="ce_composition",
        ),
    )

    assert metrics["adaptation_skipped"] is not with_support
    assert metrics["support_count"] == int(with_support)
    assert metrics["skip_reason"] == (None if with_support else "no qualifying pseudo-labels")
    assert json.loads((output_dir / "metrics.json").read_text())["adaptation_skipped"] is not with_support
    for artifact in (
        "baseline_predictions.csv",
        "adapted_predictions.csv",
        "fasta_matches.json",
        "support_membership.json",
        "projected_labels.json",
        "adapter.pt",
        "resolved_config.yaml",
        "metrics.json",
        "tto.log",
    ):
        assert (output_dir / artifact).is_file()


def test_sweep_prepares_each_run_once(tmp_path, monkeypatch) -> None:
    manifest = tmp_path / "development.yaml"
    manifest.write_text(
        "runs:\n"
        "  - name: run_a\n"
        "    hdf: run_a.hdf\n"
        "    fasta: proteome.fasta\n"
        "  - name: run_b\n"
        "    hdf: run_b.hdf\n"
        "    fasta: proteome.fasta\n"
    )
    prepared_runs: list[str] = []
    evaluated: list[tuple[str, AdaptationConfig]] = []

    def controlled_prepare(_checkpoint, hdf, _fasta, *, overrides):
        assert overrides == []
        prepared_runs.append(hdf.name)
        return hdf.name

    def controlled_evaluate(prepared, _output_dir, config):
        evaluated.append((prepared, config))
        partition = {
            "primary_non_support_pool": {
                "score_0.9_correct_count": 1.0,
                "score_0.9_selected_count": 1.0,
                "total_count": 1.0,
            }
        }
        return {
            "baseline": partition,
            "adapted": partition,
            "encoder_adapter_norm": 0.0,
            "decoder_adapter_norm": 0.0,
        }

    monkeypatch.setattr(tto_cli, "prepare_run", controlled_prepare)
    monkeypatch.setattr(tto_cli, "run_prepared_workflow", controlled_evaluate)

    tto_cli.sweep(manifest, tmp_path / "model.ckpt", tmp_path / "sweep", override=None)

    assert prepared_runs == ["run_a.hdf", "run_b.hdf"]
    assert len(evaluated) == 72
    assert len({config.to_dict()["learning_rate"] for _prepared, config in evaluated}) == 3
    assert (tmp_path / "sweep/sweep_selection.json").is_file()


def test_zero_adapter_parity_and_external_state(alphanovo_model) -> None:
    model = alphanovo_model.eval()
    adapter = RunAdapter(model.dim_model)
    spectra = torch.rand(2, 8, 2)
    precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])
    base = model.encoder(spectra, precursors=precursors)
    shifted = model.encoder(spectra, precursors=precursors, encoder_shift=adapter.encoder_shift)
    torch.testing.assert_close(base.last_hidden_state, shifted.last_hidden_state)
    assert not any("shift" in key for key in model.state_dict())


def test_adapter_only_optimization(tiny_model_kwargs, create_test_batch) -> None:
    config = {
        "enabled": True,
        "contrastive": {"enabled": False, "weight": 1.0},
        "fragment_annotation": {
            "enabled": False,
            "weight": 1.0,
            "ion_weight": 1.0,
            "charge_weight": 1.0,
            "open_set_weight": 1.0,
            "retrieval_enabled": False,
            "retrieval_weight": 1.0,
        },
        "composition": {
            "enabled": True,
            "weight": 0.1,
            "pooling": "mean",
            "smooth_l1_beta": 1.0,
        },
    }
    model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": config})
    adapter = RunAdapter(model.dim_model)
    batch = create_test_batch(batch_size=1, n_peaks=12)
    result = adapt_run(
        model,
        adapter,
        [(batch, torch.tensor([0.95]))],
        AdaptationConfig(steps=2, learning_rate=1e-2, loss_variant="ce_composition"),
    )
    assert not result.skipped
    assert all(parameter.grad is None for parameter in model.parameters())
    assert any(parameter.grad is not None for parameter in adapter.parameters())
    assert result.encoder_norm + result.decoder_norm > 0
