"""Figure data preserves spectrum denominators and source peptide identities."""

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch
from omegaconf import OmegaConf
from pyarrow import ipc

from alphanovo.tokenizers import Alphabet, BatchConverter
from experiments.ablations.figures.beam_curve import select_sources
from experiments.ablations.figures.inference_results import (
    InferenceSelection,
    load_aligned_panel,
)
from experiments.ablations.figures.study_inputs import panel_groups


@pytest.fixture
def evaluation_factory(tmp_path, alphabet, hydra_config):
    source = tmp_path / "source/species"
    source.mkdir(parents=True)
    sequences = ["RNKELNNGRL", "QPEPTIDE", "PEPTIDE", "PEPTLDE", "ALANINE"]
    identifiers = [10, 11, 12, 13, 14]
    mods = ["Deamidated@N", "Deamidated@Q", "", "", ""]
    sites = ["6", "1", "", "", ""]
    arrow = source / "data-00000-of-00001.arrow"
    table = pa.table({"spec_idx": identifiers, "sequence": sequences, "mods": mods, "mod_sites": sites})
    with arrow.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)
    metadata = source.parent / "dataset_info.json"
    metadata.write_text(json.dumps({"splits": {"species": {"num_examples": len(identifiers)}}}))
    dataset = {
        "name": "species",
        "regime": "tryptic",
        "path": str(source),
        "dataset_type": "streaming",
        "is_preprocessed": False,
        "files": [str(arrow), str(metadata)],
    }

    def build(
        variant="baseline",
        *,
        reverse=False,
        negative=False,
        output_name=None,
        n_peaks=None,
        multiple=False,
        checkpoint_alphabet=alphabet,
    ):
        destination = tmp_path / "outputs" / (output_name or variant) / "species"
        destination.mkdir(parents=True)
        checkpoint = destination.parent / "final.ckpt"
        torch.save({"alphanovo_alphabet": checkpoint_alphabet.checkpoint_state()}, checkpoint)
        _sequences, targets = BatchConverter(checkpoint_alphabet, truncation_seq_length=None).process_batch(
            {"sequence": sequences, "mods": mods, "mod_sites": sites}
        )
        config = hydra_config(
            "inference",
            overrides=[
                f"+ablations/training={variant}",
                "+ablations/inference=holdouts",
                f"inference.model.checkpoint={json.dumps(str(checkpoint))}",
                f"inference.peak_path={json.dumps(str(source))}",
                f"inference.output_path={json.dumps(str(destination / 'results'))}",
                "data.dataset_type=streaming",
                "loaders.is_preprocessed=false",
                f"logs.path={json.dumps(str(destination))}",
            ],
        )
        if n_peaks is not None:
            config.preprocessing.n_peaks = n_peaks
        OmegaConf.save(config, destination / "config.yaml", resolve=True)
        job = {
            "variant": variant,
            "profile": "holdouts",
            "dataset": "species",
            "destination": str(destination),
        }
        record = {"jobs": [job], "datasets": [dataset], "checkpoints": {variant: str(checkpoint)}}
        results = destination / "results"
        results.mkdir()
        rows = [
            {
                "spec_idx": identifier,
                "beam_rank": 0,
                "truth": str(tokens.tolist()),
                "peptide_prediction": str(tokens.tolist()),
                "uncalibrated_score": -0.1 if negative and identifier == 14 else 0.8,
                "chosen_direction": "n_to_c",
            }
            for identifier, tokens in zip(identifiers, targets, strict=True)
        ]
        if reverse:
            rows.reverse()
        if multiple:
            rows = [
                candidate
                for row in rows
                for candidate in (
                    row,
                    {
                        **row,
                        "beam_rank": 1,
                        "peptide_prediction": "[]",
                        "uncalibrated_score": -1.0,
                        "chosen_direction": "c_to_n",
                    },
                )
            ]
        with (results / "species_predictions.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        manifest = destination.parent / "manifest.json"
        manifest.write_text(json.dumps(record))
        return InferenceSelection(manifest, variant)

    return build


@pytest.mark.parametrize("multiple", [False, True])
def test_panel_aligns_spectra_and_preserves_source_backbones(evaluation_factory, alphabet, multiple):
    baseline = evaluation_factory(multiple=multiple)
    removed = evaluation_factory("rope_off", reverse=True, negative=True, multiple=multiple)
    panel = load_aligned_panel({"baseline": baseline, "removed": removed}, name="test")
    assert panel.spectrum_ids == tuple(("species", identifier) for identifier in range(10, 15))
    assert len(np.unique(panel.backbone_ids)) == 4
    assert panel.correctness[:, 0].all()
    assert panel.correctness[:, 1].tolist() == [True, True, True, True, False]
    assert panel.backbone_ids[:2].tolist() == ["RNKELNNGRL", "QPEPTLDE"]
    assert alphabet.encode("RNKELNNGRL", "Deamidated@N", "6") == alphabet.encode("RNKELDNGRL", "", "")
    assert alphabet.encode("QPEPTIDE", "Deamidated@Q", "1") == alphabet.encode("EPEPTIDE", "", "")


def test_panel_reads_the_configured_outputs_and_checkpoint(evaluation_factory, alphabet):
    reordered = Alphabet(dict(reversed(alphabet.amino_acids.items())))
    selection = evaluation_factory(checkpoint_alphabet=reordered)
    record = json.loads(selection.manifest.read_text())
    directory = Path(record["jobs"][0]["destination"])
    config = OmegaConf.load(directory / "config.yaml")
    results = directory.parent / "selected-results"
    (directory / "results").rename(results)
    config.inference.output_path = str(results)
    checkpoint = Path(config.inference.model.checkpoint).rename(directory / "selected.ckpt")
    config.inference.model.checkpoint = str(checkpoint)
    config.ablation.name = "selected"
    config.inference_ablation.name = "selected"
    config.debug.enable = True
    config.inference.compute_metrics = False
    OmegaConf.save(config, directory / "config.yaml")
    panel = load_aligned_panel({"baseline": selection}, name="selected")
    assert panel.correctness.all()
    assert panel.metadata["species"]["baseline"]["checkpoint"] == config.inference.model.checkpoint


def test_panel_requires_matching_checkpoint_vocabularies(evaluation_factory, alphabet):
    baseline = evaluation_factory()
    reordered = Alphabet(dict(reversed(alphabet.amino_acids.items())))
    removed = evaluation_factory("rope_off", checkpoint_alphabet=reordered)

    with pytest.raises(ValueError, match="Checkpoint vocabularies differ"):
        load_aligned_panel({"baseline": baseline, "removed": removed}, name="invalid")


@pytest.mark.parametrize(
    ("decoder", "beams", "correct"), [(None, 10, True), ("n_to_c", 20, True), ("c_to_n", 20, False)]
)
def test_direction_analysis_ranks_each_decoder_alone(evaluation_factory, decoder, beams, correct):
    selection = evaluation_factory(multiple=True)
    record = json.loads(selection.manifest.read_text())
    path = Path(record["jobs"][0]["destination"]) / "config.yaml"
    config = OmegaConf.load(path)
    config.model.n_beams = beams
    OmegaConf.save(config, path)

    panel = load_aligned_panel({"single": replace(selection, decoder=decoder)}, name="directions", reference="single")

    assert panel.metadata["species"]["single"]["total_beams"] == 20
    assert panel.correctness.all() == correct


def test_direction_analysis_requires_every_decoder_beam(evaluation_factory):
    selection = replace(evaluation_factory(), decoder="c_to_n")

    with pytest.raises(ValueError, match="lack a c_to_n candidate"):
        load_aligned_panel({"single": selection}, name="directions", reference="single")


@pytest.mark.parametrize("failure", ["missing_spectrum", "extra_spectrum", "duplicate_spectrum", "wrong_modification"])
def test_invalid_references_cannot_change_the_comparison_population(evaluation_factory, alphabet, failure):
    baseline = evaluation_factory()
    removed = evaluation_factory("rope_off")
    selections = {"baseline": baseline, "removed": removed}
    record = json.loads(removed.manifest.read_text())
    path = Path(record["jobs"][0]["destination"]) / "results/species_predictions.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if failure == "missing_spectrum":
        rows.pop()
        expected = "spectrum coverage differs"
    elif failure == "extra_spectrum":
        rows.append({**rows[0], "spec_idx": 99})
        expected = "spectrum coverage differs"
    elif failure == "duplicate_spectrum":
        rows.append(rows[0])
        expected = "spectrum IDs must be unique"
    else:
        wrong = [alphabet.cls_idx, *alphabet.encode("RNKELNNGRL", "", ""), alphabet.eos_idx]
        rows[0]["truth"] = rows[0]["peptide_prediction"] = str(wrong)
        selections = {"baseline": removed}
        expected = "encoded source reference"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match=expected):
        load_aligned_panel(selections, name="invalid")


def test_peak_budget_alias_retains_its_actual_panel_metadata(evaluation_factory):
    baseline = evaluation_factory()
    peaks_200 = evaluation_factory(output_name="peaks_200", n_peaks=200)
    panel = load_aligned_panel({"baseline": baseline, "peaks_200": peaks_200}, name="peak_budget")
    assert panel.correctness.all()
    settings = panel.metadata["species"]
    assert settings["baseline"]["measurement"]["preprocessing"]["n_peaks"] == 800
    assert settings["peaks_200"]["measurement"]["preprocessing"]["n_peaks"] == 200


def test_panel_groups_select_current_profiles_and_split_manifests():
    baseline = {"validation_manifest": "/validation.json", "test_manifest": "/test.json"}
    variant = {"validation_manifest": "/rope_validation.json", "test_manifest": "/rope_test.json"}
    study = {
        "models": {"baseline": baseline, "rope_off": variant},
        "validation_dataset": "validation_species",
        "test_datasets": ["test_species"],
    }

    groups = panel_groups(study)
    assert len(groups) == 9
    for comparison, _, datasets, selections, _ in groups:
        split = "validation_manifest" if datasets == ["validation_species"] else "test_manifest"
        manifest = Path(baseline[split])
        reference = InferenceSelection(manifest, "baseline", "holdouts")
        if comparison == "training":
            assert selections == {
                "baseline": reference,
                "rope_off": InferenceSelection(Path(variant[split]), "rope_off"),
            }
        elif comparison == "decoder_direction":
            assert selections == {
                "pooled": reference,
                "direction_n_to_c": InferenceSelection(manifest, "baseline", "joint_beams_20", "n_to_c"),
                "direction_c_to_n": InferenceSelection(manifest, "baseline", "joint_beams_20", "c_to_n"),
            }
        else:
            assert selections == {
                "baseline": reference,
                "no_beam_search": InferenceSelection(manifest, "baseline", "no_beam_search"),
            }


def test_beam_sources_select_declared_widths_and_profiles():
    sources = [
        {"beams_per_decoder": width, "test_manifest": f"/test_{width}.json", "profile": f"width_{width}"}
        for width in (1, 10)
    ]
    selections, budgets = select_sources(sources, "test")
    assert {
        alias: (selection.manifest, selection.profile, budgets[alias]) for alias, selection in selections.items()
    } == {
        "beams_1": (Path("/test_1.json"), "width_1", 1),
        "beams_10": (Path("/test_10.json"), "width_10", 10),
    }
