from pathlib import Path

import pytest

from experiments.benchmark.registry import DatasetCell, ModelSpec, load_datasets, load_models

CFG = Path("experiments/benchmark/config")
RUNNERS = Path("experiments/benchmark/model_runners")


def test_benchmark_cells_present():
    cells = load_datasets(CFG / "datasets.yaml")
    assert set(cells) == {
        "five_deleaked",
        "five_leaked",
        "nine_species",
        "ptm_holdout",
    }
    # All cells are preprocessed: every cell resolves to a concrete HDF dir for AlphaNovo.
    assert all(c.hdf_dir is not None for c in cells.values())
    assert isinstance(cells["five_deleaked"], DatasetCell)
    assert cells["five_deleaked"].mgf_dir.name == "mgf"
    assert cells["five_deleaked"].mgf_dir.parent.name == "five_v083_deleaked"
    assert cells["nine_species"].species_set == "nine"
    assert not cells["nine_species"].is_deleaked
    assert cells["five_deleaked"].is_deleaked
    direct = {key for key, cell in cells.items() if cell.allows_direct_inference}
    assert direct == {
        "five_deleaked",
        "five_leaked",
        "nine_species",
        "ptm_holdout",
    }
    # The PTM cell reuses the species axis for modifications: one HDF and one MGF per stratum.
    assert cells["ptm_holdout"].species_set == "ptm"
    # `_full` is the no-floor build: every modification with any held-out data gets a stratum, and
    # the reporting threshold moved to `ptm_holdout_panels --min-psms`. Pinning the root keeps a
    # silent revert to the floored 58-stratum cell from going unnoticed.
    assert cells["ptm_holdout"].mgf_dir.parent.name == "ptm_holdout_v083_full"


def test_model_cell_references_are_registered() -> None:
    cells = set(load_datasets(CFG / "datasets.yaml"))
    for model in load_models(CFG / "models.yaml").values():
        referenced = set(model.applicable_cells or ())
        referenced.update(model.multi_objective_cells)
        for overrides in (
            model.checkpoint_overrides,
            model.source_root_overrides,
            model.source_revision_overrides,
            model.alphabet_contract_overrides,
        ):
            referenced.update(cell for cell, _value in overrides)
        assert referenced <= cells, f"{model.name}: unregistered cells {sorted(referenced - cells)}"


def test_models_present_with_alphanovo_first():
    models = load_models(CFG / "models.yaml")
    alphanovo = models["AlphaNovo"]
    # One checkpoint for every cell. The per-cell override maps still exist for the runtime paths,
    # but they now agree across cells, so a species number and an HLA number share a decoder.
    joint = "Lebedev/dark/checkpoints/joint_bidirectional_epoch08.ckpt"
    assert alphanovo.checkpoint.endswith(joint)
    # The pinned checkout lives beside the suite's run inputs, not in the repo's worktrees/: merging
    # PR #292 deleted the branch and took its worktree with it, and the commit outlives both.
    joint_source = "/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/src/alphanovo_jbd_3b9fc6a4f"
    for cell in ("five_deleaked", "five_leaked", "nine_species"):
        assert alphanovo.checkpoint_for(cell) == alphanovo.checkpoint, cell
        assert alphanovo.source_root_for(cell) == joint_source, cell
        assert alphanovo.source_revision_for(cell) == "3b9fc6a4f74029ac7d977501adab72b60872c66a", cell
        assert alphanovo.alphabet_contract_for(cell).endswith("curated/five_v083_deleaked/alphabet.json"), cell
        # The 135-token vocabulary and the auxiliary heads travel with the checkpoint, not the cell.
        assert alphanovo.uses_multi_objective_for(cell), cell
    assert "AlphaNovo-default" not in models  # H4 default-decoding row was dropped
    assert models["Casanovo"].score_sub == "casanovo"
    assert models["RNoVA"].output_format == "csv"
    assert all(isinstance(m, ModelSpec) for m in models.values())
    assert models["AdaNovo"].applies_to("five_deleaked")
    assert not models["AdaNovo"].applies_to("nine_species")
    assert models["ContraNovo"].applies_to("five_leaked")
    assert not models["ContraNovo"].applies_to("nine_species")
    assert models["ModaNovo"].n_beams == 1
    assert models["ModaNovo"].prediction_method == "greedy"
    assert models["ContraNovo"].applies_to("five_deleaked")


def test_alphanovo_decoding_config():
    """AlphaNovo runs its constrained beam=10 decoding, set explicitly (no silent default)."""
    models = load_models(CFG / "models.yaml")
    assert models["AlphaNovo"].n_beams == 10
    assert models["AlphaNovo"].prediction_method == "constrained"
    assert models["AlphaNovo"].num_return_sequences == 1
    assert models["AlphaNovo"].batch_size == 32


def test_derived_cell_requires_one_direct_source(tmp_path):
    datasets = tmp_path / "datasets.yaml"
    datasets.write_text(
        """
root: /tmp
cells:
  source:
    species_set: s
    variant: direct
    execution: direct
    hdf_dir: hdf
    mgf_dir: mgf
  broken:
    species_set: s
    variant: derived
    execution: derived
    hdf_dir: hdf
    mgf_dir: mgf
"""
    )

    with pytest.raises(ValueError, match="exactly one source_cell"):
        load_datasets(datasets)


def test_piprimenovo_uses_paper_beam_width():
    models = load_models(CFG / "models.yaml")
    assert models["PiPrimeNovo"].n_beams == 40


def test_instanovo_uses_paper_knapsack_decoding():
    base = (RUNNERS / "instanovo" / "run.sh").read_text()
    plus = (RUNNERS / "instanovo-plus" / "run.sh").read_text()
    assert "use_knapsack=true" in base
    assert "use_knapsack=true" in plus
    assert "--instanovo-model" in plus


def _floored_models_yaml(tmp_path: Path, value: str) -> Path:
    path = tmp_path / "models.yaml"
    path.write_text(
        f"""
models:
  Floored:
    kind: competitor
    tier: 3
    output_format: csv
    score_sub: instanovo
    env: rival
    checkpoint: null
    min_spectra: {value}
    run_cmd: runner {{mgf}} {{out}}
"""
    )
    return path


def test_min_spectra_loads_as_a_per_species_floor(tmp_path):
    model = load_models(_floored_models_yaml(tmp_path, "487"))["Floored"]

    assert model.min_spectra == 487
    assert not model.accepts_spectra(486)
    assert model.accepts_spectra(487)


def test_absent_min_spectra_imposes_no_floor():
    models = load_models(CFG / "models.yaml")

    assert models["Casanovo"].min_spectra is None
    assert models["Casanovo"].accepts_spectra(1)


def test_rnova_native_sparse_inputs_are_dispatchable():
    # Native sparse campaigns succeeded below the old artificial 487-spectrum gate.
    model = load_models(CFG / "models.yaml")["RNoVA"]
    assert model.accepts_spectra(1)
    assert model.applies_to("ptm_holdout")


@pytest.mark.parametrize("value", ["0", "-5", "true", "'400'"])
def test_min_spectra_must_be_a_positive_integer(tmp_path, value):
    with pytest.raises(ValueError, match="min_spectra must be a positive integer"):
        load_models(_floored_models_yaml(tmp_path, value))
