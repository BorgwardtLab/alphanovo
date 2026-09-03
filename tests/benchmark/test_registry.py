import subprocess
from pathlib import Path

import pytest
import yaml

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
    assert len(models) == 12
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


def test_refinenovo_run_cmd_module_casing():
    """RefineNovo's module path must be correctly cased; Linux import is case-sensitive."""
    script = (RUNNERS / "refinenovo" / "run.sh").read_text()
    assert "RefineNovo.RefineNovo" in script
    assert "RefineNovo.refinenovo" not in script
    assert "refinenovo_to_csv.py" in script


def test_pihelix_models_use_recommended_checkpoints_and_authors_runtime():
    models = load_models(CFG / "models.yaml")
    v1 = models["PiHelixNovo"]
    v2 = models["PiHelixNovo2"]

    assert v1.checkpoint == (
        "/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/"
        "models/helixnovo/pi-helixnovo_massivekb.sanitized.ckpt"
    )
    assert "MSV000081142-epoch-5-step-800000.ckpt" not in v1.checkpoint
    assert v2.checkpoint == (
        "/fs/pool/pool-hartout/benchmark/helixnovo2/runtime/pi-helixnovo2_massivekb.sanitized.ckpt"
    )
    assert v2.env == "helixnovo"
    assert v2.prediction_column == "prediction"
    assert v2.pixi_as_is is True
    script = (RUNNERS / "pihelixnovo2" / "run.sh").read_text()
    assert "run_helixnovo2" in script
    assert "--source /fs/pool/pool-hartout/benchmark/helixnovo2/runtime/source" in script
    assert '"$PIHELIXNOVO2_TMPDIR"' in script
    assert '--runtime-python "$CONDA_PREFIX/bin/python"' in script
    assert "--no-filesystem-sandbox" in script
    assert "--no-network-sandbox" in script
    assert "env -u LD_LIBRARY_PATH " in script
    assert "adanovo" not in script
    assert "://" not in script


def test_casanovo_inference_config_is_wired() -> None:
    config_path = Path("experiments/benchmark/envs/casanovo/sequence.yaml")
    config = yaml.safe_load(config_path.read_text())
    runner = (RUNNERS / "casanovo" / "run.sh").read_text()

    assert config["n_beams"] == 10
    assert config["predict_batch_size"] == 512
    model = load_models(CFG / "models.yaml")["Casanovo"]
    assert model.n_beams == config["n_beams"]
    assert model.batch_size == config["predict_batch_size"]
    assert 'config="$script_dir/../../envs/casanovo/sequence.yaml"' in runner
    assert '--config "$config"' in runner


def test_every_model_has_an_explicit_runner_directory():
    models = load_models(CFG / "models.yaml")
    runner_dirs = {
        "Casanovo": "casanovo",
        "InstaNovo": "instanovo",
        "InstaNovo+": "instanovo-plus",
        "PiPrimeNovo": "piprimenovo",
        "AdaNovo": "adanovo",
        "PiHelixNovo": "pihelixnovo",
        "PiHelixNovo2": "pihelixnovo2",
        "RefineNovo": "refinenovo",
        "ContraNovo": "contranovo",
        "ModaNovo": "modanovo",
        "RNoVA": "rnova",
    }
    for model_name, directory in runner_dirs.items():
        runner = RUNNERS / directory / "run.sh"
        args = "{mgf} {out}" if model_name == "RNoVA" else "{mgf} {out} {ckpt}"
        assert models[model_name].run_cmd == f"bash {runner} {args}"
        assert runner.stat().st_mode & 0o100
        subprocess.run(["bash", "-n", runner], check=True)  # noqa: S603, S607
    assert models["RNoVA"].checkpoint is None

    alphanovo_runner = RUNNERS / "alphanovo" / "run.sh"
    assert alphanovo_runner.stat().st_mode & 0o100
    subprocess.run(["bash", "-n", alphanovo_runner], check=True)  # noqa: S603, S607


def test_pihelixnovo_setup_pins_v1_source_and_refuses_mismatches():
    script = Path("experiments/benchmark/envs/helixnovo/setup.sh").read_text()
    commit = "21a85120285d9a5d892f5eb610474a77532a2f9e"

    assert f'SOURCE_COMMIT="{commit}"' in script
    assert 'git clone --no-checkout "$REPO_URL" "$SRC"' in script
    assert 'git -C "$SRC" checkout --detach "$SOURCE_COMMIT"' in script
    assert 'git -C "$SRC" rev-parse HEAD' in script
    assert "expected pinned $SOURCE_COMMIT" in script
    assert "is not a self-contained verifiable git checkout" in script
    assert "rev-parse --show-toplevel" in script
    assert "--depth" not in script
    assert "BRANCH=" not in script
    assert "experiments.benchmark.pihelixnovo_checkpoint" in script
    assert "Evaluation_on_MassIVE-KB_dataset.zip" in script
    assert 'git -C "$SRC" diff --quiet HEAD --' in script
    assert "Model-weights.zip" not in script


def test_refinenovo_setup_pins_sources_and_refuses_mismatched_checkouts():
    script = Path("experiments/benchmark/envs/ctc/setup.sh").read_text()
    ctc_commit = "121bda68d33e4b19bee8668feadc4427a198facf"
    denovo_commit = "aa663be52b01005612ad90869c2b7aca013eb6fb"

    assert f'CTCDECODE_COMMIT="{ctc_commit}"' in script
    assert 'git clone --no-checkout "$CTC_REPO_URL" "$CTC"' in script
    assert 'git -C "$CTC" checkout --detach "$CTCDECODE_COMMIT"' in script
    assert 'git -C "$CTC" submodule update --init --recursive' in script
    assert 'git -C "$CTC" rev-parse HEAD' in script
    assert "expected pinned $CTCDECODE_COMMIT" in script

    assert f'DENOVO_COMMIT="{denovo_commit}"' in script
    assert 'git clone --no-checkout "$DENOVO_REPO_URL" "$DENOVO"' in script
    assert 'git -C "$DENOVO" checkout --detach "$DENOVO_COMMIT"' in script
    assert 'git -C "$DENOVO" rev-parse HEAD' in script
    assert "expected pinned $DENOVO_COMMIT" in script

    ctc_source = script[script.index("CTC_REPO_URL=") : script.index("# 4. Checkpoint")]
    denovo_source = script[script.index("DENOVO_REPO_URL=") : script.index('REFINE="$DENOVO/RefineNovo"')]
    assert "--depth" not in ctc_source
    assert "--depth" not in denovo_source
    assert "git pull" not in ctc_source
    assert "git pull" not in denovo_source


def test_refinenovo_setup_verifies_checkpoint_before_linking():
    script = Path("experiments/benchmark/envs/ctc/setup.sh").read_text()

    assert "REFINE_CKPT_SIZE=387545278" in script
    assert 'REFINE_CKPT_SHA256="d695d72900d757247343223b630e1d6fe50121f6e80778cd517658e11b16c297"' in script
    assert 'actual_size="$(stat -c \'%s\' "$checkpoint")"' in script
    assert 'actual_sha256="$(sha256sum "$checkpoint")"' in script
    assert "checkpoint size mismatch" in script
    assert "checkpoint SHA-256 mismatch" in script

    verify = script.index('verify_refinenovo_checkpoint "$REFINE_CKPT"')
    link = script.index('ln -sf "$REFINE_CKPT" "$REFINE/refineNovo_massivekb.ckpt"')
    assert script.index('gdown "1NtEIdrm1lccZRWOeO20-2c3Ekop-BhCJ"') < verify < link
    assert "checkpoint fetch FAILED" not in script


def test_refinenovo_setup_patch_is_label_free_with_recommended_decoding():
    script = Path("experiments/benchmark/envs/ctc/setup.sh").read_text()
    patch = script[script.index("# 5c-iv.") : script.index("# 5d.")]

    assert 'label_free_mass = "                    cal_mass = mass_true\\n"' in patch
    assert "src.replace(original_mass, label_free_mass, 1)" in patch
    assert 'if "mass_cal(true_peps[i])" in src:' in patch
    assert 'pinned_knap = "mass_con.knapDecode(logits, mass, 0.1)"' in patch
    assert "src = src.replace(original_knap, pinned_knap)" in patch
    assert "src.count(pinned_knap) != 2" in patch
    assert "n_beams: 40  # benchmark: paper-recommended CTC beam width" in script
    assert "Keep PMC_enable/mass_control_tol as shipped (True / 0.1 Da)." in script
    assert "s/^from depthcharge\\.components import /from ..components import /" in script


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


@pytest.mark.parametrize("value", ["0", "-5", "true", "'400'"])
def test_min_spectra_must_be_a_positive_integer(tmp_path, value):
    with pytest.raises(ValueError, match="min_spectra must be a positive integer"):
        load_models(_floored_models_yaml(tmp_path, value))
