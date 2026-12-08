# Inference ablations

Each evaluation selects a checkpoint, training variant, inference profile and
source dataset. The study contains 16 configurations on each of five recorded
populations, for 80 evaluations. Monodelphis domestica validation and the four
test datasets are analyzed separately.

`holdouts` is the default comparison: both decoders, ten beams per decoder,
20 returned candidates, recorded-window matching, constraints disabled and
`preprocessing.min_intensity=0`. Scores retain the 50 ppm tolerance, isotope
range and precursor-mismatch penalty. Analysis selects rank zero before checking
unique spectrum identities and complete source coverage.

The configurations per dataset are:

- `holdouts` for the supplied baseline and the six variants trained in both
  directions, including `massive_deleaked`.
- `direction_c_to_n` for the C-to-N-only training variant.
- `direction_n_to_c` and `direction_c_to_n` for the baseline, each with 20 beams.
- Baseline `metadata_ppm`, `constraints_enabled` and `intensity_filtering` controls.
- Baseline `no_beam_search`, `joint_beams_2` and `joint_beams_20`, with respectively
  1, 2 and 20 beams per decoder and 2, 4 and 20 returned candidates.

Reuse `holdouts` as the window, pooled-direction and ten-beam reference.
`inference.decoder_directions` explicitly selects `n_to_c`, `c_to_n` or `both`;
the selected decoders must exist in the checkpoint. An explicit checkpoint path
loads that exact file.

[species_panel.yaml](species_panel.yaml) lists the recorded-window HDF files,
which preserve the original populations and observed precursor metadata.
Use `data.dataset_type=in_memory` and `loaders.is_preprocessed=false` for these
inputs. The [metadata analysis](../isolation_window/README.md) defines paired
precision, recall and coverage comparisons.

From the repository root, compose each configuration into a fresh directory:

```bash
study_root="$PWD/logs/ablations/baseline861759/inference"
variant=baseline
profile=holdouts
dataset=Monodelphis_domestica
destination="$study_root/$variant/$profile/$dataset"
mkdir -p "$destination"
uv run --no-sync python -m scripts.inference --cfg job --resolve \
  "+ablations/training=$variant" "+ablations/inference=$profile" \
  inference.model.checkpoint=/dais/u/phih/alphanovo_checkpoints/model-epoch07-step091472-peprecall0.5983.ckpt \
  "inference.peak_path=/dais/fs/scratch/phih/alphanovo/ablations/isolation_window/recorded_inputs/hdf/$dataset.hdf" \
  data.dataset_type=in_memory loaders.is_preprocessed=false \
  "inference.output_path=$destination/results" "logs.path=$destination" \
  > "$destination/config.yaml"
```

Set the [MassIVE-KB dataset roots](../training/README.md#massive-kb-training-data)
when composing `massive_deleaked` and select its step-91,472 checkpoint.

Save `manifest.json` as an analysis index. Dataset entries include `name`,
`regime`, `split`, `path`, `dataset_type`, `is_preprocessed` and `files`; the latter
lists every source HDF file or Arrow shard. Job entries contain `variant`,
`profile`, `dataset` and `destination`, the directory containing `config.yaml`.
Saved configs remain authoritative for checkpoint, input and prediction paths.

Before full inference, run a one-batch check for each checkpoint/profile/dataset
combination in a separate output directory. Submit the saved full configurations
through the existing Hydra/Submitit executor:

```bash
configs=("$study_root"/*/*/*/config.yaml)
printf -v config_sweep '%s,' "${configs[@]}"
uv run --no-sync python -m experiments.ablations.launch --multirun \
  task=inference "+task.config_path=${config_sweep%,}" \
  +task.expected_checkpoint_step=91472 \
  hydra.launcher.array_parallelism=0 \
  "hydra.sweep.dir=$study_root/launcher"
```

The single-GPU DAIS launcher writes `runner.log` beside each config. Predictions
and metrics use `inference.output_path`. The executor checks the checkpoint step
when `expected_checkpoint_step` is supplied. It checks candidate counts, ranks,
finite descending scores and source coverage, and uses the checkpoint vocabulary
to validate reference labels. It writes `validation.json`
after successful validation; one-batch checks validate their selected subset.
Inside an existing allocation, run one saved configuration directly:

```bash
uv run --no-sync python -m experiments.ablations.inference.evaluate_checkpoints run \
  --config "$destination/config.yaml"
```
