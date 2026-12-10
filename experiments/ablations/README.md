# Ablation studies

These studies measure which model components, training inputs and capacity settings
contribute to peptide sequencing accuracy of run
[1009357](https://wandb.ai/BorgwardtLab/alphapeptseq/runs/1009357). The baseline
trains both decoders on the `merged_training_20261128` split without the
calibration holdout, reads the instrument precursor m/z, swaps in the isolation
centre for a quarter of eligible reads and stops after 115,000 optimizer updates.
`config/train.yaml` reproduces that recipe, so each variant changes one factor
on top of it. The baseline itself is 1009357's checkpoint and is not retrained.

| Training variant | Change from baseline |
| --- | --- |
| `rope_off` | Remove mass-aware rotary attention. |
| `pseudo_none` | Remove precursor pseudopeaks. |
| `rope_off_pseudo_none` | Remove both. |
| `loss_ce_only` | Remove fragment-annotation and composition objectives. |
| `bootstrap_none` | Train on observed spectra without observed-noise and PeptDeep expansion. |
| `precursor_instrument_no_swap` | Keep the instrument precursor m/z without the isolation-centre swap. |
| `augmentation_none` | Disable all online augmentation, including the swap. |
| `token_dropout_none` | Disable decoder token dropout. |
| `data_fraction_25`, `data_fraction_50` | Train on 512 or 1,024 of the 2,048 balanced shards for the same 115,000 updates. |
| `massive_deleaked` | Train on MassIVE-KB after excluding peptides shared with the evaluation cohorts. |
| `model_d256` | Halve the model width (`dim_model=256`, `dim_feedforward=1024`). |
| `model_layers_6` | Use six encoder and six decoder layers. |

Data scaling holds the update budget fixed, so smaller fractions repeat their
shards more often; it measures unique data at equal compute. Their epochs are cut
to 2,875 batches so the budget and validation interval match the baseline exactly.

MassIVE-KB stores the acquisition-reported selected-ion m/z but none of the
instrument or MS1-peak precursor columns, so `massive_deleaked` reads the observed
precursor input without the isolation-centre swap. MassIVE values sit on the
monoisotopic peak, while MetaPTCM's observed values behave like the isolation
centre, so the precursor input differs from the baseline as well as the corpus.

## Outputs

Set `ALPHANOVO_ABLATION_ROOT` to the study root. Training runs, checkpoints and the
observed-only dataset are written beneath it; it defaults to the ignored
`logs/ablations/baseline1009357`.

```bash
export ALPHANOVO_ABLATION_ROOT=/dais/fs/scratch/phih/alphanovo/ablations/baseline1009357
```

## Observed-only training data

`bootstrap_none` reads observed originals selected from the baseline's final shards.
Preparation validates the observed-noise and PeptDeep provenance of every retained
row and writes balanced shards. Online augmentation stays enabled during training.
Run it on a CPU allocation:

```bash
uv run --no-sync python -m experiments.ablations.training.observed_only \
  --input /dais/fs/scratch/mleb/alphanovo/metaptcm/merged_training_20261128/final_with_calibration_holdout/train \
  --output "$ALPHANOVO_ABLATION_ROOT/observed_only"
```

## Data-scaling and MassIVE-KB training data

Link seeded random shard subsets for the data-scaling variants, and expose the
MassIVE-KB precursor m/z under the observed-precursor column on a CPU allocation:

```bash
for shards in 512 1024; do
  uv run --no-sync python -m experiments.ablations.training.data_fraction \
    --input /dais/fs/scratch/mleb/alphanovo/metaptcm/merged_training_20261128/final_with_calibration_holdout/train \
    --output "$ALPHANOVO_ABLATION_ROOT/data_shards_$shards" --shard-count "$shards"
done
uv run --no-sync python -m experiments.ablations.training.massive_observed \
  --input /dais/fs/scratch/phih/massive/metaptcm_deleaked/20261015T084209Z_balanced/train \
  --output "$ALPHANOVO_ABLATION_ROOT/massive_observed"
```

## Training runs

From the repository root, preview one variant with `--cfg job --resolve`, check all
variants with a short run, then submit the full study. The `full/reference` preset
requests two eight-GPU H200 or B200 DAIS nodes per variant, requeues on timeout, and forwards `ALPHANOVO_ABLATION_ROOT`
into the jobs, because DAIS does not export the submitting environment.
Prepare the observed-only, data-scaling and MassIVE-KB data first.

```bash
variants=rope_off,pseudo_none,rope_off_pseudo_none,loss_ce_only,precursor_instrument_no_swap,augmentation_none,token_dropout_none,data_fraction_25,data_fraction_50,model_d256,model_layers_6,bootstrap_none,massive_deleaked
uv run --no-sync python -m scripts.train --multirun \
  "+ablations/training=$variants" +ablations/training/full=reference \
  training.max_steps=600 training.warmup_iters=0.1 training.val_check_interval=0.02 debug.limit_val_batches=20 \
  training.checkpoint.every_n_train_steps=500 \
  logs.wandb.enable=false hydra.launcher.timeout_min=45 \
  "logs.prefix=$ALPHANOVO_ABLATION_ROOT/training-check"

uv run --no-sync python -m scripts.train --multirun \
  "+ablations/training=$variants" +ablations/training/full=reference \
  +hydra.launcher.additional_parameters.dependency=aftercorr:<check-job>
```

`aftercorr` starts each full run only after the check with the same array index
succeeds, so both commands must list the variants in the same order. Keep the
checkout unchanged until its jobs finish.
