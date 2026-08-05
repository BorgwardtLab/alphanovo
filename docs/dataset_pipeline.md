# Training dataset pipeline

How a raw alphabase speclib becomes the split the model trains on. Every stage is a script in
`scripts/preprocessing/`. [Reproducing v0.8.3_holdout10](#reproducing-v083_holdout10) lists the
exact invocations, parameters and resources that produced the corpus currently in use, recovered
from the logs and summary JSONs each stage writes beside its output.

## Overview

```
alphabase speclib                       precursor/ + fragment/ + fragment_mz/ + fragment_intensity/
  │                                     one row per peak in fragment/, indexed globally by
  │                                     precursor.flat_frag_start_idx / flat_frag_stop_idx
  │  filter_annotate_split.py
  ▼
flat per-PSM dataset                    train/ + validation/ + test/, one row per PSM with
  │                                     list-valued mzs / intensities / fragment_types / …
  │  cap_psm_per_group.py --max-psms-per-group 20
  ▼
capped train split                      at most K PSMs per (sequence + mods + charge) group
  │  reshard.py --num-shards 2048
  ▼
uniform train split                     globally shuffled, equal-size shards
  │  build_observed_noise_dataset.py --target-max-psms-per-mod-seq-charge 5
  ▼
train_baseline_bootstrap_5              rare groups topped up with synthetic spectra that
  │                                     carry real transplanted noise
  │  build_peptdeep_backbone_parallel.py
  ▼
train_peptdeep_bootstrap_5              synthetic a/b/c/x/y/z backbones replaced with peptdeep_kontext
                                        predictions
```

Validation is produced on a separate track and is described under
[Validation and leakage](#validation-and-leakage).

## Stages

### 1. Gather and split — `filter_annotate_split.py`

Turns the long `fragment` table into per-PSM list columns and assigns each row to `train` or
`validation`. Both tables are written in the same precursor order, so the gather is a
co-sequential merge with a forward-only window over the fragment table; memory is flat
regardless of corpus size, and non-monotonic input fails loudly rather than silently
mis-gathering.

Precursor annotation columns (`sequence_coverage`, `normalized_count`, `sequence_gini`,
`mass_accuracy`, `pif`) are carried through unchanged rather than recomputed.

Shards are distributed across workers by **file size**, not count. A speclib that merges a few
large legacy shards with many small per-chunk shards is badly skewed otherwise — on v0.8.3 an
even split by count gave one worker 64.7% of the corpus.

The split criterion is the raw file name (`metadata_raw_name`) against the keys in
`--validation-hdf-dir`. `test` is always written as an explicitly empty shard.

### 2. Cap — `cap_psm_per_group.py`

Keeps at most `--max-psms-per-group` PSMs per `mod_seq_charge_hash`, ranked by score and
interleaved round-robin across activation types so a minority activation is not evicted
wholesale. Capping never removes a group entirely, so the set of distinct peptides is
unchanged.

### 3. Reshard — `reshard.py`

The observed-noise builder writes one output shard per input shard at fixed sizes, so it needs
uniform input; capping leaves shards uneven.

A global shuffle cannot be done by permuting one concatenated table once the split exceeds
memory, so it runs as a two-pass scatter: rows are written to randomly chosen bucket files,
then each bucket is permuted in memory and cut into exact-size shards, carrying the remainder
forward. Peak memory is one bucket plus one shard.

### 4. Bootstrap rare groups — `build_observed_noise_dataset.py`

Any group below `--target-max-psms-per-mod-seq-charge` is topped up with synthetic PSMs. A
synthetic row keeps its target's labeled fragment peaks and gets a fresh unlabeled-peak
background transplanted from real donor spectra matched on retention time, collision energy
and precursor m/z, drawn from the target itself, then other spectra of the same peptide, then
the general pool.

`--target-trypticity` selects which peptides to bootstrap; the rationale is to top up the rare
class, so check the actual trypticity balance of the corpus before assuming a value.

Work is parallelised by output-shard range. A deterministic job plan fixes the order of
synthetic copies up front, and each copy seeds its own generator from its identity, so the
output is byte-identical regardless of `--workers`. Workers fork after the donor cache is
built and share it copy-on-write, so worker count costs cores rather than memory.

Sizing note: the donor cache holds every matching donor row in memory. Budget for it — on
v0.8.3 that is a few hundred GB, far more than a default allocation.

### 5. Predicted backbones — `build_peptdeep_backbone_parallel.py`

Replaces the backbone of each synthetic row with peptdeep_kontext predictions, applying a
loss-aware dropout table so predicted spectra are not unrealistically complete. Original rows
pass through untouched.

All six backbone series are stripped and re-predicted — `a/b/c/x/y/z`, both charge states, plus
the loss variants the v2 models emit (`b_H2O`, `b_NH3`, `c_lossH`, `y_H2O`, `y_NH3`, `z_addH`),
which is all 24 predicted columns. Removal and prediction cover the same series deliberately:
restoring a narrower set than was stripped would leave synthetic rows systematically missing ion
families that real rows have, which is a difference a model can learn instead of the peptide.
Annotated peaks outside those six series are preserved rather than replaced, and a row with no
labeled backbone is passed through with status `no_labeled_backbone` instead of being emptied.

This stage cannot run in the alphanovo environment: `peptdeep_kontext` requires `numpy<2`, which
has no wheels for the Python >=3.13 alphanovo requires. Run it with `uv run --script`, which
resolves the pinned dependencies in the script's PEP 723 header into their own env. Only
torch-free `alphanovo.dataset` modules are imported, via the repo root on `sys.path`, so
alphanovo is never installed there.

Three inputs must exist first:

- **Pretrained models** — `download_pretrained_models()` fetches `models_<version>/` containing
  `ContextModel/` and `ContextDownstream/`.
- **Learned contexts** — `run_tto.py` performs test-time optimisation against an annotated
  library built by `build_tto_speclib.py`, writing `context.json`. TTO needs far fewer spectra
  than training, so the library samples a fixed number of precursors per raw file.
  `SpecLibBase.load_hdf` recovers `charged_frag_types` from `fragment_mz_df`, so that table
  must be populated or the intensity columns load empty.
- **Dropout table** — `sample_calibration_rows.py` draws non-tryptic rows from the train split,
  then `peptdeepptcm_loss_aware_dropout_calibration.py` fits the table. Calibration compares
  predictions against which ions were actually observed, so the rows must come from the real
  train split. Fitting is cheap — roughly three minutes on one GPU for ~20k rows — so refit it
  rather than reusing a table from another corpus; the table is a fit to a specific corpus and
  the script takes all four paths as required arguments so a stale default cannot be picked up
  silently. Outputs land in `<dataset>/peptdeep/` beside the data they describe.

The context key is the `project/partition/raw_name` triple joined with `/`, and TTO and
prediction must agree on it — a mismatch silently falls back to mean context vectors.

## Validation and leakage

Leakage control has two layers, and the second does most of the work:

1. **Run-level holdout** during the gather: rows whose raw file is in the validation key set go
   to `validation`. This alone does not prevent peptide leakage, because the same peptide can
   appear in both a training and a validation raw file.
2. **Peptide-level de-leak** — `filter_validation_arrow.py` drops every validation row whose normalized bare
   (unmodified) sequence occurs anywhere in train, and asserts residual overlap is zero.
   Matching is case-insensitive and collapses I/L because they are indistinguishable by mass
   spectrometry.
   `--train-dir` is repeatable, and a row is dropped if its sequence occurs in *any* of the
   given splits: comparing two models trained on different corpora on one validation set is
   only valid if the evaluation peptides are unseen by both. `--by-species` writes one split
   per species so recall can be read per organism instead of only in aggregate.

The second pass is severe: on v0.8.3 it removed 68% of distinct normalized validation
sequences and 230,886 rows, leaving 83,604 of 314,490 rows. It must be re-run whenever the
training corpus changes, or the validation set silently becomes leaky again.

Run the de-leak against the **capped** train split. Capping preserves every group and the
bootstrap only adds copies of peptides already present, so the training sequence set is
identical there and at the end of the pipeline.

**`spec_idx` must be globally unique in any evaluation split.** It is a per-raw-file scan index,
so it repeats across raw files, and both the DDP ownership mask and `canonicalize_predictions`
treat it as a row identity: colliding rows are silently dropped, and the survivor kept is the
highest-scoring duplicate, which also biases the metric upward. On the raw 24-file Monodelphis
split this discarded 15% of rows, and 69% on the full 82,838-row version. The Arrow validation filter assigns a globally unique `spec_idx` while preserving the source
value as `source_spec_idx`.

## Wiring the result

`config/data/*.yaml` points training at the finished artifacts:

```yaml
training_data_path: ${data.hf_prefix}train_peptdeep_bootstrap_5
validation_data_path: ${data.hf_prefix}validation_deleaked_by_species/Monodelphis_domestica
context_path: ${data.hf_prefix}tto/context.json
```

A single de-leaked species is used for validation rather than all five: it keeps validation cost
at ~9k rows while measuring generalisation, and the remaining species are scored offline from the
saved checkpoints. Pointing this at a leaky split is the failure mode to avoid — recall then
reports memorisation, and on this corpus the gap is large: the same checkpoint scores 0.586 on
de-leaked Monodelphis and 0.942 on the raw split, where 89% of rows are peptide-level leaked.

`context.json` from TTO is a flat mapping of `project/partition/raw_name` to a 16-dimensional
vector, which is exactly what `alphanovo.dataset.context_lookup.ContextLookup` reads.

## Reproducing v0.8.3_holdout10

The parameters below are the ones that actually produced the corpus in use, read back from the
log or summary JSON each stage writes next to its output — not a reconstruction. Every stage
records its own settings, so if a run is ever in doubt, prefer those files over this section.

Paths use `$MERGED` for the source speclib, `$V` for the dataset root, and `$V081_TRAIN`
for the second corpus included in the validation leakage union:

```bash
MERGED=/dais/fs/scratch/<user>/alphanovo/metaptcm/merged
V=/dais/fs/scratch/<user>/alphanovo/metaptcm/v0.8.3_holdout10
V081_TRAIN=/dais/fs/scratch/phih/alphanovo/metaptcm/v0.8.1/train_peptdeep_bootstrap_5
VALIDATION_HDF=/dais/fs/scratch/phih/alphanovo/metaptcm/v0.7/filtered_validation/individual
MODELS=/dais/fs/scratch/<user>/peptdeep_kontext_models/models_v2
```

Stages 1-4 and the de-leak run in the alphanovo environment (`uv run python ...`). Stage 5,
TTO, and dropout calibration use the isolated `peptdeep_kontext` environment declared by their
PEP 723 scripts. The recorded stage-5 build ran on CPU with 24 workers; TTO and calibration use
a GPU.

```bash
# 1. gather + split      2209 fragment shards / 26,764,610,121 fragment rows in,
#                        96,117,056 PSMs out over 970 shards
#    --holdout-sequences/--holdout-rate carve out benchmark_holdout (1,956,980 rows in 27
#    shards here) by withholding 10% of a 231,670-peptide pool; that is what the
#    "_holdout10" in the dataset name refers to. Drop both flags for a plain build.
uv run python scripts/preprocessing/filter_annotate_split.py \
  --input-root "$MERGED" --output-root "$V/_build/gathered" \
  --validation-hdf-dir "$VALIDATION_HDF" \
  --holdout-sequences "$V/holdout_pool.txt" --holdout-rate 10 \
  --workers 24 --rows-per-shard 100000 --overwrite

# 2. cap                 96,117,056 -> 50,280,416 rows
uv run python scripts/preprocessing/cap_psm_per_group.py \
  --input "$V/_build/gathered" --output "$V/_build/capped20" \
  --max-psms-per-group 20 --workers 24 --overwrite

# 3. reshard             970 uneven shards -> 2048 equal shards
uv run python scripts/preprocessing/reshard.py \
  --input "$V/_build/capped20" --output "$V" \
  --num-shards 2048 --buckets 64 --workers 24 --seed 42 \
  --scratch-dir "$V/_build/reshard_scratch"

# 4. bootstrap rare groups   50,280,416 -> 59,544,300 rows (9,263,884 synthetic copies)
#    Needs a few hundred GB of RAM for the donor cache.
uv run python scripts/preprocessing/build_observed_noise_dataset.py \
  --input "$V" --output "$V" --split-name train \
  --output-split-name train_baseline_bootstrap_5 \
  --target-max-psms-per-mod-seq-charge 5 --target-trypticity cterm_non_kr \
  --seed 13 --workers 24 --source-cache-size 4 --overwrite

# 5. predicted backbones     59,544,300 rows, ~27 min on CPU with 24 workers
uv run --script scripts/preprocessing/build_peptdeep_backbone_parallel.py \
  --input-root "$V" --output-root "$V" \
  --input-split-name train_baseline_bootstrap_5 \
  --output-split-name train_peptdeep_bootstrap_5 \
  --model-root "$MODELS" --context-path "$V/tto/context.json" \
  --dropout-table "$V/peptdeep/nontryptic_loss_aware_dropout_table.csv" \
  --seed 13 --workers 24 --overwrite
```

Stage 4's donor matching used the defaults, which the summary records in full: `rt_windows
[0.01, 0.025, 0.05]`, `nce_tolerance 2.0`, `precursor_mz_tolerance 100.0`,
`conflict_tolerance_da 0.05`, `noise_dedup_tolerance_da 0.05`, unlabeled peaks clamped to
`[10, 600]`, `noise_sampling_temperature 0.5`, `self_unlabeled_keep_prob 0.25`, count scale
`0.6-1.6` with `sigma 0.25`. Donors are additionally constrained to the same peptide, charge and
**activation**, so a CID donor can never be transplanted onto an HCD target.

Note `--target-trypticity cterm_non_kr`: the rare class here is peptides not ending in K/R.
Check the corpus's actual balance before reusing that value.

### Stage 5 prerequisites

```bash
# TTO library: 100 precursors per raw file over 1465 shards -> 1,500,143 precursors,
# 17,921 context groups
uv run python scripts/preprocessing/build_tto_speclib.py \
  --input-root "$MERGED" --output "$V/tto/tto_lib.hdf" --samples-per-raw 100

# Learned contexts (GPU) -> $V/tto/context.json
uv run --script scripts/preprocessing/run_tto.py \
  --tto-speclib "$V/tto/tto_lib.hdf" --model-dir "$MODELS" \
  --output "$V/tto/context.json" --epochs 10 --warmup-epochs 5

# Dropout table: ~3 min on 1 GPU, 19,823 supported non-tryptic rows
uv run python scripts/preprocessing/sample_calibration_rows.py \
  --train-dir "$V/train" --output-dir "$V/peptdeep" --samples 20000 --workers 12
cp "$V/tto/context.json" "$V/peptdeep/learned_contexts.json"
uv run --script scripts/peptdeepptcm_loss_aware_dropout_calibration.py \
  --analysis-dir "$V/peptdeep" --train-dir "$V/train" \
  --model-root "$MODELS" --output-dir "$V/peptdeep"
```

The calibration fills dropout cells it never observed by carrying the previous intensity bin
forward — 14 cells on this corpus, listed in its log. Sparse high-intensity bins for rare ion
types are expected; a large number of filled cells means the calibration sample was too small.

### Validation

```bash
uv run python scripts/preprocessing/filter_validation_arrow.py \
  --validation-dir "$V/validation" \
  --train-dir "$V081_TRAIN" \
  --train-dir "$V/train_peptdeep_bootstrap_5" \
  --output-dir "$V/validation_deleaked_by_species" --by-species --workers 14
```

Pass `--train-dir` once per corpus a model was trained on. The result already has globally
unique `spec_idx` values; original identifiers remain in `source_spec_idx`.
