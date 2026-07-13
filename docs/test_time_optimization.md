# Per-run test-time optimization

The episodic TTO workflow adapts one checkpoint to one raw/HDF run without
changing checkpoint parameters. It first performs baseline constrained
inference, resolves high-confidence predictions against a FASTA, optimizes two
zero-initialized run vectors, and performs adapted inference. One vector shifts
the encoder spectrum token and one shifts the decoder precursor embedding.

## Run one HDF

Run from the repository root:

```bash
uv run python scripts/tto.py run \
  --checkpoint /path/model.ckpt \
  --hdf /path/run.hdf \
  --fasta /path/proteome.fasta \
  --output-dir outputs/tto/run_name \
  --override model.n_beams=5
```

The MVP accepts exactly one HDF and one accelerator process. Arrow/streaming
inputs, directories containing multiple HDF files, and multi-device adaptation
are rejected. The complete model stays in evaluation mode; only the external
adapter receives gradients.

## Run from stored prediction spectral libraries

An AlphaNovo prediction spectral library can supply both the baseline
predictions and the observed spectra:

```bash
uv run python scripts/tto.py run \
  --checkpoint /path/model.ckpt \
  --prediction-speclib /path/run_predictions.hdf \
  --fasta /path/proteome.fasta \
  --output-dir outputs/tto/run_name \
  --override model.n_beams=5
```

Use exactly one of `--hdf` and `--prediction-speclib`. Prediction spectral
libraries must have unique `spec_idx` values and the precursor columns
`sequence`, `mods`, `mod_sites`, `score`, `sequence_with_bags`, `charge`,
`precursor_mz`, `flat_frag_start_idx`, and `flat_frag_stop_idx`. Their flat
fragment table must contain the copied observed `mz` and `intensity` arrays.

This mode does not perform baseline inference or recompute anchor bags. It
loads both from the spectral library, uses the same file for adaptation and
adapted inference, and treats its `sequence` column as a prediction rather
than ground truth. The checkpoint is still required for optimization and
adapted inference, and the FASTA is still required to validate pseudo-labels.

## Adapt across an acquisition batch

`scripts/tto_batch.py` fits one adapter from several logical injections without
materializing a merged HDF. Its manifest records the original spectrum HDF, a
current-checkpoint zero-adapter prediction spectral library, and the DIA raw
files for every injection. Generate the self-label libraries with `tto.py run`
and `--steps 0`; older stored predictions must not be used as labels for a
different checkpoint.

Run a leave-one-injection-out fold with:

```bash
uv run python scripts/tto_batch.py fold \
  --manifest outputs/tto/batch_manifest.yaml \
  --held-out injection_a
```

The held-out injection contributes neither pseudo-labels nor gradients. Each
remaining injection is selected and capped independently, then its support
batches are cycled to the longest injection and interleaved round-robin. Every
training injection therefore has exactly equal weight even when spectrum and
support counts differ.

The batch pilot evaluates 12 configurations: learning rates 0.01, 0.025, and
0.05; one and five complete balanced support epochs; and `ce_composition` and
`full` losses. Batch size 64, L2 coefficient 0.001, seed 0, and gradient clipping
at 1.0 are fixed. A support epoch replaces a fixed step count because the
number of batches changes with the acquisition batch.

Each fold writes its baseline once, preparation and per-injection matching
artifacts once, and configuration-specific adapted predictions, spectral
library, adapter, configuration, and metrics under `config_*/`. Selection must
use independent held-out evidence such as DIA-NN confirmation at a fixed FDR;
FASTA mapping, absolute high-confidence counts, and adapter norm are diagnostic
only.

After selecting and freezing a pilot configuration, fit one production adapter
on every injection with:

```bash
uv run python scripts/tto_batch.py production \
  --manifest outputs/tto/batch_manifest.yaml \
  --output-dir outputs/tto/production \
  --config-index 2
```

Production mode includes every manifest injection in the equally weighted
support batches, fits exactly one adapter, and applies that same adapter to all
injections. It writes the shared adapter and aggregate metrics under
`config_02/`, with predictions, spectral libraries, and diagnostics under
`config_02/injections/<name>/`. The current-checkpoint zero-adapter self-label
outputs remain the immutable baseline arm; production mode also records those
baseline predictions beside each adapted output for direct provenance checks.
On a scheduler, `fit-production` can be run once per configuration and
`infer-production` can then fan out the injection decodes in parallel while
reusing the one fitted adapter.

## Pseudo-label protocol

Only the top beam with score at least 0.9 is eligible. Baseline predictions are
enriched in memory with the same fragment-coverage `sequence_with_bags` path as
the prediction spectral-library exporter; this does not create another HDF
artifact. All predictions are then matched in one indexed FASTA batch with
exact, I/L-normalized, anchor-bag, and one-event mass-equivalent precedence.
Anchor bags and mass-equivalent transformations are alternative explanations
and are never combined.

Predictions must resolve to one unique concrete reference/transformation
explanation. Multiple occurrences of that explanation across proteins remain
valid, while distinct reference strings or competing transformations are
excluded. Unsearchable anchor patterns are recorded and excluded.

PTMs are projected through the matcher's predicted-to-reference position map.
PTMs consumed by a substitution are dropped and sites after length-changing
substitutions are shifted. For anchor bags, only unchanged resolved anchor
positions retain PTMs; all sites inside unresolved bags are dropped.
Decoder-length and precursor-mass validation happen before support selection.
At most five spectra are retained per resolved reference peptide; one label is
enough to adapt.

Fragment labels are generated dynamically against the post-preprocessing peak
array with alphabase theoretical fragments and `annotate_spectrum`. The
fragment tolerance deliberately equals `inference.precursor_mass_tol` (50 ppm
by default) and is recorded in `metrics.json`.

## Development sweep

A manifest contains annotated development runs:

```yaml
runs:
  - name: run_a
    hdf: /path/run_a.hdf
    fasta: /path/proteome.fasta
```

Run all 36 fixed configurations with:

```bash
uv run python scripts/tto.py sweep \
  --manifest development.yaml \
  --checkpoint /path/model.ckpt \
  --output-dir outputs/tto/sweep
```

Each development run loads the checkpoint and performs baseline inference once.
The prepared baseline, FASTA matches, and support labels are reused across all
36 configurations; adaptation and adapted inference remain configuration-specific.

Selection pools the primary non-eligible partition across runs. Recall at score
0.9 is maximized subject to precision not falling below baseline. Ties prefer
higher precision, fewer steps, and smaller adapter norm. The selection artifact
chooses no adaptation unless recall improves under the precision guard. Freeze
the selected configuration before benchmark/test runs.

## Artifacts and benchmark partitions

Each run writes:

- `baseline_predictions.csv` and `adapted_predictions.csv`
- `fasta_matches.json`
- `support_membership.json`
- `projected_labels.json`
- `adapter.pt`
- `resolved_config.yaml`
- `metrics.json`
- `tto.log`

Each `fasta_matches.json` entry records the query, matched/ambiguous/not-found/
unsearchable status, every concrete candidate, match type, raw reference
sequence, zero-based half-open protein coordinates, transformations, and the
predicted-to-reference position map. Ambiguous entries remain auditable even
though they are not eligible as pseudo-labels.

Ground truth is consulted only after both inference passes and optimization
finish. The primary metric partition contains spectra outside the complete
eligible pseudo-label pool. Support and full-run partitions are secondary.
Metrics include peptide precision/recall at score 0.9 and at the top 5%/10%,
exact peptide recovery, amino-acid precision/recall, edit distance, support
counts, adapter norms, fragment tolerance, and runtime.

Prediction spectral-library runs have no ground truth, so `metrics.json`
explicitly reports `ground_truth_evaluation.available: false` and omits the
`baseline` and `adapted` benchmark partitions. It still records support
counts, adaptation status, adapter norms, fragment tolerance, configuration,
and runtime. Such runs cannot be used in the development sweep because sweep
selection requires ground-truth precision and recall.

Support selection is transductive. Very small support sets, including a single
label, can produce noisy updates; results should always report support size.
Runs with no qualifying labels emit all artifacts, report the skip reason, and
make adapted predictions identical to baseline.


## Full-model pseudo-label fine-tuning

The full-model pilot reuses the same uniquely FASTA-resolved projected labels as
the vector adapter, but passes no `RunAdapter` to the model. Every screen task
loads a fresh checkpoint, marks every checkpoint parameter trainable, and runs
the configured model in training mode so dropout 0.1 and token dropout 0.2 are
active. Evaluation returns the model to evaluation mode.

A fresh combined Muon/AdamW optimizer is constructed for every task. Muon uses
momentum 0.95, Nesterov updates, five Newton–Schulz steps, and
`match_rms_adamw`; both optimizer groups use zero weight decay. No scheduler,
checkpoint optimizer state, weight anchoring, or adapter state is used.
Non-finite losses or gradients fail the task, and the global gradient norm is
clipped to 1.0.

Write the fixed 18-arm grid and run one held-out configuration with:

```bash
uv run python scripts/tto_batch.py write-full-finetune-grid \
  --output outputs/tto/full_finetune/grid.csv

uv run python scripts/tto_batch.py full-finetune-config \
  --manifest outputs/tto/batch_manifest.yaml \
  --held-out C12 \
  --output-dir outputs/tto/full_finetune \
  --cache-dir outputs/tto/support_cache_t070_c5 \
  --config-index 0
```

Each update consumes exactly one complete effective batch of 64 spectra from
the seeded, shuffled, injection-balanced list. The 10, 30, and 100 update
budgets therefore consume 640, 1,920, and 6,400 spectra. A GPU smoke command
runs one full-loss update at batch 64; if that OOMs, micro-batch 32 with two
accumulation steps preserves the same effective batch:

```bash
uv run python scripts/tto_batch.py full-finetune-smoke \
  --manifest outputs/tto/batch_manifest.yaml \
  --held-out C12 \
  --output-dir outputs/tto/full_finetune \
  --cache-dir outputs/tto/support_cache_t070_c5
```

Screen outputs contain baseline and adapted predictions, an enriched spectral
library, loss and gradient trajectories, encoder/decoder/head parameter-delta
norms, gradient-bearing parameter counts, prediction churn, FASTA-map
diagnostics, runtime, and resolved configuration. They deliberately contain no
model or optimizer state.

Only a promoted configuration is fitted on all injections and saved:

```bash
uv run python scripts/tto_batch.py fit-full-finetune-production \
  --manifest outputs/tto/batch_manifest.yaml \
  --output-dir outputs/tto/full_finetune/production \
  --cache-dir outputs/tto/support_cache_t070_c5 \
  --config-index 0

uv run python scripts/tto_batch.py infer-full-finetune-production \
  --manifest outputs/tto/batch_manifest.yaml \
  --output-dir outputs/tto/full_finetune/production \
  --config-index 0 \
  --injection C12
```

The production fitter writes one CPU-portable `model_state.pt`. Production
inference starts from the checkpoint architecture, strict-loads that full state,
enters evaluation mode, and writes one injection's predictions and diagnostics.

The fair-union screen builder accepts a control grid so the zero-adapter
baseline, all direct-fine-tuning arms, and an existing vector winner share one
DIA-NN search space. `rank-full-finetune-screen` promotes only arms with more
than 18,736 total confirmations and at least 17,905 confirmations in two or
more replicates. Passing arms rank by total confirmations, then replicate-
supported confirmations, then confirmation rate.
