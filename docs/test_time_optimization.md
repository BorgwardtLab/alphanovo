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

Support selection is transductive. Very small support sets, including a single
label, can produce noisy updates; results should always report support size.
Runs with no qualifying labels emit all artifacts, report the skip reason, and
make adapted predictions identical to baseline.
