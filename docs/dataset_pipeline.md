# Canonical dataset build

Build into `$DATASET_ROOT`, retaining intermediates under `_build/` and final splits under
`train/` and `validation/<species>/`.

1. Gather aligned precursor/fragment fields, split validation by raw file, and route holdouts.
2. Cap modified-sequence/charge groups, globally shuffle into balanced shards, and top up non-K/R groups below five PSMs to five with matched observed noise.
3. Sample an annotated library for offline PeptDeep test-time optimization (TTO), learn `project/partition/raw_name` contexts, and calibrate loss-aware dropout on real non-K/R spectra.
4. Replace synthetic backbones with context-conditioned PeptDeep predictions, then reshuffle because synthetic copies share a shard.
5. Remove validation peptide leakage and assign globally unique evaluation IDs.

Holdouts exclude 10% of `$BENCHMARK_POOL`, all of PXD006939, and all of `$PTM_POOL`
before training selection. Sequence holdouts use I/L-normalized peptides;
project holdouts exclude whole projects regardless of peptide.

TTO contexts serve offline PeptDeep prediction. AlphaNovo context conditioning is disabled.

## Commands

Run from the repository root; adjust workers, caches, scratch paths, and shard counts for the machine.

```bash
uv run python scripts/preprocessing/filter_annotate_split.py \
  --input-root "$SOURCE" \
  --output-root "$DATASET_ROOT/_build/gathered" \
  --validation-hdf-dir "$VALIDATION_HDF" \
  --holdout "benchmark_holdout=sequences:$BENCHMARK_POOL:10" \
  --holdout "pxd006939_holdout=projects:PXD006939" \
  --holdout "ptm_holdout=sequences:$PTM_POOL:100"

uv run python scripts/preprocessing/cap_psm_per_group.py \
  --input "$DATASET_ROOT/_build/gathered" \
  --output "$DATASET_ROOT/_build/capped"

uv run python scripts/preprocessing/reshard.py \
  --input "$DATASET_ROOT/_build/capped" \
  --output "$DATASET_ROOT/_build/resharded"

uv run python scripts/preprocessing/build_observed_noise_dataset.py \
  --input "$DATASET_ROOT/_build/resharded" \
  --output "$DATASET_ROOT/_build/observed_noise"

uv run python scripts/preprocessing/peptdeep/build_tto_speclib.py \
  --input-root "$SOURCE" \
  --output "$DATASET_ROOT/_build/peptdeep/tto_lib.hdf"

uv run --script scripts/preprocessing/peptdeep/run_tto.py \
  --tto-speclib "$DATASET_ROOT/_build/peptdeep/tto_lib.hdf" \
  --model-dir "$PEPTDEEP_MODELS" \
  --output "$DATASET_ROOT/_build/peptdeep/context.json"

uv run --script scripts/preprocessing/peptdeep/calibrate_dropout.py \
  --train-dir "$DATASET_ROOT/_build/observed_noise/train" \
  --model-root "$PEPTDEEP_MODELS" \
  --context-path "$DATASET_ROOT/_build/peptdeep/context.json" \
  --output "$DATASET_ROOT/_build/peptdeep/dropout_table.csv"

uv run --script scripts/preprocessing/peptdeep/build_backbone_dataset.py \
  --input-root "$DATASET_ROOT/_build/observed_noise" \
  --model-root "$PEPTDEEP_MODELS" \
  --context-path "$DATASET_ROOT/_build/peptdeep/context.json" \
  --dropout-table "$DATASET_ROOT/_build/peptdeep/dropout_table.csv" \
  --output-root "$DATASET_ROOT/_build/backbones"

uv run python scripts/preprocessing/reshard.py \
  --input "$DATASET_ROOT/_build/backbones" \
  --output "$DATASET_ROOT" \
  --seed 43

uv run python scripts/preprocessing/filter_validation_arrow.py \
  --train-dir "$DATASET_ROOT/train" \
  --validation-dir "$DATASET_ROOT/_build/gathered/validation" \
  --output-dir "$DATASET_ROOT/validation" \
  --by-species
```

## Spectrum labels

### Conversion

- **`--mode labeled` (default):** preserve valid peptide labels, including chemistry outside the training alphabet. Missing labels remain absent with `nAA=0`. Invalid supplied labels fail the affected file before replacing its output, with source and spectrum context.
- **`--mode spectra-only`:** discard labels without parsing and remove derived annotations. Omit MGF `SEQ`; clear HDF/Arrow `sequence`, `mods`, `mod_sites`; set `nAA=0`. Preserve peaks, acquisition metadata and provenance; HDF regenerates empty-label hashes.
- MGF import warns when multiple charges are listed and keeps the first. Missing charges remain `NaN`. MGF export omits missing or zero charges.
- **Precursor m/z:** `precursor_mz_observed` holds the m/z reported by the acquisition, and `precursor_mz` holds the m/z of a search-engine PSM. MGF and mzML import store the reported value as `precursor_mz_observed`. Both HDF-to-MGF modes write `precursor_mz_observed` to `PEPMASS`. HDF-to-MGF, HDF-to-Arrow and Arrow-to-HDF conversion reject an input without that column in both modes. Spectra-only conversion removes `precursor_mz` with the other peptide-derived annotations.
- **MGF spectrum identity:** HDF export writes stored `spectrum_title` as `TITLE`, `spec_idx` as `SCANS`, and `source_file` as `SOURCE_FILE`. Missing title or source metadata uses a generated title or the HDF filename.
- **Batch errors:** attempt all files before reporting conversion failures together.

### Modifications

- **Import:** accept signed/bracketed deltas, names and UniMod IDs. MGF/mzML imports resolve deltas to the closest residue/terminal-compatible modification in `MODIFICATION_NAMES` within 0.02 Da; unmatched deltas retain precision. The general parser preserves all numeric deltas.
- **Export:** ProForma `SEQ` with UniMod IDs or signed deltas; preserve precision, sites and multiplicity. Names without accessions become catalogue deltas; source names remain.

### Loading

Default streaming training uses `data=dais_metaptcm_merged_training_20261128_hf`
for the calibration-holdout training split and the *Monodelphis domestica*
validation split. This preset selects `instrument` precursor input, and
`train.yaml` swaps in the isolation centre with 25% probability per eligible
training read. Inference keeps `observed`, the acquisition-reported precursor m/z
that raw-spectrum conversion stores in `precursor_mz_observed`.

- Model inputs, precursor-peak removal and exported prediction libraries read `precursor_mz_observed`. An HDF file or Arrow shard without that column is rejected, and `precursor_mz` is never used in its place. AlphaBase raw-spectrum annotation writes the same column. [AlphaBase v1.10.2 annotation](https://github.com/MannLabs/alphabase/blob/d3deb8886d15e51021a8d3610369d30f6db1b70c/alphabase/spectral_library/annotate.py#L97-L110)
- **Streaming precursor input:** `data.hf_streaming.precursor_input` chooses the stored value that the model reads as the observed precursor m/z in every split. `observed` keeps `precursor_mz_observed`. `ms1_peak` reads `precursor_ms1_peak_mz`, the measured MS1 peak of the label's lowest isotope, and keeps `precursor_mz_observed` where that column is NaN. `instrument` gives rows of the peptide the instrument selected (`precursor_selected`) the monoisotopic m/z the instrument stored (`precursor_instrument_mono_mz`), or the isolation centre where it stored none, which is the value an acquisition reports at inference. Other rows read `precursor_ms1_peak_mz` as under `ms1_peak`. `augmentation.isolation_centre_swap_prob` makes that share of training rows with a stored monoisotopic m/z read the isolation centre instead and needs `instrument`. The training-set build outside this repository writes these three columns.
- **Inference:** test/prediction loaders skip and log missing/zero charges; no usable charges means no prediction file. Keep skipped benchmark references as recall misses. Output metrics cover retained entries; training/validation remain strict.
- **Prediction labels:** ignore supplied peptide labels during loading and collation, including label-derived length and coverage filters. Stored inputs remain unchanged. Explicit metric evaluation uses strict labeled loading.
- **Training:** encoding/length filtering use stored `mod_sites`, even if catalogue terminal positions differ. Check residues and bounds; parsing/conversion enforce terminal specificity.

## Validation

Before use, verify:

- Zero validation overlap with every training corpus after trimming, uppercasing and I/L normalization.
- Globally unique validation `spec_idx` across species.
- Finite dropout probabilities for every required fragment-type/intensity-bin pair.
- Final row count equals observed rows plus planned synthetic copies.
- Sampled peak/audit arrays remain aligned and sorted.

Stage directories contain logs; split metadata records row counts. Summaries:
`observed_noise_summary.json`, `dropout_table_summary.json`,
`_build/peptdeep/build_backbone_summary.json` and `validation/filter_summary.json`.
