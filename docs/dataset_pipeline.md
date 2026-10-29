# Canonical dataset build

The production corpus is built into a version root `$V` without deleting intermediate artifacts:

```text
$V/
├── _build/
│   ├── gathered/
│   ├── capped/
│   ├── resharded/
│   ├── observed_noise/
│   ├── backbones/
│   └── peptdeep/
│       ├── tto_lib.hdf
│       ├── context.json
│       ├── dropout_table.csv
│       └── stage summaries and logs
├── train/
└── validation/
    └── <species>/
```

## Stage order

1. `filter_annotate_split.py` gathers aligned precursor and fragment fields, applies the raw-file validation split, and routes rows into the named holdouts.
2. `cap_psm_per_group.py` caps redundant modified-sequence/charge groups.
3. `reshard.py` globally shuffles the capped train split into balanced shards.
4. `build_observed_noise_dataset.py` tops non-K/R groups below five total PSMs up to exactly five using matched observed noise.
5. `build_tto_speclib.py` samples the annotated library used only for offline PeptDeep test-time optimization.
6. `run_tto.py` learns `project/partition/raw_name` context vectors for PeptDeep prediction.
7. `calibrate_dropout.py` samples real non-K/R spectra, predicts with those contexts, and fits the complete loss-aware dropout table.
8. `build_backbone_dataset.py` replaces synthetic backbones with context-conditioned PeptDeep predictions.
9. `reshard.py` runs a second time to reshuffle the final `train` split, because the bootstrap writes a target's synthetic copies into the same shard.
10. `filter_validation_arrow.py` removes normalized peptide leakage, assigns globally unique evaluation IDs, and writes species validation splits.

The production corpus routes rows into three holdouts before training rows are selected: a benchmark holdout withholding 10% of a peptide pool, a project holdout removing all of PXD006939, and a PTM holdout withholding the full PTM peptide pool. Sequence holdouts are peptide-disjoint on the I/L-normalized sequence; project holdouts remove whole projects regardless of peptide.

## Commands

Run from the repository root. Hardware options such as worker counts, caches, scratch paths, and shard counts may be added for the target machine.

```bash
uv run python scripts/preprocessing/filter_annotate_split.py \
  --input-root "$SOURCE" \
  --output-root "$V/_build/gathered" \
  --validation-hdf-dir "$VALIDATION_HDF" \
  --holdout "benchmark_holdout=sequences:$BENCHMARK_POOL:10" \
  --holdout "pxd006939_holdout=projects:PXD006939" \
  --holdout "ptm_holdout=sequences:$PTM_POOL:100"

uv run python scripts/preprocessing/cap_psm_per_group.py \
  --input "$V/_build/gathered" \
  --output "$V/_build/capped"

uv run python scripts/preprocessing/reshard.py \
  --input "$V/_build/capped" \
  --output "$V/_build/resharded"

uv run python scripts/preprocessing/build_observed_noise_dataset.py \
  --input "$V/_build/resharded" \
  --output "$V/_build/observed_noise"

uv run python scripts/preprocessing/peptdeep/build_tto_speclib.py \
  --input-root "$SOURCE" \
  --output "$V/_build/peptdeep/tto_lib.hdf"

uv run --script scripts/preprocessing/peptdeep/run_tto.py \
  --tto-speclib "$V/_build/peptdeep/tto_lib.hdf" \
  --model-dir "$PEPTDEEP_MODELS" \
  --output "$V/_build/peptdeep/context.json"

uv run --script scripts/preprocessing/peptdeep/calibrate_dropout.py \
  --train-dir "$V/_build/observed_noise/train" \
  --model-root "$PEPTDEEP_MODELS" \
  --context-path "$V/_build/peptdeep/context.json" \
  --output "$V/_build/peptdeep/dropout_table.csv"

uv run --script scripts/preprocessing/peptdeep/build_backbone_dataset.py \
  --input-root "$V/_build/observed_noise" \
  --model-root "$PEPTDEEP_MODELS" \
  --context-path "$V/_build/peptdeep/context.json" \
  --dropout-table "$V/_build/peptdeep/dropout_table.csv" \
  --output-root "$V/_build/backbones"

uv run python scripts/preprocessing/reshard.py \
  --input "$V/_build/backbones" \
  --output "$V" \
  --seed 43

uv run python scripts/preprocessing/filter_validation_arrow.py \
  --train-dir "$V/train" \
  --validation-dir "$V/_build/gathered/validation" \
  --output-dir "$V/validation" \
  --by-species
```

TTO contexts are offline PeptDeep inputs, not AlphaNovo training inputs. AlphaNovo context conditioning remains disabled.

## Spectrum labels

MGF/mzML-to-HDF, HDF-to-MGF, and both HDF/Arrow converters support the same two
modes. `--mode labeled` is the default and requires valid labels for every
converted spectrum. A missing or invalid label fails that file's conversion before
spectrum output is written. `--mode spectra-only` discards all labels without parsing them;
MGF output omits `SEQ`, and HDF/Arrow output clears `sequence`, `mods`, `mod_sites`
and sets `nAA=0`. Neither mode selects a subset of labels.

Spectra-only conversion removes `proteins`, `genes`, source peptide hashes,
`sequence_with_bags`, `score`, `beam_rank`, and the fragment-match metrics `pif`,
`sequence_coverage`, `sequence_gini`, `normalized_count` and `mass_accuracy`.
AlphaBase generates hashes from the empty labels when saving HDF. Observed peaks,
acquisition metadata and spectrum provenance are preserved.

MGF/mzML batch conversion attempts every input file and waits for all workers to
finish before raising one grouped error listing every failed file and its cause.

Missing acquisition charge remains `NaN` in HDF and Arrow; conversion preserves
supplied charges, including zero. MGF export omits `CHARGE` when it is missing or
zero. Test and prediction loaders skip entries with missing or zero charge before
batching and log the skipped count. Stored inputs, spectrum IDs, peak offsets and
normalized retention times are preserved. Training and validation remain strict.
An input with no usable charges produces no prediction file.

Benchmark references must retain these entries so absent predictions remain recall
misses. Metrics calculated only from the inference output cover retained entries.

MGF/mzML labels accept bare signed deltas (`M+15.995`), square-bracketed
deltas (`M[+15.995]`), names (`M[Oxidation]`), and UniMod IDs (`M[UNIMOD:35]`).
On import, numeric deltas resolve to the closest default-vocabulary modification
within `INSTRUMENT_MASS_TOL_DA` (0.02 Da) that matches the residue and terminal position. For example,
`C+57.021` becomes `Carbamidomethyl@C`, and `-17.027Q` becomes
`Gln->pyro-Glu@Q^Any_N-term` at residue site 1. Unmatched deltas retain their
supplied precision. The general peptide parser preserves all numeric deltas.

External evaluation uses that shared parser for MGF references and prediction
labels, including stacked and terminal annotations. Every MGF spectrum requires
a nonempty valid reference; failures identify the file, spectrum and original
label. Missing predictions remain abstentions, while malformed nonempty
predictions raise. InstaNovo UniMod labels and PiPrimeNovo bracketed labels pass
directly to the parser. An annotation outside the model alphabet survives
parsing and raises an explicit error if token encoding is requested.

Labeled MGF exports write ProForma in `SEQ`: known catalogue accessions use
UniMod IDs (`M[UNIMOD:35]`), and supplied numeric deltas use signed brackets
(`M[+15.995]`) without assigning an identity or changing their precision.
Named modifications without a UniMod accession are exported as their catalogue
mass delta; their names remain in the source HDF/Arrow annotations. Terminal and
stacked annotations retain their sites and multiplicity. Standardized accessions
can normalize catalogue aliases on reimport.

Training encodes stored residue annotations at their supplied `mod_sites`, even
when a catalogue name specifies a different terminal position. Length filtering
uses the same placement rules. Residue matching and site bounds remain checked;
parsing and conversion enforce catalogue terminal specificity.

## Validation

Before using a rebuilt corpus, verify that validation has zero overlap with every training corpus after trimming, uppercasing, and I/L normalization; validation `spec_idx` values are globally unique across species; the dropout table contains every required fragment-type/intensity-bin pair with finite probabilities; final row count equals observed rows plus planned synthetic copies; and sampled spectra preserve aligned, sorted peak and audit arrays.

Stage logs live in each stage directory. Observed-noise writes `observed_noise_summary.json`; calibration writes `dropout_table_summary.json`; backbone replacement writes `_build/peptdeep/build_backbone_summary.json`; validation writes `validation/filter_summary.json`. Dataset metadata beside each materialized split records row counts.
