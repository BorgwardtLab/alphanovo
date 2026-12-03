# Shared benchmark preparation

AlphaNovo prepares the common cohort before any model runs. Use trusted source
paths, complete labels and explicit acquisition metadata. Private runners read
the resulting inputs and format native predictions against the saved mapping.

## Curated inputs

Prepare labeled HDF/MGF files with:

```bash
uv run python -m experiments.benchmark.prepare /path/to/prepare.yaml
```

The paper's nine-species inputs are prepared with `prepare.py` from existing HDFs.

Paths resolve beside the YAML. Each file has an explicit output name, cohort and
retention-time unit. MGF source times are seconds; HDF sources retain their own
units, and preparation converts minutes to seconds for the MGF export.

Preparation requires `precursor_mz_observed`, which MGF and mzML import and AlphaBase
raw-spectrum annotation supply. It exports this acquisition m/z as MGF `PEPMASS`
and retains any supplied reference m/z as `precursor_mz_reference` in the HDF and
reference table. [AlphaBase annotation](https://github.com/MannLabs/alphabase/blob/d3deb8886d15e51021a8d3610369d30f6db1b70c/alphabase/spectral_library/annotate.py#L97-L110)

Exclusion files contain one bare peptide backbone per line. Preparation normalizes
I to L when loading them.
Use an empty list when the configured cohort needs no exclusions.
For HDF sources with differently named acquisition fields, `source_identity`
maps `source_file` and `source_spectrum_id` to their source columns. The selected
identifiers are retained as strings while complete HDF/MGF files and reference
tables are regenerated. Declare the stored acquisition identifier, rather than
the entry's position within the curated HDF.

```yaml
output_dir: outputs/prepared
inputs:
  - path: /shared/curated/mouse.hdf
    dataset: five_deleaked
    species: mus_musculus
    name: mouse
    rt_unit: minutes
    exclusions: [/shared/training_exclusions.txt]
    source_identity:
      source_file: acquisition_source
      source_spectrum_id: source_spec_idx
```

The existing Arrow converter remains available for materialized source splits:

```bash
uv run python scripts/preprocessing/convert_hdf_arrow.py arrow-to-hdf \
  --input /shared/curated/arrow --output outputs/curated.hdf
```

### Label confidence

An input with `label_search` keeps only labels that its search engine reports as
targets with a probability of at least `probability_min`. FragPipe `psm.tsv` supplies
`Probability`; MaxQuant `evidence.txt` supplies `1 - PEP` and flags decoys with
`Reverse`. Labels join their search row by raw file (`raw_file_column`, the name the
search engine used), scan (`source_spectrum_id + scan_offset`) and bare sequence.
A label without a search row stops preparation. The four species benchmarks keep
labels from 0.99, 45,572 of 73,877 reference PSMs.

```yaml
    label_search:
      path: ../inputs/species_search/N_crassa_maxquant_evidence.txt
      engine: maxquant
      raw_file_column: raw_name
      scan_offset: 1
      probability_min: 0.99
```

### PSM selection

Preparation reports rejected labels, excluded PSMs and distinct backbones separately
from duplicate PSMs in each dataset/species cohort in `summary.json`. Training
exclusion builds fail if any selected training label cannot be parsed.

Preparation removes rejected labels and applies exclusions, then retains the first exact PSM occurrence
within each dataset/species, keyed by `source_file`, `source_spectrum_id`,
`sequence`, `mods` and `mod_sites`. Two labels for one spectrum remain two
entries. Every prepared file gets unique native entry IDs; acquisition IDs stay
in benchmark metadata. Preparation reads original MGF identities or acquisition
maps separately; HDF inputs without acquisition metadata use their stored
`spec_idx`. Generic converters store `spec_idx` and do not create
`source_spectrum_id` or export `SOURCE_SPECTRUM_ID`. References and labeled files
retain spectra with missing or zero acquisition charge. Inference skips those
spectra. See the [scoring denominators](methodology.md#matching-and-denominators)
for how this affects recall.

**TODO (user review pending):** Replace the acquisition-ID duplicate check in
`write_prepared_inputs` with exact content comparison before assigning native
entry IDs. Proposed rule:

- Within each dataset/species, fingerprint the ordered m/z and intensity arrays
  and precursor metadata: m/z, charge, retention time in seconds and isolation
  window. Verify exact equality for matching fingerprints; apply no rounding,
  peak reordering or intensity normalization.
- Retain the first PSM for each content group and complete reference label
  (`sequence`, `mods`, `mod_sites`); keep different labels as separate entries.
  Keep fingerprints local to preparation.
- Review whether identical inputs from different acquisitions should merge and
  whether reported spectrum counts should describe unique contents or physical
  acquisitions. The current duplicate rule remains active until that review.

The fresh output directory contains:

- `references.parquet`: every retained entry with complete labels and acquisition
  metadata, keyed by `(dataset, species, input_file, input_entry_id)`. HLA sample
  and allele annotations present in the source HDF are retained for figure analyses.
  `source_input_entry_id` and `source_input_position` retain the original HDF ID
  and zero-based source position for explicit alignment of completed predictions.
- `input_mapping.parquet`: the same keys plus `input_format`, `native_file`,
  `native_path`, `native_id`, `native_title` and `native_scans`. Native paths name
  the exact prepared files; runners enumerate them for each cohort and input file.
- `references.yaml`: cohort declarations for public scoring.
- `<dataset>/<species>/<name>.hdf` and `.mgf`: equivalent labeled inputs.
- `summary.json`: PSM and unique acquisition-spectrum counts.

The canonical `input_file` is the prepared HDF basename; `input_entry_id` is its
string `spec_idx`. The mapping records HDF `spec_idx` and one-based MGF block
positions, with MGF title/scan aliases for producers that emit those identifiers.
IDs can overlap across files. Run native inference separately for each prepared
file and pass that filename to its formatter. Neither inference nor scoring
deduplicates prepared entries. Files with no retained entries produce no native
input; every requested cohort must retain at least one PSM.

Training-corpus collection and PTM stratum construction are also public:

```bash
uv run python -m experiments.benchmark.build_training_exclusions build --config /path/to/training_sources.yaml
uv run python -m experiments.benchmark.build_ptm_holdout --help
```

PTM construction retains the existing isobaric groups, project/charge allocation
and seeded caps. Configure these scientific choices before inference.
`build_ptm_holdout.py` uses the shared native HDF/MGF writer for each stratum
and writes its own reference, mapping and manifest tables.

`prepare.py`, `prepare_hla.py` and `rebuild_inputs.py` share a reference and
mapping table writer. Analysis derives residue masses and I/L-normalized
backbone groups from the annotations in `references.parquet` when loading it.

## HLA references and source spectra

When HLA spectra and curated labels are stored separately, configure their
native run/scan join and prepare complete labeled inputs:

```yaml
references: /shared/hla/full.parquet
references_deleaked: /shared/hla/heldout.parquet
reference_run_column: rawbase
reference_id_column: scan
input_id_column: spec_idx
dataset: hla1_pxd6939
species: hla1_pxd6939
rt_unit: minutes
output_dir: outputs/hla_prepared
inputs:
  - {path: /shared/hla/run.hdf, run: run, name: run}
```

```bash
uv run python -m experiments.benchmark.prepare_hla /path/to/hla_prepare.yaml
```

The declared inputs select acquisition runs from the curated reference tables.
Each label must match a stored native spectrum ID. Distinct labels for one scan
become separate labeled inputs with repeated peaks and retained original source
positions. The output includes full and held-out references, input mappings and
the cohort JSON used by HLA scoring and motif analyses.

## Recover acquisition metadata

When curated references need acquisition precursor fields, rebuild complete
files through the configured RAW/mzML producer:

```bash
uv run python -m experiments.benchmark.rebuild_inputs /path/to/rebuild.yaml \
  --output-dir outputs/rebuilt
```

Acquisition paths resolve beside the manifest CSV. Other paths resolve beside
the YAML. Acquisition indices are zero-based after the configured offset.
Rebuilding checks retention time and compares peaks at reference storage precision
before exporting. The mzML intensity filter follows the source producer's
zero-intensity convention.

For RAW sources, the configured AlphaRaw environment runs `read_thermo.py`.
An extraction manifest can instead point to previously extracted spectra. These
retain both the zero-based `source_spec_idx` and the original scan string in
`source_spectrum_id`.

Pass prepared references, mappings and native outputs to the private prediction
formatter. The public scoring entry point consumes its standardized predictions.
Recreate inputs when acquisition fields or labels change and keep existing
campaign artifacts in place.

Source MGF/mzML conversion resolves numeric deltas within 0.02 Da of a compatible
default modification. Stored HDF/Arrow annotations are validated as supplied.
MGF exports use UniMod accessions where available and signed deltas otherwise.

## Workflow submission

For DDA, DIA and entrapment workflows, `workflow.executor` supplies the Submitit
`AutoExecutor` constructor arguments. `workflow.stages.<stage>` supplies each
job's resources through `update_parameters`. Submission errors for the selected
partition or GPU request propagate to the caller.
