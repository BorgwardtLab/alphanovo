# Shared benchmark preparation

AlphaNovo prepares the common cohort before any model runs. Use trusted source
paths, complete labels and explicit acquisition metadata. Private runners read
the resulting inputs and format native predictions against the saved mapping.

## Curated inputs

Prepare labeled HDF/MGF files with:

```bash
uv run python -m experiments.benchmark.prepare /path/to/prepare.yaml
```

Paths resolve beside the YAML. Each file has an explicit output name, cohort and
retention-time unit. MGF source times are seconds; HDF sources retain their own
units, and preparation converts minutes to seconds for the MGF export.

Preparation copies the optional `precursor_mz_observed` from AlphaBase raw-spectrum
annotation into the model HDF's `precursor_mz` and the MGF's `PEPMASS`. It retains
the reference m/z in `precursor_mz_reference` in the HDF and the reference table.
Inputs supplying only `precursor_mz` use that field with a warning. [AlphaBase annotation](https://github.com/MannLabs/alphabase/blob/d3deb8886d15e51021a8d3610369d30f6db1b70c/alphabase/spectral_library/annotate.py#L97-L110)

Exclusions are text files containing one I/L-normalized peptide backbone per line.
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

Exclusion files contain bare residue sequences, normalized for I/L during loading.
Preparation reports excluded PSMs and distinct backbones separately from duplicate
PSMs in each dataset/species cohort in `summary.json`. Training exclusion builds
fail if any selected training label cannot be parsed.

Preparation applies exclusions, then retains the first exact PSM occurrence
within each dataset/species, keyed by `source_file`, `source_spectrum_id`,
`sequence`, `mods` and `mod_sites`. Two labels for one spectrum remain two
entries. Every prepared file gets unique native entry IDs; acquisition IDs stay
in benchmark metadata. Preparation reads original MGF identities or acquisition
maps separately; HDF inputs without acquisition metadata use their stored
`spec_idx`. Generic converters store `spec_idx` and do not create
`source_spectrum_id` or export `SOURCE_SPECTRUM_ID`. Unknown acquisition charges
remain in the reference population and labeled files; missing model predictions
remain recall misses.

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

When `stratum_manifest` names the curated PTM manifest in the preparation YAML,
the output also contains `manifest.csv` with retained reference PSM counts.
Use this manifest with the new scoring products so display thresholds and
reported denominators describe the prepared population.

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
and seeded caps. It writes each overlapping stratum through the same preparation
writer. Configure these scientific choices before inference.

All preparation routes finish through the same table writer and move completed
outputs from a temporary directory. Reference annotations are authoritative;
analysis derives residue masses and I/L-normalized backbone groups when loading
them. These derived fields are not stored in `references.parquet`.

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

Each `benchmarks` entry declares `name`, `dataset`, `species`, `reference_hdf`,
`acquisition_manifest`, `acquisition_keys`, `source_index_column`,
`source_index_offset`, `charge_reference_column`, `precursor_match_mode`,
`rt_minutes_tolerance` and `mzml_positive_intensity_only`. Manifest paths resolve
beside their CSV; other paths resolve beside the YAML. Acquisition indices are
zero-based after applying the configured offset. The mzML flag retains the
source producer's zero-intensity convention. Rebuilding compares peaks at the
reference storage precision and checks retention time before exporting.

Set `raw: null` for mzML-only sources. RAW sources require `python`, `library_dir`,
`timeout_seconds`, `include_reference_and_exception_peaks` and
`extracted_manifest`. Set the last field to null to read RAW files, or to a CSV
mapping `acquisition_source` to `extracted_spectra` to reuse completed extraction.
Extracted spectra retain both zero-based `source_spec_idx` positions and the
original native scan strings in `source_spectrum_id`.
The configured AlphaRaw vendor environment runs `read_thermo.py`; it is separate
from AlphaNovo's uv environment. Existing source files and deployments stay intact.

## Nine Species acquisition reconstruction

Paths resolve beside the YAML file. `producer.command` is an executable argument
list, passed without a shell; use absolute paths for its runtime and executable.
The command adds the producer's input, output, mzML-format and MS2-selection
arguments. Release MGFs remain the peak source. The example shows one species;
configure every species and acquisition
present in the supplied map.

```yaml
dataset: nine_species
source_map: mouse_source_map.csv
output_dir: outputs/nine_species_prepared
producer:
  command: [/path/to/mono, /path/to/ThermoRawFileParser-1.3.4/ThermoRawFileParser.exe]
  version: 1.3.4
species:
  mus_musculus:
    source_species: Mus-musculus
    mgf: /path/to/Mus-musculus.mgf
raw_files:
  - project: PXD004565
    raw_name: example.raw
    path: /path/to/example.raw
```

The existing campaign's `acquisition/spectrum_source_map.csv` already has the
required schema:

| Column | Meaning |
| --- | --- |
| `species` | Release species name, matched by `source_species` |
| `mgf_row` | Zero-based spectrum position, covering each species MGF in order |
| `project`, `raw_name` | Original acquisition identity |
| `scan` | Original **one-based** Thermo scan number |
| `charge`, `precursor_mz` | Released acquisition charge and precursor m/z |
| `retention_time` | Released retention time in seconds |

This map is curated input data, not a filename or run-order guess. Missing scans, unconfigured acquisitions and incomplete MGF membership fail
preparation. Multiple labels may refer to the same acquisition scan. Scan numbers may repeat across different RAW
files. No peptide label is used to identify an acquisition.


The command for Nine Species is:

```bash
uv run python -m experiments.benchmark.prepare_nine_species /path/to/nine_species.yaml
```

It uses ThermoRawFileParser 1.3.4's selected-ion convention and validates release
precursors, charges and retention times against the acquired scans. Released
peaks remain exact. Original one-based RAW scan IDs remain metadata; benchmark
entry IDs identify the prepared predictions. It writes the same reference and
mapping tables, with HDF/MGF pairs under `<species>/`.

Pass prepared references, mappings and native outputs to the private prediction
formatter. The public scoring entry point consumes its standardized predictions.
Recreate inputs when acquisition fields or labels change and keep existing
campaign artifacts in place.

Source MGF/mzML conversion resolves numeric deltas within 0.02 Da of a compatible
default modification. Stored HDF/Arrow annotations are validated as supplied.
MGF exports use UniMod accessions where available and signed deltas otherwise.
References retain entries with missing or zero precursor charge; inference skips
them and scoring counts absent predictions as recall misses.
