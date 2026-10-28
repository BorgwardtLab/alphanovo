# Nine Species preparation

Run one preparation command from the benchmark checkout:

```bash
uv run python -m experiments.benchmark.prepare_nine_species /path/to/prepare.yaml
```

The command starts from labelled release MGFs, their curated source-spectrum map,
and the original Thermo RAW files. It invokes the configured
**ThermoRawFileParser 1.3.4** executable, joins selected acquisition scans, checks
the released measurements, and uses the existing MGF converter to write fresh
labeled MGF/HDF inputs. It does not require the campaign-local
`normalize_mgf.py`, `build_alpha_native_hdf.py`, or `release_precursor_rule.py`.

The producer owns its selected-ion convention. Its
[pinned implementation](https://github.com/CompOmics/ThermoRawFileParser/blob/2f1d1a030ca7dfaef5143a763412968ebc05cc7d/Writer/SpectrumWriter.cs#L111-L146)
chooses between trailer monoisotopic m/z and the reaction precursor. Preparation
checks the producer version and reads its mzML output; it does not duplicate that
formula or substitute a different precursor into the release spectra.

## Configuration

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

This map is curated input data, not a filename or run-order guess. Duplicate
acquisition identities, missing scans, unconfigured acquisitions and incomplete
MGF membership fail preparation. Scan numbers may repeat across different RAW
files. No peptide label is used to identify an acquisition.

## Scientific checks and outputs

The final spectra preserve the release's numeric peaks, precursor m/z, charge and
retention time. Conversion must preserve every released peak's value and order
exactly. RAW metadata supplies the acquisition join and isolation windows. RAW
m/z must agree after float32 projection, as in the audited campaign. Charge must
agree exactly, and RAW retention time is converted from minutes with a maximum
discrepancy of 0.001 seconds. Differences in RAW and release peak processing do
not exclude reference spectra.

Every required label must have valid reference chemistry. Model vocabulary,
target length and target coverage never select the benchmark cohort. Unknown
acquisition charge remains in the labeled inputs and reference denominator;
native inference produces no prediction for unavailable spectra.

The fresh output directory contains:

- `references.yaml`: entries declaring a labeled path, dataset and species.
- `<species>/<species>.mgf` and `.hdf`: the same complete labeled cohort with
  original source identity strings and acquisition metadata.
- `summary.json`: reference, executable-native and unavailable-spectrum counts.

The preparation verifies exact cohort-key equality between both formats and
preserves released peaks and acquisition values. Original IDs remain attached
through filtering, batches, chunks, beams, gathering and native export. No
translation index or separately prepared reference-mass table is written.

Pass the labeled paths and native outputs to the private
[prediction formatter](https://github.com/BorgwardtLab/alphanovo_baselines/blob/main/integration/experiments/benchmark/FORMATTING.md).
It preserves native text and source vocabularies and writes standardized
predictions. AlphaNovo derives reference chemistry internally. Duplicate or
extra prediction identities are errors; missing predictions retain the complete
reference denominator. Use configurable fresh output paths for preparation,
formatting and scoring. Existing campaign artifacts remain unchanged.
