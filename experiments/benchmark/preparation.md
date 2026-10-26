# Nine Species preparation

Run one preparation command from the benchmark checkout:

```bash
uv run python -m experiments.benchmark.prepare_nine_species /path/to/prepare.yaml
```

The command starts from labelled release MGFs, their curated source-spectrum map,
and the original Thermo RAW files. It invokes the configured
**ThermoRawFileParser 1.3.4** executable, joins selected acquisition scans, checks
the released measurements, and uses the existing MGF converter to write fresh
reference and inference HDFs. It does not require the campaign-local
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

Every required label must have valid reference chemistry. Model-vocabulary
limitations never remove references. Unknown acquisition charge remains in the
reference population and is excluded explicitly from inference inputs.

The fresh output directory contains:

- `references.parquet`: the complete standardized scoring references, including
  original I/L-normalized backbones and full-chemistry residue masses.
- `<species>/reference/<species>.mgf` and `.hdf`: all labelled reference spectra
  with acquisition windows and dense identifiers.
- `<species>/inference/<species>.mgf` and `.hdf`: spectra with known acquisition
  charge and empty label fields. If none are available, the MGF is empty and no
  inference HDF is written.
- `<species>/spectrum_map.csv`: reference and inference identifiers, original
  titles/scans, acquisition identities and charge availability. An empty
  `inference_spectrum_id` means the reference has no available inference input.
- `summary.json`: reference, inference and unavailable-spectrum counts. The CLI
  also writes an adjacent `.log` file and logs to standard output.

Preparation installs the output directory only after every configured species
passes. Use `references.parquet` for scoring and the mapping when formatting
native predictions: absent predictions remain recall misses. Training target
eligibility and declared training-overlap exclusions are separate operations.

RAW conversion can be expensive. Run this command in an appropriate CPU Slurm
allocation with space for one converted acquisition and one species library.
The portable tests replace the native executable with tiny mzML fixtures; they
do not rerun the recorded RAW campaign.
