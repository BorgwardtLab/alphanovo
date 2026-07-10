# DIA search workflow

The DIA search commands keep AlphaNovo preparation, spectral-library generation, DIA-NN execution, and reporting in one configured workflow. Run commands from the repository root; generated outputs belong outside the repository.

## Configuration

Per-dataset configs live in [`scripts/dia_search/configs/`](../scripts/dia_search/configs/) (e.g. `humanp1.yaml`, `humanp2.yaml`, `mouse.yaml`). Copy one and fill in absolute paths, or write a new file with the schema below. Every key is required: the loader reads values directly, so a missing section or key fails loudly with a `KeyError` rather than falling back to a default. The optional paths (`checkpoint`, `hdf_dir`, `binding_model`) must still be present as keys but may be `null`.

```yaml
paths:
  checkpoint: /path/to/model.ckpt   # only used by `submit`; set to null otherwise
  reference_fasta: /path/to/reference.fasta
  hdf_dir: /path/to/hdf_inputs      # only used by `submit`; set to null otherwise
  predictions:
    - /path/to/predictions/*_predictions.csv  # used when inference is skipped
  output_dir: /path/to/dia_search_output
  dia_files: /path/to/dia_file_list.csv

tools:
  diann_exe: /path/to/DIA-NN-2.3.x/diann-linux
  diann_scripts_dir: ../diann

inference:
  hydra_overrides:
    - data=mpib_metaptcm_v07
    - model.prediction_method=constrained

filter:
  min_score: 0.9
  require_full_coverage: true
  mass_equiv: true

speclib:
  hla_threshold: 0.9
  binding_model: null   # null uses the built-in pretrained human HLA model
  min_len: 8
  max_len: 14

slurm:
  defaults: default_slurm.yaml
  # Default is hpcl92. Use hpcl94c if you do not have access to hpcl92.
  # profile: hpcl94c
  # Optional overrides can be added here. Example:
  # diann:
  #   first_search:
  #     cpus: 12
```

FASTA extension uses the canonical `alphanovo.fasta` batch matcher. It searches
every original peptide before substring collapsing, so a hit for any original
covers its collapsed representative. Match precedence is exact,
I/L-normalized, anchor bag, then one mass-equivalent event. Anchor bags and
mass-equivalent changes are never combined. Any concrete candidate counts as
reference evidence for extension; ambiguity only matters to consumers such as
TTO that require a unique pseudo-label. Unsearchable bag patterns are skipped
instead of appended.

CAM-to-CG/GC variants, including multiple CAM sites, are part of
mass-equivalence matching. There is no separate CAM setting;
`mass_equiv: false` disables all mass-equivalent matching. `require_full_coverage` and the
CLI bag, mass-equivalence, and precursor-penalty flags retain their existing
behavior. Plain and gzipped FASTA inputs are validated before matching.

Shared SLURM defaults live in [`scripts/dia_search/configs/default_slurm.yaml`](../scripts/dia_search/configs/default_slurm.yaml). Dataset configs may override any nested value under `slurm`; values are merged recursively before validation. The default `hpcl92` profile uses `p.hpcl92` and pins DIA-NN jobs to `hpcl9201,hpcl9202,hpcl9203`. Users without hpcl92 access can set `slurm.profile: hpcl94c`, which uses `p.hpcl94c` with no nodelist pin. Explicit dataset-level overrides such as `slurm.partitions.cpu` or `slurm.diann.nodelist` still win after the selected profile is applied. The outer workflow is submitted with submitit. `slurm.partitions.cpu` is used for CPU-only workflow jobs and the inner DIA-NN searches; `slurm.partitions.gpu` is used for inference and spectral-library generation. The DIA-NN orchestration scripts are versioned under [`scripts/dia_search/diann/`](../scripts/dia_search/diann/). `tools.diann_scripts_dir` may be absolute or relative to the YAML config file. The workflow requires DIA-NN 2.3.x and validates `tools.diann_exe` before submitting search jobs. The merged `slurm.diann` resource values are written into `diann.config`; the shell orchestrator reads partition, nodelist, CPU, memory, and time settings from that file before submitting the first- and second-search `sbatch` calls. Wrapper Slurm logs stay in the wrapper `logs/` directory and are not copied into `paths.output_dir`.

## Run the steps

Run inference with the existing Hydra entry point, using the checkpoint and HDF input paths from the configuration:

```bash
uv run python scripts/inference.py \
  inference.model.checkpoint=/path/to/model.ckpt \
  inference.peak_path=/path/to/hdf_inputs \
  inference.output_path=/path/to/predictions \
  inference.save_speclib=true
```

Then run the configured preparation, library, search, and analysis steps:

```bash
uv run python scripts/dia_search.py extend-fasta --config scripts/dia_search/configs/humanp1.yaml
uv run python scripts/dia_search.py generate-speclib --config scripts/dia_search/configs/humanp1.yaml
uv run python scripts/dia_search.py search --config scripts/dia_search/configs/humanp1.yaml
uv run python scripts/dia_search.py analyze --config scripts/dia_search/configs/humanp1.yaml
```

To submit those stages as SLURM jobs with submitit-managed `afterok` dependencies (including an inference array for every HDF file), run:

```bash
uv run python scripts/dia_search.py submit --config scripts/dia_search/configs/humanp1.yaml
```

When submit starts from `inference`, the `extend-fasta` job reads generated CSVs from `paths.output_dir/predictions/*_predictions.csv`. When inference is skipped, `extend-fasta` uses the configured `paths.predictions` value.

To resume from a later step, pass the first step to submit and earlier steps are skipped:

```bash
uv run python scripts/dia_search.py submit --config scripts/dia_search/configs/humanp1.yaml --skip-to speclib
```

Valid `--skip-to` values are `inference`, `extend-fasta`, `speclib`, `search`, and `analysis`.

The search command delegates the DIA-NN job submission to the configured established `run_diann_from_filelist.sh` workflow. To reuse first-pass quantification results, add `--skip-first-search` to the search command. The analysis command writes `dia_search_report.txt` beside the generated FASTA and spectral library.
