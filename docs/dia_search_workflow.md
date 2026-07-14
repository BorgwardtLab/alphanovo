# DIA search workflow

The DIA search commands keep AlphaNovo preparation, spectral-library generation, DIA-NN execution, and reporting in one configured workflow. Run commands from the repository root; generated outputs belong outside the repository.

The workflow supports two spectral-library modes, selected by `speclib.mode`:

- `hla` — reference peptides are selected with an MHC binding classifier (no digestion), spectra are predicted with the HLA peptdeep models, and DIA-NN searches with a non-specific 20-residue cut plus the Cysteinyl modification. Configs: `humanp1.yaml`, `humanp2.yaml`, `mouse.yaml`, `humanp1_ifng.yaml`.
- `tryptic` — the whole extended FASTA (reference proteins plus the appended AlphaNovo peptide entries) is tryptically digested together with the generic peptdeep models, and DIA-NN searches with trypsin (`--cut K*,R*`), fixed carbamidomethyl (`--unimod4`), N-term Met excision, and the configured variable modifications. Each AlphaNovo entry is a single-peptide "protein", so its intact sequence is kept when it has at most `missed_cleavages` internal cleavage sites and is otherwise represented by its tryptic fragments — matching the established DIA-NN library-from-FASTA behaviour. Config: `lab_cohort_tryptic.yaml`.

## Configuration

Per-dataset configs live in [`scripts/dia_search/configs/`](../scripts/dia_search/configs/). Copy one and fill in absolute paths, or write a new file with the schema below. Every key is required: the loader reads values directly, so a missing section or key fails loudly with a `KeyError` rather than falling back to a default. The optional paths (`checkpoint`, `hdf_dir`, `binding_model`) must still be present as keys but may be `null`.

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
  mode: tryptic                       # 'hla' or 'tryptic'
  hla_threshold: 0.9                  # [hla] binding probability threshold; unused in tryptic mode
  binding_model: null                 # [hla] null uses the built-in pretrained human HLA model
  min_len: 7                          # peptide length window (hla: 8-14, tryptic: e.g. 7-30)
  max_len: 30
  charge_min: 1                       # precursor charge range for the library (both modes)
  charge_max: 4
  missed_cleavages: 1                 # DIA-NN missed cleavages; tryptic library digestion too
  max_var_mods: 1                     # [tryptic] max variable modifications per peptide
  var_mods:                           # [tryptic] peptdeep variable modification names
    - Oxidation@M
    - Acetyl@Protein_N-term

slurm:
  defaults: default_slurm.yaml
  # Default is hpcl92. Use hpcl94c if you do not have access to hpcl92.
  # profile: hpcl94c
  # A full tryptic digest of SwissProt+isoforms is millions of precursors; bump speclib GPU time/mem:
  # resources:
  #   speclib:
  #     cpus: 8
  #     mem: 128GB
  #     time: "24:00:00"
  #     gres: "gpu:1"
```

`speclib.mode` switches both the peptdeep library generation and the DIA-NN digestion flags. Only `tryptic` mode reads `missed_cleavages`, `max_var_mods`, and `var_mods` for library generation; only `hla` mode reads `hla_threshold` and `binding_model`. The `charge_min`/`charge_max` window drives the peptdeep library in both modes and the DIA-NN precursor-charge range in `tryptic` mode (HLA searches keep the established 1-4 window). Every key must still be present regardless of mode. Kathrin's manual plasma runs used DIA-NN 2.2.0; this workflow requires 2.3.x.

For `hla` mode, CAM-to-CG/GC variants are part of mass-equivalence matching. There is no separate CAM setting; `mass_equiv: false` disables all mass-equivalent matching.

Shared SLURM defaults live in [`scripts/dia_search/configs/default_slurm.yaml`](../scripts/dia_search/configs/default_slurm.yaml). Dataset configs may override any nested value under `slurm`; values are merged recursively before validation. Each profile sets both its CPU and GPU partitions plus the DIA-NN nodelist. The default `hpcl92` profile uses `p.hpcl92` (CPU) and `p.hpcl93` (GPU) and pins DIA-NN jobs to `hpcl9201,hpcl9202,hpcl9203`. Users without hpcl92 access can set `slurm.profile: hpcl94c`, which uses `p.hpcl94c` with no nodelist pin (adjust its `partitions.gpu` if the GPU partition differs too). Explicit dataset-level overrides such as `slurm.partitions.cpu`, `slurm.partitions.gpu`, or `slurm.diann.nodelist` still win after the selected profile is applied. The outer workflow is submitted with submitit. `slurm.partitions.cpu` is used for CPU-only workflow jobs and the inner DIA-NN searches; `slurm.partitions.gpu` is used for inference and spectral-library generation. The DIA-NN orchestration scripts are versioned under [`scripts/dia_search/diann/`](../scripts/dia_search/diann/). `tools.diann_scripts_dir` may be absolute or relative to the YAML config file. The workflow requires DIA-NN 2.3.x and validates `tools.diann_exe` before submitting search jobs. The merged `slurm.diann` resource values are written into `diann.config`; the shell orchestrator reads partition, nodelist, CPU, memory, and time settings from that file before submitting the first- and second-search `sbatch` calls. Wrapper Slurm logs stay in the wrapper `logs/` directory and are not copied into `paths.output_dir`.

## Spectral-library environment

`generate-speclib` runs [`scripts/dia_search/generate_speclib.py`](../scripts/dia_search/generate_speclib.py), which imports `peptdeep` (AlphaPeptDeep). `peptdeep` pins `numpy<2` on Python 3.11 and cannot share the repository's Python 3.13 / numpy 2 / torch environment, so it is not a repository dependency. Instead, `generate_speclib.py` is a self-contained [PEP 723](https://peps.python.org/pep-0723/) script: its inline `# /// script` header declares `peptdeep[hla]`, CUDA `torch` (from the PyTorch cu130 index), `pandas`, `typer`, and `loguru`, pinned to Python 3.11. The `generate-speclib` step launches it with `uv run --script`, so uv provisions and caches that locked environment on first use (independent of the repository environment) — no separate interpreter or config key is required. The first run pays a one-time environment build; subsequent runs reuse the uv cache. Both `hla` and `tryptic` modes use it, and it still needs GPU access on the SLURM node for peptdeep prediction.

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
