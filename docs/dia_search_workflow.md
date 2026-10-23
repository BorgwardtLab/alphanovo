# DIA search workflow

The DIA search workflow composes dataset, search, and SLURM settings with Hydra, then submits a fixed dependency chain with Submitit. Run it from the repository root; generated outputs belong outside the repository.

```mermaid
flowchart LR
    I[Inference array] --> F[Extend FASTA]
    F --> L[Generate spectral library]
    L --> S[DIA-NN search]
    S --> A[Analyze report]
```

`config/dia_search.yaml` gives each fixed stage its own `hydra-submitit-launcher` configuration. The workflow uses direct Submitit orchestration because one Hydra multirun cannot assign heterogeneous resources and dependencies to its array members. Do not add `-m`; the entry point submits the chain itself.

Executor construction uses the shared [Submitit helpers](../alphanovo/utils/submitit.py).
Other workflows can reuse the launcher translation with explicit job dependencies,
or use `SlurmCommand` to execute literal command arguments in a selected checkout.

The workflow submits one DIA-NN search job. DIA-NN selects mass accuracy and scan windows automatically when their configured values are zero.

## Run a workflow

Dataset configs are in [`config/dia_search/dataset/`](../config/dia_search/dataset/). Select one through Hydra:

```bash
uv run python scripts/dia_search.py dia_search/dataset=humanp1
```

Available datasets are:

- `humanp1`
- `humanp2`
- `humanp1_ifng`
- `mouse`
- `lab_cohort_tryptic`
- `cross_species` (set `cross_species.species`, for example `E_coli`)

`humanp1_ifng` and `lab_cohort_tryptic` reuse existing prediction files and do not configure inference inputs. Start those profiles at `extend_fasta` or a later stage, for example:

```bash
uv run python scripts/dia_search.py \
  dia_search/dataset=lab_cohort_tryptic \
  workflow.from_stage=extend_fasta
```

GPU and CPU partitions are independent workflow settings. The defaults follow the Hyde cluster Code of Conduct: single-GPU inference and spectral-library stages use `p.hpcl91`, while CPU-only stages use `p.hpcl94c`. GPU choices include `p.hpcl8`, `p.hpcl91`, `p.hpcl93`, and `p.hpcl94g`; CPU choices include `p.hpcl92` and `p.hpcl94c`.

Select `p.hpcl93` for the GPU stages explicitly with:

```bash
uv run python scripts/dia_search.py \
  dia_search/dataset=humanp1 \
  workflow.hardware.gpu_partition=p.hpcl93 \
  workflow.hardware.cpu_partition=p.hpcl94c
```

Inference arrays are capped at 10 GPUs. `p.hpcl8` and `p.hpcl93` share the CoC's combined co-tenant limit; check availability and leave headroom before using either profile during working hours.

The command validates static inputs before submitting anything and prints each stage's SLURM job ID as it is created. Submitit logs are written below `paths.output_dir/logs/submitit/`.
The latest submission chain is also written atomically to `paths.output_dir/dia_search_submission.json`; a partial submission retains every accepted job ID if a later submission fails.

The `humanp1`, `humanp2`, and `mouse` profiles set HDF-loading overrides and batch size. The workflow supplies checkpoint, input, and output paths; model and inference settings use the standard defaults.

## Restart or isolate stages

The default submits the complete chain. To restart at a stage and submit everything downstream:

```bash
uv run python scripts/dia_search.py \
  dia_search/dataset=lab_cohort_tryptic \
  workflow.from_stage=search
```

To submit exactly one stage:

```bash
uv run python scripts/dia_search.py \
  dia_search/dataset=lab_cohort_tryptic \
  workflow.only_stage=search
```

Stage values are `inference`, `extend_fasta`, `speclib`, `search`, and `analysis`. Do not combine a non-default `workflow.from_stage` with `workflow.only_stage`.

Restart submissions require the selected stage's upstream artifacts to exist. A downstream restart validates external inputs for all selected stages before submitting the first job.
Search destinations are never reused; rerun the search with a new `paths.output_dir`.

## Hydra overrides

Use ordinary Hydra overrides for DIA-NN parameters:

```bash
uv run python scripts/dia_search.py \
  dia_search/dataset=humanp1 \
  diann.mass_acc=10 \
  diann.scan_window=8
```

Peptide-length and precursor-charge defaults resolve from `speclib.min_len`, `speclib.max_len`, `speclib.charge_min`, and `speclib.charge_max`. HLA dataset configs use DIA-NN charges 1–4.

Stage resources use the Hydra Submitit launcher vocabulary. For example:

```bash
uv run python scripts/dia_search.py \
  dia_search/dataset=lab_cohort_tryptic \
  workflow.from_stage=extend_fasta \
  workflow.stages.speclib.launcher.cpus_per_task=8 \
  workflow.stages.speclib.launcher.mem_gb=160 \
  workflow.stages.speclib.launcher.timeout_min=1800 \
  workflow.stages.search.launcher.cpus_per_task=64
```

Common fields include `partition`, `timeout_min`, `cpus_per_task`, `gpus_per_node`, `gpus_per_task`, `mem_gb`, `name`, `submitit_folder`, `array_parallelism`, `setup`, and `additional_parameters`. The launcher is a structured `SlurmQueueConf`, so overrides are limited to its declared fields.

## Search CPU allocation

`build_diann_command` sets DIA-NN's `--threads` to `len(os.sched_getaffinity(0))`,
the number of hardware threads available in the job's CPU affinity mask.

SLURM allocates whole cores under `CR_CORE_MEMORY`. On a hyperthreaded node
such as `p.hpcl94c` (`ThreadsPerCore=2`), `cpus_per_task=64` yields a 128-CPU mask and DIA-NN runs
128 threads; on a non-hyperthreaded node such as `p.hpcl8` the same request yields 64. Deriving the
count from the mask gives DIA-NN the available hardware-thread count on either node.

The search launcher sets `setup: ["export SLURM_CPU_BIND=none"]`. Submitit runs each stage under
`srun`, which otherwise binds the step to one hardware thread per core and would strand half of a
hyperthreaded allocation. `--hint=multithread` does not change this binding, and
`srun --threads-per-core` is rejected when it exceeds the job allocation.

## Reference and contaminant FASTAs

Supply the reference proteome and contaminant databases with repeated `--fasta` options:

```bash
uv run python -m alphanovo.cli.extend_fasta \
  --predictions predictions.csv \
  --fasta reference.fasta \
  --fasta crap.fasta \
  --fasta ccp.fasta.gz \
  --output-fasta extended.fasta \
  --score-min 0.9
```

Peptides are filtered against all supplied references using the selected matching options. Reference records are copied in input order, followed by novel AlphaNovo peptides. Plain and gzip-compressed inputs can be mixed. Conflicting sequences for a protein ID and output paths that overwrite an input are rejected.

In Hydra, set `paths.reference_fastas`:

```bash
uv run python scripts/dia_search.py \
  dia_search/dataset=lab_cohort_tryptic \
  workflow.from_stage=extend_fasta \
  'paths.reference_fastas=[reference.fasta,crap.fasta,ccp.fasta.gz]'
```

Dataset defaults include their reference FASTA. Add contaminant FASTAs through `paths.reference_fastas`; library generation treats their proteins as references, digesting them in tryptic mode and applying the reference binding filter in HLA mode.

Entrapment screening uses `crap_ccp.fasta` and `haogroup_universal.fasta` for filtering only. Library generation disables AlphaBase's `include_contaminants` flag, which adds its bundled `contaminants.fasta`.

## Search modes

The `speclib.mode` setting selects library generation and DIA-NN digestion behavior:

- `hla` selects reference peptides with an MHC binding classifier, predicts spectra with the HLA peptdeep models, and uses a non-specific 20-residue DIA-NN cut with the Cysteinyl modification.
- `tryptic` digests reference proteins with trypsin and predicts spectra with the generic peptdeep models.

Both modes use AlphaNovo additions as intact peptides, including those with internal K/R sites.

FASTA extension filters each prediction independently, retaining overlapping novel peptides such as `PEPTIDEK` and `MPEPTIDEK`. Duplicate sequences, including I/L-equivalent predictions, merge with their sample IDs.

AlphaNovo peptides retain leading methionines and must meet peptide-length and precursor m/z limits.

Reference and AlphaNovo inputs use separate modification rules. Identical peptidoform/charge candidates merge while preserving their source associations.

Regenerate the extended FASTA, spectral library, and DIA search outputs to use these peptide-handling rules.

For HLA mode, CAM-to-CG/GC variants are part of mass-equivalence matching. `filter.mass_equiv=false` disables all mass-equivalent matching.

Search preflight requires DIA-NN 2.3.x and a runnable .NET SDK version 8.0.407 or newer. `tools.dotnet_root` configures the .NET runtime used for Thermo RAW input; when it is `null`, preflight resolves `dotnet` from `PATH`. The dataset profiles use the group-readable Hyde installation at `/fs/pool/pool-mann-borgwardt/alphanovo/tools/dotnet8`. Override it with an accessible local .NET root in other environments through ordinary Hydra syntax:

```bash
uv run python scripts/dia_search.py \
  dia_search/dataset=humanp1 \
  tools.dotnet_root=/path/to/dotnet/root
```

The workflow stores .NET CLI state in a mode-`0700`, per-user directory below `TMPDIR` (or the system temporary directory). First-time experience, logo, and telemetry output are disabled.

## Spectral-library environment

[`scripts/dia_search/generate_speclib.py`](../scripts/dia_search/generate_speclib.py) is an isolated PEP 723 entry point with a sibling `peptide_inputs.py` helper. It pins Python 3.11 and declares `peptdeep[hla]`, CUDA PyTorch, pandas, Typer, and Loguru independently of the repository's Python 3.13 environment; it does not require installing the `alphanovo` package.

The `speclib` stage launches it with `uv run --python 3.11 --script`. The first run provisions the environment; later runs reuse uv's cache. The workflow requests a GPU for peptdeep prediction; the standalone generator also accepts `--device cpu` for small smoke runs.

In HLA mode, `speclib.binding_model=null` uses peptdeep's built-in human pretrained HLA model. To use another peptdeep-compatible HLA classifier checkpoint, pass `speclib.binding_model=/path/to/model`; the workflow loads that path with peptdeep's `HLA1_Binding_Classifier.load` method.

## Outputs

The workflow writes its main artifacts below `paths.output_dir`:

- `predictions/`: AlphaNovo inference outputs.
- `extended.fasta`: reference FASTA plus accepted AlphaNovo peptides.
- `speclib.tsv`: predicted spectral library.
- `search_<dia-file-list-stem>_diann/`: DIA-NN report, generated library, matrices, and related search outputs.
- `dia_search_report.txt`: concise analysis summary.
