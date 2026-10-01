# DIA search workflow

The DIA search workflow composes dataset, search, and SLURM settings with Hydra, then submits a fixed dependency chain with Submitit. Run it from the repository root; generated outputs belong outside the repository.

The sibling [DDA search workflow](dda_search_workflow.md) uses the same reference-only
digestion and intact AlphaNovo input policy with MSFragger and FragPipe. Each workflow
retains its own modification eligibility and target/decoy definitions.

```mermaid
flowchart LR
    I[Inference array] --> F[Extend FASTA]
    F --> L[Generate spectral library]
    L --> S[DIA-NN search]
    S --> A[Analyze report]
```

`config/dia_search.yaml` gives each fixed stage its own `hydra-submitit-launcher` configuration. The workflow uses direct Submitit orchestration because one Hydra multirun cannot assign heterogeneous resources and dependencies to its array members. Do not add `-m`; the entry point submits the chain itself.

The previous first-search array was removed because its `.quant` files were not consumed when `diann.use_quant=false`. The remaining scalar search preserves the former final-search semantics, including DIA-NN's automatic mass-accuracy and scan-window selection when their configured values are zero.

## Run a workflow

Dataset configs live under [`config/dia_search/dataset/`](../config/dia_search/dataset/). Select one through Hydra:

```bash
uv run python scripts/dia_search.py dia_search/dataset=humanp1
```

Available datasets are:

- `humanp1`
- `humanp2`
- `humanp1_ifng`
- `mouse`
- `lab_cohort_tryptic`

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

Inference array concurrency remains capped at 10 GPUs. `p.hpcl8` and `p.hpcl93` share the CoC's combined co-tenant limit; check availability and leave headroom before using either profile during working hours.

The command validates static inputs before submitting anything and prints each stage's SLURM job ID as it is created. Submitit logs are written below `paths.output_dir/logs/submitit/`.
The latest submission chain is also written atomically to `paths.output_dir/dia_search_submission.json`; a partial submission retains every accepted job ID if a later submission fails.

The `humanp1`, `humanp2`, and `mouse` dataset configs contain only the Hydra overrides needed to load their HDF inputs at the validated batch size. Model architecture, decoding, preprocessing, and output behavior remain owned by the normal model and inference defaults. Checkpoint, input HDF, and output paths remain workflow-derived overrides for each submitted array task. Datasets that reuse existing predictions keep an empty override list.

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

Peptide-length and precursor-charge defaults resolve from `speclib.min_len`, `speclib.max_len`, `speclib.charge_min`, and `speclib.charge_max`. HLA dataset configs explicitly retain the established DIA-NN charge range of 1–4.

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

DIA-NN's thread count is derived from the allocation. `build_diann_command` passes `--threads` from
`diann_threads()`, which reads the job's CPU affinity mask, so the search always sizes itself to
the allocation SLURM actually granted.

This matters because SLURM allocates whole cores under `CR_CORE_MEMORY`. On a hyperthreaded node
such as `p.hpcl94c` (`ThreadsPerCore=2`), `cpus_per_task=64` yields a 128-CPU mask and DIA-NN runs
128 threads; on a non-hyperthreaded node such as `p.hpcl8` the same request yields 64. Deriving the
count from the mask keeps both correct without a per-partition constant.

The search launcher sets `setup: ["export SLURM_CPU_BIND=none"]`. Submitit runs each stage under
`srun`, which otherwise binds the step to one hardware thread per core and would strand half of a
hyperthreaded allocation. Note that `--hint=multithread` does not lift this binding and
`srun --threads-per-core` is rejected when it exceeds the job allocation.

## Reference and contaminant FASTAs

The extension CLI accepts repeated `--fasta` options. Supply the reference proteome and both contaminant databases directly; no manual merge is needed:

```bash
uv run python -m alphanovo.cli.extend_fasta \
  --predictions predictions.csv \
  --fasta reference.fasta \
  --fasta crap.fasta \
  --fasta ccp.fasta.gz \
  --output-fasta extended.fasta \
  --score-min 0.9
```

All supplied references participate in exact, anchor-bag, and mass-equivalence matching according to the selected filtering options. Their original records are copied in input order to one plain-text extended FASTA before novel AlphaNovo peptides are appended. Plain and gzip-compressed inputs can be mixed. Conflicting sequences for the same protein ID across files are rejected instead of silently dropping a reference; the output must not overwrite an input.

In the Hydra workflow, `paths.reference_fastas` is a list, replacing the former scalar `paths.reference_fasta`:

```bash
uv run python scripts/dia_search.py \
  dia_search/dataset=lab_cohort_tryptic \
  workflow.from_stage=extend_fasta \
  'paths.reference_fastas=[reference.fasta,crap.fasta,ccp.fasta.gz]'
```

Dataset defaults still include only their existing reference FASTA; contaminants are not added implicitly. When supplied here, contaminant proteins reach library generation as reference proteins: tryptic mode digests them, and HLA mode applies the reference binding filter.

This is distinct from JBMR panel screening, which already reads `crap_ccp.fasta` and `haogroup_universal.fasta` separately as filter-only references. It is also distinct from AlphaBase's `include_contaminants` flag: that flag adds AlphaBase's bundled `contaminants.fasta`, not either curated database. Library generation does not enable that flag.

## Search modes

The `speclib.mode` setting selects library generation and DIA-NN digestion behavior:

- `hla` selects reference peptides with an MHC binding classifier, predicts spectra with the HLA peptdeep models, and uses a non-specific 20-residue DIA-NN cut with the Cysteinyl modification.
- `tryptic` digests canonical/reference proteins with trypsin and predicts spectra with the generic peptdeep models. Reference missed-cleavage, N-terminal methionine-excision, modification and charge/m/z rules remain unchanged.

AlphaNovo FASTA additions are peptide inputs in both modes: they are never re-digested, and internal K/R sites do not fragment or exclude an otherwise eligible AN peptide.
Library generation identifies AN records by the case-sensitive `alphanovo` marker in
their headers. DDA uses explicit AN target/decoy accession prefixes and its own private
boundary encoding; supply the unencoded extended FASTA to this DIA workflow.

FASTA extension retains distinct normalized predictions even when one is contained in another. For example, novel predictions `PEPTIDEK` and `MPEPTIDEK` are both retained. Exact duplicate sequences (including I/L-equivalent predictions) still merge, with sample IDs combined only for that same peptide. Score, coverage, and reference-matching rules remain unchanged, but each peptide is filtered independently: a reference match or unsearchable anchor-bag pattern for the shorter prediction does not remove the longer one.

Leading methionines are retained in AlphaNovo peptides; there is no AN methionine-excision option. Existing peptide-length and precursor m/z limits still apply, without shortening an out-of-range prediction to make it eligible. Reference-protein methionine handling is unchanged.

Tryptic AN additions retain their existing terminal-modification eligibility: they
are marked as protein-N-terminal and protein-C-terminal peptide inputs. Reference and
AN evidence stay separate through modification expansion; only identical processed
peptidoform/charge candidates merge, preserving all source associations without giving
a reference protein an AN-only terminal modification. Identity includes sequence,
modification names and sites, charge, and decoy status or labeling channel when present.
Substring predictions do not acquire each other's source associations. This differs
from DDA's artificial-boundary handling, which prevents AN protein-terminal chemistry.

The intact-input policy is implemented during spectral-library construction.
DIA-NN still receives the configured digestion and modification arguments and the
extended FASTA through `--fasta` and `--reannotate`; the library's processed precursor
and source records define which AN inputs were offered. Use the composed dataset
configuration and executed commands for Methods settings. The defaults in this
guide do not define the frozen Figure 5 DDA searches.

Apply this change by regenerating the extended FASTA, spectral library, and DIA search outputs. Existing reports and published results are not rewritten.

For HLA mode, CAM-to-CG/GC variants are part of mass-equivalence matching. `filter.mass_equiv=false` disables all mass-equivalent matching.

Search preflight requires DIA-NN 2.3.x and a runnable .NET SDK version 8.0.407 or newer. `tools.dotnet_root` configures the .NET runtime used for Thermo RAW input; when it is `null`, preflight resolves `dotnet` from `PATH`. The dataset profiles use the group-readable Hyde installation at `/fs/pool/pool-mann-borgwardt/alphanovo/tools/dotnet8`. Override it with an accessible local .NET root in other environments through ordinary Hydra syntax:

```bash
uv run python scripts/dia_search.py \
  dia_search/dataset=humanp1 \
  tools.dotnet_root=/path/to/dotnet/root
```

The workflow isolates .NET CLI state in a mode-`0700`, per-user directory below `TMPDIR` (or the system temporary directory) rather than writing beneath `paths.output_dir` or the SDK installation. First-time experience, logo, and telemetry output are disabled.

## Spectral-library environment

[`scripts/dia_search/generate_speclib.py`](../scripts/dia_search/generate_speclib.py) is an isolated PEP 723 entry point with a sibling `peptide_inputs.py` helper. It pins Python 3.11 and declares `peptdeep[hla]`, CUDA PyTorch, pandas, Typer, and Loguru independently of the repository's Python 3.13 environment; it does not require installing the `alphanovo` package.

The `speclib` stage launches it with `uv run --python 3.11 --script`, explicitly selecting the script's interpreter rather than the repository's `.python-version`. The first run provisions the environment; later runs reuse uv's cache. The workflow requests a GPU for peptdeep prediction; the standalone generator also accepts `--device cpu` for small smoke runs.

In HLA mode, `speclib.binding_model=null` uses peptdeep's built-in human pretrained HLA model. To use another peptdeep-compatible HLA classifier checkpoint, pass `speclib.binding_model=/path/to/model`; the workflow loads that path with peptdeep's `HLA1_Binding_Classifier.load` method.

## Outputs

The workflow writes its main artifacts below `paths.output_dir`:

- `predictions/` — AlphaNovo inference outputs.
- `extended.fasta` — reference FASTA plus accepted AlphaNovo peptides.
- `speclib.tsv` — predicted spectral library.
- `search_<dia-file-list-stem>_diann/` — DIA-NN report, generated library, matrices, and related search outputs.
- `dia_search_report.txt` — concise analysis summary.
