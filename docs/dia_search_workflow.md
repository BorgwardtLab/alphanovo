# DIA search workflow

The DIA search workflow submits the dependency chain below. Run it from the repository root; generated outputs belong outside the repository.

```mermaid
flowchart LR
    I[Inference array] --> F[Extend FASTA]
    F --> L[Generate spectral library]
    L --> S[DIA-NN search]
    S --> A[Analyze report]
```

[`config/search_stages/shared.yaml`](../config/search_stages/shared.yaml) holds the inference and FASTA-extension settings and stages shared with the [DDA workflow](dda_search_workflow.md); [`config/dia_search.yaml`](../config/dia_search.yaml) adds the spectral-library, search and analysis stages. [`alphanovo/cli/search.py`](../alphanovo/cli/search.py) selects and submits the stages of both workflows.

The workflow submits one DIA-NN search job. DIA-NN selects mass accuracy and scan windows automatically when their configured values are zero.

## Run a workflow

Select a dataset config from [`experiments/dia_search/dataset/`](../experiments/dia_search/dataset/):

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

The `cross_species` and `lab_cohort_tryptic` profiles require explicit input and
tool paths. Supply `paths.reference_fastas`, `paths.predictions`, `paths.dia_files`,
`tools.diann_exe` and `tools.dotnet_root` through a local configuration or CLI
overrides. Cross-species inference also requires `paths.checkpoint`, `paths.hdf_dir`
and the selected `cross_species.raw_files.<species>` acquisition. Keep campaign
configuration beside its artifacts; the examples below show stage/resource overrides.

GPU and CPU partitions are independent workflow settings. The defaults follow the Hyde cluster Code of Conduct: single-GPU inference and spectral-library stages use `p.hpcl91`, while CPU-only stages use `p.hpcl94c`. GPU choices include `p.hpcl8`, `p.hpcl91`, `p.hpcl93`, and `p.hpcl94g`; CPU choices include `p.hpcl92` and `p.hpcl94c`.

`workflow.hardware.gpu_preset` names the `config/hardware/` preset of the GPU partition's card, which sets the inference batch size, precision and attention kernel. Change it together with the partition. Select `p.hpcl93`, whose cards are L40S, for the GPU stages explicitly with:

```bash
uv run python scripts/dia_search.py \
  dia_search/dataset=humanp1 \
  workflow.hardware.gpu_partition=p.hpcl93 \
  workflow.hardware.gpu_preset=l40s \
  workflow.hardware.cpu_partition=p.hpcl94c
```

Inference arrays are capped at 10 GPUs. `p.hpcl8` and `p.hpcl93` share the CoC's combined co-tenant limit; check availability and leave headroom before using either profile during working hours.

The command validates static inputs before submitting anything and prints each stage's SLURM job ID as it is created. Submitit logs are written below `paths.output_dir/logs/submitit/`.
Once every stage is submitted, the job IDs are also written to `paths.output_dir/dia_search_submission.json`. The file records what was queued and no stage reads it.

The `humanp1`, `humanp2`, and `mouse` profiles set HDF-loading overrides and batch size. The workflow supplies checkpoint, input, and output paths; model and inference settings use the standard defaults: unconstrained beam search with 10 beams per decode direction, 20 returned candidates per spectrum and [isolation-window precursor matching](precursor_matching.md), which requires isolation windows in the HDF files. The profiles read HDF copies that carry them (`hdf_isowin` folders).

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

Stage values are `inference`, `extend_fasta`, `speclib`, `search`, and `analysis`.

Restart submissions require the selected stage's upstream artifacts to exist. A downstream restart validates external inputs for all selected stages before submitting the first job.
Search destinations are never reused; rerun the search with a new `paths.output_dir`.

## Search and resource settings

Set DIA-NN search parameters:

```bash
uv run python scripts/dia_search.py \
  dia_search/dataset=humanp1 \
  diann.mass_acc=10 \
  diann.scan_window=8
```

Peptide-length and precursor-charge defaults resolve from `speclib.min_len`, `speclib.max_len`, `speclib.charge_min`, and `speclib.charge_max`. HLA dataset configs use DIA-NN charges 1–4.

The search always passes `--fasta <paths.extended_fasta>`, which DIA-NN needs for its modification-site reports. `diann.reannotate` (default `true`) adds `--reannotate`, so DIA-NN reassigns library peptides to proteins by its own digestion of that FASTA. `false` keeps the protein assignments written in the library. Reference forms (`speclib.reference_forms`) in tryptic mode require `false`, because reannotation leaves forms outside DIA-NN's tryptic digestion without a protein. The non-specific HLA cut contains every form, so HLA mode keeps reannotation. `diann.individual_mass_acc`, `diann.individual_windows`, and `diann.no_norm` (default `false`) add `--individual-mass-acc`, `--individual-windows`, and `--no-norm`.

Override stage resources:

```bash
uv run python scripts/dia_search.py \
  dia_search/dataset=lab_cohort_tryptic \
  workflow.from_stage=extend_fasta \
  workflow.stages.speclib.cpus_per_task=8 \
  workflow.stages.speclib.mem_gb=160 \
  workflow.stages.speclib.timeout_min=1800 \
  workflow.stages.search.cpus_per_task=64
```

Set the log directory with `workflow.executor.folder`.

## Search CPU allocation

`build_diann_command` sets DIA-NN's `--threads` to `len(os.sched_getaffinity(0))`,
the number of hardware threads available in the job's CPU affinity mask.

SLURM allocates whole cores under `CR_CORE_MEMORY`. On a hyperthreaded node
such as `p.hpcl94c` (`ThreadsPerCore=2`), `cpus_per_task=64` yields a 128-CPU mask and DIA-NN runs
128 threads; on a non-hyperthreaded node such as `p.hpcl8` the same request yields 64. Deriving the
count from the mask gives DIA-NN the available hardware-thread count on either node.

The search stage sets `slurm_setup: ["export SLURM_CPU_BIND=none"]`. Submitit runs each stage under
`srun`, which otherwise binds the step to one hardware thread per core and would strand half of a
hyperthreaded allocation. `--hint=multithread` does not change this binding.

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

Peptides are filtered against all supplied references using the selected matching options. Reference records are copied in input order, followed by novel AlphaNovo peptides under `>a|alphanovo_{n}|alphanovo_{n}` headers. Plain and gzip-compressed inputs can be mixed. Conflicting sequences for a protein ID and output paths that overwrite an input are rejected.

With `canonical_prefixes` (set through the `extend_fasta.options` of `alphanovo.cli.candidate_selection`), only entries whose ID starts with one of the prefixes explain a peptide. A peptide that reaches only other entries is appended once per reference spelling of the matched window as `alphanovo_nc_{n}`, so the search scores that reference peptide. A window matches only when a predicted form of the peptide fits its spelling. A pyroglutamate prediction, for example, does not match a window with a different first residue and is treated as a novel peptide. `<output>.extend_manifest.json` records each appended entry's class (`novel` or `noncanonical`), sequence, predicted sequences, matched entries and samples, and for a noncanonical entry the predicted forms placed on its spelling (`forms`, with `mods` and `mod_sites`). `<output>.reference_forms.tsv` lists the reference forms of the predictions the reference explains (see [Spectral-library environment](#spectral-library-environment)).

Library generation adds entries whose header starts with `a|` as appended peptides and digests every other entry as a reference protein. In an extended FASTA written with the earlier `>alphanovo_peptide_N` headers, the AlphaNovo peptides are therefore digested; regenerate it before restarting at `speclib`.

For the workflow, set `paths.reference_fastas`:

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

Both modes add appended peptides intact, whether or not they contain internal K or R.

FASTA extension filters each prediction independently, retaining overlapping novel peptides such as `PEPTIDEK` and `MPEPTIDEK`. Duplicate sequences, including I/L-equivalent predictions, merge with their sample IDs.

Appended peptides retain leading methionines and must meet peptide-length and precursor m/z limits.

Reference and appended inputs use separate modification rules. Candidates that DIA-NN reads as one precursor (the same sequence, UniMod accessions by site and charge) merge while preserving their source associations.

Libraries write modifications as UniMod accessions (for example `UniMod:4`, `UniMod:35` and `UniMod:1`).

Regenerate the extended FASTA, spectral library, and DIA search outputs to use these peptide-handling rules.

For HLA mode, CAM-to-CG/GC variants are part of mass-equivalence matching. `filter.mass_equiv=false` disables all mass-equivalent matching.

Search preflight requires DIA-NN 2.3.x and a runnable .NET SDK version 8.0.407 or newer. `tools.dotnet_root` configures the .NET runtime used for Thermo RAW input; when it is `null`, preflight resolves `dotnet` from `PATH`. The dataset profiles use the group-readable biochemistry cluster installation at `/fs/pool/pool-mann-borgwardt/alphanovo/tools/dotnet8`. Override it with an accessible local .NET root in other environments:

```bash
uv run python scripts/dia_search.py \
  dia_search/dataset=humanp1 \
  tools.dotnet_root=/path/to/dotnet/root
```

The workflow stores .NET CLI state in a mode-`0700`, per-user directory below `TMPDIR` (or the system temporary directory). First-time experience, logo, and telemetry output are disabled.

## Spectral-library environment

[`scripts/dia_search/generate_speclib.py`](../scripts/dia_search/generate_speclib.py) is an isolated PEP 723 entry point with a sibling `peptide_inputs.py` helper. It pins Python 3.11 and declares `peptdeep[hla]`, CUDA PyTorch, pandas, Typer, and Loguru independently of the repository's Python 3.13 environment; it does not require installing the `alphanovo` package.

Before submitting the `speclib` stage, the workflow builds this environment with `uv sync --script`, and each job runs the environment's interpreter. Parallel searches therefore share one prepared environment instead of each creating it in the uv cache. After a change to the script header, the first submission downloads the new dependencies on the submitting machine. The workflow requests a GPU for peptdeep prediction; the standalone generator also accepts `--device cpu` for small smoke runs.

In HLA mode, `speclib.binding_model=null` uses peptdeep's built-in human pretrained HLA model. To use another peptdeep-compatible HLA classifier checkpoint, pass `speclib.binding_model=/path/to/model`; the workflow loads that path with peptdeep's `HLA1_Binding_Classifier.load` method.

`speclib.appended_forms=/path/to/forms.tsv` restricts appended peptides to listed modified forms. The tab-separated table has `sequence`, `mods`, and `mod_sites` columns in AlphaBase notation, with fixed modifications written explicitly. The library's fixed and variable modification rules then apply only to reference peptides in tryptic mode and to binders in HLA mode, and library generation fails on an appended sequence within the length bounds that has no listed form. Every listed modification needs a UniMod accession in AlphaBase: the search declares each accession with `--mod` and its AlphaBase mass, because DIA-NN otherwise reports an unknown modification and turns off fragmentation-based scoring for the whole search. Submission fails on a modification without an accession; the entrapment form writers exclude such forms with a warning.

FASTA extension writes `extended.reference_forms.tsv` beside the extended FASTA. For every prediction the reference explains, it lists the reference spelling with the modifications that make it weigh what the predicted peptidoform weighs. The substitutions that matched the prediction are replayed on its modifications: a mass-equivalent swap writes unmodified residues, a predicted pyroglutamate becomes the pyroglutamate of the other residue that forms it, a predicted D or E read as N or Q becomes a deamidated N or Q, and a predicted glycine read as carbamidomethyl puts carbamidomethyl on the N-terminus, lysine or histidine. A modified predicted residue is only moved, never rewritten, and a match without such a form is appended as a candidate. A form carrying a predicted modification that the library neither writes nor reads from a prediction, such as phospho or cysteinyl, is left out of the table, and its peptide still counts as reference. `speclib.reference_forms` adds each listed form within the peptide-length bounds as written on every reference protein that contains its spelling, so DIA-NN can identify the reference peptide of a prediction even when tryptic digestion with the variable modifications, or the binding filter in HLA mode, does not produce it. The tryptic dataset profiles set it to the table of their FASTA extension stage. The library stage writes `speclib.reference_forms.tsv` with the forms the library holds and `in_digest`, whether tryptic digestion or the binders, with the library modification rules, produced the same precursor. The search declares every UniMod accession of appended and reference forms that the digestion arguments leave undeclared.

## Outputs

The workflow writes its main artifacts below `paths.output_dir`:

- `predictions/`: AlphaNovo inference outputs.
- `extended.fasta`: reference FASTA plus accepted AlphaNovo peptides.
- `extended.reference_forms.tsv`: reference forms of the predictions the reference explains.
- `speclib.tsv`: predicted spectral library.
- `speclib.reference_forms.tsv`: reference forms in the library, with `in_digest`.
- `search_<name>_diann/`: DIA-NN report, generated library, matrices, and related search outputs. `<name>` is `paths.dia_name`, or the stem of the `paths.dia_files` list when that is unset.
- `dia_search_report.txt`: concise analysis summary.
