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

By default the search stage is one DIA-NN process over every DIA file, which keeps DIA-NN's automatic mass-accuracy and scan-window selection when their configured values are zero. `diann.split_first_pass=true` instead searches each file in its own array task and assembles the results in a dependent final pass; see [Split first pass](#split-first-pass).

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
- `humanp1_fair_old`, `humanp1_fair_jgw`, `humanp1_fair_jcw_fixed`, `humanp1_fair_b10w` and `humanp1_fair_merged` (see [Merge tracks](#merge-tracks))
- `humanp1_beam10_window`, `humanp2_beam10_window` and `humanp3_beam10_window` (see [Default decode on the three plates](#default-decode-on-the-three-plates))

`humanp1_ifng`, `lab_cohort_tryptic` and the `humanp1_fair_*` track configs reuse existing prediction files and do not configure inference inputs. Start those profiles at `extend_fasta` or a later stage, for example:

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

The `humanp1`, `humanp2`, and `mouse` dataset configs contain only the Hydra overrides needed to load their HDF inputs at the validated batch size. Model architecture, decoding, preprocessing, and output behavior remain owned by the normal model and inference defaults. Checkpoint, input HDF, and output paths remain workflow-derived overrides for each submitted array task. Datasets that reuse existing predictions keep an empty override list. The `inference.hydra_overrides` list is passed verbatim to `scripts/inference.py`, so a dataset config can also carry a complete decode, as the `*_beam10_window` configs below do.

### Default decode on the three plates

`humanp1_beam10_window`, `humanp2_beam10_window` and `humanp3_beam10_window` run the joint bidirectional checkpoint `/fs/pool/pool-mann-projects/Lebedev/dark/checkpoints/joint_bidirectional_epoch08.ckpt` with unconstrained beam search inside the isolation window: `model.n_beams=5 model.num_return_sequences=10 model.use_constraints=false model.prediction_method=constrained inference.precursor_match_mode=window`, plus the model, preprocessing and data flags the checkpoint was trained with, all spelled out in each config's `inference.hydra_overrides`. The three configs share the reference `/fs/pool/pool-mann-projects/Maria_Wahle/Projects/deNovo/New_FASTA/combined_human_reference.fasta`, the two contaminant FASTAs, the `humanp1_fair_b10w` filter (`filter.min_score=0.9`, `filter.min_length=9`–`filter.max_length=14`, `filter.require_full_coverage=all`, `filter.mass_equiv=true`, `filter.remove_precursor_penalty=false`, `filter.sibling_requires_precursor_fit=true`) and the HLA 8–14 library, and differ only in plate paths:

| Config | `paths.hdf_dir` | `paths.dia_files` | `paths.output_dir` |
| --- | --- | --- | --- |
| `humanp1_beam10_window` | `/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/isolation_window_ablation/hdf_isowin` | `/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/diann_model_cmp/mpnst_dia_files.csv` | `/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/beam10_window` |
| `humanp2_beam10_window` | `/fs/pool/pool-mann-projects/Lebedev/dark/HumanP2/DDA/raw/hdf_isowin` | `/fs/pool/pool-mann-projects/Lebedev/dark/HumanP2/diann_search/HumanP2_DIA_all_files.csv` | `/fs/pool/pool-mann-projects/Lebedev/dark/HumanP2/beam10_window` |
| `humanp3_beam10_window` | `/fs/pool/pool-mann-projects/Lebedev/dark/HumanP3/DDA/raw/hdf` | `/fs/pool/pool-mann-projects/Lebedev/dark/HumanP3/diann_search/HumanP3_DIA_all_files.csv` | `/fs/pool/pool-mann-projects/Lebedev/dark/HumanP3/beam10_window` |

`humanp1_beam10_window_bags`, `humanp2_beam10_window_bags` and `humanp3_beam10_window_bags` compose the matching plate config through Hydra defaults and change two keys: `filter.require_full_coverage=novel`, so a candidate carrying an unresolved anchor bag lets its spectrum take part and is appended when a non-canonical entry resolves it, and `paths.output_dir`, which moves to the sibling directory `beam10_window_bags` on the same plate root so the two libraries stay side by side.

Inference with this decode runs separately into `/fs/pool/pool-mann-projects/Lebedev/dark/HumanP{1,2,3}/DDA/raw/joint_beam10_window/*_predictions.csv`, which is each config's `paths.predictions`. Enter at `extend_fasta` to reuse those files:

```bash
uv run python scripts/dia_search.py dia_search/dataset=humanp1_beam10_window workflow.from_stage=extend_fasta
```

A run from `inference` re-predicts with the same overrides into `<paths.output_dir>/predictions/` and reads those instead.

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

## Extend FASTA stage

`alphanovo/cli/extend_fasta.py` decides per spectrum, not per peptide. A spectrum takes part only if at least one of its candidates passes the gate described below (score, length of the candidate's own sequence, coverage); spectra with no passing candidate are dropped before classification and never appended. Every candidate of a participating spectrum (all beams, at any score; greedy outputs carry one candidate per spectrum) is matched against the reference through three layers in order: exact I/L-normalised substring, anchor-bag pattern from the candidate's own `sequence_with_bags`, and mass-equivalent variants (same-mass rewritings such as GG for N, and CG/GC expansions of carbamidomethylated cysteines, up to `filter.mass_equiv_max_substitutions` per variant). In this layer a written D at a reference N or a written E at a reference Q also matches, at up to three residues per peptide and without counting against that depth, because a deamidated N or Q is the same molecule as D or E. A written N or Q at a reference D or E does not match. Rows whose sequence contains the unknown token `<` are never candidates.

Reference entries split into two families by header-ID prefix (`filter.canonical_prefixes`, default `sp|`, `tr|`, `NP_`): canonical entries and everything else (nuORF translations, `IP_`/`II_`/`XP_` records, transcript translations). `paths.contaminants` lists contaminant FASTAs; their records join the canonical reference for matching and are written into `extended.fasta` after the reference records, deduplicated by protein ID.

The per-spectrum rule then reads:

- any candidate reaches a canonical entry or a contaminant: the spectrum is discarded whole;
- otherwise some candidate reaches only non-canonical entries: the highest-scoring such candidate is appended in the reference's own spelling, sliced from the first matched entry (sorted by ID) where the match locates — the normalised peptide for the exact layer, the bag pattern (anchors verbatim, each bag any window with the same residue multiset) for the anchor-bag layer, the matched variant for the mass-equivalent layer. The entry is written as `>a|alphanovo_nc_<n>|alphanovo_nc_<n>`, numbered from 1 on its own counter, with the header tag ` noncanonical={layer}:{id1};...` carrying at most five IDs and a `+k` remainder;
- otherwise: the highest-scoring candidate is appended in its I/L-normalised de novo spelling as a novel entry `>a|alphanovo_<n>|alphanovo_<n>`.

An appended candidate of either class must reach `filter.min_score`, lie within `filter.min_length`–`filter.max_length` (inclusive; independent of `speclib.min_len`–`speclib.max_len`, which bounds the reference binders entering the library) measured on the sequence that is written (the prediction for a novel entry, the reference spelling for a non-canonical-supported one; when that slice falls outside the bounds the spectrum's next-best non-canonical candidate is tried), and carry no unresolved anchor bag where `filter.require_full_coverage` demands one: `all` bars bagged candidates from both classes and from letting their spectrum take part, so a spectrum whose every gated candidate is bagged is skipped before classification; `novel` bars them from novel entries only and lets such spectra take part, so a bagged candidate that a non-canonical entry resolves is appended in the reference's spelling (the manifest records the candidate's `bag_pattern` and how many of the entry's spectra selected a bagged candidate as `n_bagged_spectra`, and the stage logs `appended_noncanonical_bag_only`, the non-canonical entries every spectrum of which was bagged); `none` never gates on bags. These gates apply to the appended candidate only; the explanation check runs over every candidate regardless of score or length, with one exception: under `filter.sibling_requires_precursor_fit` (default `true`) a candidate whose stored score is negative — the decoder's precursor penalty, applied when the predicted mass falls outside the isotope-adjusted isolation window (window mode) or the ppm tolerance (ppm mode) — takes no part in the check and neither discards nor explains its spectrum; the stage counts such rows as `penalised_siblings_ignored`. This holds regardless of `filter.remove_precursor_penalty`, which adds 1 to negative scores before the `min_score` gate so a penalised candidate is judged by its underlying confidence when appended (a penalised candidate that itself reaches the reference is still never appended as a novel entry). `filter.mass_equiv_max_substitutions` sets how many swap-table substitutions a mass-equivalent variant may compose. Within each class, identical appended sequences are merged across spectra before writing; a peptide that is a substring of another appended peptide is kept, because appended peptides enter the library intact and only a written sequence can be searched; novel entries precede non-canonical ones in the file. The stage logs the spectrum partition: seen, skipped for lack of a passing candidate (`skipped_no_candidate`), discarded by canonical match, discarded by contaminant match, explained by non-canonical entries, unexplained, and appended (novel and non-canonical counted separately). The discard and explained counts refer to spectra with at least one passing candidate. A candidate that matches a non-canonical entry is still carried into the later layers, so a canonical explanation within the configured substitutions still discards its spectrum; canonical wins whenever both are reached.

`scripts/dia_search/generate_speclib.py` recognises AlphaNovo entries by the substring `alphanovo` in the header, so both accession forms enter the spectral library as single-peptide proteins.

Anchor-bag matching is always on in this stage. `filter.mass_equiv=false` disables all mass-equivalent matching, including the CG/GC variants.

## Merge tracks

`alphanovo/cli/merge_extended.py` builds one extended FASTA from several `extend_fasta` runs (tracks) over the same reference, so a single spectral library and DIA-NN search can cover the predictions of several decoders or checkpoints. It reads each track's `extended.extend_manifest.json`, never the prediction CSVs or the track FASTAs.

```bash
uv run python -m alphanovo.cli.merge_extended \
  --track old=/runs/tracks/old/extended.extend_manifest.json \
  --track jgw=/runs/tracks/jgw/extended.extend_manifest.json \
  --reference /path/to/reference.fasta \
  --contaminants /path/to/crap_ccp.fasta \
  --contaminants /path/to/haogroup_universal.fasta \
  --output-dir /runs/merged
```

`--track LABEL=PATH` is repeated once per track (at least two, labels unique). The entries of every track are unioned and collapsed into mass-equivalence groups: two entries share a group when their I/L-normalised sequences are identical or one reaches the other through the swap-table variants of `alphanovo.utils.mass_equivalent.generate_variants` (`--mass-equiv-max-substitutions`, default 1), taken as connected components. Each class has:

- `models`: the sorted labels of the tracks contributing a member;
- `class`: `noncanonical` when any member is non-canonical-supported, else `novel`;
- a representative sequence: the reference spelling of the highest-scoring non-canonical member when the group has one, else the sequence of the highest-scoring member overall; samples, `noncanonical_proteins` and `matched_protein` are folded in the same way as within one `extend_fasta` run (`_absorb`: samples and reached entries unioned, earliest layer wins, the representative keeps its matched protein);
- per track: `score` (max `best_score`), `best_beam_rank` (min), `n_spectra` (sum), `samples` (union) and `members` (the track's accessions with their written and predicted sequences).

Outputs below `--output-dir`:

- `extended.fasta` — the reference records, the `--contaminants` records deduplicated against the reference, then one entry per group: novel groups as `>a|{prefix}_novel_g<n>|{prefix}_novel_g<n> models=... samples=...` and non-canonical groups as `>a|{prefix}_nc_g<n>|{prefix}_nc_g<n> models=... samples=... noncanonical={layer}:{ids}` (at most five IDs plus `+k`), each kind numbered from 1 in order of representative sequence, novel groups first (`--prefix` defaults to `alphanovo`).
- `merged_manifest.json` — `{"tracks": [labels in command order], "groups": {accession: {sequence, class, models, per_track, noncanonical_layer, noncanonical_proteins, matched_protein}}}`.
- `merge_extended.log`.

The log reports entries per track, groups total / novel / non-canonical, and how many groups are shared by 1, 2, ... tracks.

### HumanP1 fair rebuild

The `humanp1_fair_*` configs run this flow over the eight MPNST wells C7–D2 with four prediction tracks: `humanp1_fair_old` (old checkpoint), `humanp1_fair_jgw` (joint checkpoint, greedy, isolation window), `humanp1_fair_jcw_fixed` (joint checkpoint, constrained, isolation window, post-fix code; `filter.remove_precursor_penalty=true`) and `humanp1_fair_b10w` (joint checkpoint, unconstrained beam 10, isolation window). Every track uses the same reference, contaminants, `filter.min_score=0.9`, `filter.mass_equiv=true`, `filter.require_full_coverage=all` (bagged siblings still take part in the explanation check), `filter.min_length=9`–`filter.max_length=14` for appended peptides, and the 8–14 speclib range for reference binders. Each track writes below `/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/fair_rebuild/tracks/<label>`.

1. Extend per track (inference already ran, so start at `extend_fasta`; only that stage is needed before the merge):

   ```bash
   for dataset in humanp1_fair_old humanp1_fair_jgw humanp1_fair_jcw_fixed humanp1_fair_b10w; do
     uv run python scripts/dia_search.py dia_search/dataset=$dataset workflow.only_stage=extend_fasta
   done
   ```

2. Merge the four `extended.extend_manifest.json` files into `/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/fair_rebuild/merged/extended.fasta` with the `merge_extended` command quoted in the header comment of `config/dia_search/dataset/humanp1_fair_merged.yaml`.

3. Build the library, search and analyse the merged FASTA:

   ```bash
   uv run python scripts/dia_search.py dia_search/dataset=humanp1_fair_merged workflow.from_stage=speclib
   ```

`humanp1_fair_merged` carries no `paths.predictions`, `paths.checkpoint` or `paths.hdf_dir` because none of its stages read them; it fails at preflight if `inference` or `extend_fasta` is selected.

## Search CPU allocation

DIA-NN is never told a thread count directly. `build_diann_command` passes `--threads` from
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

## Split first pass

`diann.split_first_pass=true` replaces the single search job with three dependent submissions on `workflow.stages.search.launcher`:

1. One library-conversion job running `build_library_conversion_command`: the flags of a first-pass task without a DIA file and without `--matrices`, with `--lib <search_dir>/library/<library filename>`, a symlink to the real library. DIA-NN loads the library, reannotates it against the FASTA, saves its converted copy beside the `--lib` path as `<search_dir>/library/<library filename>.skyline.speclib` (`converted_library_path`) and exits, in under ten minutes for the HLA library. Measured 2026-09-06: a converted copy lying beside a `.parquet` `--lib` is never reused, but passed as `--lib` it loads in seconds and gives the same report as the parquet (DIA-NN warns that only in-silico predicted libraries should be loaded this way; ours are peptdeep predictions).
2. A Submitit array with one task per DIA file, `afterok` on the conversion, each running `build_first_pass_command`: the flags of `build_diann_command` minus `--reanalyse`, `--f` for the task's one file, `--temp <search_dir>/quant` shared by every task, `--out <search_dir>/first_pass/<index>/report.tsv` with `--out-lib` beside it, and `--lib` naming the converted library. `<index>` is the file's zero-based position in `paths.dia_files`, the same number as the task's Submitit log. A first-pass task refuses to run when its `first_pass/<index>` directory already exists. Before 2026-09-06 every task converted the library itself through a per-task symlink and left a 2.2 GB copy in its directory.
3. One final pass, `afterok` on the array, running `build_final_pass_command`: the full command over every file with `--use-quant`, `--temp <search_dir>/quant` and `--lib` naming the converted library, so DIA-NN reuses the tasks' `.quant` files and proceeds straight to the cross-run stages (`--reanalyse` follows `diann.reanalyse` as in the monolithic search). It writes the normal `report.*` into `<search_dir>`, so the analysis stage is unchanged.

Split mode requires explicit non-zero `diann.mass_acc`, `diann.mass_acc_ms1` and `diann.scan_window`; submission fails otherwise. DIA-NN optimises a zero value on the first file it sees, which in a split search is a different file for every task, so the tasks would search with tolerances that disagree with each other and with the final pass, and with `--mass-acc` alone DIA-NN fixes MS1 accuracy at 20 ppm unless `--mass-acc-ms1` is given. Take the values from a monolithic run's `report.log.txt` when in doubt. `diann.use_quant` has no effect in split mode: the first passes never read `.quant` files and the final pass always does. A first-pass task refuses to run when its `first_pass/<index>` directory exists, and the final pass refuses when `<search_dir>/report.parquet` exists, so a search destination is still never reused.

All three submissions use the search launcher unchanged, so every array task receives the monolithic job's cores and memory and `workflow.stages.search.launcher.array_parallelism` (Hydra Submitit's default when unset) caps how many tasks run at once. `dia_search_submission.json` records the conversion as `search_library_conversion`, the array as `search_first_pass` and the final pass as `search`; the analysis stage depends on the final pass.

Measured on the HumanP1 fair rebuild (`/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/fair_rebuild/merged_parallel`, 23 MPNST files, `--mass-acc 7 --window 6` pinned and MS1 therefore at DIA-NN's fixed 20 ppm, run by hand on 2026-09-04 before this option existed): 38 min end to end against 2 h 09 for the monolithic search of the same library, with 1% fewer peptides, 3% fewer confirmed de novo classes, and an unchanged ranking of the merged tracks. Wall time scales with the slowest file instead of the file count; the price is that small loss of identifications from searching each file alone in the first pass.

## Search modes

The `speclib.mode` setting selects library generation and DIA-NN digestion behavior:

- `hla` selects reference peptides with an MHC binding classifier, predicts spectra with the HLA peptdeep models, and uses a non-specific 20-residue DIA-NN cut with the Cysteinyl modification.
- `tryptic` digests the extended FASTA with trypsin, predicts spectra with the generic peptdeep models, and enables fixed carbamidomethyl, N-terminal methionine excision, and the configured variable modifications.

Each AlphaNovo FASTA entry is a single-peptide protein. In tryptic mode its intact sequence is retained when it has at most `speclib.missed_cleavages` internal cleavage sites; otherwise its tryptic fragments are represented.

`config/dia_search/dataset/lab_cohort_tryptic.yaml` requires appended predictions to have more than eight residues (`filter.min_length=9`) and applies no upper length bound before digestion (`filter.max_length=null`). The existing digestion and DIA-NN length settings admit peptides of 9–30 residues (`speclib.min_len=9`, `speclib.max_len=30`).

Search preflight requires DIA-NN 2.3.x and a runnable .NET SDK version 8.0.407 or newer. `tools.dotnet_root` configures the .NET runtime used for Thermo RAW input; when it is `null`, preflight resolves `dotnet` from `PATH`. The dataset profiles use the group-readable Hyde installation at `/fs/pool/pool-mann-borgwardt/alphanovo/tools/dotnet8`. Override it with an accessible local .NET root in other environments through ordinary Hydra syntax:

```bash
uv run python scripts/dia_search.py \
  dia_search/dataset=humanp1 \
  tools.dotnet_root=/path/to/dotnet/root
```

The workflow isolates .NET CLI state in a mode-`0700`, per-user directory below `TMPDIR` (or the system temporary directory) rather than writing beneath `paths.output_dir` or the SDK installation. First-time experience, logo, and telemetry output are disabled.

## Spectral-library environment

[`scripts/dia_search/generate_speclib.py`](../scripts/dia_search/generate_speclib.py) is a self-contained PEP 723 script. It pins Python 3.11 and declares `peptdeep[hla]`, CUDA PyTorch, pandas, Typer, and Loguru independently of the repository's Python 3.13 environment.

The `speclib` stage launches it with `uv run --script`. The first run provisions the environment; later runs reuse uv's cache. Both HLA and tryptic modes require a GPU for peptdeep prediction.

`speclib.output_format` selects the library file DIA-NN searches: `parquet` (default) writes `speclib.parquet`, a single zstd-compressed file in the column layout of DIA-NN's own `report_lib.parquet` export, which is the only parquet layout DIA-NN accepts as a library (`--lib`); `tsv` writes `speclib.tsv` through alphabase's `translate_to_tsv`. Both formats hold the same rows: fragments are windowed, ranked and thresholded identically, and the parquet path translates the same 100,000-precursor batches into one row group each. The search stage reads whichever file the format names.

In HLA mode, `speclib.binding_model=null` uses peptdeep's built-in human pretrained HLA model. To use another peptdeep-compatible HLA classifier checkpoint, pass `speclib.binding_model=/path/to/model`; the workflow loads that path with peptdeep's `HLA1_Binding_Classifier.load` method.

## Outputs

The workflow writes its main artifacts below `paths.output_dir`:

- `predictions/` — AlphaNovo inference outputs.
- `extended.fasta` — reference FASTA, then the `paths.contaminants` records, then the novel AlphaNovo entries (`>a|alphanovo_<n>|alphanovo_<n>`), then the non-canonical-supported entries (`>a|alphanovo_nc_<n>|alphanovo_nc_<n>`).
- `extended.extend_manifest.json` — per appended entry, keyed by accession (`alphanovo_<n>` or `alphanovo_nc_<n>`): `class` (`novel` or `noncanonical`), `sequence` (as written to the FASTA), `predicted_sequence` (the I/L-normalised de novo spelling), `matched_protein`, best score, best beam rank, number of spectra, samples, and the layer and non-canonical entries reached, so downstream ranking never re-reads the prediction CSVs.
- `speclib.parquet` or `speclib.tsv` (per `speclib.output_format`) — predicted spectral library.
- `search_<dia-file-list-stem>_diann/` — DIA-NN report, generated library, matrices, and related search outputs. With `diann.split_first_pass=true` it also holds `quant/` (the per-file `.quant` files) and `first_pass/<index>/` (each task's own report, generated library and library symlink).
- `dia_search_report.txt` — concise analysis summary.
