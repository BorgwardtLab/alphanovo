# Producers for the benchmark figure download

Audit date: 2026-09-09. Shared PTM directory:
`/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout/`.

All 20 PTM figures (20 PDFs and 20 PNGs) have plotting producers in the repository. The initial
render is recorded in `publication_artwork_audit.json`. The subsequent separation of model and
support-type legends is recorded in `legend_artwork_audit.json`; the two training-support figures
retain their initial rendering. `publication_sources.json` and `SHA256SUMS` identify the current
shared copies. There are no additional, unaccounted-for PTM images.

## Figure producers

Module names below are relative to `experiments.benchmark`.

| Download location | Figures, each PDF + PNG | Producer | Selection |
| --- | ---: | --- | --- |
| `compositing/*composite*head_to_head.*` | 1 | `ptm_holdout_composite` | Both metrics; head-to-head family |
| `compositing/*composite*alphanovo_rnova.*` | 1 | `ptm_holdout_composite` | Both metrics; capability family |
| `compositing/*rows*.*` | 2 | `ptm_holdout_rows` | One figure for each family |
| `ptm_holdout_v083/` | 6 | `ptm_holdout_panels` | At least 200 PSMs per stratum |
| `ptm_holdout_v083_all/` | 8 | `ptm_holdout_panels` | At least 3 PSMs per stratum |
| `ptm_support_performance/*relationships.*`, `*3d.*` | 2 | `ptm_support_performance` | AlphaNovo peptide recall versus training support |
| `../fig2.pdf`, `../fig2.png` | 1 | `compositing.render_fig2` | Main species/HLA benchmark |

The `compositing/` folder is an output layout category. It is not the only folder whose contents
have producers. Individual panels and alternate layouts are generated separately.

## Regenerating the PTM plots

Run from the benchmark-suite checkout on Hyde, with its existing `uv` environment and installed
Arimo font. These commands regenerate the final plots from existing scored results; they do not
rerun model inference. They overwrite the corresponding shared figures.

```bash
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
export UV_NO_SYNC=1 UV_OFFLINE=1 MPLBACKEND=Agg
export PTM_FIGURES=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout

uv run --offline --frozen python -m experiments.benchmark.ptm_holdout_panels \
  --runtag 20260628 --min-psms 200 --out-dir "$PTM_FIGURES/ptm_holdout_v083"
uv run --offline --frozen python -m experiments.benchmark.ptm_holdout_panels \
  --runtag 20260628 --min-psms 3 --out-dir "$PTM_FIGURES/ptm_holdout_v083_all"
uv run --offline --frozen python -m experiments.benchmark.ptm_holdout_rows \
  --runtag 20260628 --min-psms 200 --family head_to_head --out-dir "$PTM_FIGURES/compositing"
uv run --offline --frozen python -m experiments.benchmark.ptm_holdout_rows \
  --runtag 20260628 --min-psms 200 --family capability --out-dir "$PTM_FIGURES/compositing"
uv run --offline --frozen python -m experiments.benchmark.ptm_holdout_composite \
  --runtag 20260628 --min-psms 200 --metric both --family head_to_head --out-dir "$PTM_FIGURES/compositing"
uv run --offline --frozen python -m experiments.benchmark.ptm_holdout_composite \
  --runtag 20260628 --min-psms 200 --metric both --family capability --out-dir "$PTM_FIGURES/compositing"
uv run --offline --frozen python -m experiments.benchmark.ptm_support_performance \
  --runtag 20260628 --min-psms 200 --model alphanovo --metric pep_recall \
  --training-support "$PTM_FIGURES/ptm_support_performance/ptm_training_support.csv" \
  --out-dir "$PTM_FIGURES/ptm_support_performance"
```

The original publication used the same module arguments through
`outputs/publication_regeneration_20260905.lHuWWO/ptm_renders.sbatch`, with output paths pointing
to staging directories. Its seven tasks completed successfully in job array `5895355`.

Figure 2 and its two `fig2_search_yield*.csv` tables share one producer. From the same checkout:

```bash
uv run --offline --frozen python -m experiments.benchmark.compositing.render_fig2
```

This writes the existing shared `fig2.pdf`, `fig2.png`, and tables in place. It is separate from
the PTM render commands. Its validated data cache is in `../cache/fig2_data.json`; add
`--refresh-data` to rebuild that cache. The download command excludes that cache. Figure 2 also
uses shared benchmark/HLA inputs and generated digest-profile data under `docs/`, whose producer
is `experiments.benchmark.digest_profile`. These inputs exist on the cluster but are not bundled
with the downloaded figures.

## Supporting files

These are not additional figures. A historical audit receipt records a past execution; rerunning
its checker creates a new receipt rather than reproducing its original timestamp.

| File | Producer or origin |
| --- | --- |
| `ptm_support_performance/ptm_training_support.csv` | Repository module `experiments.benchmark.census_ptm_training_support` |
| `ptm_support_performance/*pep_recall.csv`, `*statistics.csv` | Repository module `experiments.benchmark.ptm_support_performance` |
| `pooled_vs_per_stratum.csv` | `outputs/ptm_fixed_vs_discovery_20260909.LFnuwz/summarize_results.py`; reads the preserved pooled archive and verified current master table |
| `validated_manifest.json` | `outputs/ptm_fixed_vs_discovery_20260909.LFnuwz/validate_run.py` |
| `publication_verified.json` | `outputs/ptm_fixed_vs_discovery_20260909.LFnuwz/prepare_publication.py verify` |
| `inputs.tsv`, `execution_amendment.json`, `unavailable_strata.json`, `publication_artwork_audit.json` | Static/session-authored records; no standalone generator identified. The validator checks the unavailable inventory but does not generate it. |
| `legend_artwork_audit.json` | Inspection receipt for the subsequent legend-only rerender; historical metric verification remains separate. |
| `README.md` | Authored experiment note, copied from `experiments/benchmark/ptm_fixed_vs_discovery.md` |
| `PRODUCERS.md` | This authored audit, copied from `experiments/benchmark/ptm_figure_producers.md` |
| `publication_sources.json`, `SHA256SUMS` | Session publication/copy commands, not a saved repository publishing entry point |

The session-generated manifests and receipts are retained as provenance. They should not be
mistaken for a complete, versioned reproduction workflow.

The training census has a repository producer, but rebuilding it requires the training corpus.
Its configured default is the DAIS path
`/dais/fs/scratch/mleb/alphanovo/metaptcm/v0.8.3_ptmsplit/train_peptdeep_bootstrap_5`.
Those shards are not included in this download. The census CSV records scan counts, not a full
manifest of per-shard input hashes. The support plots can be rerendered from the included census
CSV; independently rebuilding that census has this additional data/provenance dependency.

## Required inputs and limits

The plot producers read these existing shared inputs:

- `/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/master_table.csv`
- `/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/metrics/ptm_holdout_bootstrap.parquet`
- `/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/curated/ptm_holdout_v083_full/manifest.csv`
- `ptm_support_performance/ptm_training_support.csv` in this download, for the support plots.

They also depend on repository configuration and shared figure styling. All these inputs exist
at audit time. The bootstrap parquet is required to reproduce the published confidence intervals;
the plotting module can otherwise emit a figure without intervals.

This download is a deliverable bundle, not a self-contained software/data reproduction archive.
The plotting and scoring sources are versioned with the benchmark suite, but some orchestration
scripts still live under ignored `outputs/`. The historical publication receipts refer to their
original source hashes; versioning the current sources does not retroactively attest those runs.
Scoring and cache validation reject implementation-hash changes, including behavior-preserving
cleanup, so rerendering workflows that validate those inputs must first refresh stale derived
artifacts or use the matching archived source snapshot.

The shared inputs, session orchestration, and historical receipts are not bundled in a clean
checkout or an image download. Source hashes identify versions but do not preserve their contents.
PDF timestamps may also change on rerender, so identical scientific content does not imply
identical PDF bytes. Repository cleanup leaves existing figures and their producers intact.
