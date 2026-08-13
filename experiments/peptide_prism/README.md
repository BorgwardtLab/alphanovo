# Peptide-PRISM integration

Shared code and dataset-specific settings are stored separately:

- `alphanovo/peptide_prism/` contains prediction conversion, output parsing,
  target-decoy filtering, and genomic-annotation aggregation.
- `alphanovo/cli/peptide_prism.py` exposes those operations as Typer commands.
  Callers supply input and output paths, score calibration, peptide-length
  bounds, FDR thresholds, and annotation priorities.
- `scripts/peptide_prism/` contains the generic GEDI adapter, the patched
  Peptide-PRISM FDR resource, and the isolated Python 3.11 PeptDeep
  fragment-agreement environment.
- `instances/` contains one directory per dataset with paths, analysis settings,
  compute resources, and launchers.

Shared modules contain no MPNST, A375, plasma, worktree, or cluster-data paths.
To add another dataset, create a directory under `instances/` that invokes the
existing converter, parser, and aggregator.

## Package CLI

Run from the repository root:

```bash
uv run --frozen python -m alphanovo.cli.peptide_prism --help
```

The commands are:

- `convert-file`: convert one AlphaNovo prediction CSV to Peptide-PRISM's
  PEAKS-formatted input using supplied score anchors and peptide-length bounds.
- `convert-cohort`: fit one supplied percentile calibration across an explicit
  prediction directory, then write PEAKS-formatted CSVs, `manifest.tsv`, and
  `calibration.json` (`lo`, `hi`, `min_len`, `max_len`) to an explicit output
  directory.
- `aggregate`: filter and aggregate an explicit Peptide-PRISM output directory
  using an explicit annotation priority.

## Generic GEDI runner

`scripts/peptide_prism/run_prism.sh` runs one CSV that is already in
Peptide-PRISM's PEAKS-compatible input format. The CSV does not need to come
from PEAKS: `convert-file` and `convert-cohort` create PEAKS-formatted CSVs from
AlphaNovo predictions with `Fraction`, `Scan`, `Peptide`, integer `ALC (%)`,
and provenance `length` columns. The runner does not convert arbitrary CSV
schemas.

The dataset launcher must export `PRISM_GEDI`, `PRISM_GENOME`, `PRISM_XMX`,
`PRISM_CATEGORIES`, `PRISM_MIN_LENGTH`, `PRISM_MAX_LENGTH`, and `PRISM_RLIB`.
`run_prism.sh` does not select dataset defaults.

The runner prepends `scripts/peptide_prism/fdr_patch` to GEDI's classpath.
GEDI 1.0.6f otherwise enters its mixture fit for peptide lengths without a
fitted decoy/reference model, which can abort or reuse the previous length's
model. The patch resets model state and skips those uncontrolled lengths
without modifying the shared GEDI jar.

## Dataset workflows

- [`instances/mpnst/`](instances/mpnst/README.md): GRCh38/Ensembl-110 MPNST
  HLA-I search and its fragment-spectrum control.
