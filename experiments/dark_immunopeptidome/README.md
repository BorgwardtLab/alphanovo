# Figure 6: noncanonical peptides in MPNST cell lines

Reproduce the Figure 6 used in `manuscripts/nature_biotech/build/sn-article.pdf`.
The PDF preserves panels a–k, including the supplied EpiScan schematic and
ILWPVEITL DIA evidence.

## Build

From the repository root, with Ghostscript:

```bash
uv sync --locked --extra dev --extra dark-immunopeptidome
uv run --locked --extra dev --extra dark-immunopeptidome python -m experiments.dark_immunopeptidome.render
```

The output is
`/fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/outputs/figure_6.pdf`.
Use `--output-dir` to render elsewhere. To make the 300 dpi PNG proof:

```bash
gs -q -dSAFER -dBATCH -dNOPAUSE -sDEVICE=png16m -r300 \
  -sOutputFile=/fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/outputs/figure_6.png \
  /fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/outputs/figure_6.pdf
```

## Data and provenance

All small inputs and provenance are under
`/fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/`:

| Path | Contents |
| --- | --- |
| `inputs/` | EpiScan workbook, screen-selection tables, cytometry traces, final editable schematic, GENCODE ORFs, contaminant FASTAs and WGS matches |
| `inputs/fonts/` | Exact Arimo Regular/Bold faces and Fontconfig configuration used by both renderers |
| `inputs/evidence/` | Selected DIA-NN report row, extracted fragments and chromatograms, and extraction receipt |
| `provenance/files.json` | Original locations and SHA-256 hashes of the copied files |
| `provenance/upstream.json` | Exact locations, sizes and hashes of the 12 existing search/prediction inputs |
| `provenance/methods.md` | Population definitions, annotation and screen rules, and panel-specific provenance |
| `provenance/derivations.tar.gz` | Historical source scripts for the frozen upstream tables and DIA extraction, with source hashes in `derivations.json` |
| `provenance/figure_6.pdf` | Preserved manuscript figure used for exact comparison |
| `provenance/schematic.json` | Original SVG, final SVG hash and the committed styling procedure |
| `provenance/reproduction.json` | Verified PDF/table equality and runtime/font versions |
| `provenance/code.json` | Published revision and hashes of the runtime source files |
| `provenance/access.json` | Effective group permissions and directory traversal checks |
| `HISTORY.md` | Changes, reasons and validation from this migration |
| `outputs/` | Figure, ten derived CSV tables, and the plot/schematic layers used for PDF assembly |

The large existing inputs remain at their original locations under
`/fs/pool/pool-mann-projects/Lebedev/dark/`: the report, FASTA and manifest in
`HumanP1/mpnst_beam10_window_bags/`, eight prediction CSVs in
`HumanP1/DDA/raw/joint_bidir_eval/inf_unconstrained_window_beam10/`, and
`shared/beam10_window_bags_merged/source_matches.csv`. They are read in place;
the figure package does not duplicate those datasets. All figure inputs come from
the pool share; runtime code comes from the checkout and declared dependencies.
The shared package and the 12 upstream files have `b_borgwardt:rwx`; parent
directories provide traversal. No home-directory permission change is needed.

## Reproduction check

The reference PDF has SHA-256
`3b735c7f588fc4636641672ebe92dc6efd3baf8a8153055894385913091d6614`.
The rebuilt PDF must compare equal:

```bash
cmp /fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/provenance/figure_6.pdf \
    /fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/outputs/figure_6.pdf
```

`render.py` loads the archived fonts directly; no font installation is required.
It converts the final editable `inputs/fig6_schematic.svg` to PDF. The original
artwork and its styling history are retained under `provenance/`.
It is the only figure entry point. `mpnst_dia.py` and `phase1_orfs.py`
derive the MPNST populations and ORF matches; `data.py` reads the retained
screen and cytometry data; `figure6.py`, `logo.py` and `evidence.py` draw the
panels. No generated figure or dataset belongs in Git.

The existing scientific checks run with:

```bash
uv run --locked --extra dev --extra dark-immunopeptidome pytest tests/unit/test_figure6.py tests/unit/test_phase1_orfs.py
```

[HISTORY.md](HISTORY.md) records the migration and full-code audit.
