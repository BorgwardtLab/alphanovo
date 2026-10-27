# Figure 6

Run from the repository root:

```bash
uv sync --extra dev --extra figures
uv run python -m experiments.dark_immunopeptidome.source_screen
uv run python -m experiments.dark_immunopeptidome.tables
uv run python -m experiments.dark_immunopeptidome.render
```

Each stage accepts `--config` and defaults to `figures.yaml` beside these modules.
It defines inputs, outputs and scientific settings; relative paths resolve from the
configuration file. `figure_layouts.yaml` sets the page size, row height and cell width weights, letter rows and
the schematic and legend offsets; the boxes are fitted to the measured labels and titles. Install Arimo system-wide;
outputs include scientific tables, editable PDF and 300 dpi PNG.

Source exclusions cover recorded group members and predicted sequences. Matching uses
I/L equivalence and up to two directional substitutions from predictions/MS sequences
toward references. Canonical explanations take precedence over ORF assignments at every
allowed depth. Required evidence must be present before rebuilding.

Retain measured assay responses, exact-spelling binding joins, RNA associations and
exclusions, flow counts, the signed KL logo and the selected DIA extraction.
Source flags cover screened DIA-confirmed groups and their recorded alternatives;
interpret construct / viral protein matches within the cell line supplying the evidence.
