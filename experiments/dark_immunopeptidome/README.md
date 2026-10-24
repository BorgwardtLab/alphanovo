# Figure 6

Recalculate scientific tables from recorded searches and measurements, then render
editable PDF and 300 dpi PNG. Run from the repository root:

```bash
uv sync --extra dev --extra figures
uv run python -m experiments.dark_immunopeptidome.source_screen --config config/figures.yaml
uv run python -m experiments.dark_immunopeptidome.tables --config config/figures.yaml
uv run python -m experiments.dark_immunopeptidome.render --config config/figures.yaml
```

`config/figures.yaml` lists all input locations, output directories and scientific
settings. Relative paths resolve from that configuration file. The measured canvas,
plot positions, letters and legend positions live in `config/figure_layouts.yaml`.
Arimo must be installed system-wide. The fixed schematic and supplementary gating
artwork are editable PDFs in `assets/`.

The source stage retains every qualifying bacterial subject and reversed control,
bovine/construct evidence and the original delivery columns. Exclusions expand to
all recorded group members and predicted sequences before population counts, ORF
attribution and EpiScan overlap. Unmapped taxonomy is recorded separately.

Peptide comparisons normalize I/L and allow up to two substitutions, including
one-way D→N and E→Q explanations. Predictions are compared toward searched
references; MS sequences toward source references or assay peptides. Peptide pairs
require whole-sequence matches; protein references allow substrings. Any canonical
explanation through the full allowed depth rejects an ORF assignment. Otherwise,
the earliest depth and then lexicographically first spelling select the ORF hits.

The screen preserves measured responses and the recorded assay selection. Binding
predictions join exact assay spellings, with EL rank <0.5% and response >0.3 retained.
Required prediction and genome coverage failures identify the missing sequences and
stop the affected stage. New searches and invented measurements are outside this
workflow.

Outputs retain scientific tables, RNA gene associations and exclusion reasons,
unsmoothed flow counts and display transformations, and logo weights, frequencies
and heights. Spectrum mirrors, fragment mass errors and chromatograms use the same
recorded DIA extraction through `alphanovo.utils.figures.spectra`. Figure 6 geometry
and shared typography come from configuration and `alphanovo.utils.figures`.
Runtime hashes and build receipts are not generated.

Validate the numerical transformations with the Figure 6, ORF, source-annotation and
configuration tests under `tests/unit/`. Check appearance, canvas dimensions and
editable text using complete renders and native-resolution views of dense regions.

The construct / viral protein reference covers the complete cell-line collection.
A match does not establish that the construct was introduced into the particular stock;
interpret it within the cell line supplying the MS evidence. Source flags cover the
screened DIA-confirmed groups and their recorded alternatives, not an independent
source search of every sequence in the experimental assay library.
