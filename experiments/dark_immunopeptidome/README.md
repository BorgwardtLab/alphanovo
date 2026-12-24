# Figure 6

Figure 6 shows the noncanonical HLA class I peptides of four MPNST cell lines. The run
1009357 de novo predictions of the DDA runs are accepted at a predicted error level, appended to the
reference FASTA, and searched in the 23 DIA runs with DIA-NN. A DIA detection is
noncanonical when no canonical protein explains it. Noncanonical peptides that match bovine,
construct or reagent-bacterial proteins form a separate source-match population. The others
are attributed to annotated ORFs, single genomic variants of the detecting cell line, or an
exact genome or transcriptome frame, and the remainder are unassigned.

Submit one SLURM chain per predicted error level from the repository root:

```bash
uv sync --extra dev --extra analysis
uv run python -m experiments.dark_immunopeptidome.figure6_workflow --predicted-error 0.05
```

The chain runs the prediction selection and FASTA extension, the shuffled controls, the spectral
library, the DIA search, the false discovery proportion of the controls, the tables, the DIA
example of panel l and the figure. The controls stage pairs every appended peptide and every
reference form with a shuffle, as for plasma, and the search reads the FASTA that carries them.
The library holds the appended peptides and their controls only in their predicted forms, and the
tables leave the control rows out. `--from-stage` resubmits from a
later stage. Each level writes to the `output_root` named in
`figures.yaml`, which ends in `predicted_error_<level>/`. `tables` and `render` take the level as `--predicted-error` when run
alone, for example:

```bash
uv run python -m experiments.dark_immunopeptidome.render --predicted-error 0.05
```

After the tables, `episcan export` writes Supplementary Data 2, which pairs every screened EpiScan
sequence with the noncanonical detections that reach it and its NetMHCpan rank, and `episcan figure`
draws the supplementary EpiScan figure from it. `peptidoforms` counts the distinct peptidoforms of
the level's spectral library by origin and reports the added peptidoforms as shares of the binder
peptidoforms. It needs the number of predicted reference binders that
`search/generate_speclib.log` reports as `<binders>`.

```bash
uv run python -m experiments.dark_immunopeptidome.episcan export --predicted-error 0.05
uv run python -m experiments.dark_immunopeptidome.episcan figure --predicted-error 0.05
uv run python -m experiments.dark_immunopeptidome.peptidoforms --predicted-error 0.05 --reference-binders <binders>
```

`figures.yaml` holds the inputs, outputs, settings and stage resources. Relative paths resolve
from the repository root. `figure_layouts.yaml` sets the page size, row heights, cell
widths, letter rows and the schematic and legend positions. Install Arimo system-wide. The
panel l slice runs in the raw-file environment that `experiments/trustability/README.md`
describes, with the alphadia-validate checkout named in the `mpnst` section.

Peptide comparisons use I/L equivalence and up to two directional mass-equivalent
substitutions from the observed sequence toward the reference. Bacterial proteins are searched
to one substitution. Canonical explanations take precedence over ORF assignments.
