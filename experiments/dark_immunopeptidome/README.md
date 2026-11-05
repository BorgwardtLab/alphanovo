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

## Shuffled entrapment rerun

Reuse the saved pre-search candidates, reference membership and shuffle pairs in
`/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/mpnst_dda_entrapment_20261105`.
The script rebuilds the spectral library, submits the original DIA search and reports
the existing entrapment estimates before and after PEP filtering.

Run from the hpcl8 login environment with a fresh output directory:

```bash
bash experiments/dark_immunopeptidome/rerun_entrapment.sh /fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/mpnst_dda_entrapment_rerun
```

The script waits for library prediction on `p.hpcl93`, then submits DIA and estimation
on `p.hpcl92`. Estimates are written to the output directory's `entrapment.out`.
Only control headers are relabelled so the library command treats them as appended
sequences. Original candidate and reference entries retain their sequences and headers.

This recipe uses the original search checkout at
`/fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo`
([PR #302](https://github.com/MannLabs/alphanovo/pull/302)) and the estimator checkout at
`/fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo/worktrees/main-figures-20261029`,
with their recorded Python environments. The cached-reference library option comes
from the original search checkout and is not yet available on `main`.
