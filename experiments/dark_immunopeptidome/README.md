# Dark immunopeptidome figures

Figures HL1 and HL2, redrawn from the deposited workbook instead of the Illustrator
originals. Every number on the page comes from a sheet of that workbook, so a panel
that disagrees with the paper is a bug in this code rather than a mystery.

## Where things live

The repository holds only code. The workbook and everything rendered from it sit on
the group share at
`/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/dark_immunopeptidome`:

| Path | Contents |
| --- | --- |
| `Source Data-1.xlsx` | The deposited workbook, one sheet per panel |
| `artifacts/hl*.pdf`, `artifacts/hl*.png` | The 13 individual panels, unlettered |
| `artifacts/figure_hl*.pdf`, `artifacts/figure_hl*.png` | The assembled lettered sheets |
| `artifacts/dark_library_selection.csv` | The 1,705-row screen table behind HL2c-e |
| `DARK_ElledgeLab/` | Plate DIA-NN output. No panel reads it yet |

## Rendering

```bash
uv sync --extra dev --extra dark-immunopeptidome
```

`openpyxl` (reads the workbook) and `scipy` (paired-sample stats) live behind the
`dark-immunopeptidome` extra, not `dev`. No other script in the repo declares them.

```bash
uv run python -m experiments.dark_immunopeptidome.panels
uv run python -m experiments.dark_immunopeptidome.composite
```

Both read and write the share. Point them somewhere else with `--source-data` and
`--output-dir`.

The first command writes one PDF per panel at its final printed size, plus a 300 dpi
PNG proof. The second builds each sheet as a single matplotlib figure, re-drawing the
panels into it through the same renderer callables the tiles use, so a panel on a sheet
and its own file are the same drawing rather than a copy that can drift. Panel letters
are stamped by `draw_panel_label` and tagged with a GID, then validators run after the
draw and raise on a text outside the 5-7 pt band or a letter that overlaps its panel.

This follows the benchmark figure's approach in
`experiments/benchmark/compositing/render_fig2.py`. Its helpers live in
`alphanovo/utils/figures/{layout,bands}.py` on the unmerged benchmark branch, so the
equivalents here are named to match and can be swapped for the shared ones once it
lands.

## Sheets

| Sheet | Size | Use |
| --- | --- | --- |
| `figure_hl1` | 180 x 102 mm | Manuscript figure. `render_sheet` checks the envelope |
| `figure_hl2` | 144 x 84 mm | Manuscript figure. `render_sheet` checks the envelope |
| `figure_hl_all` | 180 x 189 mm | Every panel on one sheet, for review |

The all-panel sheet cannot be artwork. Four rows of panels stand 189 mm tall and the
ceiling is 170 mm. Rather than shrink the panels to fit, `SHEETS` marks that sheet
`submission=False` and it skips the envelope check. HL1 and HL2 both letter through
`e`, so on the combined sheet the letters read `HL1a` to `HL2e`. Without the prefix,
two different panels would both be `c`.

## Gaps

Three things to know before quoting these panels.

- HL2 `a`, `b` and `f` are missing. All three need per-event cytometry data, and the
  workbook has peptide-level tables only. I left them out rather than approximate them.
- Panel letters render at regular weight, not bold. Only the Arimo variable font is
  installed here, and matplotlib treats a variable font as one weight-400 face without
  reaching its weight axis. Asking for bold gives back regular. The two renders are
  byte-identical, which is how I found it. Bold the letters during assembly, or install
  the static Arimo faces. The same silent fallback hits every bold request in the repo.
- The source data does not record the binder cut. `BINDER_LOG2FC_THRESHOLD = 0.3`
  reproduces the published counts: 131 binders, splitting 78/28/21 across the 9-, 10-
  and 11-mers plus four 8-mers.
