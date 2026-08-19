# Dark immunopeptidome figures

Figures HL1 and HL2 redrawn from the deposited source-data workbook rather than from
the Illustrator originals, so every number on the page traces back to the deposit.

## Where things live

Nothing but code is in the repository. Inputs and rendered output sit on the group
share at `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/dark_immunopeptidome`:

| Path | Contents |
| --- | --- |
| `Source Data-1.xlsx` | The deposited workbook, one sheet per panel |
| `artifacts/hl*.pdf`, `artifacts/hl*.png` | The 13 individual panels, unlettered |
| `artifacts/figure_hl*.pdf`, `artifacts/figure_hl*.png` | The assembled lettered sheets |
| `artifacts/dark_library_selection.csv` | The 1,705-row screen table behind HL2c-e |
| `DARK_ElledgeLab/` | Plate DIA-NN output, not yet consumed by any panel |

## Rendering

```bash
uv run python -m figures.dark_immunopeptidome.panels
uv run python -m figures.dark_immunopeptidome.composite
```

Both read from and write to the share. Override with `--source-data`, `--panel-dir`
and `--output-dir` to work off it.

The panel step emits one PDF per panel at its final printed size plus a 300 dpi PNG
proof. The composite step lays those PDFs onto a sheet at 100 %, stamps the panel
letters and merges the result, leaving the panel files untouched.

## Sheets

| Sheet | Size | Use |
| --- | --- | --- |
| `figure_hl1` | 180 x 102 mm | Manuscript figure, checked against the artwork envelope |
| `figure_hl2` | 144 x 84 mm | Manuscript figure, checked against the artwork envelope |
| `figure_hl_all` | 180 x 189 mm | Every panel on one sheet, review only |

Four rows of panels stand 189 mm tall against a 170 mm ceiling, so the all-panel
sheet cannot be artwork. It is flagged in `SHEETS` and skips the envelope check
instead of shrinking the panels to fit. HL1 and HL2 both letter through `e`, so the
review sheet qualifies its letters as `HL1a`-`HL2e`.

## Gaps

- HL2 `a`, `b` and `f` are absent rather than approximated. All three need per-event
  cytometry data and the workbook carries peptide-level tables only.
- Panel letters render at regular weight. Only the Arimo *variable* font is installed;
  matplotlib registers a variable font as one weight-400 face and cannot instance its
  weight axis, so `fontweight="bold"` renders byte-identical regular text. Bold the
  letters during assembly, or install the static Arimo faces. This affects every bold
  request in every figure family, not just these panels.
- The binder cut (`BINDER_LOG2FC_THRESHOLD = 0.3`) is not recorded in the source data.
  It is the value that recovers the published result exactly: 131 binders splitting
  78/28/21 across the 9-, 10- and 11-mers plus four 8-mers.
