# Figure 4

## Scientific question

Which DIA-confirmed de novo plasma peptides fall outside the human reference proteome, which personal source explains them, and where do retained immunoglobulin peptides occur across donors and antibody domains?

Only peptides with at least nine resolved residues enter the analysis.

## Panels

| Artifact stem | Panel |
|---|---|
| `plasma_search_yield` | Search yield |
| `plasma_grouped_origins_pie` | Peptide origins |
| `ig_donor_spread` | Donors per immunoglobulin peptide |
| `plasma_ig_by_donor` | Immunoglobulin peptides per donor |
| `plasma_bcr_imgt_coverage` | Antibody-domain coverage |

## Regenerate

```bash
uv run --frozen python -m experiments.plasma.panels.figure4
```

Current artifacts are `runs/plasma/panels/fig4.pdf` and `runs/plasma/panels/fig4.png`.
