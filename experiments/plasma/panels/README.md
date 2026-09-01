# Figure 4

## Scientific question

Which DIA-confirmed de novo plasma peptides fall outside the human reference proteome, which personal source explains them, and where do retained immunoglobulin peptides occur across donors and antibody domains?

Only peptides with at least nine resolved residues enter the analysis.

## Panels

| Artifact stem | Panel |
|---|---|
| `plasma_search_yield` | Search yield |
| `plasma_partial_origins_pie` | Strict origins and resolved-position partial outer ring |
| `plasma_private_pair_counts` | Private peptide-repertoire pair counts |
| `plasma_private_pair_fractions` | Owner detection of private pairs |
| `plasma_bcr_imgt_coverage` | Antibody V-domain coverage |
| `plasma_vc_junction_mirrors` | Variable-to-constant junction spectra |

## Regenerate

Current figure inputs and outputs are generation-bound outside the worktree. Rebuild them with the
tracked reconstruction entry point:

```bash
uv run --frozen python -m experiments.plasma.panels.reconstruct \
  --bundle-root /fs/pool/pool-mann-borgwardt/alphanovo/personal_proteome/plasma_jbd_epoch08_resolved9_1a263c84 \
  --output-root /tmp/plasma-figure-rebuild
```

The worktree intentionally retains no `runs/` data.
