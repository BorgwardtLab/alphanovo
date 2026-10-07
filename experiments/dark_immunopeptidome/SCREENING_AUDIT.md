# MPNST reference-screening audit

`screening_audit.py` checks the existing selection manifest against the FASTA actually searched, exports original/emitted sequence lineage with the recorded bag evidence, and reconciles the accepted population table. It reads shared inputs and rejects output paths inside them, including symlink aliases. It does not change selection thresholds, regenerate candidates or rerun searches.

Run from this worktree with its Python dependencies:

```bash
uv run python -m experiments.dark_immunopeptidome.screening_audit \
  --manifest /fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/mpnst_beam10_window_bags/extended.extend_manifest.json \
  --fasta /fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/mpnst_beam10_window_bags/extended.fasta \
  --detections /fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/updates/20260923/outputs/mpnst_detections.csv \
  --candidate-table /fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/beam10_window_bags_candidates/candidates.parquet \
  --output data/mpnst_screening_audit_20261004
```

The optional candidate table is a **later-generation comparison**, explicitly excluded as a replacement for the manuscript screening experiment. The manifest, searched FASTA, detections and optional comparison are hash-bound in `summary.json`; `selected_candidate_lineage.csv` retains original and emitted identities separately.

The 4 October 2026 audit verified all 1,717 searched appended entries: 1,259 unexplained and 458 noncanonical-reference entries. The latter comprise 387 exact, 69 mass-equivalent and two anchor-bag first-match assignments; these are sequential assignment categories, not an independent overlap table. Eighty-eight entries record some bag evidence, which is distinct from uniquely bag-dependent selection. Accepted appended sequences comprise 896 intact parents and 16 shorter products. Removing 147 source-matched contaminants and adding 60 folded reference-only assignments reconciles the 825-peptide analysis population: `896 + 16 - 147 + 60 = 825`.

The later export has 48,419 participating spectra, 484,190 rows and 183,829 distinct original parents in the same eight wells, compared with the manuscript's 48,405/484,050/183,783. It yields 1,725 selected emitted sequences: 1,706 shared, 11 manuscript-only and 19 later-only. Matching sample names and nearly matching counts do not establish matching provenance. Its verdicts must not be substituted for the manuscript's exact/bag/isobaric exclusions.

The manuscript's existing sensitivity tables give 43,399 exact-explained spectra among 48,405 participating spectra, followed by 1,142 bag/isobaric explanations among the remaining 5,006. Of those 1,142, one is bag-only, 1,099 isobaric-only and 42 shared. The final set differs from exact-only selection by 714 removed and 57 added sequences, reducing the count from 2,374 to 1,717. The original row-level producer and overlapping witnesses for that precise generation remain missing. Neither these exclusion counts nor this audit estimates genuine false negatives without truth-bearing sequences.

## Presentation identity audit

`presentation_identity_audit.py` uses the same native mass matcher as the frozen Figure 6 producer (matching source digest recorded in its receipt). It retains the existing screen positivity and exports every compatible screened-peptide/DIA-assignment pair, minimum substitution depth and assigned source category. It does not change assay thresholds or identification acceptance.

```bash
uv run python -m experiments.dark_immunopeptidome.presentation_identity_audit \
  --screen /fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/updates/20260923/outputs/screen_reidentified.csv \
  --detections /fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/updates/20260923/outputs/mpnst_detections.csv \
  --output data/episcan_identity_audit_20261004
```

The audit partitions 370 screened sequences into 307 I/L-identical and 63 isobaric-only matches to the DIA analysis population. The 37 positive responses comprise 32 I/L-identical and five isobaric-only sequences. The crosswalk has 381 compatible pairs because some tested sequences have several compatible assignments. I/L identity uses the published mass-spectrometric equivalence and does not establish endogenous translation, tumour specificity or T-cell recognition.

Focused verification:

```bash
uv run python -m pytest -c /dev/null --confcutdir=tests/unit \
  -p no:cacheprovider tests/unit/test_mpnst_screening_audit.py \
  tests/unit/test_presentation_identity_audit.py -q
uv run ruff check experiments/dark_immunopeptidome/screening_audit.py \
  tests/unit/test_mpnst_screening_audit.py
```
