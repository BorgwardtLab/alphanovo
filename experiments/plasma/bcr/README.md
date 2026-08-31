# Plasma BCR pipeline

Six stages run in order from the repository root.

| Stage | Input contract | Primary output |
|---|---|---|
| `01_aggregate_predictions.py` | `COHORT/cohort_manifest.tsv` binds each donor to one AlphaNovo prediction CSV. | `peptides_all.parquet` |
| `02_classify_reference.py` | Stage 01 peptides and the human reference FASTAs configured in `plasma_bcr_data.py`. | `peptide_categories.parquet` |
| `03_select_candidates.py` | Stage 02 categories plus same-donor `COHORT/peptide_confirmations.tsv`; candidates require score at least 0.9 and nine resolved residues. | `dia_confirmed_candidates.parquet` |
| `04_match_repertoires.py` | Stage 03 candidates, `IG_FASTA/ig_fasta_manifest.tsv`, all donor FASTAs, and `CONTAMINANT_FASTA`. | `donor_specific_peptides.tsv`, `04_match_repertoires/peptide_matches.tsv` |
| `05_place_regions.py` | Stage 04 matches and `IG_FASTA/Ind<N>.ig.records.parquet`. | `05_place_regions/peptide_regions.tsv` |
| `06_compare_germline.py` | Stage 05 placements and AIRR germline alignments. | `06_compare_germline/peptide_strata.tsv` |

Matching uses exact, unresolved-region, and mass-equivalent relations with I/L collapse. Stage 04 records `matched_spelling` and `spelled_positions`; stages 05 and 06 consume those fields.

The pipeline output contract ends at `06_compare_germline/peptide_strata.tsv`. Figure 4 reads stage 05
placements and stage 04 match evidence for its CDR and IMGT panels; stage 06 remains the terminal
germline-comparison output rather than a plotting dependency.
