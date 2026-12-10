# Plasma peptide provenance

The cascade assigns each accepted DIA peptide to the first matching source in the following order.

1. Canonical protein or contaminant assignments in the search report.
2. Donor B-cell receptor sequences from the AIRR repertoires.
3. Human NCBI proteins.
4. Partial NCBI or UniRef90 alignments to the complete predicted peptide.
5. Paired immunoglobulin framework sequences.

Each reported peptide is searched with the sequences that the selection's mass-equivalence relation reaches from it, under the same alkylation setting (`filter.carbamidomethyl_amines`). The projection adds the anchor-bag evidence of its original predictions for the literal reported span. Framework support traces the residues of each reading back to the predictions with the plain swap table, so a reading that adds or removes a residue contributes no framework residues. AIRR matching also records donor, read count and coordinates for peptides assigned earlier in the cascade. The NCBI stage records its matches for every peptide outside the reference, so `ncbi/matches.tsv` shows which AIRR-assigned peptides also match a human NCBI protein. For partial matches, MMseqs uses the configured identity and query coverage thresholds on ungapped I/L-equivalent alignments.

## Run the analysis

Compose the [plasma search configuration](../dia_search/README.md) with the searched FASTA, selected predictions, reports and output paths. Submit the attribution stages from the repository root.

```bash
uv run python -m experiments.plasma.stages --config "$CONFIG" \
    --from-stage projection --through-stage figure_inputs
```

The final assignments are in `cascade/peptide_provenance.tsv` under `workflow.output_root`. Set `provenance.mmseqs_accepted_hits` to a completed search of the same predictions to replay its alignments. Replay keeps the hits of the queries that reach the MMseqs stage, so a search from before a cascade stage was added still applies. For replay, set `workflow.stages.cascade.mem_gb` to the memory needed for sequence and framework matching. The full-search preset includes memory for the MMseqs target index. `cascade/mmseqs/partial_alignments.tsv` counts, for each partial-alignment category, the peptides whose longest NCBI alignment misses one terminal residue.

## Variants and isoforms of reference proteins

Right after the reference assignment, the cascade assigns `variant_isoform` to accepted peptides that lie outside every canonical SwissProt and contaminant entry of the searched FASTA and that a reference protein still explains. These peptides reach neither the antibody sources nor the framework inference. A variant peptide has exactly one placement in the canonical entries with one substituted residue, and UniProt's list of human variants (humsavar) records that substitution with a dbSNP identifier as benign or likely benign. An isoform peptide is assigned to the reference by the search, lies in an entry labelled as an isoform and is not one residue away from a canonical entry. A peptide that the search assigns to the reference counts only as a reference form that predictions put in the library. Immunoglobulin, T-cell receptor and HLA genes are excluded.

`cascade/variant_isoform/peptides.tsv` lists the peptides with the variant site and its humsavar and dbSNP identifiers. Set `references.uniprot.humsavar` to the `humsavar.txt` of a UniProt release.

## Reference libraries

The configured AIRR FASTAs contain the donors' translated reads and aligned V(D)J sequences. Each AIRR flank pair comes from two framework regions on the same aligned read. To generate both FASTAs and the cohort table from the annotated AIRR inputs, configure their destinations and submit the reference stages.

```bash
uv run python -m experiments.plasma.stages --config "$CONFIG" \
    --from-stage airr_references --through-stage framework_pairs
```

The cascade reads the archived NCBI accession map and numbered domains. To reproduce them, the NCBI stages apply the snapshot report's run and global precursor q-value limits to select peptides, search each distinct reference protein, and number matched proteins with ANARCII and Classifii. The numbering array partitions proteins by sequence ID.

```bash
uv run python -m experiments.plasma.stages --config "$CONFIG" --group ncbi
```

## Shuffled framework matches

For each peptide–donor observation, the null searches that donor's AIRR pairs and the shared NCBI pairs from the cascade. It deduplicates identical normalized sequence pairs across the two sources. Each replicate shuffles query residue order while preserving the framework sequences and donor memberships, peptide composition, bag positions and coherent sets of supported residues. The denominator for the pooled chance-hit rates is the number of distinct peptide–donor observations entering framework inference.

```bash
uv run python -m experiments.plasma.stages --config "$CONFIG" \
    --from-stage null_prepare --through-stage null_summary
```

The summary under `framework_null_shared_ncbi/` writes `framework_match_rates.tsv` and `framework_library_by_donor.tsv`. The latter gives each donor's AIRR library size and the shared NCBI library size.
