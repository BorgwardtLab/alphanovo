# Spectrum and chromatograms for Figure 4

The illustration uses an observation at the exact median PEP among accepted
Direct IG DIA observations. Candidate discovery retains all ties and their linked
DDA predictions and own-donor AIRR records. It selects the first eligible record
in acquisition, precursor, AIRR record and DDA prediction order. The example
requires an annotated CDR and a supported residue alignment.

Run from the repository root using the resolved plasma analysis configuration.
Set `CONFIG` to that file, `LIBRARY` to the searched spectral library TSV, and
`INPUTS` to the figure-input directory for the new run. Prepare the PEP
distribution from the corresponding DIA report and completed provenance cascade
before discovering the median observation.

```bash
cdr=experiments/plasma/scripts/06_paper_figures/cdr_example
uv run python "$cdr/prepare_median_candidates.py" \
  --config-path "$CONFIG" --output-dir "$INPUTS/median_candidates"
uv run python "$cdr/prepare_library_evidence.py" --library "$LIBRARY" \
  --peptides "$INPUTS/median_candidates/library_peptides.txt" \
  --output "$INPUTS/median_candidates/library.tsv"
uv run python "$cdr/prepare_example_sources.py" \
  --settings "$INPUTS/median_candidates/extraction_settings.json" \
  --output-dir "$INPUTS/sources/uniprot"
```

The RAW reader uses AlphaRaw with the Mono runtime. Set `RAW_PYTHON` to the
Python executable in that environment and activate its Mono libraries.
Extract the fragment traces over the reported peak interval, select the
precursor isolation scan nearest the reported apex, and pair its measured
peaks with the searched-library intensities.

```bash
uv run --no-project --python "$RAW_PYTHON" --with typer python \
  "$cdr/extract_dia_chromatograms.py" --requests "$INPUTS/sources/uniprot/dia_requests.json"
uv run --no-project --python "$RAW_PYTHON" --with typer python \
  "$cdr/prepare_dia_spectrum.py" --source "$INPUTS/sources" --output "$INPUTS/spectra"
uv run python "$cdr/select_example.py" --source-dir "$INPUTS/spectra/uniprot" \
  --distribution-dir "$INPUTS/pep_distribution" --output-dir "$INPUTS/selected_evidence"
```

The selected evidence contains the literal DIA and AIRR sequences, fragment
identities, intensities and mass errors. Panels d–f use the same observation.
