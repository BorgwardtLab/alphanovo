# AlphaNovo-augmented FASTA confirmation search (PXD006939)

Builds one AlphaNovo-extended FASTA per PXD006939 DDA run, re-searches that run against it with
FragPipe/MSFragger, and audits the result. This is the **confirmation** search, not the ground truth:

| Search | Database | Depends on the checkpoint? |
|---|---|---|
| Standard (`searches/pxd006939_repro`, `PXD006939/msfragger_search`) | reference FASTA only | No — it is the ground truth every de novo model is scored against |
| Confirmation (this directory) | reference FASTA **+** AlphaNovo predictions appended as `alphanovo_<N>` records | **Yes** — different predictions append different records |

Because the appended records come from a checkpoint, this whole chain has to be rebuilt whenever the
AlphaNovo arm changes. `PREDICTION_DIR_NAME` in `build.py` names that arm and is the bundle's
provenance; it currently reads `predictions_alphanovo_joint_bidirectional`.

**Changing it requires archiving the bundle first.** The FASTAs on disk came from the previous
predictions, the search pins them by SHA-256, and `verify.py` cross-checks PSMs against the
predictions that produced them, so a bundle holding two arms would compare one checkpoint's peptides
against another's without failing. `build.py manifest` refuses to overwrite a manifest describing a
different arm rather than allowing that:

```bash
mv $IMMUNO/pxd006939_alphanovo_per_run_fasta \
   $IMMUNO/pxd006939_alphanovo_per_run_fasta_<previous-arm>_archived_<YYYYMMDD>
```

## Code here, artifacts on the pool

These scripts run from the repository; every input and output lives under
`$IMMUNO/pxd006939_alphanovo_per_run_fasta/`. `build.py` names that bundle root explicitly instead of
deriving it from `__file__`, so moving the source does not redirect the artifacts.

```mermaid
graph TD
    P[predictions_alphanovo_*/*_predictions.csv] -->|build.py manifest| M[manifest.tsv]
    M -->|build_array.sbatch: build.py build --line N| F[fasta/&lt;run&gt;.fasta]
    F -->|audit.sbatch: build.py audit| A[audit.json]
    A -->|prepare.py| T[search_confirmation/tasks.tsv]
    T -->|run_search.sbatch| O[search_confirmation/out/&lt;run&gt;/psm.tsv]
    O -->|verify.sbatch: verify.py| S[results_summary.tsv + results_audit.json]
    S -->|benchmark/compositing/render_fig2.py| FIG[figure 2]
```

## Order

1. `build.py manifest` — resolve the exact 91-run input/output mapping.
2. `sbatch build_array.sbatch` — one extended FASTA per run (array `1-91`), resumable: a run with a
   complete summary whose digest matches its output is skipped.
3. `sbatch audit.sbatch` — validate every row and aggregate the filter counts into `audit.json`.
4. `python prepare.py` — authenticate the audited bundle and publish `tasks.tsv`, pinning the
   Chong-2018 reproduction workflow by SHA-256.
5. `sbatch pull_container.sbatch` — stage `fragpipe-23.1.sif` once, if absent.
6. `sbatch run_search.sbatch` — FragPipe per run (array `1-91%8`). Builds each target-decoy database
   with Philosopher on first use, takes a per-run lock, and refuses to overwrite an existing output.
7. `sbatch verify.sbatch` — audit all 91 outputs into `results_summary.tsv` and `results_audit.json`.

`render_fig2.py` refuses to render unless `results_audit.json` reports `status: complete`, so a
partial rebuild cannot silently reach the figure.

## Licensed tools

MSFragger 4.3, Philosopher 5.1.2 and DIA-NN are vendored under
`/fs/pool/pool-mann-projects/Lebedev/tools/fragpipe-23.1/tools` and checked against
`search_confirmation/tools/search-tool.sha256` at the start of every search task. They are not
managed by pixi.
