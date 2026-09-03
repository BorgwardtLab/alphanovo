# RNoVA HLA subset runs (PXD006939)

Faithful RNoVA (k=0, canonical-mass guard, `useunimod=false`) over the PXD006939
HLA-class-I MGFs, packed several processes per GPU to saturate VRAM.

## Files

- `rnova_hla.sbatch` — SLURM array driver. Defaults to **3× H100 on p.hpcl91, PACK=6**.
  Override via env for L40S: `PARTITION=... GRES=gpu:l40s:1 PACK=5 NGPU=6 sbatch --array=0-5%6 rnova_hla.sbatch`.
  (SLURM directives can't read env, so `--partition`/`--gres`/`--array` are edited or passed as `sbatch` flags.)
- `run_one_hla.sh` — per-file worker: strips blank lines + adds `SCANS=`, hardlinks an
  isolated pipeline dir per worker, runs `RNovA.sh <workdir> false 0`, with a startup
  stagger and up-to-4 OOM-retry-with-backoff. Skips files whose output CSV already exists.
- `expected_predictions.txt` (generated artifact, not committed) — immutable scoring manifest,
  one bare MGF stem per line. Generate it before submitting inference; blank lines, paths,
  duplicates, and filename suffixes are invalid.

## Required artifact (not in git)

`FIX` = a persistent copy of the RNovA pipeline + checkpoints (~990 MB):
`/fs/pool/pool-mann-borgwardt/alphanovo/rnova_repro/rnova_fix`.
Override with `FIX=... sbatch ...`. This is the canonical-mass-guard variant, distinct
from the vendored `../RNovA/` tree.

## Packing math

~12 GB VRAM per RNoVA process on big HLA files (50–64k spectra).
H100 80 GB → PACK=6 (~72 GB); L40S 44 GB → PACK=5. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
plus the worker's stagger + OOM-retry absorb transient peaks.

## Output

`/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/PXD006939/rnova_subset_predictions/`
(`*_rnova_denovo_seq.csv`, plus `logs/` and `*.FAILED.log` for permanent failures).

## Scoring

Create the exact expected-file manifest **before** inference with the same deterministic
selection as `rnova_hla.sbatch`:

```bash
export LC_ALL=C
MGFDIR=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/PXD006939/MGF
OUT=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/PXD006939/rnova_subset_predictions
NFILES=48
mkdir -p "$OUT"
find "$MGFDIR" -maxdepth 1 -type f -iname '*HLApI[_.]*.mgf' ! -iname '*HLApII*' \
  -printf '%f\n' | sort | head -n "$NFILES" | sed -E 's/\.[mM][gG][fF]$//' \
  > "$OUT/expected_predictions.txt"
test "$(wc -l < "$OUT/expected_predictions.txt")" -eq "$NFILES"
```

Do not regenerate the manifest after inference starts: it is the declared denominator.
Submit scoring with `afterok`, never `afterany`, and export that manifest explicitly:

```bash
PRED_JOB=$(sbatch --parsable rnova_hla.sbatch)
EXPECTED_MANIFEST="$OUT/expected_predictions.txt" \
  sbatch --dependency="afterok:$PRED_JOB" --export=ALL,EXPECTED_MANIFEST score_hla.sbatch
```

`score_hla_search.py` — PXD006939 is real data with no labels, so scoring is
**agreement of the de novo call vs the MSFragger/Philosopher search** (`msfragger_search/psm.tsv`,
already FDR-filtered), using the GraphNovo `match_AA_novor` metric (I=L). Scan alignment:
RNoVA `title` (0-based `SCANS=` index) → the MGF's i-th `TITLE` → real scan → `psm.tsv`.
Reuses the validated matcher (`parse_rnova`, `match_aa_novor`, `score_pairs`) from
`rnova_repro/score_graphnovo.py` — single source of truth for RNoVA's parser quirk.

Before loading the PSMs, the scorer requires the prediction CSV set to match the manifest
exactly and requires every CSV to be parseable, contain `title`/`sequence`, contain one
row per MGF spectrum, and contain every zero-based title exactly once. Missing,
unexpected, malformed, or wrong-cardinality predictions fail without replacing an
existing score. A valid score is staged beside the destination and atomically renamed to
`rnova_subset_predictions/rnova_hla_scores.csv` (per-file + micro-averaged OVERALL:
n_ident, coverage, aa_recall/precision, pep_recall).

`score_hla.sbatch` runs it as a CPU-only job (single-threaded, memory-bound — do **not**
run the full 2.5M-row PSM load on the login node, it OOMs).
