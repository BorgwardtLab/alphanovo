#!/usr/bin/env bash
# Faithful RNoVA (k=0, canonical-mass guard) on ONE HLA MGF, isolated, OOM-retry, stagger.
# Args: <mgf> <outdir> <fixdir>. Env (pixi) assumed active (parent runs inside `pixi run`).
set -uo pipefail
mgf="$1"; outdir="$2"; FIX="$3"
stem="$(basename "$mgf" .mgf)"
out="$outdir/${stem}_rnova_denovo_seq.csv"
[ -s "$out" ] && { echo "SKIP $stem (exists)"; exit 0; }

# Desync PathSearcher VRAM peaks across oversubscribed workers on the same GPU.
sleep $(( RANDOM % 150 ))

run_once() {
  local work; work="$(mktemp -d "${TMPDIR:-/tmp}/rnova_${stem}_XXXX")"
  WORK="$work"
  # MGF -> workdir: strip blank lines (RNoVA decoy parser reads them as peaks -> float('') crash) + add SCANS.
  python3 - "$mgf" "$work/${stem}.mgf" <<'PY'
import sys
src, dst = sys.argv[1], sys.argv[2]; n = 0
with open(src) as fi, open(dst, "w") as fo:
    for line in fi:
        if line.strip() == "": continue
        fo.write(line)
        if line.startswith("BEGIN IONS"):
            fo.write(f"SCANS={n}\n"); n += 1
PY
  # Isolated pipeline dir per worker (they cd in and write cwd-relative temp files).
  # Copy CONTENTS ("$FIX/." -> "$work/fix/") so semantics don't change when the dest
  # already exists. Hardlink fast-path needs FIX on the same filesystem as TMPDIR;
  # fall back to a real copy across filesystems.
  mkdir -p "$work/fix"
  cp -al "$FIX/." "$work/fix/" 2>/dev/null || cp -a "$FIX/." "$work/fix/"
  ( cd "$work/fix" && ./RNovA.sh "$work" false 0 ) >"$work/${stem}.log" 2>&1
  return $?
}

echo "[$(date +%H:%M:%S)] START $stem ($(grep -c '^BEGIN IONS' "$mgf") spectra) GPU=${CUDA_VISIBLE_DEVICES:-?}"
attempt=1; WORK=""
while [ $attempt -le 4 ]; do
  run_once; rc=$?
  if [ -s "$WORK/${stem}_rnova_denovo_seq.csv" ]; then
    cp "$WORK/${stem}_rnova_denovo_seq.csv" "$out"
    echo "[$(date +%H:%M:%S)] DONE  $stem -> $out ($(wc -l <"$out") lines, attempt $attempt)"
    rm -rf "$WORK"; exit 0
  fi
  if grep -qiE "out of memory|OutOfMemoryError" "$WORK/${stem}.log" 2>/dev/null && [ $attempt -lt 4 ]; then
    echo "[$(date +%H:%M:%S)] OOM   $stem attempt $attempt — backoff+retry"
    rm -rf "$WORK"; sleep $(( 60 + RANDOM % 180 )); attempt=$((attempt+1)); continue
  fi
  echo "[$(date +%H:%M:%S)] FAIL  $stem rc=$rc (attempt $attempt) — tail:"; tail -5 "$WORK/${stem}.log" 2>/dev/null
  cp "$WORK/${stem}.log" "$outdir/${stem}.FAILED.log" 2>/dev/null || true
  rm -rf "$WORK"; exit 1
done
