#!/usr/bin/env bash
# setup.sh -- build the from-source RNovA env and fetch its checkpoints.
#
# Usage:   bash setup.sh [CKPT_DEST]
#   CKPT_DEST  directory to download/unzip the Zenodo checkpoint into.
#              Defaults to <env_dir>/checkpoints.
#
# Prerequisite: the rnova environment is already installed from the shared
# workspace (`pixi install --manifest-path <envs>/pixi.toml -e rnova`). The
# separate sbatch build step runs that install first, then this script.
#
# Steps:
#   1. clone RNovA with both submodules (PathSearcher + SeqFiller)
#   2. install flash-attn into the pixi env (PathSearcher/SeqFiller need it)
#   3. build the SeqFiller Cython knapsack extension in-place
#   4. download + unzip the Zenodo checkpoint bundle (record 18352464)
#   5. place save/rnova.pt for each module (both hardcode-load that path)
set -euo pipefail

ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CKPT_DEST="${1:-$ENV_DIR/checkpoints}"
MANIFEST="$ENV_DIR/../pixi.toml"
RNOVA_DIR="$ENV_DIR/RNovA"
REPO_ROOT="$(cd "$ENV_DIR/../../../.." && pwd)"
ZENODO_URL="https://zenodo.org/records/18352464/files/RNovA_Checkpoint.zip?download=1"
RNOVA_COMMIT="b016f830309d8446e68651a1ee88b495a6a7c7e7"

# Run a command inside the rnova pixi env (gives access to nvcc, python, pip).
run() { pixi run --manifest-path "$MANIFEST" -e rnova bash -lc "$*"; }

echo "[1/5] Preparing pinned RNoVA $RNOVA_COMMIT with submodules in $RNOVA_DIR ..."
if [[ ! -d "$RNOVA_DIR/.git" ]]; then
  git clone --no-checkout https://github.com/zqq66/RNovA.git "$RNOVA_DIR"
  git -C "$RNOVA_DIR" checkout --detach "$RNOVA_COMMIT"
else
  actual_commit="$(git -C "$RNOVA_DIR" rev-parse HEAD)"
  if [[ "$actual_commit" != "$RNOVA_COMMIT" ]]; then
    echo "FATAL: $RNOVA_DIR is at $actual_commit, expected pinned $RNOVA_COMMIT" >&2
    echo "Remove or relocate the environment tree before rebuilding it." >&2
    exit 1
  fi
fi
git -C "$RNOVA_DIR" submodule update --init --recursive
# Upstream tracks RNovA.sh as non-executable (mode 100644); the harness invokes it
# as `./RNovA.sh`, so without +x the run fails with rc=126 (Permission denied).
chmod +x "$RNOVA_DIR/RNovA.sh"

# Upstream's stage-one FDR search scales an array index until the rounded
# cumulative decoy fraction equals exactly 1%. It can overflow or loop forever,
# splits equal-score ties by row order, and has a producer/consumer filename
# mismatch. Install the tracked replacement, which selects the largest
# tie-complete prefix at unrounded FDR <= 1% and writes the consumed filename.
cp "$ENV_DIR/../../rnova_fdr_stage1.py" "$RNOVA_DIR/FDR_stage1.py"

# FDR-stage2.py (Step 6) has the SAME unbounded `while fdr != 0.01` merged[mid] overflow as
# FDR_stage1.py (crashes AFTER SeqFiller, wasting the whole run -- seen on Vigna-mungo). Same
# bounded-loop + index-clamp fix. Idempotent.
python3 - "$RNOVA_DIR/FDR-stage2.py" <<'PYEOF'
import sys
p = sys.argv[1]
s = open(p).read()
if "clamp so merged" not in s:
    s = s.replace(
        "        while fdr != 0.01:\n"
        "            # print(mid)\n"
        "            if fdr > 0.01:\n"
        "                mid = mid // 2\n"
        "            elif fdr < 0.01:\n"
        "                mid = mid + mid // 2\n"
        "            fdr = round(sum(tags[:mid])/len(tags[:mid]),2)\n"
        '        logger.info("Amino Acid level fdr %s model score threshold %s", fdr, merged[mid])\n',
        "        while fdr != 0.01:\n"
        "            if fdr > 0.01:\n"
        "                mid = mid // 2\n"
        "            elif fdr < 0.01:\n"
        "                mid = mid + mid // 2\n"
        "            if mid <= 0 or mid >= len(tags):\n"
        "                break\n"
        "            fdr = round(sum(tags[:mid])/len(tags[:mid]),2)\n"
        "        mid = max(0, min(mid, len(merged) - 1))  # clamp so merged[mid] can't go out of range\n"
        '        logger.info("Amino Acid level fdr %s model score threshold %s", fdr, merged[mid])\n',
    )
    s = s.replace(
        "        while fdr != 0.01:\n"
        "            if fdr > 0.01:\n"
        "                mid = mid // 2\n"
        "            elif fdr < 0.01:\n"
        "                mid = mid + mid // 2\n"
        "            fdr = round(sum(tags[:mid])/len(tags[:mid]),2)\n"
        "        threshold_path_score = merged[mid][0]\n",
        "        while fdr != 0.01:\n"
        "            if fdr > 0.01:\n"
        "                mid = mid // 2\n"
        "            elif fdr < 0.01:\n"
        "                mid = mid + mid // 2\n"
        "            if mid <= 0 or mid >= len(tags):\n"
        "                break\n"
        "            fdr = round(sum(tags[:mid])/len(tags[:mid]),2)\n"
        "        mid = max(0, min(mid, len(merged) - 1))  # clamp so merged[mid] can't go out of range\n"
        "        threshold_path_score = merged[mid][0]\n",
    )
    open(p, "w").write(s)
    print("patched FDR-stage2.py (bounded FDR search + index clamp)")
else:
    print("FDR-stage2.py already patched (FDR search clamp)")
PYEOF

# SeqFiller's upstream configuration uses batch_size=1. Larger batches change
# roughly 22% of decode calls and degraded mod-aware peptide metrics in direct
# comparisons, so keep the author setting. Throughput comes from independent
# batch-one processes, never from changing the decoding batch.
sed -i 's/^batch_size:.*/batch_size: 1/' "$RNOVA_DIR/RNovA_SeqFiller_Inference/configs/train/train.yaml"

# SeqFiller's decode loop writes output only through a buffered file handle with no progress
# log, so a multi-hour run is indistinguishable from a hang. Add fw.flush() + a per-batch
# progress line for observability. Idempotent (skips if already patched).
python3 - "$RNOVA_DIR/RNovA_SeqFiller_Inference/Inference_Sequence.py" <<'PYEOF'
import sys
p = sys.argv[1]
s = open(p).read()
if "SeqFiller progress" not in s:
    s = s.replace(
        "        fw.write('title,sequence,score\\n')\n",
        "        fw.write('title,sequence,score\\n')\n        n_done = 0\n",
    )
    s = s.replace(
        '                fw.write(f"{title},{result_str},{result_score}\\n")\n',
        '                fw.write(f"{title},{result_str},{result_score}\\n")\n'
        "            n_done += len(titles)\n"
        "            fw.flush()\n"
        '            logger.info("  SeqFiller progress: %d spectra decoded", n_done)\n',
    )
    # When Step 4 finds no top-k PTMs, RNovA.sh passes a candidate string ending in ';'
    # (".;Y;"), whose split() yields an '' entry -> float('') crash in Environment.__init__.
    # Drop empties so empty-topk species run on the base residues instead of crashing.
    s = s.replace(
        "    candidate_amino_acids = candidate_amino_acids.split(';')\n",
        "    candidate_amino_acids = [aa for aa in candidate_amino_acids.split(';') if aa]\n",
    )
    open(p, "w").write(s)
    print("patched Inference_Sequence.py (flush + progress log)")
else:
    print("Inference_Sequence.py already patched (flush + progress log)")
PYEOF

echo "[2/5] Installing flash-attn into the env (no build isolation) ..."
# PathSearcher/model/decoderlayer.py does `from flash_attn import
# flash_attn_with_kvcache`. A prebuilt wheel (torch 2.7 / cu12 / cp311) is used
# when available; otherwise it compiles with the conda cuda-nvcc toolchain.
# CUDA_HOME points at the pixi env prefix (where cuda-toolkit/nvcc + headers live).
# TORCH_CUDA_ARCH_LIST defaults to 9.0 (H100; both p.hpcl91 and p.hpcl94g are
# H100) to keep the from-source compile tractable -- override the env var to build
# for other architectures. MAX_JOBS caps compile RAM. RNoVA imports flash-attn
# unconditionally, so setup must fail here rather than leave a broken env marked built.
# Pin the cached wheel used by the benchmark; a floating compiled extension would
# make the runtime stack irreproducible even though torch and Triton are locked.
ARCH="${TORCH_CUDA_ARCH_LIST:-9.0}"
JOBS="${MAX_JOBS:-4}"
FLASH_ATTN_VERSION="2.8.3.post1"
run "CUDA_HOME=\$CONDA_PREFIX MAX_JOBS=$JOBS TORCH_CUDA_ARCH_LIST='$ARCH' pip install --no-build-isolation 'flash-attn==$FLASH_ATTN_VERSION'"

echo "[3/5] Building SeqFiller Cython knapsack extension ..."
run "cd '$RNOVA_DIR/RNovA_SeqFiller_Inference' && python setup.py build_ext --inplace"

echo "[4/5] Fetching Zenodo checkpoint bundle into $CKPT_DEST ..."
mkdir -p "$CKPT_DEST"
ZIP="$CKPT_DEST/RNovA_Checkpoint.zip"
# Single CC-BY-4.0 artifact (~498 MB): RNovA_Checkpoint.zip from record 18352464.
if [[ ! -f "$ZIP" ]]; then
  curl -L --fail -o "$ZIP" "$ZENODO_URL"
fi
unzip -o "$ZIP" -d "$CKPT_DEST/rnova_ckpt"

echo "[5/5] Placing save/rnova.pt for each module ..."
# Inference_Node.py and Inference_Sequence.py both load the hardcoded relative
# path `save/rnova.pt` from inside their own module dir. The zip ships both
# checkpoints under the SAME basename `rnova.pt`, distinguished only by the parent
# directory (`RNovA_Checkpoint/PathSearcher/rnova.pt` vs
# `RNovA_Checkpoint/SeqFiller/rnova.pt`). Matching on basename therefore fails;
# match on the directory path instead.
mkdir -p "$RNOVA_DIR/RNovA_PathSearcher_Inference/save" \
         "$RNOVA_DIR/RNovA_SeqFiller_Inference/save"
path_ckpt="$(find "$CKPT_DEST/rnova_ckpt" -type f -ipath '*PathSearcher*' -iname '*.pt' | head -n1 || true)"
seq_ckpt="$(find "$CKPT_DEST/rnova_ckpt" -type f -ipath '*SeqFiller*' -iname '*.pt' | head -n1 || true)"
[[ -n "$path_ckpt" ]] && ln -sf "$path_ckpt" "$RNOVA_DIR/RNovA_PathSearcher_Inference/save/rnova.pt"
[[ -n "$seq_ckpt"  ]] && ln -sf "$seq_ckpt"  "$RNOVA_DIR/RNovA_SeqFiller_Inference/save/rnova.pt"
echo "VERIFY checkpoint placement:" >&2
echo "  PathSearcher save/rnova.pt -> ${path_ckpt:-MISSING (set manually)}" >&2
echo "  SeqFiller    save/rnova.pt -> ${seq_ckpt:-MISSING (set manually)}" >&2
echo "  All .pt files found in bundle:" >&2
find "$CKPT_DEST/rnova_ckpt" -type f -name '*.pt' >&2 || true

RUNTIME_MANIFEST="$ENV_DIR/runtime_manifest.json"
uv run --project "$REPO_ROOT" python -m experiments.benchmark.rnova_cache runtime-manifest \
  "$ENV_DIR" "$RUNTIME_MANIFEST" \
  --flash-attn-version "$FLASH_ATTN_VERSION" \
  --gpu-arch "$ARCH"

echo "setup.sh complete."
