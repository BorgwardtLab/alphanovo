#!/usr/bin/env bash
# Fetch the ModaNovo checkpoint into the destination dir passed as $1.
#
# Weights: Hugging Face gagneurlab/Modanovo-model, file `modanovo_model.ckpt`
# (~542 MB, public, no auth). License: Apache-2.0 (permissive).
# No Google Drive / manual click required.
#
# The model is built + installed from source by the `modanovo` environment of
# ../pixi.toml; this script only retrieves the checkpoint weights.
set -euo pipefail

DEST="${1:?usage: fetch.sh <dest_dir>}"
mkdir -p "$DEST"

CKPT_URL="https://huggingface.co/gagneurlab/Modanovo-model/resolve/main/modanovo_model.ckpt"
CKPT_OUT="$DEST/modanovo_model.ckpt"

if [[ -f "$CKPT_OUT" ]]; then
  echo "[modanovo] checkpoint already present: $CKPT_OUT"
  exit 0
fi

echo "[modanovo] downloading checkpoint -> $CKPT_OUT"
curl -fL --retry 3 --retry-delay 5 -o "$CKPT_OUT.tmp" "$CKPT_URL"
mv "$CKPT_OUT.tmp" "$CKPT_OUT"
echo "[modanovo] done: $(du -h "$CKPT_OUT" | cut -f1) $CKPT_OUT"
