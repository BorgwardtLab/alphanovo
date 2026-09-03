#!/usr/bin/env bash
# Fetch Casanovo v5.2.0 model weights into the destination directory passed as $1.
# Weights are public GitHub release assets (no auth, no Google Drive needed).
set -euo pipefail

dest="${1:?usage: fetch.sh <dest_dir>}"
mkdir -p "$dest"

base="https://github.com/Noble-Lab/casanovo/releases/download/v5.2.0"
ckpt="casanovo_orbitrap_v5-2-0.ckpt"
out="$dest/$ckpt"

if [[ -f "$out" ]]; then
  echo "already present: $out"
else
  echo "downloading $ckpt -> $out"
  curl -fL --retry 3 -o "$out" "$base/$ckpt"
fi
echo "$out"

# Optional: timsTOF weights for Bruker timsTOF data (not used by the default
# Orbitrap benchmark). Uncomment to also fetch:
# curl -fL --retry 3 -o "$dest/casanovo_timstof_v5-2-0.ckpt" "$base/casanovo_timstof_v5-2-0.ckpt"
