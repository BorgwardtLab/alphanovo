#!/usr/bin/env bash
# Fetch InstaNovo + InstaNovo+ checkpoints to a destination directory ($1).
#
# Weights are public GitHub release assets (no Google Drive, no gating, no auth).
# InstaNovo's model-id loader (`--instanovo-model instanovo-v1.2.0`) auto-downloads
# these same files into ~/.cache/instanovo on first use; we pre-fetch them and link
# them into that cache so inference never hits the network.
set -euo pipefail

DEST="${1:?usage: fetch.sh <dest_dir>}"
mkdir -p "$DEST"

# Release sizes detect incomplete downloads; they do not authenticate contents.
TRANSFORMER_URL="https://github.com/instadeepai/InstaNovo/releases/download/1.2.0/instanovo-v1.2.0.ckpt"
TRANSFORMER_SIZE=379222924
DIFFUSION_URL="https://github.com/instadeepai/InstaNovo/releases/download/1.1.3/instanovoplus-v1.1.0.ckpt"
DIFFUSION_SIZE=690576497

check_download() {
  local checkpoint="$1"
  local expected_size="$2"
  local actual_size

  [[ -f "$checkpoint" && ! -L "$checkpoint" ]] || return 1
  actual_size="$(stat -c '%s' "$checkpoint")"
  if [[ "$actual_size" != "$expected_size" ]]; then
    echo "checkpoint size mismatch for $checkpoint: got $actual_size, expected $expected_size" >&2
    return 1
  fi
}

fetch_checkpoint() {
  local url="$1"
  local output="$2"
  local expected_size="$3"
  local partial="${output}.partial"

  if check_download "$output" "$expected_size"; then
    echo "already present: $output"
    return
  fi
  if [[ -e "$partial" && ( ! -f "$partial" || -L "$partial" ) ]]; then
    echo "FATAL: checkpoint partial is not a regular file: $partial" >&2
    return 1
  fi
  if check_download "$partial" "$expected_size"; then
    echo "publishing complete partial: $partial"
    mv -f -- "$partial" "$output"
    return
  fi
  if [[ -f "$partial" ]] && (( $(stat -c '%s' "$partial") >= expected_size )); then
    echo "discarding oversized partial before a clean retry: $partial" >&2
    : > "$partial"
  fi


  echo "downloading $url -> $partial"
  curl -fL --retry 3 --retry-delay 5 -C - -o "$partial" "$url"
  if ! check_download "$partial" "$expected_size"; then
    echo "FATAL: downloaded checkpoint is incomplete; partial retained at $partial" >&2
    return 1
  fi
  mv -f -- "$partial" "$output"
}

fetch_checkpoint "$TRANSFORMER_URL" "$DEST/instanovo-v1.2.0.ckpt" "$TRANSFORMER_SIZE"
fetch_checkpoint "$DIFFUSION_URL" "$DEST/instanovoplus-v1.1.0.ckpt" "$DIFFUSION_SIZE"

# Stage into InstaNovo's auto-download cache (~/.cache/instanovo, keyed by basename)
# only after both downloads have completed.
CACHE="${HOME}/.cache/instanovo"
mkdir -p "$CACHE"
ln -sfn "$DEST/instanovo-v1.2.0.ckpt" "$CACHE/instanovo-v1.2.0.ckpt"
ln -sfn "$DEST/instanovoplus-v1.1.0.ckpt" "$CACHE/instanovoplus-v1.1.0.ckpt"

echo "InstaNovo weights ready in $DEST (linked into $CACHE)"
