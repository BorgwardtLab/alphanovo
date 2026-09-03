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

# Pinned from GitHub's release-asset metadata (`digest` and `size` fields).
TRANSFORMER_URL="https://github.com/instadeepai/InstaNovo/releases/download/1.2.0/instanovo-v1.2.0.ckpt"
TRANSFORMER_SIZE=379222924
TRANSFORMER_SHA256="60fc0a964328be8dd07d53eca84ac0b41afedd73ecc3e04cbba2fd4c3b9da51a"
DIFFUSION_URL="https://github.com/instadeepai/InstaNovo/releases/download/1.1.3/instanovoplus-v1.1.0.ckpt"
DIFFUSION_SIZE=690576497
DIFFUSION_SHA256="f2ad1cceed907e1a2afe0e7a0d0b09df255f9776e89237ad65f30479a2e1e78a"

verify_checkpoint() {
  local checkpoint="$1"
  local expected_size="$2"
  local expected_sha256="$3"
  local actual_size actual_sha256

  [[ -f "$checkpoint" && ! -L "$checkpoint" ]] || return 1
  actual_size="$(stat -c '%s' "$checkpoint")"
  if [[ "$actual_size" != "$expected_size" ]]; then
    echo "checkpoint size mismatch for $checkpoint: got $actual_size, expected $expected_size" >&2
    return 1
  fi
  actual_sha256="$(sha256sum "$checkpoint")"
  actual_sha256="${actual_sha256%% *}"
  if [[ "$actual_sha256" != "$expected_sha256" ]]; then
    echo "checkpoint SHA-256 mismatch for $checkpoint: got $actual_sha256, expected $expected_sha256" >&2
    return 1
  fi
}

fetch_checkpoint() {
  local url="$1"
  local output="$2"
  local expected_size="$3"
  local expected_sha256="$4"
  local partial="${output}.partial"

  if verify_checkpoint "$output" "$expected_size" "$expected_sha256"; then
    echo "verified: $output"
    return
  fi
  if [[ -e "$partial" && ( ! -f "$partial" || -L "$partial" ) ]]; then
    echo "FATAL: checkpoint partial is not a regular file: $partial" >&2
    return 1
  fi
  if verify_checkpoint "$partial" "$expected_size" "$expected_sha256"; then
    echo "publishing previously verified partial: $partial"
    mv -f -- "$partial" "$output"
    return
  fi
  if [[ -f "$partial" ]] && (( $(stat -c '%s' "$partial") >= expected_size )); then
    echo "discarding completed but unverified partial before a clean retry: $partial" >&2
    : > "$partial"
  fi


  echo "downloading $url -> $partial"
  curl -fL --retry 3 --retry-delay 5 -C - -o "$partial" "$url"
  if ! verify_checkpoint "$partial" "$expected_size" "$expected_sha256"; then
    echo "FATAL: downloaded checkpoint failed verification; partial retained at $partial" >&2
    return 1
  fi
  mv -f -- "$partial" "$output"
}

fetch_checkpoint "$TRANSFORMER_URL" "$DEST/instanovo-v1.2.0.ckpt" "$TRANSFORMER_SIZE" "$TRANSFORMER_SHA256"
fetch_checkpoint "$DIFFUSION_URL" "$DEST/instanovoplus-v1.1.0.ckpt" "$DIFFUSION_SIZE" "$DIFFUSION_SHA256"

# Stage into InstaNovo's auto-download cache (~/.cache/instanovo, keyed by basename)
# only after both final files have passed their pinned size and digest checks.
CACHE="${HOME}/.cache/instanovo"
mkdir -p "$CACHE"
verify_checkpoint "$DEST/instanovo-v1.2.0.ckpt" "$TRANSFORMER_SIZE" "$TRANSFORMER_SHA256"
ln -sfn "$DEST/instanovo-v1.2.0.ckpt" "$CACHE/instanovo-v1.2.0.ckpt"
verify_checkpoint "$DEST/instanovoplus-v1.1.0.ckpt" "$DIFFUSION_SIZE" "$DIFFUSION_SHA256"
ln -sfn "$DEST/instanovoplus-v1.1.0.ckpt" "$CACHE/instanovoplus-v1.1.0.ckpt"

echo "InstaNovo weights ready in $DEST (linked into $CACHE)"
