#!/usr/bin/env bash
# Set up the AdaNovo competitor env: clone the application repo and fetch the checkpoint.
#
# AdaNovo (Westlake-OmicsAI/adanovo_v1) ships adanovo.py + config.yaml as a script, not a
# pip package, so the repo itself must be present to run inference. The Python deps come
# from the `adanovo` environment of ../pixi.toml; this script only handles the repo + weights.
#
# Usage: setup.sh <weights_dest_dir>
set -euo pipefail

DEST="${1:?usage: setup.sh <weights_dest_dir>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${HERE}/adanovo_v1"
REPO_URL="https://github.com/Westlake-OmicsAI/adanovo_v1.git"
# Exact size pinned from GitHub release asset 203570341. GitHub publishes no
# digest for this asset, so this check cannot provide cryptographic integrity.
CKPT_URL="https://github.com/Westlake-OmicsAI/adanovo_v1/releases/download/add_a_ckpt/ckpt_1.ckpt"
CKPT_SIZE=265411994

mkdir -p "${DEST}"

if [ ! -d "${REPO_DIR}/.git" ]; then
  echo "Cloning AdaNovo application repo into ${REPO_DIR}"
  git clone --depth 1 "${REPO_URL}" "${REPO_DIR}"
else
  echo "Repo already present: ${REPO_DIR}"
fi

CKPT_PATH="${DEST}/ckpt_1.ckpt"
CKPT_PARTIAL="${CKPT_PATH}.partial"

verify_checkpoint_size() {
  local checkpoint="$1"
  local actual_size

  [[ -f "$checkpoint" && ! -L "$checkpoint" ]] || return 1
  actual_size="$(stat -c '%s' "$checkpoint")"
  if [[ "$actual_size" != "$CKPT_SIZE" ]]; then
    echo "checkpoint size mismatch for $checkpoint: got $actual_size, expected $CKPT_SIZE" >&2
    return 1
  fi
}

echo "WARNING: AdaNovo publishes no trustworthy checkpoint checksum; verifying pinned release-asset size only." >&2
if verify_checkpoint_size "$CKPT_PATH"; then
  echo "Checkpoint verified by pinned size: ${CKPT_PATH}"
else
  if [[ -e "$CKPT_PARTIAL" && ( ! -f "$CKPT_PARTIAL" || -L "$CKPT_PARTIAL" ) ]]; then
    echo "FATAL: checkpoint partial is not a regular file: $CKPT_PARTIAL" >&2
    exit 1
  fi
  if verify_checkpoint_size "$CKPT_PARTIAL"; then
    echo "Publishing previously size-verified partial: ${CKPT_PARTIAL}"
    mv -f -- "$CKPT_PARTIAL" "$CKPT_PATH"
  else
    if [[ -f "$CKPT_PARTIAL" ]] && (( $(stat -c '%s' "$CKPT_PARTIAL") >= CKPT_SIZE )); then
      echo "discarding completed but size-invalid partial before a clean retry: $CKPT_PARTIAL" >&2
      : > "$CKPT_PARTIAL"
    fi
    echo "Downloading checkpoint to ${CKPT_PARTIAL}"
    curl -L --fail --retry 3 --retry-delay 5 -C - -o "${CKPT_PARTIAL}" "${CKPT_URL}"
    if ! verify_checkpoint_size "$CKPT_PARTIAL"; then
      echo "FATAL: downloaded checkpoint failed size verification; partial retained at ${CKPT_PARTIAL}" >&2
      exit 1
    fi
    mv -f -- "$CKPT_PARTIAL" "$CKPT_PATH"
  fi
fi

echo "AdaNovo setup complete:"
echo "  repo:       ${REPO_DIR}"
echo "  checkpoint: ${CKPT_PATH}"
