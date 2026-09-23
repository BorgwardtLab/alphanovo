#!/usr/bin/env bash
# Prepare the pinned pi-HelixNovo V1 source and recommended MassIVE-KB checkpoint.
#
# Usage: bash setup.sh <artifact_root> [checkpoint_destination]
#   artifact_root stores the quarantined Zenodo archive and provenance JSON.
#   checkpoint_destination defaults to the path registered in models.yaml.
#
# HARDWARE: the authors' torch 1.13.1+cu117 runtime ships sm_86 cubins but no
# sm_90 code. Run inference on L40S (sm_89), never H100 (sm_90).
set -euo pipefail

ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$ENV_DIR/../../../.." && pwd)"
ARTIFACT_ROOT="${1:?usage: setup.sh <artifact_root> [checkpoint_destination]}"
CHECKPOINT_DESTINATION="${2:-/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/models/helixnovo/pi-helixnovo_massivekb.sanitized.ckpt}"

REPO_URL="https://github.com/PHOENIXcenter/pi-HelixNovo.git"
SOURCE_COMMIT="21a85120285d9a5d892f5eb610474a77532a2f9e"
SRC="$ENV_DIR/pi-HelixNovo"

if [[ ! -e "$SRC" ]]; then
  echo "cloning $REPO_URL at pinned commit $SOURCE_COMMIT -> $SRC"
  git clone --no-checkout "$REPO_URL" "$SRC"
  git -C "$SRC" checkout --detach "$SOURCE_COMMIT"
else
  if ! source_root="$(git -C "$SRC" rev-parse --show-toplevel 2>/dev/null)" \
    || [[ "$(realpath "$source_root")" != "$(realpath "$SRC")" ]] \
    || ! actual_commit="$(git -C "$SRC" rev-parse HEAD 2>/dev/null)"; then
    echo "FATAL: existing source at $SRC is not a self-contained git checkout" >&2
    echo "Remove or relocate it before preparing pinned source $SOURCE_COMMIT." >&2
    exit 1
  fi
  if [[ "$actual_commit" != "$SOURCE_COMMIT" ]]; then
    echo "FATAL: $SRC is at $actual_commit, expected pinned $SOURCE_COMMIT" >&2
    echo "Remove or relocate the source tree before rebuilding it." >&2
    exit 1
  fi
  echo "source already present at selected commit $SOURCE_COMMIT"
fi

ARCHIVE_URL="https://zenodo.org/records/16735542/files/Evaluation_on_MassIVE-KB_dataset.zip?download=1"
ARCHIVE="$ARTIFACT_ROOT/quarantine/Evaluation_on_MassIVE-KB_dataset.zip"
ARCHIVE_PARTIAL="${ARCHIVE}.partial"
ARCHIVE_SIZE=1558588729
PROVENANCE="$ARTIFACT_ROOT/pihelixnovo_checkpoint_provenance.json"

check_archive_download() {
  local archive="$1"
  local actual_size

  [[ -f "$archive" && ! -L "$archive" ]] || return 1
  actual_size="$(stat -c '%s' "$archive")"
  if [[ "$actual_size" != "$ARCHIVE_SIZE" ]]; then
    echo "archive size mismatch for $archive: got $actual_size, expected $ARCHIVE_SIZE" >&2
    return 1
  fi
}

mkdir -p "$(dirname "$ARCHIVE")" "$(dirname "$CHECKPOINT_DESTINATION")"
if check_archive_download "$ARCHIVE"; then
  echo "MassIVE-KB evaluation archive already present: $ARCHIVE"
else
  if [[ -e "$ARCHIVE_PARTIAL" && ( ! -f "$ARCHIVE_PARTIAL" || -L "$ARCHIVE_PARTIAL" ) ]]; then
    echo "FATAL: archive partial is not a regular file: $ARCHIVE_PARTIAL" >&2
    exit 1
  fi
  if check_archive_download "$ARCHIVE_PARTIAL"; then
    echo "publishing complete archive partial: $ARCHIVE_PARTIAL"
    mv -f -- "$ARCHIVE_PARTIAL" "$ARCHIVE"
  else
    if [[ -f "$ARCHIVE_PARTIAL" ]] && (( $(stat -c '%s' "$ARCHIVE_PARTIAL") >= ARCHIVE_SIZE )); then
      echo "discarding oversized archive partial before a clean retry: $ARCHIVE_PARTIAL" >&2
      : > "$ARCHIVE_PARTIAL"
    fi
    echo "downloading pinned MassIVE-KB evaluation archive from Zenodo 16735542 -> $ARCHIVE_PARTIAL"
    curl -L --fail --retry 3 --retry-delay 10 -C - -o "$ARCHIVE_PARTIAL" "$ARCHIVE_URL"
    if ! check_archive_download "$ARCHIVE_PARTIAL"; then
      echo "FATAL: downloaded archive is incomplete; partial retained at $ARCHIVE_PARTIAL" >&2
      exit 1
    fi
    mv -f -- "$ARCHIVE_PARTIAL" "$ARCHIVE"
  fi
fi

uv run --offline --frozen --no-sync --project "$REPO_ROOT" \
  python -m experiments.benchmark.pihelixnovo_checkpoint \
  "$ARCHIVE" "$CHECKPOINT_DESTINATION" "$PROVENANCE"

echo "pi-HelixNovo source     : $SRC @ $SOURCE_COMMIT"
echo "sanitized checkpoint   : $CHECKPOINT_DESTINATION"
echo "checkpoint provenance  : $PROVENANCE"
