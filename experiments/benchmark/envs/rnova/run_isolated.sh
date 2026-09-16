#!/usr/bin/env bash
# Whole-file and resumable runs share discovery, candidate retention, and stage five.
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <input.mgf> <output.csv>" >&2
  exit 64
fi

ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$ENV_DIR/run_isolated_pinned.sh" whole "$1" "$2" "${2}.pin"
