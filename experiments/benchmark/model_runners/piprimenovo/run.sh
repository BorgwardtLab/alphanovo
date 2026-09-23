#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <input.mgf> <output.tsv> <checkpoint>" >&2
  exit 64
fi

abspath() {
  if [[ "$1" = /* ]]; then
    printf '%s\n' "$1"
  else
    printf '%s/%s\n' "$PWD" "$1"
  fi
}

mgf=$(abspath "$1")
out=$(abspath "$2")
checkpoint=$(abspath "$3")
source_dir="$PIXI_PROJECT_ROOT/pi-PrimeNovo"
work_root=${TMPDIR:-/tmp}
mkdir -p "$work_root" "$(dirname "$out")"
work_dir=$(mktemp -d "$work_root/piprimenovo.XXXXXX")
partial="$(dirname "$out")/.$(basename "$out").partial.$$"
cleanup() {
  rm -rf "$work_dir"
  rm -f "$partial"
}
trap cleanup EXIT

# The upstream clone ships `n_beams: 5 # No beam search`, and the width lives in a config
# file rather than on the command line, so a clone whose setup.sh edit never ran decodes at
# 5 while models.yaml advertises 40. That is what produced the published beam-5 predictions.
# Stage a private copy and set the width here so the declared value is enforced on every
# path, and fail loudly rather than silently decoding at the shipped default.
beams=${PIPRIMENOVO_N_BEAMS:-40}
if [[ ! "$beams" =~ ^[1-9][0-9]*$ ]]; then
  echo "PIPRIMENOVO_N_BEAMS must be a positive integer, got '$beams'" >&2
  exit 64
fi
repo="$work_dir/pi-PrimeNovo"
mkdir -p "$repo"
cp -a "$source_dir/." "$repo/"
config="$repo/PrimeNovo/config.yaml"
sed -i -E "s/^n_beams: .*/n_beams: ${beams}  # benchmark: enforced by run.sh/" "$config"
grep -q "^n_beams: ${beams}\b" "$config" || {
  echo "FATAL: could not set n_beams=${beams} in $config" >&2
  exit 1
}
echo "PiPrimeNovo config: $(grep '^n_beams:' "$config")"

cd "$work_dir"
PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}" \
  python "$PIXI_PROJECT_ROOT/../../primenovo_native.py" \
    --mode=denovo \
    --peak_path="$mgf" \
    --model="$checkpoint"
cp "$work_dir/denovo.tsv" "$partial"
mv -f "$partial" "$out"
