#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <input.mgf> <output.mztab> <checkpoint>" >&2
  exit 64
fi

mgf=$1
out=$2
checkpoint=$3
script_dir=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
config="$script_dir/../../envs/casanovo/sequence.yaml"
if [[ ! -f "$config" ]]; then
  echo "missing Casanovo inference config: $config" >&2
  exit 66
fi
out_dir=$(dirname "$out")
out_base=$(basename "$out" .mztab)
partial_root=".${out_base}.partial.$$"
partial_out="$out_dir/$partial_root.mztab"
partial_log="$out_dir/$partial_root.log"
mkdir -p "$out_dir"

cleanup() {
  rm -f "$partial_out" "$partial_log"
}
cleanup
trap cleanup EXIT

casanovo sequence -d "$out_dir" -o "$partial_root" --model "$checkpoint" --config "$config" "$mgf"
if [[ ! -s "$partial_out" ]]; then
  echo "Casanovo completed without writing $partial_out" >&2
  exit 1
fi
if [[ -f "$partial_log" ]]; then
  mv -f "$partial_log" "$out_dir/$out_base.log"
fi
mv -f "$partial_out" "$out"
