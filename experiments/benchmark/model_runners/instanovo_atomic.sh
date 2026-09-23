#!/usr/bin/env bash

_instanovo_quarantine() {
  local source=$1
  local candidate
  while :; do
    candidate="${source}.invalid.$(date +%s).$$.${RANDOM}"
    [[ -e "$candidate" ]] || break
  done
  mv -- "$source" "$candidate"
  printf 'quarantined invalid InstaNovo output: %s\n' "$candidate" >&2
}

run_instanovo_atomic() (
  set -euo pipefail
  local mgf=$1
  local output=$2
  local predictor=$3
  local partial=""
  local validation_status
  if [[ -n "${INSTANOVO_KNAPSACK_PATH:-}" ]]; then
    local cache_file
    for cache_file in chart.npy masses.npy parameters.pkl; do
      if [[ ! -f "$INSTANOVO_KNAPSACK_PATH/$cache_file" ]]; then
        printf 'explicit InstaNovo knapsack cache is incomplete: %s/%s\n' "$INSTANOVO_KNAPSACK_PATH" "$cache_file" >&2
        return 64
      fi
    done
  fi

  if [[ -e "$output" ]]; then
    if python -m experiments.benchmark.instanovo_output validate "$mgf" "$output"; then
      printf 'already complete: %s\n' "$output"
      return 0
    else
      validation_status=$?
      if [[ $validation_status -ne 1 ]]; then
        return "$validation_status"
      fi
    fi
    _instanovo_quarantine "$output"
  fi

  mkdir -p -- "$(dirname -- "$output")"
  partial=$(mktemp "$(dirname -- "$output")/.$(basename -- "$output").partial.XXXXXX")
  trap 'rc=$?; if [[ -n "$partial" && -e "$partial" ]]; then _instanovo_quarantine "$partial"; fi; exit "$rc"' EXIT

  "$predictor" "$partial"
  python -m experiments.benchmark.instanovo_output validate "$mgf" "$partial"
  mv -f -- "$partial" "$output"
  trap - EXIT
)
