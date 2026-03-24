#!/usr/bin/env bash
# Wrapper that sets HDF5_PLUGIN_PATH for the LZF filter plugin,
# then forwards all arguments to the Rust binary.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export HDF5_PLUGIN_PATH="${SCRIPT_DIR}/lzf_plugin"

exec "${SCRIPT_DIR}/target/release/venable_cross_correlation" "$@"
