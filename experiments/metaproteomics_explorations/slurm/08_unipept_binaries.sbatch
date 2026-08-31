#!/bin/bash
#SBATCH --job-name=mp_unipept_binaries
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.log
set -euo pipefail

# Builds sa-builder and sa-server (unipept-index). generate_sa_tables.sh builds
# its own rust-utils binaries, so this only covers the index tools.
UROOT="${UROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/unipept}"
export PATH="$UROOT/bin:$HOME/.cargo/bin:$PATH:/fs/pool/pool-hartout/.conda/bin"
# libsais64-rs builds its FFI bindings with bindgen, which needs libclang at build time.
export LIBCLANG_PATH="${LIBCLANG_PATH:-/mpcdf/soft/SLE_15/packages/x86_64/clang/20.1.8/lib}"
# libsais is a static C lib; without -fPIC its libc calls become PC32 relocations that
# overflow at load time and segfault sa-builder the moment it enters suffix-array
# construction. cmake seeds CMAKE_C_FLAGS from CFLAGS on a fresh configure (builder.rs
# wipes the cache every build), so this is the reliable knob.
export CFLAGS="${CFLAGS:--fPIC}"

cd "$UROOT/src/unipept-index"
cargo build --release
test -x target/release/sa-builder
test -x target/release/sa-server

# Smoke test: a broken build exits 0 on --help but segfaults in real construction, so
# actually build a tiny suffix array and fail loudly if it does not produce outputs.
SMOKE="$UROOT/tmp/smoketest"
mkdir -p "$SMOKE"
printf 'P1\t9606\tMKTAYIAKQR\t\nP2\t562\tMSKIAALLPSVLLPR\t\nP3\t1280\tACDEFGHIKLMNPQRSTVWY\t\n' > "$SMOKE/proteins.tsv"
target/release/sa-builder -d "$SMOKE/proteins.tsv" \
    --output-sa "$SMOKE/x.sa" --output-proteins "$SMOKE/x.prot" --output-mapping "$SMOKE/x.map" \
    -s 3 -a lib-sais -c --mapping-style bit-vec
test -s "$SMOKE/x.sa" && test -s "$SMOKE/x.prot" && test -s "$SMOKE/x.map"
echo "OK: sa-builder and sa-server built and smoke-tested"
