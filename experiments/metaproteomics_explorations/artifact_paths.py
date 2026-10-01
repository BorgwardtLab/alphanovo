"""Canonical shared locations for generated metaproteomics artifacts."""

from pathlib import Path

SHARED_ROOT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping")
OUTPUT_ROOT = SHARED_ROOT / "outputs"
LOG_ROOT = SHARED_ROOT / "logs"
CACHE_ROOT = SHARED_ROOT / "cache"
TMP_ROOT = SHARED_ROOT / "tmp"
FIGURE_SUMMARY = SHARED_ROOT / "summary"
