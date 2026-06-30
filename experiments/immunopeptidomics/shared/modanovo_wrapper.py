"""Run Modanovo's CLI with a runtime fix for its `split` bug.

Modanovo's tokenizer `split` swallows `_parse_peptide` failures with a bare `except` that never
assigns `pep`, then references it -> `UnboundLocalError` crashes the whole batch on a single malformed
prediction (e.g. a bad N-terminal mod). We wrap `split`: on any failure, fall back to a dummy peptide
(used only for the mzTab `calc_mass` column; the real predicted string is still written and our adapter
strips it). Invoke exactly like the CLI: ``python modanovo_wrapper.py sequence -c ... -m ... -o ... *.mgf``.
"""

from __future__ import annotations

import sys

from modanovo.denovo.tokenizers import DanielasPeptideTokenizer

_orig_split = DanielasPeptideTokenizer.split


def _safe_split(self: DanielasPeptideTokenizer, sequence: str) -> list[str]:
    try:
        return _orig_split(self, sequence)
    except Exception:  # noqa: BLE001
        return _orig_split(self, "PEPTIDE")


DanielasPeptideTokenizer.split = _safe_split

from modanovo.modanovo import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
