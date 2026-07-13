"""Stable per-model colors for benchmark figures.

The color values come from the ported alphapepttools qualitative palette
(:func:`alphanovo.utils.figures.colors.BasePalettes.get`); this module only
fixes which model maps to which palette entry so a model reads as the same
color across figures.
"""

from alphanovo.utils.figures.colors import BasePalettes

_QUALITATIVE = BasePalettes.get("qualitative", n=9)

MODEL_COLORS: dict[str, tuple] = {
    "AlphaNovo": _QUALITATIVE[0],
    "InstaNovo": _QUALITATIVE[1],
    "CasaNovo": _QUALITATIVE[2],
    "PiPrimeNovo": _QUALITATIVE[3],
}
