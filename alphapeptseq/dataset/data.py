# -*- coding: utf-8 -*-
"""data.py
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class MassSpecData:
    charge: int
    precursor_mz: float
    rt: float
    mods: str
    mod_sites: str
    sequence: str
    nAA: int
    mz: np.ndarray
    intensity: np.ndarray
