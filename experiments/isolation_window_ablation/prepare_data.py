"""Build the derived validation HDFs used by the observed-mz ablation.

Two transforms, both writing copies (originals untouched):

1. **metaptcm observed mz** — replace ``precursor_mz`` (a back-calculated
   monoisotopic value) with ``precursor_mz_observed`` (the genuine instrument
   value), keeping the calculated value only where the observed one is missing
   or non-physical.
2. **nine-species schema fix** — the casanovo nine-species HDFs lack the
   mandatory ``rt_norm``/``spec_idx`` precursor columns. Add ``rt_norm = rt/rt_max``
   (the converter's own formula) and ``spec_idx = arange``. ``include_rt=false``,
   so ``rt_norm``'s value is never read by the model — the columns only need to
   exist for the loader.

Run from the repo root:  ``python experiments/isolation_window_ablation/prepare_data.py``
"""

from __future__ import annotations

import glob
import os
import shutil

import h5py
import numpy as np
from loguru import logger

ALPHANOVO = "/fs/pool/pool-mann-borgwardt/alphanovo"
METAPTCM_SRC = f"{ALPHANOVO}/metaptcm/v0.8/filtered_validation"
METAPTCM_DST = f"{ALPHANOVO}/metaptcm/v0.8/filtered_validation_observed_mz"
NINE_SRC = f"{ALPHANOVO}/casanovo/ninespecies/ninespecies_filtered_metaptcm_massive_hdf"
NINE_DST = f"{ALPHANOVO}/inference/isolation_window_ablation/derived_data/ninespecies_filtered_observed_schemafix"


def build_metaptcm_observed(src: str = METAPTCM_SRC, dst: str = METAPTCM_DST) -> None:
    for fp in sorted(glob.glob(f"{src}/*/validation.hdf")):
        species = os.path.basename(os.path.dirname(fp))
        out_dir = os.path.join(dst, species)
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, "validation.hdf")
        shutil.copy2(fp, out)
        with h5py.File(out, "r+") as f:
            g = f["library/precursor_df"]
            calc = g["precursor_mz"][:].astype(np.float64)
            obs = g["precursor_mz_observed"][:].astype(np.float64)
            invalid = ~np.isfinite(obs) | (obs <= 50.0)
            g["precursor_mz"][...] = np.where(invalid, calc, obs).astype(g["precursor_mz"].dtype)
        logger.info(f"metaptcm observed-mz: {species} (n={len(calc)}, kept calc on {int(invalid.sum())} invalid)")


def build_ninespecies_schemafix(src: str = NINE_SRC, dst: str = NINE_DST) -> None:
    os.makedirs(dst, exist_ok=True)
    for fp in sorted(glob.glob(f"{src}/*.hdf")):
        out = os.path.join(dst, os.path.basename(fp))
        shutil.copy2(fp, out)
        with h5py.File(out, "r+") as f:
            g = f["library/precursor_df"]
            n = g["charge"].shape[0]
            if "rt_norm" not in g:
                rt = g["rt"][:].astype(np.float64)
                rt_max = rt.max()
                g.create_dataset("rt_norm", data=(rt / rt_max if rt_max > 0 else np.zeros(n)))
            if "spec_idx" not in g:
                g.create_dataset("spec_idx", data=np.arange(n, dtype=np.int64))
        logger.info(f"nine-species schema-fix: {os.path.basename(fp)} (n={n})")


def main() -> None:
    build_metaptcm_observed()
    build_ninespecies_schemafix()
    logger.info("derived datasets ready")


if __name__ == "__main__":
    main()
