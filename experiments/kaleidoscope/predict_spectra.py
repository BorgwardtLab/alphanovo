"""Predict MS2 fragments and retention indices for called peptides, out of process.

Run this under the peptdeep environment, not the project environment:

    pixi run --manifest-path /fs/pool/pool-hartout/pixi/peptdeep/pixi.toml \
        python experiments/kaleidoscope/predict_spectra.py --predictions <csv> --out-dir <dir>

peptdeep pins ``numpy<2`` while this project runs numpy 2 on Python 3.13, so the two cannot
share an interpreter. This script therefore imports peptdeep and nothing from ``kaleidoscope``;
it hands back parquet that ``kaleidoscope.spectral`` consumes in the project environment.

Modifications are carried through. Roughly three in ten plasma calls have one, and predicting
the unmodified form would ask the model for a different molecule than the one called.
"""

import argparse
import re
from pathlib import Path

import h5py
import pandas as pd
from peptdeep.pretrained_models import ModelManager

# Alphabase writes residue-specific tokens in place of the residue they modify, and terminal
# tokens before the sequence. Both forms are `[Name@Site]`.
MODIFICATION_TOKEN = re.compile(r"\[([^\]]+)\]")

# Batch size for model inference. Chosen so a batch's activations stay well inside a CPU node's
# memory; prediction over a whole cohort otherwise materialises every fragment at once.
PREDICT_BATCH_SIZE = 4096


def parse_modified(modified: str) -> tuple[str, str, str]:
    """Split an alphabase token string into sequence, mod names, and 1-based mod sites.

    Three token shapes appear and they behave differently. A residue-specific token such as
    ``[Oxidation@M]`` stands *in place of* the residue it modifies, so the residue is restored.
    A terminal token such as ``[Acetyl@Any_N-term]`` stands before the sequence and adds no
    residue. A combined token such as ``[Gln->pyro-Glu@Q^Any_N-term]`` names the residue it
    requires but still adds none, because the sequence already carries it — treating it like a
    residue-specific token duplicates that residue and lengthens the peptide by one.

    Terminal and combined modifications take site 0 or -1, matching alphabase's convention.
    """
    sequence: list[str] = []
    names: list[str] = []
    sites: list[str] = []
    position = 0
    for piece in re.split(r"(\[[^\]]+\])", modified):
        if not piece:
            continue
        token = MODIFICATION_TOKEN.fullmatch(piece)
        if token is None:
            sequence.append(piece)
            position += len(piece)
            continue
        name = token.group(1)
        names.append(name)
        site = name.split("@", 1)[1]
        terminal = site.rsplit("^", 1)[-1]
        if terminal.endswith("N-term"):
            sites.append("0")
        elif terminal.endswith("C-term"):
            sites.append("-1")
        else:
            sequence.append(site)
            position += len(site)
            sites.append(str(position))
    return "".join(sequence), ";".join(names), ";".join(sites)


def build_precursor_frame(
    predictions: pd.DataFrame,
    charges: pd.DataFrame,
    nce: float,
    instrument: str,
) -> pd.DataFrame:
    """Assemble the precursor table peptdeep's model manager expects."""
    modified_column = (
        "peptide_prediction_detokenized"
        if "peptide_prediction_detokenized" in predictions
        else "peptide_prediction_detokenized_unmodified"
    )
    rank_zero = predictions.loc[predictions["beam_rank"].eq(0)] if "beam_rank" in predictions else predictions
    parsed = [parse_modified(str(value)) for value in rank_zero[modified_column]]
    frame = pd.DataFrame(parsed, columns=["sequence", "mods", "mod_sites"])
    frame["spec_idx"] = rank_zero["spec_idx"].to_numpy()
    frame = frame.merge(charges, on="spec_idx", how="inner")
    frame["nce"] = nce
    frame["instrument"] = instrument
    frame["nAA"] = frame["sequence"].str.len()
    supported = frame["sequence"].str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+")
    dropped = int((~supported).sum())
    if dropped:
        print(f"dropping {dropped} peptides with residues the model does not support")
    return frame.loc[supported].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, help="AlphaNovo prediction CSV")
    parser.add_argument("--spectrum-hdf", required=True, help="paired source spectrum HDF")
    parser.add_argument("--out-dir", required=True, help="directory for the predicted parquet")
    parser.add_argument("--model-type", default="HLA", help="peptdeep model bundle; HLA covers nontryptic peptides")
    parser.add_argument("--nce", type=float, default=30.0)
    parser.add_argument("--instrument", default="Lumos")
    args = parser.parse_args()

    with h5py.File(args.spectrum_hdf, "r") as handle:
        group = handle["library/precursor_df"]
        charges = pd.DataFrame({"spec_idx": group["spec_idx"][:], "charge": group["charge"][:]})

    predictions = pd.read_csv(args.predictions)
    precursors = build_precursor_frame(predictions, charges, args.nce, args.instrument)
    print(f"predicting {len(precursors)} precursors with the {args.model_type} models")

    manager = ModelManager(device="cpu")
    manager.load_installed_models(model_type=args.model_type)
    manager.nce = args.nce
    manager.instrument = args.instrument
    predicted = manager.predict_all(
        precursors,
        predict_items=["ms2", "rt"],
        frag_types=["b_z1", "y_z1"],
        multiprocessing=False,
    )

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    predicted["precursor_df"].to_parquet(out / "predicted_precursors.parquet")
    predicted["fragment_mz_df"].to_parquet(out / "predicted_fragment_mz.parquet")
    predicted["fragment_intensity_df"].to_parquet(out / "predicted_fragment_intensity.parquet")
    print(f"wrote predictions for {len(predicted['precursor_df'])} precursors to {out}")


if __name__ == "__main__":
    main()
