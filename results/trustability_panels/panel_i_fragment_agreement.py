"""DIA-based fragment intensity agreement for every accepted MPNST precursor.

The measured side is the XIC-integrated fragment intensity sliced from the DIA raw file
itself with the alphadia-validate toolkit, so every accepted precursor contributes, not only
those the de novo model also sequenced in DDA. The predicted side is the AlphaPeptDeep
intensities the search library carried — which exist only for b/y noloss fragments at charge
1-2, so the per-precursor correlation runs over those, while every ion type the toolkit can
slice is kept in the long table for side-by-side comparison of measured signal.

Three subcommands so the runs can be sliced in parallel:

- ``prep``: filter the report to the accepted MPNST precursors once, and extract the search
  library's predicted grid once.
- ``slice --part K --n-parts N``: slice every Kth run's precursors and write a partial table.
- ``merge``: combine the parts, correlate against the predicted grid, write the panel CSV.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger

VALIDATE_ROOT = Path("/fs/home/lebedev/alphadia-validate/notebooks")
PANEL_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(VALIDATE_ROOT))

from alphabase.peptide.fragment import get_charged_frag_types  # noqa: E402
from panel_hj_rt_cv import DEFAULT_FASTA, DEFAULT_REPORT, DEFAULT_SPECLIB, load_report  # noqa: E402
from src.diann_io import load_diann_data  # noqa: E402
from src.slicer import SpectrumSlicer  # noqa: E402

from alphanovo.utils.peptides import normalize_peptide_sequence  # noqa: E402

DARK_ROOT = Path("/fs/pool/pool-mann-projects/Lebedev/dark")
DEFAULT_RAW_DIR = DARK_ROOT / "HumanP1/DIA/raw"
DEFAULT_WORK = PANEL_ROOT / "dia_agreement_work"
MIN_SHARED_FRAGMENTS = 4
SPECLIB_CHUNK = 2_000_000
FRAG_KINDS = ["b", "y", "b_modloss", "y_modloss", "b_H2O", "y_H2O", "b_NH3", "y_NH3"]

app = typer.Typer(add_completion=False)


def _parse_label(label: str) -> tuple[str, int, int]:
    """Split the toolkit's ``b2(+1)`` / ``b_H2O2(+1)`` label into kind, number, charge."""
    body, charge = label[:-1].split("(+")
    kind = body.rstrip("0123456789")
    number = body[len(kind) :]
    return kind, int(number), int(charge)


def predicted_grids(speclib: Path, wanted: set[str]) -> pd.DataFrame:
    """Library fragment intensities for the wanted peptides, normalised per precursor."""
    kept = []
    for chunk in pd.read_csv(
        speclib,
        sep="\t",
        usecols=[
            "StrippedPeptide",
            "PrecursorCharge",
            "FragmentType",
            "RelativeIntensity",
            "FragmentCharge",
            "FragmentNumber",
            "FragmentLossType",
        ],
        chunksize=SPECLIB_CHUNK,
    ):
        hit = chunk[chunk.StrippedPeptide.isin(wanted) & (chunk.FragmentLossType == "noloss")]
        if not hit.empty:
            kept.append(hit)
    frame = pd.concat(kept, ignore_index=True).rename(
        columns={
            "StrippedPeptide": "sequence",
            "PrecursorCharge": "precursor_charge",
            "FragmentType": "series",
            "FragmentCharge": "fragment_charge",
            "FragmentNumber": "number",
            "RelativeIntensity": "predicted",
        }
    )
    peak = frame.groupby(["sequence", "precursor_charge"]).predicted.transform("max")
    frame["predicted"] = frame.predicted / peak
    logger.info("Library: {} fragment rows for {} peptides", len(frame), frame.sequence.nunique())
    return frame.drop(columns=["FragmentLossType"])


@app.command()
def prep(
    report: Path = typer.Option(DEFAULT_REPORT),
    fasta: Path = typer.Option(DEFAULT_FASTA),
    speclib: Path = typer.Option(DEFAULT_SPECLIB),
    work: Path = typer.Option(DEFAULT_WORK),
) -> None:
    """Write the accepted-precursor list, a run-filtered mini report, and the predicted grid."""
    work.mkdir(exist_ok=True)
    accepted = load_report(report, fasta)
    # One row per I/L-normalised peptide and charge - the same precursor key the RT panel
    # uses, so the two panels share one universe; the best-PEP raw spelling is the one sliced.
    best = accepted.loc[accepted.groupby(["peptide", "Precursor.Charge"]).PEP.idxmin()]
    best = best[["Run", "sequence", "peptide", "Precursor.Charge", "side"]].rename(
        columns={"Precursor.Charge": "charge"}
    )
    best.to_parquet(work / "accepted.parquet")
    logger.info("{} precursors over {} runs", len(best), best.Run.nunique())

    full = pd.read_parquet(report)
    full[full.Run.isin(best.Run.unique())].to_parquet(work / "mini_report.parquet")
    logger.info("Mini report: {} rows", full.Run.isin(best.Run.unique()).sum())

    predicted = predicted_grids(speclib, set(best.sequence.unique()))
    predicted.to_parquet(work / "predicted_grid.parquet")
    logger.info("Predicted grid: {} rows", len(predicted))


@app.command("slice")
def slice_runs(
    part: int = typer.Option(...),
    n_parts: int = typer.Option(...),
    raw_dir: Path = typer.Option(DEFAULT_RAW_DIR),
    work: Path = typer.Option(DEFAULT_WORK),
) -> None:
    """Slice the accepted precursors of every ``part``-th run and write a partial table."""
    best = pd.read_parquet(work / "accepted.parquet")
    runs = sorted(best.Run.unique())[part::n_parts]
    frag_types = get_charged_frag_types(FRAG_KINDS, 2)

    frames = []
    for run, wanted in best[best.Run.isin(runs)].groupby("Run"):
        precursor_df, _, flat, dia_data = load_diann_data(
            diann_report_path=str(work / "mini_report.parquet"),
            raw_file_path=[str(raw_dir / f"{run}.raw")],
            model_device="cpu",
            charged_frag_types=frag_types,
        )
        slicer = SpectrumSlicer(flat, precursor_df, dia_data)
        keys = set(zip(wanted.sequence, wanted.charge, strict=True))
        entries = precursor_df[
            [(s, c) in keys for s, c in zip(precursor_df.sequence, precursor_df.charge, strict=True)]
        ].drop_duplicates(["sequence", "charge"])
        sliced = 0
        for entry in entries.itertuples():
            try:
                _, _, spectrum_slice, labels = slicer.get_by_hash(entry.mod_seq_charge_hash, raw_name=entry.raw_name)
            except Exception as error:  # noqa: BLE001
                logger.warning("{} {}+ in {}: {}", entry.sequence, entry.charge, run, error)
                continue
            area = spectrum_slice[0].sum(axis=(1, 2, 3))
            keep = area > 0
            if not keep.any():
                continue
            parsed = [_parse_label(label) for label in np.asarray(labels)[keep]]
            frames.append(
                pd.DataFrame(
                    {
                        "sequence": entry.sequence,
                        "precursor_charge": int(entry.charge),
                        "kind": [kind for kind, _, _ in parsed],
                        "number": [number for _, number, _ in parsed],
                        "fragment_charge": [charge for _, _, charge in parsed],
                        "measured": area[keep] / area[keep].max(),
                    }
                )
            )
            sliced += 1
        logger.info("{}: {} of {} precursors sliced", run, sliced, len(wanted))
        del precursor_df, flat, dia_data, slicer

    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out.to_parquet(work / f"observed_part_{part}.parquet")
    logger.info("part {}: {} fragment rows", part, len(out))


@app.command()
def merge(
    work: Path = typer.Option(DEFAULT_WORK),
    out_dir: Path = typer.Option(PANEL_ROOT),
) -> None:
    """Combine the parts, correlate b/y noloss against the library, write the panel CSV."""
    best = pd.read_parquet(work / "accepted.parquet")
    predicted = pd.read_parquet(work / "predicted_grid.parquet").rename(columns={"series": "kind"})
    observed = pd.concat(
        [pd.read_parquet(path) for path in sorted(work.glob("observed_part_*.parquet"))], ignore_index=True
    ).drop_duplicates(["sequence", "precursor_charge", "kind", "number", "fragment_charge"])
    observed.to_parquet(work / "observed_all.parquet")

    by_kind = observed.groupby("kind").agg(fragment_rows=("measured", "size"), median_signal=("measured", "median"))
    logger.info("Measured signal by ion kind:\n{}", by_kind.round(4).to_string())

    shared = observed.merge(predicted, on=["sequence", "precursor_charge", "kind", "fragment_charge", "number"])
    table = (
        shared.groupby(["sequence", "precursor_charge"])
        .apply(
            lambda group: pd.Series({"n_shared": len(group), "pearson": group.measured.corr(group.predicted)}),
            include_groups=False,
        )
        .reset_index()
    )
    table = table[table.n_shared >= MIN_SHARED_FRAGMENTS]
    table["peptide"] = table.sequence.map(normalize_peptide_sequence)
    table = table.merge(best[["peptide", "side"]].drop_duplicates("peptide"), on="peptide", how="left")
    table = table.drop_duplicates(["peptide", "precursor_charge"])
    table = table.assign(n_shared=table.n_shared.astype(int), pearson=table.pearson.round(4))
    table.to_csv(out_dir / "panel_i_fragment_agreement.csv.gz", index=False)

    receipt = {
        "measured_side": "XIC-integrated fragment intensity from the DIA raw (alphadia-validate slicing)",
        "predicted_side": "search library RelativeIntensity (b/y noloss z1-2; the library carries nothing else)",
        "frag_kinds_sliced": FRAG_KINDS,
        "min_shared_fragments": MIN_SHARED_FRAGMENTS,
        "precursor_rule": "each accepted precursor once, in its best-PEP run",
        "measured_rows_by_kind": {kind: int(count) for kind, count in by_kind.fragment_rows.items()},
        "precursors": {
            side: {
                "n": int((table.side == side).sum()),
                "median_pearson": round(float(table.loc[table.side == side, "pearson"].median()), 4),
            }
            for side in ("canonical", "appended")
        },
    }
    (out_dir / "panel_i_fragment_agreement_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("Wrote panel_i_fragment_agreement.csv.gz ({} precursors)", len(table))


if __name__ == "__main__":
    app()
