"""DDA and library-predicted fragments of the manuscript exemplar AESPIKPSW."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import typer
from alphabase.io.hdf import HDF_File
from loguru import logger
from mpnst_inputs import DEFAULT_MANIFEST, DEFAULT_SPECLIB, WELL_LINES

OUT_DIR = Path(__file__).resolve().parent
PREDICTION_DIR = Path(
    "/fs/pool/pool-mann-borgwardt/Lebedev/dark/HumanP1/DDA/raw/joint_bidir_eval/inf_unconstrained_window_beam10"
)
ION_COLUMNS = ("b_z1", "b_z2", "y_z1", "y_z2")
app = typer.Typer(add_completion=False)


def measured_fragments(hdf: Path, sequence: str, charge: int) -> tuple[pd.DataFrame, dict]:
    """Matched b/y fragment m/z and intensity of the DDA spectrum AlphaNovo sequenced."""
    handle = HDF_File(hdf)
    precursors = handle.library.precursor_df.values  # noqa: PD011
    matches = precursors[(precursors.sequence == sequence) & (precursors.charge == charge)]
    if matches.empty:
        raise ValueError(f"{sequence} {charge}+ has no spectrum in {hdf}")
    row = matches.sort_values(["sequence_coverage", "score"], ascending=False).iloc[0]
    start, stop = int(row.frag_start_idx), int(row.frag_stop_idx)
    n_residues = stop - start + 1
    intensities = handle.library.fragment_intensity_df.values.iloc[start:stop]  # noqa: PD011
    masses = handle.library.fragment_mz_df.values.iloc[start:stop]  # noqa: PD011
    records = []
    for column in ION_COLUMNS:
        series, frag_charge = column.split("_z")
        for position, (mz, intensity) in enumerate(
            zip(masses[column].to_numpy(), intensities[column].to_numpy(), strict=True), start=1
        ):
            if intensity > 0:
                records.append(
                    {
                        "series": series,
                        "number": position if series == "b" else n_residues - position,
                        "charge": int(frag_charge),
                        "mz": float(mz),
                        "intensity": float(intensity),
                    }
                )
    frame = pd.DataFrame(records)
    frame["intensity"] = frame.intensity / frame.intensity.max()
    frame["source"] = "measured"
    spectrum = {
        "spec_idx": int(row.spec_idx),
        "beam_rank": int(row.beam_rank),
        "score": float(row.score),
        "sequence_coverage": float(row.sequence_coverage),
        "precursor_mz_observed": float(row.precursor_mz_observed),
    }
    logger.info("Measured: {} matched fragments, spectrum {} of {}", len(frame), spectrum["spec_idx"], hdf.name)
    return frame, spectrum


def predicted_fragments(speclib: Path, sequence: str, charge: int) -> pd.DataFrame:
    """Library fragment m/z and relative intensity (b/y, no loss) for one precursor."""
    condition = (
        (pc.field("Stripped.Sequence") == sequence)
        & (pc.field("Precursor.Charge") == charge)
        & (pc.field("Fragment.Loss.Type") == "noloss")
    )
    columns = ["Fragment.Type", "Fragment.Series.Number", "Fragment.Charge", "Product.Mz", "Relative.Intensity"]
    frame = ds.dataset(str(speclib), format="parquet").to_table(columns=columns, filter=condition).to_pandas()
    if frame.empty:
        raise ValueError(f"{sequence} charge {charge} is absent from {speclib}")
    frame = frame.rename(
        columns={
            "Fragment.Type": "series",
            "Fragment.Series.Number": "number",
            "Fragment.Charge": "charge",
            "Product.Mz": "mz",
            "Relative.Intensity": "intensity",
        }
    )
    frame = frame.drop_duplicates(["series", "number", "charge"])
    frame["intensity"] = frame.intensity / frame.intensity.max()
    frame["source"] = "predicted"
    logger.info("Predicted: {} fragments from the search library", len(frame))
    return frame[["series", "number", "charge", "mz", "intensity", "source"]]


@app.command()
def main(  # noqa: PLR0913
    sequence: str = typer.Option("AESPIKPSW"),
    charge: int = typer.Option(2),
    entry: str = typer.Option("alphanovo_575"),
    speclib: Path = typer.Option(DEFAULT_SPECLIB),
    manifest: Path = typer.Option(DEFAULT_MANIFEST),
    prediction_dir: Path = typer.Option(PREDICTION_DIR),
    work: Path = typer.Option(OUT_DIR / "dia_agreement_work"),
    out_dir: Path = typer.Option(OUT_DIR),
) -> None:
    """Write panel_f_mirror.csv and panel_f_mirror_receipt.json for the exemplar."""
    record = json.loads(manifest.read_text())[entry]
    if record["sequence"] != sequence:
        raise ValueError(f"{entry} spells {record['sequence']}, not {sequence}")
    well = record["samples"][0]
    stem = f"20251126_OA3_Eno03_16p3min_MW_DDA_HumanP1_{well}"
    hdf = prediction_dir / f"{stem}.hdf"
    measured, spectrum = measured_fragments(hdf, sequence, charge)
    predicted = predicted_fragments(speclib, sequence, charge)
    table = pd.concat([measured, predicted], ignore_index=True)
    table["sequence"] = sequence
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "panel_f_mirror.csv", index=False)

    matched = measured.merge(predicted, on=["series", "number", "charge"], suffixes=("_measured", "_predicted"))
    correlation = matched.intensity_measured.corr(matched.intensity_predicted) if len(matched) > 2 else float("nan")
    accepted = pd.read_parquet(work / "accepted.parquet")
    best = accepted[(accepted.sequence == sequence) & (accepted.charge == charge)].iloc[0]
    receipt = {
        "sequence": sequence,
        "charge": charge,
        "entry": entry,
        "manifest_class": record["class"],
        "label": "novel peptide",
        "de_novo_score": record["best_score"],
        "dda_well": well,
        "dda_hdf": str(hdf),
        "dda_spectrum": spectrum,
        "dia_run": best.Run,
        "dia_well": best.Run.split("_HumanP1_")[1].split("_")[1],
        "cell_line": WELL_LINES[best.Run.split("_HumanP1_")[1].split("_")[1]],
        "pep": float(best.PEP),
        "q_value": float(best["Q.Value"]),
        "speclib": str(speclib),
        "measured_fragments": len(measured),
        "predicted_fragments": len(predicted),
        "shared_fragments": len(matched),
        "intensity_pearson": None if np.isnan(correlation) else round(float(correlation), 4),
        "selection_rule": "manuscript exemplar, present in the Figure 6 population",
    }
    (out_dir / "panel_f_mirror_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "Exemplar {} {}+: {} shared fragments, r={}", sequence, charge, len(matched), receipt["intensity_pearson"]
    )


if __name__ == "__main__":
    app()
