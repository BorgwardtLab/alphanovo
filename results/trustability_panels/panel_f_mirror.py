"""Extract measured and predicted MS2 fragments for one MPNST exemplar peptide.

The measured side comes from the DDA HDF that AlphaNovo sequenced: ``fragment_mz_df`` and
``fragment_intensity_df`` hold the matched peaks of the spectrum on the peptide's fragment
grid. The predicted side comes from the spectral library the DIA search used, so both sides
are the artefacts the pipeline actually produced rather than a fresh prediction.

The exemplar is chosen by a criterion fixed before looking at any spectrum: among appended
peptides that carry a ribosome-profiling ORF assignment and are accepted in the MPNST DIA
search, the one with the lowest PEP.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from alphabase.io.hdf import HDF_File
from loguru import logger

DARK_ROOT = Path("/fs/pool/pool-mann-projects/Lebedev/dark")
DEFAULT_EXEMPLARS = Path(__file__).resolve().parent / "panel_f_exemplar_candidates.csv"
DEFAULT_HDF_ROOT = DARK_ROOT / "HumanP1/DDA/raw/alphanovo_old"
DEFAULT_SPECLIB = DARK_ROOT / "HumanP1/speclib/combined_human_reference_extended_speclib_no_hlafilter_alphanovo.tsv"
OUT_DIR = Path(__file__).resolve().parent

ION_COLUMNS = ("b_z1", "b_z2", "y_z1", "y_z2")
app = typer.Typer(add_completion=False)


def measured_fragments(hdf: Path, sequence: str) -> tuple[pd.DataFrame, dict[str, float]]:
    """Matched fragment m/z and intensity of the spectrum AlphaNovo sequenced.

    ``fragment_intensity_df`` and ``fragment_mz_df`` are the b/y grid of the peptide, one row
    per backbone cleavage; a non-zero intensity means the peak was matched in the spectrum.
    The flat ``fragment_df`` is the unannotated peak list, so the grid is the annotated source.
    """
    handle = HDF_File(hdf)
    precursors = handle.library.precursor_df.values  # noqa: PD011  (alphabase HDF accessor, not a pandas frame)
    matches = precursors[precursors.sequence == sequence]
    if matches.empty:
        raise ValueError(f"{sequence} has no spectrum in {hdf}")
    row = matches.sort_values("sequence_coverage", ascending=False).iloc[0]
    start, stop = int(row.frag_start_idx), int(row.frag_stop_idx)
    n_residues = stop - start + 1

    intensities = handle.library.fragment_intensity_df.values.iloc[start:stop]  # noqa: PD011  (alphabase HDF accessor, not a pandas frame)
    masses = handle.library.fragment_mz_df.values.iloc[start:stop]  # noqa: PD011  (alphabase HDF accessor, not a pandas frame)
    records = []
    for column in ION_COLUMNS:
        series, charge = column.split("_z")
        for position, (single_mz, single_intensity) in enumerate(
            zip(masses[column].to_numpy(), intensities[column].to_numpy(), strict=True), start=1
        ):
            if single_intensity > 0:
                records.append(
                    {
                        "series": series,
                        "number": position if series == "b" else n_residues - position,
                        "charge": int(charge),
                        "mz": float(single_mz),
                        "intensity": float(single_intensity),
                    }
                )
    frame = pd.DataFrame(records)
    frame["intensity"] = frame.intensity / frame.intensity.max()
    frame["source"] = "measured"
    spectrum = {
        "spec_idx": int(row.spec_idx),
        "sequence_coverage": float(row.sequence_coverage),
        "normalized_count": float(row.normalized_count),
        "precursor_mz_observed": float(row.precursor_mz_observed),
        "nce": float(row.nce),
    }
    logger.info("Measured: {} matched fragments, spectrum {} of {}", len(frame), spectrum["spec_idx"], hdf.name)
    return frame, spectrum


def predicted_fragments(speclib: Path, sequence: str, charge: int) -> pd.DataFrame:
    """Library fragment m/z and relative intensity for one precursor."""
    wanted = []
    for chunk in pd.read_csv(
        speclib,
        sep="\t",
        usecols=[
            "StrippedPeptide",
            "PrecursorCharge",
            "FragmentType",
            "FragmentMz",
            "RelativeIntensity",
            "FragmentCharge",
            "FragmentNumber",
            "FragmentLossType",
        ],
        chunksize=2_000_000,
    ):
        hit = chunk[(chunk.StrippedPeptide == sequence) & (chunk.PrecursorCharge == charge)]
        if not hit.empty:
            wanted.append(hit)
    if not wanted:
        raise ValueError(f"{sequence} charge {charge} is absent from {speclib}")
    frame = pd.concat(wanted)
    frame = frame[frame.FragmentLossType == "noloss"]
    frame = frame.rename(
        columns={
            "FragmentType": "series",
            "FragmentMz": "mz",
            "RelativeIntensity": "intensity",
            "FragmentCharge": "charge",
            "FragmentNumber": "number",
        }
    )
    frame["intensity"] = frame.intensity / frame.intensity.max()
    frame["source"] = "predicted"
    logger.info("Predicted: {} fragments from the search library", len(frame))
    return frame[["series", "number", "charge", "mz", "intensity", "source"]]


@app.command()
def main(
    exemplars: Path = typer.Option(DEFAULT_EXEMPLARS, help="Ranked exemplar candidates from panel_hj_rt_cv.py."),
    hdf_root: Path = typer.Option(DEFAULT_HDF_ROOT, help="Per-well DDA HDF directories."),
    speclib: Path = typer.Option(DEFAULT_SPECLIB, help="Spectral library the DIA search used."),
    rank: int = typer.Option(0, help="Row of the exemplar table to use, after ranking by PEP."),
    out_dir: Path = typer.Option(OUT_DIR, help="Destination for the mirror table."),
) -> None:
    """Write the measured and predicted fragments of the chosen exemplar."""
    candidates = pd.read_csv(exemplars).sort_values("PEP").reset_index(drop=True)
    chosen = candidates.loc[rank]
    stem = f"20251126_OA3_Eno03_16p3min_MW_DDA_HumanP1_{chosen.dda_well}"
    hdf = hdf_root / stem / f"{stem}.hdf"

    measured, spectrum = measured_fragments(hdf, chosen.sequence)
    predicted = predicted_fragments(speclib, chosen.sequence, int(chosen.charge))
    table = pd.concat([measured, predicted], ignore_index=True)
    table["sequence"] = chosen.sequence
    table.to_csv(out_dir / "panel_f_mirror.csv", index=False)

    matched = measured.merge(predicted, on=["series", "number", "charge"], suffixes=("_measured", "_predicted"))
    correlation = matched.intensity_measured.corr(matched.intensity_predicted) if len(matched) > 2 else float("nan")
    receipt = {
        "sequence": chosen.sequence,
        "charge": int(chosen.charge),
        "gene": chosen.gene,
        "orf_id": chosen.orf_id,
        "orf_type": chosen.orf_type,
        "dia_well": chosen.well,
        "cell_line": chosen.line,
        "dia_run": chosen.Run,
        "dda_hdf": str(hdf),
        "dda_spectrum": spectrum,
        "pep": float(chosen.PEP),
        "de_novo_score": float(chosen.de_novo_score),
        "rt_error_min": float(chosen.rt_error),
        "measured_fragments": len(measured),
        "predicted_fragments": len(predicted),
        "shared_fragments": len(matched),
        "intensity_pearson": None if np.isnan(correlation) else round(float(correlation), 4),
        "selection_rule": "lowest PEP among appended peptides with a ribosome-profiling ORF assignment",
    }
    (out_dir / "panel_f_mirror_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "Exemplar {} charge {}: {} shared fragments, r={}",
        chosen.sequence,
        chosen.charge,
        len(matched),
        receipt["intensity_pearson"],
    )


if __name__ == "__main__":
    app()
