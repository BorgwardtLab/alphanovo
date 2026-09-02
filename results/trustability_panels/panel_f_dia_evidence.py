"""Extract DIA evidence for one exemplar: fragment XICs, ppm errors, and a DIA mirror.

Uses the alphadia-validate toolkit (notebooks/src of ``/fs/home/lebedev/alphadia-validate``)
to slice the DIA raw file of the run the exemplar was accepted in, at the retention-time
window DIA-NN assigned. The dense slice carries the intensity plane (the elution profile of
every library fragment, alphaDIA figure 3f) and the mass-error plane in ppm (figure 3g
bottom strip). The toolkit also predicts an AlphaPeptDeep library for the report's
precursors, whose intensities are the predicted side of the DIA mirror (figure 3g top):
observed is the XIC-integrated fragment intensity, as in that figure's caption.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import typer

VALIDATE_ROOT = Path("/fs/home/lebedev/alphadia-validate/notebooks")
sys.path.insert(0, str(VALIDATE_ROOT))

from src.diann_io import load_diann_data  # noqa: E402
from src.slicer import SpectrumSlicer  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent

app = typer.Typer(add_completion=False)


@app.command()
def main(  # noqa: PLR0913
    report: Path = typer.Option(..., help="DIA-NN report of the search the exemplar was accepted in."),
    raw: Path = typer.Option(..., help="Raw file of the run the exemplar was accepted in."),
    sequence: str = typer.Option(..., help="Stripped sequence of the exemplar."),
    charge: int = typer.Option(..., help="Precursor charge of the exemplar."),
    cohort: str = typer.Option(..., help="Cohort name; prefixes every output file."),
    out_dir: Path = typer.Option(OUT_DIR, help="Destination for the tables and receipt."),
) -> None:
    """Write <cohort>_dia_xic.csv, <cohort>_dia_fragments.csv and a receipt."""
    precursor_df, _, spectral_library_flat, dia_data = load_diann_data(
        diann_report_path=str(report),
        raw_file_path=[str(raw)],
        model_device="cpu",
    )
    slicer = SpectrumSlicer(spectral_library_flat, precursor_df, dia_data)

    hits = precursor_df[(precursor_df.sequence == sequence) & (precursor_df.charge == charge)]
    if hits.empty:
        raise SystemExit(f"{sequence} {charge}+ not in the loaded run")
    entry = hits.sort_values("fdr").iloc[0]
    mz_library, intensity_library, spectrum_slice, fragment_labels = slicer.get_by_hash(
        entry.mod_seq_charge_hash, raw_name=entry.raw_name
    )

    # The dense slice is [plane, fragment, observation, scan, rt]; a fragment can be seen in
    # more than one quadrupole window per cycle, so the observation and scan axes are summed
    # (as the toolkit's own plots do) rather than flattened into the RT axis.
    intensity = spectrum_slice[0].sum(axis=(1, 2))
    weights = spectrum_slice[0]
    with np.errstate(invalid="ignore"):
        ppm = np.where(
            weights.sum(axis=(1, 2)) > 0,
            (spectrum_slice[1] * weights).sum(axis=(1, 2)) / weights.sum(axis=(1, 2)),
            np.nan,
        )
    n_points = intensity.shape[1]
    rt_axis = np.linspace(entry.rt_start, entry.rt_stop, n_points) / 60.0

    xic = pd.DataFrame(intensity.T, columns=fragment_labels)
    xic.insert(0, "rt_min", rt_axis)
    xic.to_csv(out_dir / f"{cohort}_dia_xic.csv", index=False)

    rows = []
    for index, label in enumerate(fragment_labels):
        trace = intensity[index]
        if trace.max() <= 0:
            continue
        apex = int(trace.argmax())
        rows.append(
            {
                "fragment": label,
                "library_mz": float(mz_library[index]),
                "predicted_intensity": float(intensity_library[index]),
                "apex_rt_min": float(rt_axis[apex]),
                "apex_intensity": float(trace[apex]),
                "apex_ppm": float(ppm[index, apex]),
                "xic_area": float(trace.sum()),
            }
        )
    fragments = pd.DataFrame(rows)
    fragments["observed_intensity"] = fragments.xic_area / fragments.xic_area.max()
    fragments.to_csv(out_dir / f"{cohort}_dia_fragments.csv", index=False)

    matched = fragments[fragments.predicted_intensity > 0]
    mirror_r = float(matched.observed_intensity.corr(matched.predicted_intensity)) if len(matched) > 2 else None
    receipt = {
        "cohort": cohort,
        "sequence": sequence,
        "charge": charge,
        "report": str(report),
        "raw": str(raw),
        "raw_name": str(entry.raw_name),
        "fdr": float(entry.fdr),
        "rt_window_min": [round(float(entry.rt_start) / 60, 3), round(float(entry.rt_stop) / 60, 3)],
        "mass_tolerance_ppm": 30,
        "dense_slice_shape": [int(v) for v in spectrum_slice.shape],
        "ppm_reduction": "intensity-weighted over the observation and scan axes",
        "predicted_side": "AlphaPeptDeep, predicted by the alphadia-validate loader",
        "observed_side": "XIC-integrated fragment intensity",
        "n_library_fragments": len(mz_library),
        "n_fragments_with_signal": len(fragments),
        "mirror_pearson": round(mirror_r, 4) if mirror_r is not None else None,
        "ppm_range": [round(float(fragments.apex_ppm.min()), 2), round(float(fragments.apex_ppm.max()), 2)]
        if len(fragments)
        else None,
    }
    (out_dir / f"{cohort}_dia_evidence_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    app()
