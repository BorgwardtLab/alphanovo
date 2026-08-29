# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "h5py>=3.15",
#     "loguru>=0.7.3",
#     "matplotlib>=3.9",
#     "numpy==1.26.4",
#     "pandas>=2.3",
#     "peptdeep[hla]==1.4.2",
#     "torch>=2.10",
#     "typer>=0.24",
# ]
# ///
"""Render AlphaPeptDeep mirror spectra for variable-to-constant junction peptides."""

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from alphabase.peptide.fragment import get_charged_frag_types
from loguru import logger
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from peptdeep.pretrained_models import ModelManager

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from alphanovo.utils.mass_equivalent import STANDARD_AMINO_ACIDS
from alphanovo.utils.spectrum_mirror import FragmentMatch, mirror_plot
from experiments.plasma.plasma_config import VC_JUNCTION_MIRROR_PEPTIDES

app = typer.Typer(add_completion=False)

IDENTITY_COLUMNS = ("individual", "spec_idx", "peptide")
REQUIRED_COLUMNS = (
    *IDENTITY_COLUMNS,
    "peptide_il",
    "locus",
    "constant_gene",
    "fr4",
    "v_residues",
    "c_residues",
    "junction_offset",
    "score",
    "dia_confirmed",
)
BY_COLUMNS = get_charged_frag_types(["b", "y"], max_frag_charge=2)
AMINO_ACIDS = frozenset(STANDARD_AMINO_ACIDS)
MAX_PLOTS = 50


@dataclass(frozen=True)
class SelectedSpectrum:
    """One collapsed junction identity with its observed spectrum."""

    junction: dict[str, Any]
    hdf_path: Path
    charge: int
    precursor_mz: float
    mz: np.ndarray
    intensity: np.ndarray


@dataclass(frozen=True)
class PredictedSpectrum:
    """AlphaPeptDeep b/y fragments aligned to one selected spectrum."""

    mz: pd.DataFrame
    intensity: pd.DataFrame


def _parse_dia_confirmed(values: pd.Series, source: Path) -> pd.Series:
    """Parse the junction table's explicit boolean confirmation column."""
    normalized = values.astype(str).str.strip().str.lower()
    invalid = ~normalized.isin({"true", "false"})
    if invalid.any():
        examples = sorted(values.loc[invalid].astype(str).unique())[:5]
        raise ValueError(f"{source} has invalid dia_confirmed values: {examples}")
    return normalized.eq("true")


def _validate_junction_values(table: pd.DataFrame, source: Path) -> pd.DataFrame:
    """Validate identity, boundary, and ranking values before fan-out collapse."""
    if table.empty:
        raise ValueError(f"Junction table is empty: {source}")
    if table[[*IDENTITY_COLUMNS, "constant_gene"]].isna().any().any():
        raise ValueError(f"{source} has missing junction identity or constant_gene values")

    table = table.copy()
    table["peptide"] = table["peptide"].astype(str)
    for column in ("individual", "spec_idx", "v_residues", "c_residues", "junction_offset"):
        table[column] = pd.to_numeric(table[column], errors="raise").astype(np.int64)
    table["score"] = pd.to_numeric(table["score"], errors="raise")
    table["dia_confirmed"] = _parse_dia_confirmed(table["dia_confirmed"], source)

    invalid_peptides = sorted(
        peptide for peptide in table["peptide"].unique() if not peptide or not set(peptide) <= AMINO_ACIDS
    )
    if invalid_peptides:
        raise ValueError(f"{source} has peptides AlphaPeptDeep cannot predict: {invalid_peptides[:5]}")
    boundary_size = table["v_residues"] + table["c_residues"]
    wrong_boundary = boundary_size.ne(table["peptide"].str.len())
    if wrong_boundary.any():
        rows = table.loc[wrong_boundary, list(IDENTITY_COLUMNS)].head(5).to_dict("records")
        raise ValueError(f"Junction residue counts do not span the peptide for identities: {rows}")
    return table


def load_junction_records(junction_tsv: Path) -> pd.DataFrame:
    """Load the TSV and collapse constant-gene fan-out by the stable identity."""
    source = junction_tsv.resolve(strict=True)
    table = pd.read_csv(source, sep="\t")
    missing = sorted(set(REQUIRED_COLUMNS) - set(table.columns))
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")
    table = _validate_junction_values(table, source)

    peptide_counts = table.groupby(["individual", "spec_idx"], sort=False)["peptide"].nunique()
    conflicting_spectra = peptide_counts[peptide_counts > 1]
    if not conflicting_spectra.empty:
        examples = list(conflicting_spectra.index[:5])
        raise ValueError(f"One spectrum maps to conflicting peptide identities: {examples}")

    grouped = table.groupby(list(IDENTITY_COLUMNS), sort=False, dropna=False)
    comparable_columns = [column for column in table.columns if column != "constant_gene"]
    distinct = grouped[comparable_columns].nunique(dropna=False)
    conflicting = distinct.max(axis=1).gt(1)
    if conflicting.any():
        examples = list(distinct.index[conflicting][:5])
        raise ValueError(f"Duplicate junction identities disagree outside constant_gene: {examples}")

    collapsed = grouped.first().reset_index().drop(columns="constant_gene")
    constant_genes = grouped["constant_gene"].agg(lambda values: ",".join(sorted(set(values.astype(str)))))
    return collapsed.merge(
        constant_genes.rename("constant_genes"),
        on=list(IDENTITY_COLUMNS),
        validate="one_to_one",
    )


def _requested_peptides(specification: str) -> list[str]:
    """Parse a bounded, ordered comma-separated peptide list."""
    requested = [value.strip() for value in specification.split(",")]
    if not requested or any(not value for value in requested):
        raise ValueError("--peptides must be a comma-separated list without empty entries")
    if len(requested) > MAX_PLOTS:
        raise ValueError(f"--peptides accepts at most {MAX_PLOTS} entries")
    if len(set(requested)) != len(requested):
        raise ValueError("--peptides contains a duplicate peptide")
    return requested


def select_junction_records(records: pd.DataFrame, peptides: str) -> pd.DataFrame:
    """Choose the best DIA-confirmed stable identity for each requested peptide."""
    requested = _requested_peptides(peptides)
    ranked = records.sort_values(
        ["peptide", "dia_confirmed", "score", "individual", "spec_idx"],
        ascending=[True, False, False, True, True],
        kind="stable",
    )
    best_per_peptide = ranked.drop_duplicates("peptide").set_index("peptide", drop=False)
    missing = [peptide for peptide in requested if peptide not in best_per_peptide.index]
    if missing:
        raise ValueError(f"Requested peptides are absent from the collapsed junction table: {missing}")
    selected = best_per_peptide.loc[requested].reset_index(drop=True)
    if not selected["dia_confirmed"].all():
        unconfirmed = selected.loc[~selected["dia_confirmed"], "peptide"].tolist()
        raise ValueError(f"Requested peptides lack DIA-confirmed junction records: {unconfirmed}")
    return selected


def hdf_for_individual(spectrum_hdf_dir: Path, individual: int) -> Path:
    """Resolve exactly one per-individual spectrum HDF."""
    pattern = re.compile(rf"_Ind{individual}_")
    matches = sorted(path for path in spectrum_hdf_dir.glob("*.hdf") if pattern.search(path.name))
    if not matches:
        raise FileNotFoundError(f"No spectrum HDF for individual {individual} under {spectrum_hdf_dir}")
    if len(matches) > 1:
        raise RuntimeError(f"Ambiguous spectrum HDFs for individual {individual}: {matches}")
    return matches[0].resolve(strict=True)


def _load_spectrum(hdf_path: Path, spec_idx: int, expected_peptide: str) -> tuple[int, float, np.ndarray, np.ndarray]:
    """Read and validate one precursor and its observed peaks in one HDF pass."""
    required = {
        "spec_idx",
        "sequence",
        "charge",
        "precursor_mz",
        "flat_frag_start_idx",
        "flat_frag_stop_idx",
    }
    with h5py.File(hdf_path, "r") as handle:
        if "library/precursor_df" not in handle:
            raise KeyError(f"{hdf_path} lacks library/precursor_df")
        precursors = handle["library/precursor_df"]
        missing = sorted(required - set(precursors.keys()))
        if missing:
            raise KeyError(f"{hdf_path} precursor table lacks columns: {missing}")
        rows = np.flatnonzero(precursors["spec_idx"][:] == spec_idx)
        if rows.size == 0:
            raise FileNotFoundError(f"Missing spectrum identity spec_idx={spec_idx} in {hdf_path}")
        metadata = {
            (
                int(precursors["charge"][row]),
                int(precursors["flat_frag_start_idx"][row]),
                int(precursors["flat_frag_stop_idx"][row]),
                float(precursors["precursor_mz"][row]),
                precursors["sequence"][row].decode()
                if isinstance(precursors["sequence"][row], bytes)
                else str(precursors["sequence"][row]),
            )
            for row in rows.tolist()
        }
        if len(metadata) != 1:
            raise RuntimeError(f"Duplicate conflicting spectrum identity spec_idx={spec_idx} in {hdf_path}")
        charge, start, stop, precursor_mz, sequence = metadata.pop()
        peak_mz = handle["library/fragment_df/mz"]
        peak_intensity = handle["library/fragment_df/intensity"]
        if sequence and sequence != expected_peptide:
            raise ValueError(
                f"Spectrum spec_idx={spec_idx} in {hdf_path} spells {sequence}, expected {expected_peptide}"
            )
        if charge <= 0 or not np.isfinite(precursor_mz):
            raise ValueError(f"Invalid precursor metadata for spec_idx={spec_idx} in {hdf_path}")
        if start < 0 or stop <= start or stop > len(peak_mz) or stop > len(peak_intensity):
            raise ValueError(f"Invalid peak bounds [{start}, {stop}) for spec_idx={spec_idx} in {hdf_path}")
        mz = np.asarray(peak_mz[start:stop])
        intensity = np.asarray(peak_intensity[start:stop])
    return charge, precursor_mz, mz, intensity


def load_selected_spectra(selected: pd.DataFrame, spectrum_hdf_dir: Path) -> list[SelectedSpectrum]:
    """Resolve and load every selected observed spectrum before writing outputs."""
    directory = spectrum_hdf_dir.resolve(strict=True)
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    hdf_paths: dict[int, Path] = {}
    spectra: list[SelectedSpectrum] = []
    for row in selected.itertuples(index=False):
        junction = row._asdict()
        individual = int(junction["individual"])
        spec_idx = int(junction["spec_idx"])
        if individual not in hdf_paths:
            hdf_paths[individual] = hdf_for_individual(directory, individual)
        hdf_path = hdf_paths[individual]
        charge, precursor_mz, mz, intensity = _load_spectrum(hdf_path, spec_idx, str(junction["peptide"]))
        if mz.size == 0 or intensity.size == 0:
            raise FileNotFoundError(f"Spectrum spec_idx={spec_idx} in {hdf_path} has no observed peaks")
        if mz.shape != intensity.shape:
            raise ValueError(f"Spectrum spec_idx={spec_idx} in {hdf_path} has misaligned peak arrays")
        spectra.append(SelectedSpectrum(junction, hdf_path, charge, precursor_mz, mz, intensity))
    return spectra


def predict_spectra(
    spectra: list[SelectedSpectrum], instrument: str, nce: float, device: str
) -> list[PredictedSpectrum]:
    """Predict b/y spectra in one AlphaPeptDeep batch and restore input order."""
    precursors = pd.DataFrame(
        {
            "sequence": [spectrum.junction["peptide"] for spectrum in spectra],
            "mods": [""] * len(spectra),
            "mod_sites": [""] * len(spectra),
            "charge": [spectrum.charge for spectrum in spectra],
            "nce": [float(nce)] * len(spectra),
            "instrument": [instrument] * len(spectra),
            "_record_id": np.arange(len(spectra), dtype=np.int64),
        }
    )
    manager = ModelManager(mask_modloss=None, device=device)
    manager.load_installed_models(model_type="generic")
    prediction = manager.predict_all(precursors, predict_items=["ms2"])
    predicted_precursors = prediction["precursor_df"]
    if "_record_id" not in predicted_precursors.columns:
        raise RuntimeError("AlphaPeptDeep dropped _record_id; predictions cannot be mapped to junction identities")
    if predicted_precursors["_record_id"].duplicated().any():
        raise RuntimeError("AlphaPeptDeep returned duplicate conflicting prediction identities")
    missing_mz_columns = set(BY_COLUMNS) - set(prediction["fragment_mz_df"].columns)
    missing_intensity_columns = set(BY_COLUMNS) - set(prediction["fragment_intensity_df"].columns)
    missing_columns = sorted(missing_mz_columns | missing_intensity_columns)
    if missing_columns:
        raise RuntimeError(f"AlphaPeptDeep prediction lacks b/y columns: {missing_columns}")

    by_record: dict[int, PredictedSpectrum] = {}
    prediction_rows = predicted_precursors[["_record_id", "frag_start_idx", "frag_stop_idx"]]
    for record_id_value, start_value, stop_value in prediction_rows.itertuples(index=False, name=None):
        record_id = int(record_id_value)
        start = int(start_value)
        stop = int(stop_value)
        mz = prediction["fragment_mz_df"].iloc[start:stop][BY_COLUMNS].reset_index(drop=True)
        intensity = prediction["fragment_intensity_df"].iloc[start:stop][BY_COLUMNS].reset_index(drop=True)
        expected_sites = len(spectra[record_id].junction["peptide"]) - 1
        if len(mz) != expected_sites or len(intensity) != expected_sites:
            raise RuntimeError(
                f"AlphaPeptDeep returned {len(mz)} sites for record {record_id}, expected {expected_sites}"
            )
        maximum = float(intensity.to_numpy().max())
        if maximum <= 0.0 or not np.isfinite(maximum):
            raise RuntimeError(f"AlphaPeptDeep returned no positive b/y prediction for record {record_id}")
        by_record[record_id] = PredictedSpectrum(mz=mz, intensity=intensity / maximum)
    missing_records = sorted(set(range(len(spectra))) - set(by_record))
    if missing_records:
        raise RuntimeError(f"AlphaPeptDeep omitted prediction records: {missing_records}")
    return [by_record[index] for index in range(len(spectra))]


def _plot_title(spectrum: SelectedSpectrum, spectral_angle: float, matched_fraction: float) -> str:
    """Describe the V-C split, stable identity, and fragment evidence."""
    junction = spectrum.junction
    peptide = str(junction["peptide"])
    split = int(junction["v_residues"])
    boundary = f"{peptide[:split]}|{peptide[split:]}"
    return (
        f"{boundary}  {junction['locus']} {junction['constant_genes']}  z={spectrum.charge}\n"
        f"Ind{int(junction['individual']):02d} spec_idx={int(junction['spec_idx'])}  "
        f"spectral angle={spectral_angle:.3f}  matched intensity={matched_fraction:.3f}"
    )


def _save_mirror(
    spectrum: SelectedSpectrum,
    prediction: PredictedSpectrum,
    pdf_path: Path,
    png_path: Path,
    multipage: PdfPages,
    tolerance_ppm: float,
) -> FragmentMatch:
    """Draw and save one observed/predicted mirror in all requested containers."""
    peptide = str(spectrum.junction["peptide"])
    fig: Figure
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    try:
        _, match = mirror_plot(
            spectrum.mz,
            spectrum.intensity,
            prediction.mz,
            prediction.intensity,
            peptide=peptide,
            charge=spectrum.charge,
            ax=ax,
            tolerance_ppm=tolerance_ppm,
        )
        title = _plot_title(
            spectrum,
            match.spectral_angle,
            match.matched_intensity_fraction,
        )
        ax.set_title(title, fontsize=10)
        fig.savefig(
            pdf_path,
            format="pdf",
            bbox_inches="tight",
            pad_inches=0.02,
        )
        fig.savefig(
            png_path,
            format="png",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.02,
        )
        multipage.savefig(fig, bbox_inches="tight", pad_inches=0.02)
    finally:
        plt.close(fig)
    return match


def render_mirrors(
    spectra: list[SelectedSpectrum],
    predictions: list[PredictedSpectrum],
    output_dir: Path,
    nce: float,
    instrument: str,
    tolerance_ppm: float,
) -> pd.DataFrame:
    """Write per-peptide PNG/PDF files, one multipage PDF, and evidence rows."""
    output_dir.mkdir(parents=True, exist_ok=True)
    multipage_path = output_dir / "vc_junction_mirrors.pdf"
    evidence: list[dict[str, Any]] = []
    metadata = {"Title": "AlphaNovo V-C junction mirror spectra"}
    with PdfPages(multipage_path, metadata=metadata) as multipage:
        for spectrum, prediction in zip(spectra, predictions, strict=True):
            junction = spectrum.junction
            peptide = str(junction["peptide"])
            stem = f"{peptide}_Ind{int(junction['individual']):02d}_spec{int(junction['spec_idx'])}"
            pdf_path = output_dir / f"{stem}.pdf"
            png_path = output_dir / f"{stem}.png"
            arrays_path = output_dir / f"{stem}.npz"
            np.savez_compressed(
                arrays_path,
                experimental_mz=spectrum.mz,
                experimental_intensity=spectrum.intensity,
                fragment_mz=prediction.mz.to_numpy(),
                fragment_intensity=prediction.intensity.to_numpy(),
                fragment_columns=np.asarray(prediction.mz.columns, dtype=str),
            )
            match = _save_mirror(
                spectrum,
                prediction,
                pdf_path,
                png_path,
                multipage,
                tolerance_ppm,
            )
            evidence.append(
                {
                    **junction,
                    "charge": spectrum.charge,
                    "precursor_mz": spectrum.precursor_mz,
                    "nce": nce,
                    "instrument": instrument,
                    "tolerance_ppm": tolerance_ppm,
                    "observed_peak_count": int(spectrum.mz.size),
                    "spectral_angle": match.spectral_angle,
                    "matched_intensity_fraction": match.matched_intensity_fraction,
                    "spectrum_hdf": str(spectrum.hdf_path),
                    "pdf": str(pdf_path),
                    "png": str(png_path),
                    "multipage_pdf": str(multipage_path),
                    "arrays": str(arrays_path),
                }
            )
    return pd.DataFrame(evidence)


@app.command()
def main(
    junction_tsv: Path = typer.Option(..., "--junction-tsv", help="V-C junction peptide TSV"),
    spectrum_hdf_dir: Path = typer.Option(
        ...,
        "--spectrum-hdf-dir",
        help="Directory of per-individual DDA HDFs",
    ),
    output_dir: Path = typer.Option(
        ...,
        "--output-dir",
        help="Destination for mirror plots and evidence TSV",
    ),
    peptides: str = typer.Option(
        ",".join(VC_JUNCTION_MIRROR_PEPTIDES),
        "--peptides",
        help="Comma-separated DIA-confirmed peptides; defaults to the Figure 4 evidence set",
    ),
    nce: float = typer.Option(
        30.0,
        "--nce",
        min=1.0,
        max=100.0,
        help="Normalized collision energy for prediction",
    ),
    instrument: str = typer.Option("Lumos", "--instrument", help="AlphaPeptDeep instrument key"),
    device: str = typer.Option("cpu", "--device", help="AlphaPeptDeep torch device"),
    tolerance_ppm: float = typer.Option(
        20.0,
        "--tolerance-ppm",
        min=0.1,
        max=100.0,
        help="Observed/predicted fragment match tolerance",
    ),
) -> None:
    """Plot observed spectra against AlphaPeptDeep predictions for V-C junction peptides."""
    plt.switch_backend("Agg")
    mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    records = load_junction_records(junction_tsv)
    selected = select_junction_records(records, peptides)
    spectra = load_selected_spectra(selected, spectrum_hdf_dir)
    predictions = predict_spectra(spectra, instrument, nce, device)
    evidence = render_mirrors(
        spectra,
        predictions,
        output_dir,
        nce,
        instrument,
        tolerance_ppm,
    )
    evidence_path = output_dir / "mirror_evidence.tsv"
    evidence.to_csv(evidence_path, sep="\t", index=False)
    logger.info(f"Wrote {len(evidence)} V-C mirror plots and evidence to {output_dir}")


if __name__ == "__main__":
    app()
