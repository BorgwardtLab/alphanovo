# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "peptdeep[hla]==1.4.2",
#     "torch==2.11.0",
#     "pandas==2.3.3",
#     "typer==0.24.1",
#     "loguru==0.7.3",
# ]
# ///
"""Compare accepted non-CDS peptides with matched CDS controls by spectrum cosine.

Kaleidoscope assigns possible genomic origins but cannot prove that a proposed peptide explains its
source spectrum. This experiment predicts b/y fragment intensities with AlphaPeptDeep and compares
them with the observed spectrum. The matched CDS control makes the cosine distribution interpretable.

Run from the repository root with ``PYTHONPATH=$PWD uv run --script --python 3.11``.
AlphaPeptDeep requires NumPy 1.x, so this experiment is isolated from the repository's Python 3.13
environment while importing the repository's validation code from ``PYTHONPATH``.
"""

import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import typer
from alphabase.peptide.fragment import create_fragment_mz_dataframe, get_charged_frag_types
from analysis import (
    CDS_CONTROL_GROUP,
    NON_CDS_GROUP,
    _prediction_source_name,
    accepted_spectrum_groups,
    cosine_against_observed,
    normalize_il,
    select_representatives,
)
from loguru import logger
from peptdeep.pretrained_models import ModelManager

from alphanovo.utils.prediction_provenance import content_file_identity
from kaleidoscope.prediction_validation import certify_prediction_population, validate_prediction_provenance

app = typer.Typer(add_completion=False)

FRAGMENT_TYPES = ["b", "y"]
MAX_FRAGMENT_CHARGE = 2
MATCH_TOLERANCE_PPM = 20.0
PREDICTION_COLUMNS = [
    "peptide_prediction_detokenized_unmodified",
    "score",
    "spec_idx",
    "prec_charge",
]


def _load_sample_predictions(
    sample: str,
    prediction_path: Path,
    spectrum_hdf: Path,
    accepted_calls: pd.DataFrame,
) -> pd.DataFrame:
    """Load and certify one sample's rank-zero accepted predictions."""
    if not prediction_path.is_file():
        raise FileNotFoundError(prediction_path)
    if not spectrum_hdf.is_file():
        raise FileNotFoundError(spectrum_hdf)
    header = set(pd.read_csv(prediction_path, nrows=0).columns)
    missing_columns = set(PREDICTION_COLUMNS) - header
    if missing_columns:
        raise ValueError(f"prediction table is missing columns: {sorted(missing_columns)}")
    columns = [*PREDICTION_COLUMNS, *(["beam_rank"] if "beam_rank" in header else [])]
    frame = pd.read_csv(prediction_path, usecols=columns)
    hdf_identity, _completion = certify_prediction_population(frame, prediction_path, spectrum_hdf)
    validate_prediction_provenance(prediction_path, content_file_identity(prediction_path), hdf_identity)
    if "beam_rank" in frame:
        frame = frame.loc[frame["beam_rank"].eq(0)].copy()
    if frame["spec_idx"].duplicated().any():
        raise ValueError(f"rank-zero predictions contain duplicate spectrum identities: {prediction_path}")
    frame["sequence"] = frame["peptide_prediction_detokenized_unmodified"].astype(str).str.upper()
    frame["key"] = normalize_il(frame["sequence"])
    frame["sample"] = sample
    sample_calls = accepted_calls.loc[accepted_calls["sample"].eq(sample)]
    matched = frame.merge(
        sample_calls,
        on=["sample", "spec_idx", "key"],
        how="inner",
        validate="one_to_one",
    )
    if len(matched) != len(sample_calls):
        raise ValueError(f"{sample}: accepted cohort calls do not match rank-zero prediction identities")
    if not matched.empty:
        matched["source_file"] = _prediction_source_name(prediction_path)
        matched["spectrum_hdf"] = str(spectrum_hdf)
    return matched


def load_representatives(
    cohort_results: Path,
    manifest_path: Path,
    *,
    max_per_group: int,
) -> pd.DataFrame:
    """Load the exact spectra used for the non-CDS and matched-CDS comparison.

    Parameters
    ----------
    cohort_results : pathlib.Path
        Accepted cohort PSM table.
    manifest_path : pathlib.Path
        Manifest pairing each sample with its prediction CSV and spectrum HDF.
    max_per_group : int
        Maximum peptide identities retained in either comparison group.

    Returns
    -------
    pandas.DataFrame
        One accepted spectrum per selected peptide identity.
    """
    psms = pd.read_parquet(cohort_results)
    accepted_calls = accepted_spectrum_groups(psms)
    manifest = pd.read_csv(manifest_path, sep="\t")
    required = {"sample", "predictions", "spectrum_hdf"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"manifest is missing columns: {sorted(missing)}")
    if manifest["sample"].duplicated().any():
        raise ValueError("manifest sample labels must be unique")
    cohort_samples = set(psms["sample"])
    manifest_samples = set(manifest["sample"])
    if manifest_samples != cohort_samples:
        raise ValueError(
            f"manifest samples do not match cohort results: "
            f"missing={sorted(cohort_samples - manifest_samples)}, extra={sorted(manifest_samples - cohort_samples)}"
        )

    frames: list[pd.DataFrame] = []
    for sample, prediction, spectrum_hdf in manifest[["sample", "predictions", "spectrum_hdf"]].itertuples(
        index=False, name=None
    ):
        matched = _load_sample_predictions(
            sample,
            Path(prediction),
            Path(spectrum_hdf),
            accepted_calls,
        )
        if not matched.empty:
            frames.append(matched)
    if not frames:
        raise ValueError("no accepted cohort peptide was found in the manifest prediction files")
    predictions = pd.concat(frames, ignore_index=True)
    predictions = predictions.rename(columns={"prec_charge": "charge"})
    predictions["nAA"] = predictions["sequence"].str.len()
    predictions["mods"] = ""
    predictions["mod_sites"] = ""
    return select_representatives(predictions, max_per_group=max_per_group)


def observed_spectrum(handle: h5py.File, row: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the observed peak arrays for one precursor row of a spectrum HDF."""
    library = handle["library"]
    start = int(library["precursor_df"]["flat_frag_start_idx"][row])
    stop = int(library["precursor_df"]["flat_frag_stop_idx"][row])
    return library["fragment_df"]["mz"][start:stop], library["fragment_df"]["intensity"][start:stop]


def score_frame(frame: pd.DataFrame, model_manager: ModelManager) -> pd.DataFrame:
    """Predict every selected peptide and compare it with its observed spectrum."""
    charged_types = get_charged_frag_types(FRAGMENT_TYPES, MAX_FRAGMENT_CHARGE)
    frame = frame.reset_index(drop=True)
    precursor_df = frame[["sequence", "mods", "mod_sites", "charge", "nAA"]].copy()
    precursor_df["row_key"] = np.arange(len(precursor_df))

    logger.info(f"predicting MS2 for {len(precursor_df):,} precursors")
    predicted = model_manager.predict_all(
        precursor_df,
        predict_items=["ms2"],
        frag_types=charged_types,
        multiprocessing=False,
    )
    predicted_precursors = predicted["precursor_df"].set_index("row_key", verify_integrity=True)
    if len(predicted_precursors) != len(frame):
        raise ValueError("AlphaPeptDeep did not return one prediction for every selected spectrum")
    mz_df = create_fragment_mz_dataframe(predicted["precursor_df"], charged_types)
    intensity_df = predicted["fragment_intensity_df"][mz_df.columns]

    cosines = np.full(len(frame), np.nan)
    matched_counts = np.zeros(len(frame), dtype=int)
    for hdf_path, block in frame.groupby("spectrum_hdf", sort=False):
        with h5py.File(hdf_path, "r") as handle:
            spec_idx = handle["library"]["precursor_df"]["spec_idx"][:]
            row_of_spec = {int(value): index for index, value in enumerate(spec_idx)}
            for key, row in block.iterrows():
                spectrum_row = row_of_spec.get(int(row["spec_idx"]))
                if spectrum_row is None:
                    raise ValueError(f"spectrum {row['spec_idx']} is absent from {hdf_path}")
                start = int(predicted_precursors.loc[key, "frag_start_idx"])
                stop = int(predicted_precursors.loc[key, "frag_stop_idx"])
                observed_mz, observed_intensity = observed_spectrum(handle, spectrum_row)
                cosines[key], matched_counts[key] = cosine_against_observed(
                    mz_df.iloc[start:stop].to_numpy().ravel(),
                    intensity_df.iloc[start:stop].to_numpy().ravel(),
                    observed_mz,
                    observed_intensity,
                    MATCH_TOLERANCE_PPM,
                )

    result = frame.copy()
    result["cosine"] = cosines
    result["matched_fragments"] = matched_counts
    return result


@app.command()
def run(
    cohort_results: Path = typer.Option(..., exists=True, dir_okay=False),
    manifest: Path = typer.Option(..., exists=True, dir_okay=False),
    out_dir: Path = typer.Option(..., help="Destination for spectral_agreement.tsv."),
    max_per_group: int = typer.Option(4_000, min=1, help="Maximum peptides per group."),
) -> None:
    """Score accepted non-CDS representatives and length/charge-matched CDS controls."""
    logger.remove()
    logger.add(sys.stdout, level="INFO")

    selected = load_representatives(cohort_results, manifest, max_per_group=max_per_group)
    counts = selected["group"].value_counts()
    logger.info(
        f"scoring {counts[NON_CDS_GROUP]:,} non-CDS and "
        f"{counts[CDS_CONTROL_GROUP]:,} length/charge-matched CDS peptides"
    )
    model_manager = ModelManager(mask_modloss=True)
    model_manager.load_installed_models()
    scored = score_frame(selected, model_manager)

    out_dir.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out_dir / "spectral_agreement.tsv", sep="\t", index=False)
    summary = scored.groupby("group")["cosine"].describe()[["count", "25%", "50%", "75%"]]
    logger.info(f"cosine by group:\n{summary.to_string()}")


if __name__ == "__main__":
    app()
