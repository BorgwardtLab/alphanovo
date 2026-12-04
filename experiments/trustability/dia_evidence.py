"""Slice raw DIA evidence for manuscript panels f, g and i with alphadia-validate."""

import json
import re
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import typer
from alphabase.peptide.fragment import get_charged_frag_types
from alphabase.peptide.precursor import hash_precursor_df
from alphabase.psm_reader import psm_reader_provider
from alphabase.psm_reader.dia_psm_reader import register_readers
from alphabase.spectral_library.base import SpecLibBase
from alphabase.spectral_library.flat import SpecLibFlat
from alphadia.raw_data.alpharaw_wrapper import Thermo
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import OmegaConf
from peptdeep.pretrained_models import ModelManager
from src.slicer import SpectrumSlicer

from experiments.trustability.mpnst_inputs import accepted_exemplar

FRAG_KINDS = ["b", "y", "b_modloss", "y_modloss", "b_H2O", "y_H2O", "b_NH3", "y_NH3"]
app = typer.Typer(add_completion=False)


def _parse_label(label: str) -> tuple[str, int, int]:
    """Split the slicer's ``b2(+1)`` / ``y5_modification_loss(+1)`` label into kind, number, charge.

    A loss joins the ion letter in the kind, such as ``y_modification_loss``.
    """
    ion, number, loss, charge = re.fullmatch(r"([a-z])(\d+)(?:_(\w+))?\(\+(\d+)\)", label).groups()
    return ion if loss is None else f"{ion}_{loss}", int(number), int(charge)


def load_dia(report: Path, data: Thermo, run: str) -> tuple[pd.DataFrame, SpectrumSlicer]:
    """Predict the fragment grid of one loaded DIA run without spawning prediction workers."""
    nce = float(data.spectrum_df.nce.max())
    register_readers()
    # DIA-NN writes pyro-Glu reference forms on their residue, which the reader's UniMod mapping does not cover.
    reader = psm_reader_provider.get_reader(
        "diann",
        modification_mapping={
            "Phospho@S": "S(Phospho)",
            "Phospho@T": "T(Phospho)",
            "Phospho@Y": "Y(Phospho)",
            "Glu->pyro-Glu@E^Any_N-term": "E(UniMod:27)",
            "Gln->pyro-Glu@Q^Any_N-term": "Q(UniMod:28)",
        },
    )
    precursors = reader.import_file(str(report))
    precursors = precursors[precursors.raw_name == run].copy()
    precursors["instrument"] = "Orbitrap"
    precursors["nce"] = nce
    precursors = hash_precursor_df(precursors)
    precursors[["rt", "rt_start", "rt_stop"]] *= 60
    model = ModelManager(device="cpu")
    model.instrument = "Orbitrap"
    model.nce = nce
    # Spawned prediction workers import the Thermo runtime and hang during pool shutdown.
    prediction = model.predict_all(precursors.copy(), multiprocessing=False)
    library = SpecLibBase(charged_frag_types=get_charged_frag_types(FRAG_KINDS, 2))
    library._precursor_df = prediction["precursor_df"]
    library._fragment_mz_df = prediction["fragment_mz_df"]
    library._fragment_intensity_df = prediction["fragment_intensity_df"]
    flat = SpecLibFlat()
    flat.parse_base_library(library)
    precursors[["mods", "mod_sites"]] = precursors[["mods", "mod_sites"]].replace("", np.nan)
    return precursors, SpectrumSlicer(flat, precursors, data)


@app.command("slice")
def slice_runs(
    part: int = typer.Option(...),
    n_parts: int = typer.Option(...),
    config: Path = typer.Option(Path(__file__).with_name("figures.yaml"), exists=True, dir_okay=False),
) -> None:
    """Slice the accepted precursors of every ``part``-th run and write a partial table."""
    with initialize_config_dir(version_base="1.3", config_dir=str(config.parent.resolve())):
        figures = compose(config.stem)
    cfg = cast("dict", OmegaConf.to_container(figures.mpnst, resolve=True))
    raw_dir, work = Path(cfg["inputs"]["raw_directory"]), Path(cfg["outputs"]["work"])
    best = pd.read_parquet(work / "accepted.parquet")
    runs = sorted(best.Run.unique())[part::n_parts]

    frames = []
    for run, wanted in best[best.Run.isin(runs)].groupby("Run"):
        precursor_df, slicer = load_dia(work / "mini_report.parquet", Thermo(str(raw_dir / f"{run}.raw")), run)
        keys = set(zip(wanted.sequence, wanted.charge, strict=True))
        entries = precursor_df[
            [(s, c) in keys for s, c in zip(precursor_df.sequence, precursor_df.charge, strict=True)]
        ].drop_duplicates(["sequence", "charge"])
        sliced = 0
        for entry in entries.itertuples():
            _, _, spectrum_slice, labels = slicer.get_by_hash(entry.mod_seq_charge_hash, raw_name=entry.raw_name)
            area = spectrum_slice[0].sum(axis=(1, 2, 3))
            keep = area > 0
            if not keep.any():
                continue
            parsed = [_parse_label(label) for label in np.asarray(labels)[keep]]
            frames.append(
                pd.DataFrame(
                    {
                        "run": run,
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
        del precursor_df, slicer

    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out.to_parquet(work / f"observed_part_{part}.parquet")
    logger.info("part {}: {} fragment rows", part, len(out))


@app.command()
def exemplar(
    config: Path = typer.Option(Path(__file__).with_name("figures.yaml"), exists=True, dir_okay=False),
    predicted_error: float | None = typer.Option(
        None, help="Predicted error level, for a configuration whose paths name one"
    ),
) -> None:
    """Fragment XICs, apex mass errors and integrated intensities of one precursor in its best-PEP run."""
    overrides = [] if predicted_error is None else [f"+predicted_error={predicted_error}"]
    with initialize_config_dir(version_base="1.3", config_dir=str(config.parent.resolve())):
        figures = compose(config.stem, overrides=overrides)
    cfg = cast("dict", OmegaConf.to_container(figures.mpnst, resolve=True))
    raw_dir, work = Path(cfg["inputs"]["raw_directory"]), Path(cfg["outputs"]["work"])
    out_dir = Path(cfg["outputs"]["exemplar"])
    identification = accepted_exemplar(pd.read_parquet(work / "accepted.parquet"), cfg["settings"]["exemplars"])
    sequence, charge, run = identification.sequence, int(identification.charge), identification.Run
    raw = raw_dir / f"{run}.raw"
    write_exemplar(
        work / "mini_report.parquet", raw, (sequence, charge, identification.PEP), out_dir, data=Thermo(str(raw))
    )


def write_exemplar(
    report: Path, raw: Path, identification: tuple[str, int, float], out_dir: Path, *, data: Thermo
) -> None:
    """Extract b/y chromatograms and fragment evidence for one selected DIA precursor.

    Parameters
    ----------
    report, raw : Path
        DIA-NN mini report and the corresponding Thermo RAW file.
    identification : tuple[str, int, float]
        Literal peptide sequence, precursor charge and PEP of the selected identification.
    out_dir : Path
        Destination for both CSV tables and the extraction receipt.
    data : Thermo
        The loaded ``raw`` file, which candidates from the same run share.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    run = raw.stem
    sequence, charge, pep = identification
    precursor_df, slicer = load_dia(report, data, run)
    hits = precursor_df[
        (precursor_df.sequence == sequence) & (precursor_df.charge == charge) & (precursor_df.raw_name == run)
    ]
    if hits.empty:
        raise SystemExit(f"{sequence} {charge}+ not in {run}")
    entry = hits.sort_values("fdr").iloc[0]
    mz_library, intensity_library, spectrum_slice, labels = slicer.get_by_hash(
        entry.mod_seq_charge_hash, raw_name=entry.raw_name
    )
    labels = list(np.asarray(labels))
    keep = [index for index, label in enumerate(labels) if _parse_label(label)[0] in ("b", "y")]

    intensity = spectrum_slice[0].sum(axis=(1, 2))
    weights = spectrum_slice[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        ppm = np.where(
            weights.sum(axis=(1, 2)) > 0,
            (spectrum_slice[1] * weights).sum(axis=(1, 2)) / weights.sum(axis=(1, 2)),
            np.nan,
        )
    rt_axis = np.linspace(entry.rt_start, entry.rt_stop, intensity.shape[1]) / 60.0

    xic = pd.DataFrame(intensity[keep].T, columns=[labels[index] for index in keep])
    xic.insert(0, "rt_min", rt_axis)
    xic.to_csv(out_dir / "panel_f_dia_xic.csv", index=False)
    rows = []
    for index in keep:
        trace = intensity[index]
        if trace.max() <= 0:
            continue
        apex = int(trace.argmax())
        rows.append(
            {
                "fragment": labels[index],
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
    fragments.to_csv(out_dir / "panel_f_dia_fragments.csv", index=False)
    matched = fragments[fragments.predicted_intensity > 0]
    mirror_r = float(matched.observed_intensity.corr(matched.predicted_intensity)) if len(matched) > 2 else None
    receipt = {
        "sequence": sequence,
        "charge": charge,
        "report": str(report),
        "raw": str(raw),
        "raw_name": run,
        "fdr": float(entry.fdr),
        "pep": float(pep),
        "rt_window_min": [round(float(entry.rt_start) / 60, 3), round(float(entry.rt_stop) / 60, 3)],
        "dense_slice_shape": [int(v) for v in spectrum_slice.shape],
        "ion_kinds_kept": ["b", "y"],
        "ppm_reduction": "intensity-weighted over the observation and scan axes",
        "predicted_side": "AlphaPeptDeep, predicted by dia_evidence.py",
        "observed_side": "XIC-integrated fragment intensity",
        "n_library_fragments": len(keep),
        "n_fragments_with_signal": len(fragments),
        "mirror_pearson": round(mirror_r, 4) if mirror_r is not None else None,
        "ppm_range": [round(float(fragments.apex_ppm.min()), 2), round(float(fragments.apex_ppm.max()), 2)]
        if len(fragments)
        else None,
    }
    (out_dir / "panel_f_dia_evidence_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    logger.info("{}", receipt)


if __name__ == "__main__":
    app()
