# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "alphabase==1.11.0",
#     "alphapepttools",
#     "alpharaw==0.7.1",
#     "h5py==3.16.0",
#     "loguru==0.7.3",
#     "matplotlib==3.11.2",
#     "numpy==1.26.4",
#     "pandas==2.3.3",
#     "peptdeep==1.5.1",
#     "torch==2.16.0",
#     "typer==0.24.1",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
#
# [tool.uv.sources.torch]
# index = "pytorch-cpu"
# marker = "sys_platform != 'darwin'"
#
# [tool.uv.sources.alphapepttools]
# git = "https://github.com/pjhartout/alphapepttools.git"
# rev = "545ad33fe5f16f854bad7486a83d9146a71f94bd"
#
# [[tool.uv.dependency-metadata]]
# name = "alphapepttools"
# version = "0.2.1.dev0"
# requires-dist = ["cmcrameri", "matplotlib>=3.10.5", "numpy", "pandas"]
# ///
"""Compare measured MS2 fragments with their AlphaPeptDeep predictions.

For DDA, use the exact spectra retained by discovery. For PRM and DIA, extract each target
across its retention time window and show the fragment mass errors and chromatograms.
``docs/mirror_plot.md`` describes the inputs and outputs.

Run it with ``uv run scripts/mirror_plot.py``. uv then installs the exact versions in
``mirror_plot.py.lock``. AlphaPeptDeep needs ``numpy<2`` and ``transformers<5`` and cannot share the
repository's environment.
"""

import hashlib
import json
import logging
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import typer
from alphabase.peptide.precursor import update_precursor_mz
from loguru import logger
from matplotlib import font_manager
from peptdeep.pretrained_models import ModelManager, get_model_zip_file_path
from peptdeep.settings import global_settings

from alphanovo import __version__
from alphanovo.utils.checkout import checkout_root
from alphanovo.utils.dotnet import ensure_dotnet_runtime
from alphanovo.utils.figures.defaults import COLUMN_WIDTHS_MM, plot_settings
from alphanovo.utils.figures.spectra import draw_evidence, draw_mirror, drop_overlapping_labels, prepare_mirror
from alphanovo.utils.figures.units import MM_PER_INCH
from alphanovo.utils.fragment_evidence import discovery_targets, measure_fragments, read_dda_spectrum, select_scans

TARGET_DTYPES = {
    "sequence": str,
    "mods": str,
    "mod_sites": str,
    "charge": int,
    "rt_start_min": float,
    "rt_stop_min": float,
}
FRAGMENT_CHARGE_MAX = 2
PREDICTED_INTENSITY_MIN = 0.01
FIGURE_HEIGHT_MM = 70.0
FONT_FAMILIES = ("Arimo", "Arial", "DejaVu Sans")
RECORDED_PACKAGES = ("alphabase", "alpharaw", "peptdeep", "torch")

app = typer.Typer(add_completion=False)


def read_targets(path: Path) -> pd.DataFrame:
    """Read the target table and check its columns."""
    targets = pd.read_csv(path, dtype=TARGET_DTYPES, keep_default_na=False)
    missing = [column for column in TARGET_DTYPES if column not in targets.columns]
    if missing:
        raise typer.BadParameter(f"{path} lacks the columns {missing}")
    return targets


def load_raw_file(path: Path) -> Any:
    """Read the centroided spectra of a Thermo raw file with alpharaw."""
    ensure_dotnet_runtime()
    # alpharaw fixes its .NET backend when imported, so the runtime has to be in place first.
    from alpharaw.thermo import ThermoRawData  # noqa: PLC0415

    # Worker processes that loaded the .NET runtime hang on shutdown, so this process reads the file itself.
    raw_data = ThermoRawData(centroided=True, process_count=1)
    raw_data.import_raw(str(path))
    return raw_data


def predict_fragments(models: ModelManager, precursor: pd.DataFrame, nce: float) -> pd.DataFrame:
    """Predict the b and y fragments of one precursor.

    Parameters
    ----------
    models : ModelManager
        AlphaPeptDeep models with their instrument set.
    precursor : pandas.DataFrame
        One row in alphabase's precursor format.
    nce : float
        Normalized collision energy.

    Returns
    -------
    pandas.DataFrame
        ``fragment`` label such as ``b2(+1)``, ``library_mz`` and ``predicted_intensity``, sorted by m/z.
    """
    models.nce = nce
    prediction = models.predict_all(precursor.copy(), predict_items=["ms2"], multiprocessing=False)
    length = len(precursor.sequence.iloc[0])
    rows = []
    for series in "by":
        for charge in range(1, min(int(precursor.charge.iloc[0]), FRAGMENT_CHARGE_MAX) + 1):
            mz = prediction["fragment_mz_df"][f"{series}_z{charge}"]
            intensity = prediction["fragment_intensity_df"][f"{series}_z{charge}"]
            for bond in range(1, length):
                number = bond if series == "b" else length - bond
                rows.append((f"{series}{number}(+{charge})", mz.iloc[bond - 1], intensity.iloc[bond - 1]))
    fragments = pd.DataFrame(rows, columns=["fragment", "library_mz", "predicted_intensity"])
    predicted = fragments.predicted_intensity > PREDICTED_INTENSITY_MIN
    return fragments[predicted].sort_values("library_mz", ignore_index=True)


def apply_style() -> None:
    """Apply the shared figure settings with the first installed of the manuscript's font and its substitutes."""
    installed = {font.name for font in font_manager.fontManager.ttflist}
    axes, ticks = plot_settings.axes, plot_settings.ticks["major"]
    mpl.rcParams.update(
        {
            "font.family": [family for family in FONT_FAMILIES if family in installed],
            "font.size": plot_settings.font_sizes["medium"],
            "axes.titlesize": axes["title_size"],
            "axes.labelsize": axes["label_size"],
            "axes.linewidth": axes["linewidth"],
            "axes.spines.top": axes["spines_top"],
            "axes.spines.right": axes["spines_right"],
            "lines.linewidth": plot_settings.linewidths["large"],
            "legend.frameon": plot_settings.legend["frameon"],
            **{f"{axis}.labelsize": axes["tick_size"] for axis in ("xtick", "ytick")},
            **{f"{axis}.major.{key}": value for axis in ("xtick", "ytick") for key, value in ticks.items()},
            "pdf.fonttype": plot_settings.export["pdf_fonttype"],
            "svg.fonttype": "none",
        }
    )


def draw_dda(fragments: pd.DataFrame, sequence: str, observed_label: str, predicted_label: str) -> plt.Figure:
    """Draw the manuscript mirror panel for a single spectrum without an elution trace."""
    figure, ax = plt.subplots(figsize=(0.7 * COLUMN_WIDTHS_MM["double"] / MM_PER_INCH, 52 / MM_PER_INCH))
    figure.subplots_adjust(left=0.095, bottom=0.16, right=0.98, top=0.95)
    draw_mirror(
        ax,
        prepare_mirror(fragments),
        sequence,
        label_offsets={},
        observed_label=observed_label,
        predicted_label=predicted_label,
    )
    ax.set_xlabel("m/z")
    drop_overlapping_labels(ax)
    return figure


def draw_target(  # noqa: PLR0913
    fragments: pd.DataFrame, xic: pd.DataFrame, sequence: str, title: str, observed_label: str, predicted_label: str
) -> plt.Figure:
    """Draw the mirror plot, mass errors and chromatograms of one target."""
    figure = plt.figure(figsize=(COLUMN_WIDTHS_MM["double"] / MM_PER_INCH, FIGURE_HEIGHT_MM / MM_PER_INCH))
    grid = figure.add_gridspec(
        2, 2, width_ratios=[1.7, 1], height_ratios=[5, 1], hspace=0.12, left=0.07, right=0.84, top=0.88, bottom=0.12
    )
    axes = {"mirror": figure.add_subplot(grid[0, 0]), "xic": figure.add_subplot(grid[:, 1])}
    axes["ppm"] = figure.add_subplot(grid[1, 0], sharex=axes["mirror"])
    layout = {
        "fragment_label_offsets_pt": {},
        "xic_legend": {"loc": "center left", "bbox_to_anchor": (1.02, 0.5), "ncols": 2},
    }
    draw_evidence(
        axes, fragments, xic, sequence, title, layout, observed_label=observed_label, predicted_label=predicted_label
    )
    drop_overlapping_labels(axes["mirror"])
    return figure


def file_sha256(path: Path) -> str:
    """Return the SHA-256 checksum of a file."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def code_version() -> str:
    """Return the package version and the commit of the checkout, marked ``-dirty`` if files were changed."""
    git = ["git", "-C", str(checkout_root()), "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    commit = subprocess.run(git, check=True, capture_output=True, text=True).stdout.strip()  # noqa: S603
    return f"{__version__}+{commit}"


def plot_targets(  # noqa: PLR0913
    targets: pd.DataFrame,
    raw_data: Any,
    models: ModelManager,
    output_dir: Path,
    observed_label: str,
    nce: float | None,
    tolerance_ppm: float,
) -> list[dict]:
    """Measure and render each target, recording the source and result of the comparison."""
    records = []
    for row, target in enumerate(targets.to_dict("records"), start=1):
        name = f"{row:03d}_{target['sequence']}_{target['charge']}"
        precursor = pd.DataFrame([{key: target[key] for key in ("sequence", "mods", "mod_sites", "charge")}])
        precursor["nAA"] = precursor.sequence.str.len()
        precursor_mz = float(update_precursor_mz(precursor.copy()).precursor_mz.iloc[0])
        try:
            if raw_data is None:
                peaks, scans = read_dda_spectrum(Path(target["spectrum_file"]), target["spec_idx"])
            else:
                peaks = raw_data.peak_df
                scans = select_scans(raw_data.spectrum_df, precursor_mz, target["rt_start_min"], target["rt_stop_min"])
            target_nce = float(scans.nce.median()) if nce is None else nce
            predicted = predict_fragments(models, precursor, target_nce)
            fragments, xic = measure_fragments(peaks, scans, predicted, tolerance_ppm)
        except (ValueError, FileNotFoundError) as error:
            logger.error("{}: {}", name, error)
            records.append({"name": name, **target, "precursor_mz": precursor_mz, "error": str(error)})
            continue
        found = int((fragments.observed_intensity > 0).sum())
        pearson = float(fragments.observed_intensity.corr(fragments.predicted_intensity))
        predicted_label = f"AlphaPeptDeep, NCE {target_nce:g}"
        if raw_data is None:
            label = f"{observed_label} · {target['charge']}+ · ID {target['spec_idx']}"
            figure = draw_dda(fragments, target["sequence"], label, predicted_label)
            figure.savefig(output_dir / f"{name}.svg")
            peaks.to_csv(output_dir / f"{name}_peaks.csv", index=False)
            target["outside_peak_range"] = predicted.loc[
                ~predicted.fragment.isin(fragments.fragment), "fragment"
            ].tolist()
            matched = fragments.drop_duplicates("apex_mz").observed_intensity.sum()
            target["matched_intensity_fraction"] = float(matched / peaks.intensity.sum())
            fragments.insert(0, "source_file", target["source_file"])
            fragments.insert(1, "spec_idx", target["spec_idx"])
        else:
            title = f"{target['charge']}+, m/z {precursor_mz:.4f}{', ' + target['mods'] if target['mods'] else ''}\n"
            title += f"{found} of {len(fragments)} predicted fragments found, r = {pearson:.2f}"
            figure = draw_target(fragments, xic, target["sequence"], title, observed_label, predicted_label)
            xic.to_csv(output_dir / f"{name}_xic.csv", index=False)
        figure.savefig(output_dir / f"{name}.pdf")
        plt.close(figure)
        fragments.to_csv(output_dir / f"{name}_fragments.csv", index=False)
        logger.info("{}: {} of {} fragments found, r = {:.2f}", name, found, len(fragments), pearson)
        records.append(
            {
                "name": name,
                **target,
                "precursor_mz": precursor_mz,
                "nce": target_nce,
                "scan_count": len(scans),
                "fragments_predicted": len(fragments),
                "fragments_found": found,
                "pearson": pearson,
            }
        )
    return records


@app.command()
def main(  # noqa: PLR0913
    source: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="Thermo raw file or discovery spectra.tsv.")
    ],
    instrument: Annotated[str, typer.Option(help="Instrument for the prediction, such as QE, Exploris or Lumos.")],
    targets_csv: Annotated[Path | None, typer.Argument(exists=True, dir_okay=False, help="PRM or DIA targets.")] = None,
    sequence: Annotated[str | None, typer.Option(help="Exact unmodified de novo prediction in spectra.tsv.")] = None,
    output_dir: Annotated[Path, typer.Option(help="Directory for figures and tables.")] = Path("outputs/mirror_plot"),
    observed_label: Annotated[str, typer.Option(help="Name of the measured half.")] = "measured",
    nce: Annotated[float | None, typer.Option(help="Model NCE. Required for DDA, otherwise read from raw.")] = None,
    tolerance_ppm: Annotated[float, typer.Option(min=0, help="Fragment mass tolerance.")] = 20.0,
) -> None:
    """Mirror an AlphaNovo DDA prediction or extract PRM and DIA targets from a raw file."""
    if (targets_csv is None) == (sequence is None):
        raise typer.BadParameter("Pass a targets CSV for a raw file or --sequence for spectra.tsv")
    if sequence is not None and nce is None:
        raise typer.BadParameter("Set --nce for the prediction. The discovery report contains no collision energy.")
    # AlphaPeptDeep would silently predict for a Lumos if it did not know the instrument.
    instruments = global_settings["model_mgr"]["instrument_group"]
    if instrument.upper() not in instruments:
        raise typer.BadParameter(f"Unknown instrument {instrument!r}. AlphaPeptDeep knows {sorted(instruments)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout, level="INFO")
    logger.add(output_dir / "mirror_plot.log", level="INFO")
    # AlphaPeptDeep sets the root logger to INFO, which makes fontTools report every embedded glyph.
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    apply_style()

    logger.info("Reading {}", source)
    if targets_csv is not None:
        targets = read_targets(targets_csv)
        raw_data = load_raw_file(source)
    else:
        try:
            targets = discovery_targets(source, sequence)
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
        raw_data = None
    models = ModelManager(device="cpu")
    models.instrument = instrument

    records = plot_targets(targets, raw_data, models, output_dir, observed_label, nce, tolerance_ppm)
    model_file = Path(get_model_zip_file_path())
    receipt = {
        "alphanovo": code_version(),
        "packages": {package: version(package) for package in RECORDED_PACKAGES},
        "prediction_model": {"file": model_file.name, "sha256": file_sha256(model_file)},
        "spectra_report" if raw_data is None else "raw_file": {"file": source.name, "sha256": file_sha256(source)},
        "instrument": models.instrument,
        "tolerance_ppm": tolerance_ppm,
        "predicted_intensity_min": PREDICTED_INTENSITY_MIN,
        "targets": records,
    }
    (output_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    failed = sum("error" in record for record in records)
    logger.info("Wrote {} of {} targets to {}", len(records) - failed, len(records), output_dir)
    if failed:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
