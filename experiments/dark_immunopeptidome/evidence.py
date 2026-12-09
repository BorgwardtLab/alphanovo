"""Extract the Figure 6 DIA example from the raw data and draw it with shared spectrum utilities.

The example precursor is the first configured candidate that the Figure 6 population accepts,
evaluated in its best-PEP run. Its fragments are sliced from that raw file by
``experiments.trustability.dia_evidence exemplar``, which runs in the separate raw-file
environment pinned by ``experiments/trustability/raw_requirements.txt``.
"""

import json
import os
import subprocess
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import pandas as pd
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pyprojroot import here

from alphanovo.utils.figures.spectra import draw_evidence as draw_extraction
from experiments.trustability.mpnst_inputs import accepted_exemplar, best_precursors, load_report


def extract_evidence(config: Path, predicted_error: float) -> None:
    """Select the example's best-PEP run and slice its DIA evidence from the raw file.

    Parameters
    ----------
    config : Path
        Configuration whose ``mpnst`` section names the report, population table, raw
        directory, slicer and .NET locations, output directories and the example precursor.
    predicted_error : float
        Predicted error level of the predictions, which names the output directory.
    """
    with initialize_config_dir(version_base="1.3", config_dir=str(config.parent.resolve())):
        figures = compose(config.stem, overrides=[f"+predicted_error={predicted_error}"])
    cfg = cast("dict", OmegaConf.to_container(figures.mpnst, resolve=True))
    inputs, work = cfg["inputs"], Path(cfg["outputs"]["work"])
    work.mkdir(parents=True, exist_ok=True)
    best = best_precursors(load_report(Path(inputs["report"]), Path(inputs["detections"]), cfg["settings"]))
    best.to_parquet(work / "accepted.parquet")
    run = accepted_exemplar(best, cfg["settings"]["exemplars"]).Run
    report = pd.read_parquet(inputs["report"])
    report[report.Run == run].to_parquet(work / "mini_report.parquet")
    environment = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    environment |= {
        "PYTHONPATH": inputs["alphadia_validate"],
        "DOTNET_ROOT": inputs["dotnet_root"],
        "PYTHONNET_RUNTIME": "coreclr",
        "ALPHARAW_DOTNET_RUNTIME": "coreclr",
    }
    requirements = here() / "experiments" / "trustability" / "raw_requirements.txt"
    command = ["uv", "run", "--no-project", "--python", "3.11", "--with-requirements", str(requirements)]
    command += ["python", "-m", "experiments.trustability.dia_evidence", "exemplar", "--config", str(config)]
    command += ["--predicted-error", str(predicted_error)]
    subprocess.run(command, cwd=here(), env=environment, check=True)  # noqa: S603


def load_evidence(exemplar_dir: Path, exemplars: list[dict]) -> dict:
    """Read the DIA extraction that ``experiments.trustability.dia_evidence exemplar`` wrote."""
    receipt = json.loads((exemplar_dir / "panel_f_dia_evidence_receipt.json").read_text())
    example = next(entry for entry in exemplars if entry["sequence"] == receipt["sequence"])
    return {
        "fragments": pd.read_csv(exemplar_dir / "panel_f_dia_fragments.csv"),
        "xic": pd.read_csv(exemplar_dir / "panel_f_dia_xic.csv"),
        "sequence": receipt["sequence"],
        "source": example["source"],
        "pep": receipt["pep"],
        "correlation": receipt["mirror_pearson"],
    }


def draw_evidence(axes: dict[str, plt.Axes], evidence: dict, layout: dict) -> None:
    """Draw mirrored DIA intensities, fragment mass errors and elution profiles."""
    draw_extraction(
        axes,
        evidence["fragments"],
        evidence["xic"],
        evidence["sequence"],
        f"{evidence['source']} DIA evidence\nPEP {evidence['pep']:.0e}; r = {evidence['correlation']:.2f}",
        layout,
    )
    axes["xic"].set_title("fragment elution")
    axes["xic"].tick_params(axis="x", labelrotation=45)
