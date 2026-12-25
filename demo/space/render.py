"""Render DDA mirrors in the manuscript script's separate Python environment."""

import json
import logging
import sys
from base64 import b64encode
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd
from loguru import logger

from scripts.mirror_plot import ModelManager, apply_style, plot_targets


def render(folder: Path, models: ModelManager, instrument: str, nce: float) -> None:
    """Write one SVG and the underlying measurements per top sequence."""
    models.instrument = instrument
    targets = pd.DataFrame(json.loads((folder / "targets.json").read_text()))
    targets = targets.loc[targets.sequence.str.len() > 1]
    result = {}
    records = plot_targets(targets, None, models, folder, "Measured", nce, 20.0)
    for record in records:
        if "error" in record:
            continue
        path = folder / record["name"]
        result[record["spec_idx"]] = {
            "svg": b64encode(path.with_suffix(".svg").read_bytes()).decode(),
            "fragments": path.with_name(path.name + "_fragments.csv").read_text(),
            "peaks": path.with_name(path.name + "_peaks.csv").read_text(),
            "found": record["fragments_found"],
            "total": record["fragments_predicted"],
        }
    (folder / "plots.json").write_text(json.dumps(result))


def main() -> None:
    """Keep the prediction model loaded. Only the server can write to this pipe."""
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        logger.remove()
        logging.getLogger("fontTools").setLevel(logging.WARNING)
        apply_style()
        models = ModelManager(device="cpu")
        for line in sys.stdin:
            job = json.loads(line)
            try:
                render(Path(job["folder"]), models, job["instrument"], job["nce"])
            except (RuntimeError, OSError, ValueError, KeyError) as error:
                print(type(error).__name__, file=sys.stderr)
                print("\nfailed", file=output, flush=True)
            else:
                print("\ndone", file=output, flush=True)


if __name__ == "__main__":
    main()
