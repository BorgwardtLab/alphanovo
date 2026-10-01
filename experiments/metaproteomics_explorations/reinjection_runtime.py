"""Freeze the actual enabled FragPipe runtime independently of scientific inputs."""

import json
import subprocess
from pathlib import Path
from typing import Annotated

import typer

from experiments.metaproteomics_explorations import dda_verification as dda

app = typer.Typer(add_completion=False)
JAVA = Path("/mpcdf/soft/SLE_15/packages/x86_64/jdk/17.0.10/bin/java")
REQUIRED = {"java", "fragpipe", "msfragger", "msbooster", "diann", "percolator", "philosopher", "ionquant", "splitter"}


def validate_search_runtime(root: Path) -> dict:
    path = root / "provenance" / "SEARCH_RUNTIME.json"
    runtime = json.loads(path.read_text())
    if runtime["status"] != "complete" or set(runtime["tools"]) != REQUIRED:
        raise ValueError("Incomplete enabled search runtime freeze")
    for item in [*runtime["tools"].values(), *runtime["support_files"]]:
        dda._validate_file_identity(item, "enabled search runtime")
    return dda._file_identity(path)


@app.command()
def freeze(root: Annotated[Path, typer.Option()]) -> None:
    """Hash installed paths observed in the current tools directory and successful logs."""
    tools = dda.FRAGPIPE_ROOT / "tools"
    diann = tools / "diann" / "1.8.2_beta_8" / "linux"
    paths = {
        "java": JAVA,
        "fragpipe": dda.FRAGPIPE_BIN,
        "msfragger": tools / "MSFragger-4.1.jar",
        "msbooster": tools / "MSBooster-1.2.31.jar",
        "diann": diann / "diann-1.8.1.8",
        "percolator": tools / "percolator_3_6_5" / "linux" / "percolator",
        "philosopher": dda.PHILOSOPHER_BIN,
        "ionquant": tools / "IonQuant-1.10.27.jar",
        "splitter": tools / "msfragger_pep_split.py",
    }
    support = sorted(
        {
            *(dda.FRAGPIPE_ROOT / "lib").glob("*.jar"),
            *(path for path in diann.iterdir() if path.is_file() and path != paths["diann"]),
            tools / "batmass-io-1.33.4.jar",
        }
    )
    version = subprocess.run([str(JAVA), "-version"], check=True, capture_output=True, text=True)  # noqa: S603 -- fixed executable and explicit argv; shell is disabled
    payload = {
        "status": "complete",
        "tools": {name: dda._file_identity(path) for name, path in paths.items()},
        "support_files": [dda._file_identity(path) for path in support],
        "java_home": str(JAVA.parent.parent),
        "java_version": version.stdout + version.stderr,
        "producer": dda._file_identity(Path(__file__)),
    }
    destination = root / "provenance" / "SEARCH_RUNTIME.json"
    with destination.open("x") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    typer.echo(str(destination))


if __name__ == "__main__":
    app()
