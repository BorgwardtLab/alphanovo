"""Author-released phospho baselines; acquisition is separate from offline inference.

Acquisition receipts record public URLs and source revisions, not byte
authentication or training independence. Run ``fetch`` explicitly before dispatch.
"""

import csv
import json
import os
import shutil
import subprocess
import tempfile
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import typer
import yaml

from experiments.benchmark.artifacts import temporary_path_alias

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DEST = ROOT / "outputs/specialist_baselines"
PRIME_REPO = "https://github.com/PHOENIXcenter/pi-PrimeNovo.git"
PRIME_COMMIT = "3bdb1db911eee571dcc2fbd9f831372331bf4ef1"
RELEASES = {
    "InstaNovo-P": {
        "filename": "instanovo-phospho-v1.0.0.ckpt",
        "url": "https://github.com/instadeepai/InstaNovo/releases/download/1.1.2/instanovo-phospho-v1.0.0.ckpt",
        "size": 1117397476,
        "instructions": "https://github.com/instadeepai/InstaNovo/blob/1.2.0/notebooks/InstaNovo-P.ipynb",
    },
    "PrimeNovo-PTM": {
        "filename": "PTM_Phosphorylation.ckpt",
        "url": "https://drive.google.com/file/d/1YcF9VNE1gFF8T0EfwcFb7v1tiKw25-ai/view",
        "size": None,
        "instructions": f"https://github.com/PHOENIXcenter/pi-PrimeNovo/blob/{PRIME_COMMIT}/pi-PrimeNovo-PTM/README.md",
    },
}


def _receipt_path(checkpoint: Path) -> Path:
    return checkpoint.with_suffix(checkpoint.suffix + ".acquisition.json")


def load_acquisition(model: str, checkpoint: Path) -> dict:
    """Load staged release metadata; never acquire or authenticate implicitly."""
    checkpoint = checkpoint.resolve(strict=True)
    receipt = json.loads(_receipt_path(checkpoint).read_text())
    release = RELEASES[model]
    if receipt.get("schema_version") != 1 or receipt.get("model") != model or receipt.get("url") != release["url"]:
        raise ValueError(f"Acquisition record does not describe {model}: {checkpoint}")
    if model == "PrimeNovo-PTM":
        if receipt.get("source_revision") != PRIME_COMMIT:
            raise ValueError("PrimeNovo-PTM acquisition records a different source revision")
        if not (checkpoint.parent / "pi-PrimeNovo").is_dir():
            raise FileNotFoundError("PrimeNovo-PTM source directory is missing")
    return receipt


def fetch(model: str, destination: Path) -> Path:
    """Stage only inside this checkout's ignored outputs; never install packages."""
    destination = destination.resolve()
    if not destination.is_relative_to((ROOT / "outputs").resolve()):
        raise ValueError("Specialist acquisition must remain inside repository outputs/")
    destination.mkdir(parents=True, exist_ok=True)
    release = RELEASES[model]
    checkpoint = destination / release["filename"]
    if checkpoint.exists() or _receipt_path(checkpoint).exists():
        load_acquisition(model, checkpoint)
        return checkpoint
    # A private staging directory prevents failed downloads from becoming usable assets.
    with tempfile.TemporaryDirectory(prefix="acquire-", dir=destination) as temporary:
        staging = Path(temporary)
        partial = staging / checkpoint.name
        if model == "InstaNovo-P":
            with urllib.request.urlopen(release["url"]) as response, partial.open("wb") as output:  # noqa: S310 - fixed author HTTPS release
                shutil.copyfileobj(response, output)
            if partial.stat().st_size != release["size"]:
                raise ValueError("Downloaded InstaNovo-P size differs from release metadata")
        else:
            # gdown is already in the isolated ctc runtime. No dependency mutation here.
            subprocess.run(  # noqa: S603 - fixed acquisition CLI with explicit argv
                [  # noqa: S607 - use the repository's selected Pixi installation
                    "pixi",
                    "run",
                    "--frozen",
                    "--no-install",
                    "--manifest-path",
                    str(ROOT / "experiments/benchmark/envs/pixi.toml"),
                    "-e",
                    "ctc",
                    "python",
                    "-m",
                    "gdown",
                    release["url"],
                    "-O",
                    str(partial),
                ],
                check=True,
            )
        # Both released PyTorch formats are binary. Do not accept a Drive HTML/error page.
        with partial.open("rb") as handle:
            prefix = handle.read(4)
        if not prefix.startswith((b"PK", b"\x80")):
            raise ValueError("Download is not a PyTorch checkpoint archive/pickle")
        receipt = {
            "schema_version": 1,
            "model": model,
            **release,
            "checkpoint_bytes": partial.stat().st_size,
            "acquired_at": datetime.now(UTC).isoformat(),
            "training_independence": "unverified",
        }
        if model == "PrimeNovo-PTM":
            source = staging / "pi-PrimeNovo"
            target = destination / "pi-PrimeNovo"
            if target.exists():
                raise FileExistsError(f"Refusing to replace unreceipted source: {target}")
            subprocess.run(["git", "clone", "--no-checkout", PRIME_REPO, str(source)], check=True)  # noqa: S603, S607 - fixed author repository
            subprocess.run(["git", "-C", str(source), "checkout", "--detach", PRIME_COMMIT], check=True)  # noqa: S603, S607 - pinned author commit
            receipt.update(source_repository=PRIME_REPO, source_revision=PRIME_COMMIT, source_path=str(target))
            source.rename(target)
        _receipt_path(partial).write_text(json.dumps(receipt, indent=2) + "\n")
        partial.rename(checkpoint)
        _receipt_path(partial).rename(_receipt_path(checkpoint))
    return checkpoint


def _normalise_prime_output(source: Path, output: Path) -> None:
    """Translate only this author's native mass token, preserving the raw sequence.

    B represents a free +79.9663 mass token, not Asx and not a residue-specific
    phosphosite assertion. No sequence material is removed or label consulted.
    """
    with source.open(newline="") as incoming, output.open("w", newline="") as outgoing:
        reader = csv.DictReader(incoming, delimiter="\t")
        if reader.fieldnames != ["label", "prediction", "charge", "score"]:
            raise ValueError("Unexpected native PrimeNovo-PTM TSV schema")
        writer = csv.DictWriter(outgoing, fieldnames=[*reader.fieldnames, "prediction_native"], delimiter="\t")
        writer.writeheader()
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Malformed PrimeNovo-PTM prediction row")
            row["prediction_native"] = row["prediction"]
            row["prediction"] = row["prediction"].replace("B", "[+79.9663]")
            writer.writerow(row)


def run_prime(mgf: Path, output: Path, checkpoint: Path, runtime_python: Path) -> None:
    """Run pinned PTM code in the existing CTC environment and a private cwd."""
    checkpoint = checkpoint.resolve(strict=True)
    mgf = mgf.resolve(strict=True)
    output = output.resolve()
    load_acquisition("PrimeNovo-PTM", checkpoint)
    source = checkpoint.parent / "pi-PrimeNovo/pi-PrimeNovo-PTM"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to replace existing prediction: {output}")
    with tempfile.TemporaryDirectory(prefix="primenovo-ptm-", dir=output.parent) as temporary:
        work = Path(temporary)
        config = yaml.safe_load((source / "PrimeNovo/config.yaml").read_text())
        if config["residues"].get("B") != 79.9663:
            raise ValueError("Expected author phosphorylation mass token")
        # Author-recommended width; keep shipped PMC and all preprocessing filters.
        # A fixed seed removes the native random_seed=-1 randomization.
        config.update(n_beams=40, random_seed=101)
        config_path = work / "config.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))
        with temporary_path_alias(work) as alias:
            environment = dict(
                os.environ,
                PYTHONPATH=str(source),
                PYTHONDONTWRITEBYTECODE="1",
                TMPDIR=alias,
                TMP=alias,
                TEMP=alias,
            )
            subprocess.run(  # noqa: S603 - explicitly selected isolated author runtime, without a shell
                [
                    str(runtime_python.absolute()),
                    str(Path(__file__).with_name("primenovo_native.py")),
                    "--mode=denovo",
                    f"--peak_path={mgf}",
                    f"--model={checkpoint}",
                    f"--config={config_path}",
                ],
                cwd=work,
                env=environment,
                check=True,
            )
        partial = work / "predictions.tsv"
        _normalise_prime_output(work / "denovo.tsv", partial)
        partial.rename(output)


app = typer.Typer(help=__doc__, add_completion=False)


@app.command("fetch")
def fetch_command(
    model: str,
    destination: Path = typer.Option(DEFAULT_DEST, "--destination"),
) -> None:
    """Acquire a specialist release without installing dependencies."""
    if model not in RELEASES:
        raise typer.BadParameter(f"Model must be one of {', '.join(RELEASES)}")
    typer.echo(fetch(model, destination))


@app.command("record")
def record_command(model: str, checkpoint: Path) -> None:
    """Read acquisition metadata before offline inference."""
    if model not in RELEASES:
        raise typer.BadParameter(f"Model must be one of {', '.join(RELEASES)}")
    typer.echo(json.dumps(load_acquisition(model, checkpoint), sort_keys=True))


@app.command("run-prime")
def run_prime_command(
    mgf: Path,
    output: Path,
    checkpoint: Path,
    runtime_python: Path = typer.Option(..., "--runtime-python"),
) -> None:
    """Run the author PTM package using an explicitly isolated interpreter."""
    run_prime(mgf, output, checkpoint, runtime_python)


if __name__ == "__main__":
    app()
