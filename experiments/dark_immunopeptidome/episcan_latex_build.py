"""Compile a frozen manuscript with portable pixi pdfLaTeX and preserve provenance."""

import hashlib
import json
import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import typer
from loguru import logger

app = typer.Typer(add_completion=False)


def _inventory(manuscript: Path) -> dict[str, str]:
    return {
        str(path.relative_to(manuscript)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(manuscript.rglob("*"))
        if path.is_file()
    }


def _stage(name: str, command: list[str], cwd: Path, output: Path, environment: dict[str, str]) -> dict:
    logger.info(f"Running {name}")
    with (output / f"{name}.stdout.txt").open("w") as stdout, (output / f"{name}.stderr.txt").open("w") as stderr:
        result = subprocess.run(  # noqa: S603
            command, cwd=cwd, env=environment, stdout=stdout, stderr=stderr, timeout=240, check=False
        )
    return {"name": name, "command": command, "cwd": str(cwd), "returncode": result.returncode}


def _commands(prefix: Path, manuscript: Path, output: Path) -> list[tuple[str, list[str], Path]]:
    latex = [
        str(prefix / "bin/pdflatex"),
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-file-line-error",
        "-recorder",
        f"-output-directory={output}",
        "sn-article.tex",
    ]
    return [
        ("pdflatex_1", latex, manuscript),
        ("bibtex", [str(prefix / "bin/bibtex"), "sn-article"], output),
        ("pdflatex_2", latex, manuscript),
        ("pdflatex_3", latex, manuscript),
    ]


@app.command()
def build(
    environment: Path = typer.Option(..., exists=True),
    manuscript: Path = typer.Option(..., exists=True),
    source_manifest: Path = typer.Option(..., exists=True),
    output: Path = typer.Option(...),
) -> None:
    """Build outside the source tree and check every manuscript input before and after."""
    expected = json.loads(source_manifest.read_text())["sha256"]
    if _inventory(manuscript) != expected:
        raise ValueError("Manuscript input hashes do not match the final frozen build manifest")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "build_receipt.json").exists():
        raise ValueError("Build output already has a receipt; use a fresh directory")
    prefix = environment / ".pixi/envs/default"
    settings = {
        "PATH": str(prefix / "bin") + ":" + os.environ["PATH"],
        "TEXMFCNF": str(environment / "config") + ":" + str(prefix / "share/texmf-dist/web2c"),
        "BIBINPUTS": str(manuscript) + ":",
        "BSTINPUTS": str(manuscript) + ":",
    }
    runtime = os.environ.copy()
    runtime.update(settings)
    receipt = {
        "started_utc": datetime.now(UTC).isoformat(),
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": hashlib.sha256(source_manifest.read_bytes()).hexdigest(),
        "environment": str(environment),
        "environment_input_sha256": {
            name: hashlib.sha256((environment / name).read_bytes()).hexdigest()
            for name in (
                "pixi.toml",
                "pixi.lock",
                "texlive_repository.json",
                "texlive_data_manifest.json",
                "config/texmf.cnf",
                "formats/pdflatex.fmt",
                "texmf-local/fonts/map/pdftex/pdftex.map",
                ".pixi/envs/default/bin/pdftex",
            )
        },
        "environment_overrides": settings,
        "stages": [],
    }
    try:
        for name, command, cwd in _commands(prefix, manuscript, output):
            stage = _stage(name, command, cwd, output, runtime)
            receipt["stages"].append(stage)
            if stage["returncode"]:
                raise RuntimeError(f"{name} failed; inspect the preserved build logs")
    finally:
        receipt["finished_utc"] = datetime.now(UTC).isoformat()
        receipt["source_hashes_unchanged"] = _inventory(manuscript) == expected
        if (output / "sn-article.pdf").exists():
            receipt["pdf_sha256"] = hashlib.sha256((output / "sn-article.pdf").read_bytes()).hexdigest()
        log = output / "sn-article.log"
        if log.exists():
            receipt["unresolved_reference_messages"] = re.findall(
                r"[^\n]*(?:Citation[^\n]*undefined|Reference[^\n]*undefined|There were undefined|Rerun to get cross-references|Label\(s\) may have changed)[^\n]*",
                log.read_text(errors="replace"),
                re.IGNORECASE,
            )
        (output / "build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if not receipt["source_hashes_unchanged"]:
        raise ValueError("Manuscript inputs changed during compilation")
    logger.info(f"Built manuscript PDF: {output / 'sn-article.pdf'}")


if __name__ == "__main__":
    app()
