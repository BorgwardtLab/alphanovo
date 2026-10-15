"""Prepare checksum-verified TeX Live data for a separate pixi pdfLaTeX build."""

import hashlib
import json
import re
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import typer
from loguru import logger

app = typer.Typer(add_completion=False)
BASE_PACKAGES = {
    "ec",
    "cm-super",
    "latex-bin",
    "pdftex",
    "latexconfig",
    "cm",
    "amsfonts",
    "cbfonts",
    "texlive-scripts",
    "grfext",
}


def _catalogue(path: Path) -> tuple[dict, dict]:
    packages = {}
    files = {}
    for block in path.read_text().split("\n\n"):
        lines = block.splitlines()
        if not lines or not lines[0].startswith("name "):
            continue
        name = lines[0][5:]
        record = {"dependencies": [], "maps": [], "relocated": "relocated 1" in lines}
        for line in lines[1:]:
            if line.startswith("depend "):
                record["dependencies"].append(line[7:].split()[0])
            elif line.startswith("containerchecksum "):
                record["sha512"] = line.split()[1]
            elif line.startswith("containersize "):
                record["size"] = int(line.split()[1])
            elif re.match(r"execute add(?:Mixed)?Map\s+", line):
                record["maps"].append(line.split()[-1])
            elif line.startswith((" RELOC/tex/", " texmf-dist/tex/")):
                _file_provider(name, line, files)
        packages[name] = record
    return packages, files


def _file_provider(name: str, line: str, files: dict) -> None:
    if not name.endswith("-dev"):
        files.setdefault(Path(line.strip().split()[0]).name, set()).add(name)


def _required_packages(manuscript: Path, files: dict) -> set[str]:
    required = set(BASE_PACKAGES)
    for name in ("sn-article.tex", "sn-jnl.cls", "preamble.tex"):
        source = "\n".join(line.split("%")[0] for line in (manuscript / name).read_text().splitlines())
        matches = re.findall(r"\\(?:usepackage|RequirePackage)(?:\s*\[[^]]*\])?\s*\{([^}]*)\}", source, re.DOTALL)
        for match in matches:
            for package in match.split(","):
                providers = files[package.strip() + ".sty"]
                if len(providers) != 1:
                    raise ValueError(f"Ambiguous TeX package provider: {package} {providers}")
                required.update(providers)
    return required


def _dependency_closure(required: set[str], catalogue: dict) -> list[str]:
    selected = set()
    pending = sorted(required)
    while pending:
        name = pending.pop()
        if name.endswith(".ARCH") or name.startswith("setting_") or name in selected:
            continue
        record = catalogue[name]
        selected.add(name)
        pending.extend(record["dependencies"])
        if len(selected) > 128:
            raise ValueError("TeX dependency selection exceeded the bounded package budget")
    archives = sorted(name for name in selected if "sha512" in catalogue[name])
    if sum(catalogue[name]["size"] for name in archives) > 256 * 1024**2:
        raise ValueError("TeX runtime archive plan exceeded the bounded download budget")
    return archives


def _download_package(name: str, record: dict, archive_dir: Path, base_url: str) -> dict:
    url = f"{base_url}/archive/{name}.tar.xz"
    if not url.startswith("https://"):
        raise ValueError("TeX runtime archive URL must use HTTPS")
    path = archive_dir / f"{name}.tar.xz"
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310
            data = response.read(record["size"] + 1)
    if len(data) != record["size"] or hashlib.sha512(data).hexdigest() != record["sha512"]:
        raise ValueError(f"TeX runtime archive checksum or size mismatch: {name}")
    if not path.exists():
        path.write_bytes(data)
    logger.info(f"Verified TeX runtime package {name}")
    return {
        "package": name,
        "sha512": record["sha512"],
        "bytes": len(data),
        "relocated": record["relocated"],
        "url": f"{base_url}/archive/{name}.tar.xz",
    }


def _extract(archives: list[dict], archive_dir: Path, data_dir: Path) -> None:
    data_dir.mkdir(exist_ok=True)
    total_bytes = 0
    for record in archives:
        with tarfile.open(archive_dir / f"{record['package']}.tar.xz", "r:xz") as archive:
            members = archive.getmembers()
            total_bytes += sum(member.size for member in members)
            if total_bytes > 1024**3:
                raise ValueError("Extracted TeX runtime data exceeded its bounded size budget")
            target = data_dir / "texmf-dist" if record["relocated"] else data_dir
            target.mkdir(exist_ok=True)
            archive.extractall(target, members=members, filter="data")


def _font_map(catalogue: dict, names: list[str], data_dir: Path, local_dir: Path) -> None:
    maps = sorted({name for package in names for name in catalogue[package]["maps"]})
    contents = []
    for name in maps:
        paths = list((data_dir / "texmf-dist/fonts/map").rglob(name))
        if len(paths) != 1:
            raise ValueError(f"Missing or ambiguous TeX font map {name}: {paths}")
        contents.append(paths[0].read_text())
    target = local_dir / "fonts/map/pdftex/pdftex.map"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(contents))


def _hyphenation(data_dir: Path, local_dir: Path) -> dict:
    source = data_dir / "texmf-dist/tex/generic/config/language.dat"
    initial, marker, _ = source.read_text().partition("% (end of static file language.us)")
    if not marker:
        raise ValueError("TeX language data lacks the standard language.us boundary")
    target = local_dir / "tex/generic/config/language.dat"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("% Private English-only manuscript build format.\n" + initial)
    return {
        "scope": "Standard English, dummy testing language, and no hyphenation",
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "configuration": str(target),
        "configuration_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }


def _configuration(environment: Path) -> None:
    config = environment / "config"
    config.mkdir(exist_ok=True)
    settings = {
        "TEXMFROOT": str(environment),
        "TEXMFDIST": "$TEXMFROOT/texlive-data/texmf-dist",
        "TEXMFLOCAL": "$TEXMFROOT/texmf-local",
        "TEXMFVAR": "$TEXMFROOT/texmf-var",
        "TEXMFCONFIG": "$TEXMFROOT/texmf-config",
        "TEXMFHOME": "$TEXMFROOT/texmf-home",
        "TEXMF": "{$TEXMFVAR,$TEXMFCONFIG,$TEXMFHOME,$TEXMFLOCAL,!!$TEXMFDIST}",
        "TEXFORMATS": "$TEXMFROOT/formats",
    }
    (config / "texmf.cnf").write_text("\n".join(f"{key} = {value}" for key, value in settings.items()) + "\n")
    for name in ("formats", "texmf-var", "texmf-config", "texmf-home"):
        (environment / name).mkdir(exist_ok=True)


@app.command()
def prepare(
    environment: Path = typer.Option(..., exists=True),
    manuscript: Path = typer.Option(..., exists=True),
) -> None:
    """Resolve manuscript macros and install only verified TeX runtime data."""
    catalogue, files = _catalogue(environment / "texlive.tlpdb")
    required = _required_packages(manuscript, files)
    names = _dependency_closure(required, catalogue)
    logger.info(f"Selected {len(names)} TeX runtime archives")
    repository = json.loads((environment / "texlive_repository.json").read_text())
    base_url = repository["resolved_url"].split("/tlpkg/")[0]
    overrides_path = environment / "archive_source_overrides.json"
    overrides = json.loads(overrides_path.read_text()) if overrides_path.exists() else {}
    archive_dir = environment / "archives"
    archive_dir.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [
            pool.submit(_download_package, name, catalogue[name], archive_dir, overrides.get(name, base_url))
            for name in names
        ]
        records = [future.result() for future in futures]
    data_dir = environment / "texlive-data"
    _extract(records, archive_dir, data_dir)
    _font_map(catalogue, names, data_dir, environment / "texmf-local")
    hyphenation = _hyphenation(data_dir, environment / "texmf-local")
    _configuration(environment)
    manifest = {
        "repository": repository,
        "requested_packages": sorted(required),
        "archives": records,
        "hyphenation": hyphenation,
    }
    (environment / "texlive_data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info(f"Prepared portable TeX runtime data in {data_dir}")


if __name__ == "__main__":
    app()
