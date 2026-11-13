"""Collect configured model-training peptide exclusions for shared preparation.

Adapted from alphanovo_baselines' training-corpus collectors, retaining configured
split selection and replacing its audit workflow with the shared peptide parser:
https://github.com/BorgwardtLab/alphanovo_baselines/blob/7b281597ab7add9c94dd37a7f551134eea0bbcda/integration/experiments/benchmark/build_training_exclusions.py
"""

import io
import json
import zipfile
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from pathlib import Path

import fsspec
import pyarrow.parquet as pq
import typer
import yaml
from huggingface_hub import HfFileSystem
from loguru import logger
from pyarrow import csv as pacsv

from alphanovo.peptides import parse_modified_sequence
from alphanovo.utils.logging import configure_logging


def _bare(value: object) -> str:
    """Return the parsed training peptide with I/L-normalized residues."""
    backbone, _, _, _ = parse_modified_sequence(str(value))
    return backbone.replace("I", "L")


app = typer.Typer(add_completion=False, help="Build model-training exclusions for strict sequence isolation.")


def _load_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text())
    assert isinstance(config, dict), "training-exclusion configuration must be a mapping"
    assert config["parquet_batch_rows"] > 0, "Parquet batches must contain peptide labels"
    sources = config["sources"]
    assert sources, "training-exclusion sources must be configured"
    assert set(config["build_sources"]).issubset(sources), "default sources must be configured"
    return config


def _normalize_into(values: Iterator[object], target: set[str]) -> tuple[int, int]:
    """Normalize an iterable of raw peptide strings into ``target``.

    Returns
    -------
    tuple[int, int]
        Counts of peptide labels read and rejected; rejected labels failed bare-sequence
        normalization (non-residue characters after modification removal).
    """
    read = 0
    rejected = 0
    for value in values:
        if value is None:
            continue
        read += 1
        try:
            bare = _bare(value)
        except ValueError as error:
            if rejected == 0:
                logger.warning("Rejected training label {!r}: {}", value, error)
            rejected += 1
            continue
        if bare:
            target.add(bare)
    return read, rejected


def _iter_parquet_column(fs: HfFileSystem, path: str, column: str, batch_rows: int) -> Iterator[object]:
    with fs.open(path) as handle:
        parquet = pq.ParquetFile(handle)
        for batch in parquet.iter_batches(batch_size=batch_rows, columns=[column]):
            yield from batch.column(0).to_pylist()


def _collect_hf_parquet(spec: dict, batch_rows: int) -> tuple[set[str], dict]:
    fs = HfFileSystem()
    repo = spec["repo"]
    column = spec["column"]
    files: list[str] = []
    for glob in spec["globs"]:
        files.extend(sorted(fs.glob(f"datasets/{repo}/{glob}")))
    if not files:
        raise ValueError(f"no files matched for {repo}: {spec['globs']}")
    peptides: set[str] = set()
    labels_read_total = 0
    labels_rejected_total = 0
    for path in files:
        read, rejected = _normalize_into(_iter_parquet_column(fs, path, column, batch_rows), peptides)
        labels_read_total += read
        labels_rejected_total += rejected
        logger.info(
            f"{repo}: {Path(path).name} peptide_labels={read} rejected={rejected} unique_so_far={len(peptides)}"
        )
    return peptides, {
        "repo": repo,
        "files": [p.split(f"{repo}/", 1)[-1] for p in files],
        "column": column,
        "labels_read": labels_read_total,
        "labels_rejected": labels_rejected_total,
    }


def _collect_modanovo_csv(spec: dict) -> tuple[set[str], dict]:
    fs = HfFileSystem()
    path = f"datasets/{spec['repo']}/{spec['file']}"
    keep = set(spec["keep_splits"])
    column = spec["column"]
    split_column = spec["split_column"]
    peptides: set[str] = set()
    labels_read_total = 0
    labels_rejected_total = 0
    labels_kept = 0
    with fs.open(path) as handle:
        reader = pacsv.open_csv(
            handle,
            read_options=pacsv.ReadOptions(block_size=64 << 20),
            convert_options=pacsv.ConvertOptions(include_columns=[split_column, column]),
        )
        while True:
            try:
                batch = reader.read_next_batch()
            except StopIteration:
                break
            splits = batch.column(0).to_pylist()
            seqs = batch.column(1).to_pylist()
            labels_read_total += len(seqs)
            selected = (seq for split, seq in zip(splits, seqs, strict=True) if split in keep)
            read, rejected = _normalize_into(selected, peptides)
            labels_kept += read
            labels_rejected_total += rejected
    logger.info(
        f"{spec['repo']}: peptide_spectrum_matches={labels_read_total} kept={labels_kept} rejected={labels_rejected_total} unique={len(peptides)}"
    )
    return peptides, {
        "repo": spec["repo"],
        "files": [spec["file"]],
        "column": column,
        "keep_splits": sorted(keep),
        "labels_read": labels_read_total,
        "labels_kept": labels_kept,
        "labels_rejected": labels_rejected_total,
    }


def _iter_seq_labels(lines: Iterable[str]) -> Iterator[str]:
    for line in lines:
        if line.startswith("SEQ="):
            yield line[4:].strip()


def peptides_from_mgf(source: Path | Iterable[str], target: set[str] | None = None) -> tuple[set[str], int, int]:
    """Extract bare peptides from an annotated MGF's ``SEQ=`` headers.

    Parameters
    ----------
    source : Path or Iterable[str]
        Annotated MGF path, or an already-open iterable of its lines (each
        spectrum block carries a ``SEQ=`` peptide label).
    target : set[str], optional
        Set to accumulate into, so a caller streaming many archive members pays
        no per-member copy. A new set is created when omitted.

    Returns
    -------
    tuple[set[str], int, int]
        Accumulated bare peptides, the number of ``SEQ=`` lines read, and the
        number of those lines that failed normalization.
    """
    peptides = set() if target is None else target
    with ExitStack() as stack:
        lines = stack.enter_context(Path(source).open()) if isinstance(source, str | Path) else source
        read, rejected = _normalize_into(_iter_seq_labels(lines), peptides)
    return peptides, read, rejected


def _collect_mgf_corpus(spec: dict, source_dir: Path | None = None) -> tuple[set[str], dict]:
    directory = Path(spec["directory"] if source_dir is None else source_dir)
    peptides: set[str] = set()
    read = 0
    rejected = 0
    for filename in spec["files"]:
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(f"required annotated training MGF is missing: {path}")
        _, file_read, file_rejected = peptides_from_mgf(path, peptides)
        read += file_read
        rejected += file_rejected
        logger.info(f"{directory}: {filename} seq_read={read} unique_so_far={len(peptides)}")
    return peptides, {
        "directory": str(directory),
        "files": list(spec["files"]),
        "seq_lines_read": read,
        "seq_lines_rejected": rejected,
    }


def _write_cache(peptides: set[str], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as handle:
        for peptide in sorted(peptides):
            handle.write(f"{peptide}\n")


def _record(name: str, spec: dict, peptides: set[str], provenance: dict, out_path: Path) -> dict:
    rejected = sum(provenance[key] for key in ("labels_rejected", "seq_lines_rejected") if key in provenance)
    if rejected:
        raise ValueError(
            f"exclusion source {name!r} rejected {rejected} training labels; fix parsing before writing exclusions"
        )
    if not peptides:
        raise ValueError(
            f"exclusion source {name!r} yielded no peptides: the upstream corpus layout changed and a "
            "strict sequence isolation built from this cache would silently retain every spectrum it must exclude"
        )
    _write_cache(peptides, out_path)
    entry = {
        "name": name,
        "models": list(spec["models"]),
        "note": spec["note"],
        "unique_peptides": len(peptides),
        "output": str(out_path),
        **provenance,
    }
    logger.info(f"wrote {len(peptides)} unique peptides to {out_path}")
    return entry


def _merge_manifest(manifest_path: Path, entries: list[dict]) -> None:
    """Merge ``entries`` into the manifest JSON, replacing same-named sources."""
    existing: dict[str, dict] = {}
    if manifest_path.exists():
        for entry in json.loads(manifest_path.read_text()):
            existing[entry["name"]] = entry
    for entry in entries:
        existing[entry["name"]] = entry
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps([existing[k] for k in sorted(existing)], indent=2) + "\n")
    logger.info(f"manifest now has {len(existing)} sources: {manifest_path}")


def _collect_casanovo_multienzyme(spec: dict, zip_path: Path | None = None) -> tuple[set[str], dict]:
    peptides: set[str] = set()
    read = 0
    rejected = 0
    with ExitStack() as stack:
        if zip_path is not None:
            raw = stack.enter_context(Path(zip_path).open("rb"))
        else:
            raw = stack.enter_context(fsspec.open(spec["url"], block_size=32 << 20).open())
        archive = zipfile.ZipFile(raw)
        for member in spec["members"]:
            with archive.open(member) as handle:
                _, member_read, member_rejected = peptides_from_mgf(
                    io.TextIOWrapper(handle, encoding="utf-8", errors="replace"), peptides
                )
            read += member_read
            rejected += member_rejected
            logger.info(f"casanovo multienzyme: {member} seq_read={read} unique_so_far={len(peptides)}")
    return peptides, {
        "url": spec["url"],
        "members": list(spec["members"]),
        "seq_lines_read": read,
        "seq_lines_rejected": rejected,
    }


@app.command("build")
def build(
    config_path: Path = typer.Option(..., "--config", help="Training-source YAML."),
    out_dir: Path | None = typer.Option(None, "--out-dir", help="Override the configured cache directory."),
    only: list[str] | None = typer.Option(None, "--only", help="Restrict to named sources (repeatable)."),
) -> None:
    """Download and normalize the configured training-peptide corpora.

    Parameters
    ----------
    config_path : Path
        Source corpora, split selection, batch size and output configuration.
    out_dir : Path or None
        Cache destination override; otherwise use the configured directory.
    only : list[str] or None
        Exact sources to collect; otherwise use the configured default sources.
    """
    config = _load_config(config_path)
    out_dir = config_path.resolve().parent / config["output_dir"] if out_dir is None else out_dir
    configure_logging(out_dir / "collection.log")
    sources = config["sources"]
    selected = config["build_sources"] if only is None else only
    unknown = set(selected).difference(sources)
    if unknown:
        raise typer.BadParameter(f"unknown training-exclusion sources: {sorted(unknown)}")
    assert selected, "select at least one training-exclusion source"
    assert len(selected) == len(set(selected)), "select unique training-exclusion sources"
    manifest: list[dict] = []
    for name in selected:
        spec = sources[name].copy()
        if spec["format"] == "mgf":
            spec["directory"] = str(config_path.resolve().parent / spec["directory"])
        match spec["format"]:
            case "hf_parquet":
                peptides, provenance = _collect_hf_parquet(spec, config["parquet_batch_rows"])
            case "hf_csv":
                peptides, provenance = _collect_modanovo_csv(spec)
            case "mgf":
                peptides, provenance = _collect_mgf_corpus(spec)
            case "mgf_zip":
                peptides, provenance = _collect_casanovo_multienzyme(spec)
            case format_name:
                raise ValueError(f"unknown training-exclusion source format: {format_name!r}")
        manifest.append(_record(name, spec, peptides, provenance, out_dir / f"{name}.txt"))
    _merge_manifest(out_dir / "manifest.json", manifest)


@app.command("casanovo-multienzyme")
def casanovo_multienzyme(
    config_path: Path = typer.Option(..., "--config", help="Training-source YAML."),
    out_dir: Path | None = typer.Option(None, "--out-dir", help="Override the configured cache directory."),
    zip_path: Path | None = typer.Option(None, "--zip", help="Local mgf_data.zip (avoids Zenodo range throttling)."),
) -> None:
    """Extract the configured Casanovo multi-enzyme training peptides.

    Parameters
    ----------
    config_path : Path
        Source archive and output configuration.
    out_dir : Path or None
        Cache destination override; otherwise use the configured directory.
    zip_path : Path or None
        Local copy of the configured archive; otherwise stream its URL.
    """
    config = _load_config(config_path)
    out_dir = config_path.resolve().parent / config["output_dir"] if out_dir is None else out_dir
    configure_logging(out_dir / "collection.log")
    spec = config["sources"]["casanovo_multienzyme"]
    peptides, provenance = _collect_casanovo_multienzyme(spec, zip_path=zip_path)
    entry = _record("casanovo_multienzyme", spec, peptides, provenance, out_dir / "casanovo_multienzyme.txt")
    _merge_manifest(out_dir / "manifest.json", [entry])


if __name__ == "__main__":
    app()
