"""Acquire competitor training-peptide corpora as bare-peptide exclusion lists.

The maximal de-leaking union removes any benchmark spectrum whose bare peptide
appears in *any* model's training set. Several baselines train on corpora beyond
the MassIVE-KB dump already captured by ``deleak_v2`` (InstaNovo: ProteomeTools +
CompOmics PRIDE + phospho; ModaNovo: PROSPECT MULTI-PTM synthetic; Casanovo v5:
MassIVE-KB v2.0.15 multi-enzyme). This module downloads only the peptide-label
columns of those public corpora (train + validation splits — the corpus's own
peptide-disjoint test split was never trained on), normalizes them to the same
bare-peptide form ``deleak_v2`` uses, and writes one de-duplicated text cache per
source plus a SHA-256 provenance manifest.

Spectra are never downloaded: parquet column projection over
:class:`huggingface_hub.HfFileSystem` transfers only the peptide column.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from pathlib import Path

import fsspec
import h5py
import pandas as pd
import pyarrow.parquet as pq
import typer
from huggingface_hub import HfFileSystem
from loguru import logger
from pyarrow import csv as pacsv

from experiments.benchmark import deleak_v2
from experiments.benchmark.deleak_v2 import bare_sequence
from experiments.benchmark.registry import load_datasets

DEFAULT_OUT_DIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/exclusions/maximal")

_BATCH_ROWS = 262_144


def _bare(value: object) -> str:
    """Normalize a possibly-ProForma peptide to bare residues.

    ProForma writes terminal modifications with a ``-`` linker (e.g.
    ``[+42.011]-PEPTIDE``); the linker survives modification stripping and would
    otherwise be rejected by :func:`deleak_v2.bare_sequence`. Bare benchmark and
    MassIVE-KB peptides never contain ``-``, so removing it is safe.
    """
    return bare_sequence(str(value).replace("-", ""))


# HuggingFace parquet corpora. Each exposes a bare-peptide column; we read only
# that column from the train/validation split files.
HF_PARQUET_SOURCES: dict[str, dict] = {
    "instanovo_proteometools": {
        "repo": "InstaDeepAI/ms_proteometools",
        "globs": ("data/train-*.parquet", "data/validation-*.parquet"),
        "column": "sequence",
        "models": ("InstaNovo", "InstaNovo+", "ModaNovo"),
        "note": "ProteomeTools AC-PT (PXD004732/010595/021013); InstaNovo base + ModaNovo synthetic base.",
    },
    "instanovo_compomics_pride": {
        "repo": "InstaDeepAI/CompOmics_PRIDE",
        "globs": ("data/train/*.parquet", "data/validation/*.parquet"),
        "column": "sequence",
        "models": ("InstaNovo", "InstaNovo+"),
        "note": "18-project CompOmics PRIDE corpus mixed into InstaNovo Extended-MassIVE-KB.",
    },
    "instanovo_phospho": {
        "repo": "InstaDeepAI/InstaNovo-P",
        "globs": ("dataset-phospho-train-*.parquet", "dataset-phospho-valid-*.parquet"),
        "column": "sequence",
        "models": ("InstaNovo", "InstaNovo+"),
        "note": "InstaNovo phospho fine-tuning corpus.",
    },
}

# ModaNovo development CSV: one file, split-labelled; keep train/val peptides.
MODANOVO_CSV = {
    "repo": "gagneurlab/Modanovo-development-dataset",
    "file": "Modanovo_developmet_psms.csv",
    "column": "peptide_proforma",
    "split_column": "split",
    "keep_splits": ("train", "val"),
    "models": ("ModaNovo",),
    "note": "ModaNovo dev PSMs (MassIVE-KB subset + PROSPECT MULTI-PTM synthetic).",
}

# Casanovo v5 multi-enzyme (MassIVE-KB v2.0.15) non-tryptic split, streamed from
# the Zenodo archive one member at a time (train + val; the test split is held out).
CASANOVO_MULTIENZYME = {
    "url": "https://zenodo.org/records/12587317/files/mgf_data.zip",
    "members": (
        "mgf_data/multi_enzyme_simple/multi-enzyme-simple.train.mgf",
        "mgf_data/multi_enzyme_simple/multi-enzyme-simple.val.mgf",
    ),
    "models": ("Casanovo",),
    "note": "Casanovo v5 non-tryptic multi-enzyme peptides (MassIVE-KB v2.0.15).",
}

# AdaNovo and the released ContraNovo checkpoint were trained leave-one-species-out
# on the original nine-species benchmark, but their released artifacts do not
# carry enough per-fold provenance to narrow the training species safely. The
# conservative exclusion is therefore the union of all nine species.
NINE_SPECIES_V1 = {
    "directory": Path("/fs/pool/pool-mann-borgwardt/alphanovo/casanovo/ninespecies/ninespecies_mgf"),
    "files": (
        "Apis-mellifera.mgf",
        "Bacillus-subtilis.mgf",
        "Candidatus-endoloripes.mgf",
        "H.-sapiens.mgf",
        "Methanosarcina-mazei.mgf",
        "Mus-musculus.mgf",
        "Saccharomyces-cerevisiae.mgf",
        "Solanum-lycopersicum.mgf",
        "Vigna-mungo.mgf",
    ),
    "models": ("AdaNovo", "ContraNovo"),
    "note": "Conservative union of the nine-species-v1 corpus used for leave-one-out training.",
}

app = typer.Typer(add_completion=False, help="Build maximal per-model training-peptide exclusion caches.")


@app.callback()
def _main() -> None:
    """Build maximal per-model training-peptide exclusion caches."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_into(values: Iterator[object], target: set[str]) -> tuple[int, int]:
    """Normalize an iterable of raw peptide strings into ``target``.

    Returns
    -------
    tuple[int, int]
        ``(rows_read, rows_rejected)`` where rejected rows failed bare-sequence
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
        except ValueError:
            rejected += 1
            continue
        if bare:
            target.add(bare)
    return read, rejected


def _iter_parquet_column(fs: HfFileSystem, path: str, column: str) -> Iterator[object]:
    with fs.open(path) as handle:
        parquet = pq.ParquetFile(handle)
        for batch in parquet.iter_batches(batch_size=_BATCH_ROWS, columns=[column]):
            yield from batch.column(0).to_pylist()


def _collect_hf_parquet(spec: dict) -> tuple[set[str], dict]:
    fs = HfFileSystem()
    repo = spec["repo"]
    column = spec["column"]
    files: list[str] = []
    for glob in spec["globs"]:
        files.extend(sorted(fs.glob(f"datasets/{repo}/{glob}")))
    if not files:
        raise ValueError(f"no files matched for {repo}: {spec['globs']}")
    peptides: set[str] = set()
    total_read = 0
    total_rejected = 0
    for path in files:
        read, rejected = _normalize_into(_iter_parquet_column(fs, path, column), peptides)
        total_read += read
        total_rejected += rejected
        logger.info(f"{repo}: {Path(path).name} rows={read} rejected={rejected} unique_so_far={len(peptides)}")
    return peptides, {
        "repo": repo,
        "files": [p.split(f"{repo}/", 1)[-1] for p in files],
        "column": column,
        "rows_read": total_read,
        "rows_rejected": total_rejected,
    }


def _collect_modanovo_csv(spec: dict) -> tuple[set[str], dict]:
    fs = HfFileSystem()
    path = f"datasets/{spec['repo']}/{spec['file']}"
    keep = set(spec["keep_splits"])
    column = spec["column"]
    split_column = spec["split_column"]
    peptides: set[str] = set()
    total_read = 0
    total_rejected = 0
    kept_rows = 0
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
            total_read += len(seqs)
            selected = (seq for split, seq in zip(splits, seqs, strict=True) if split in keep)
            read, rejected = _normalize_into(selected, peptides)
            kept_rows += read
            total_rejected += rejected
    logger.info(f"{spec['repo']}: rows={total_read} kept={kept_rows} rejected={total_rejected} unique={len(peptides)}")
    return peptides, {
        "repo": spec["repo"],
        "files": [spec["file"]],
        "column": column,
        "keep_splits": sorted(keep),
        "rows_read": total_read,
        "rows_kept": kept_rows,
        "rows_rejected": total_rejected,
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
        logger.info(f"nine-species v1: {filename} seq_read={read} unique_so_far={len(peptides)}")
    return peptides, {
        "directory": str(directory),
        "files": list(spec["files"]),
        "seq_lines_read": read,
        "seq_lines_rejected": rejected,
    }


def _write_cache(peptides: set[str], out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as handle:
        for peptide in sorted(peptides):
            handle.write(f"{peptide}\n")
    return _sha256(out_path)


def _record(name: str, spec: dict, peptides: set[str], provenance: dict, out_path: Path) -> dict:
    if not peptides:
        raise ValueError(
            f"exclusion source {name!r} yielded no peptides: the upstream corpus layout changed and a "
            "maximal de-leak built from this cache would silently retain every spectrum it must exclude"
        )
    sha = _write_cache(peptides, out_path)
    entry = {
        "name": name,
        "models": list(spec["models"]),
        "note": spec["note"],
        "unique_peptides": len(peptides),
        "output": str(out_path),
        "sha256": sha,
        **provenance,
    }
    logger.info(f"wrote {len(peptides)} unique peptides to {out_path} (sha256={sha})")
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
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, "--out-dir", help="Destination for per-source caches."),
    only: list[str] = typer.Option(None, "--only", help="Restrict to named sources (repeatable)."),
) -> None:
    """Download and normalize the HuggingFace training-peptide corpora."""
    out_dir = Path(out_dir)
    manifest: list[dict] = []
    selected = set(only) if only else None
    for name, spec in HF_PARQUET_SOURCES.items():
        if selected is not None and name not in selected:
            continue
        peptides, provenance = _collect_hf_parquet(spec)
        manifest.append(_record(name, spec, peptides, provenance, out_dir / f"{name}.txt"))
    if selected is None or "modanovo" in selected:
        peptides, provenance = _collect_modanovo_csv(MODANOVO_CSV)
        manifest.append(_record("modanovo", MODANOVO_CSV, peptides, provenance, out_dir / "modanovo.txt"))
    if selected is None or "nine_species_v1" in selected:
        peptides, provenance = _collect_mgf_corpus(NINE_SPECIES_V1)
        manifest.append(
            _record(
                "nine_species_v1",
                NINE_SPECIES_V1,
                peptides,
                provenance,
                out_dir / "nine_species_v1.txt",
            )
        )
    _merge_manifest(out_dir / "manifest.json", manifest)


@app.command("casanovo-multienzyme")
def casanovo_multienzyme(
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, "--out-dir", help="Destination for the cache."),
    zip_path: Path = typer.Option(None, "--zip", help="Local mgf_data.zip (avoids Zenodo range throttling)."),
) -> None:
    """Extract Casanovo's multi-enzyme (MassIVE-KB v2.0.15) training peptides."""
    out_dir = Path(out_dir)
    peptides, provenance = _collect_casanovo_multienzyme(CASANOVO_MULTIENZYME, zip_path=zip_path)
    entry = _record(
        "casanovo_multienzyme", CASANOVO_MULTIENZYME, peptides, provenance, out_dir / "casanovo_multienzyme.txt"
    )
    _merge_manifest(out_dir / "manifest.json", [entry])


def _species_bare_sequences(hdf_path: Path) -> list[str]:
    with h5py.File(hdf_path, "r") as handle:
        raw = handle["library/precursor_df/sequence"][:]
    out: list[str] = []
    for value in raw:
        text = value.decode() if isinstance(value, bytes) else str(value)
        try:
            out.append(_bare(text))
        except ValueError:
            continue
    return out


@app.command("audit")
def audit(
    datasets_yaml: Path = typer.Option(
        Path("experiments/benchmark/config/datasets.yaml"), "--datasets", help="Dataset registry."
    ),
    cells: list[str] = typer.Option(
        ["nine_species", "five_leaked", "nine_species"], "--cell", help="Cells to audit (repeatable)."
    ),
    out_csv: Path = typer.Option(DEFAULT_OUT_DIR / "maximal_overlap_audit.csv", "--out", help="Audit CSV path."),
) -> None:
    """Quantify per-species retained peptides/spectra under the maximal union vs the current de-leak."""
    current = deleak_v2.load_exclusion_union([deleak_v2.CAPPED20_EXCLUSION_FILE, deleak_v2.MASSIVEKB_EXCLUSION_FILE])
    maximal = deleak_v2.load_maximal_exclusion_union(list(deleak_v2.maximal_exclusion_sources()))
    logger.info(f"current union={len(current)} maximal union={len(maximal)} peptides")
    registry = load_datasets(datasets_yaml)
    rows: list[dict] = []
    for cell_key in cells:
        cell = registry[cell_key]
        for hdf_path in sorted(p for p in cell.hdf_dir.glob("*.hdf") if not p.name.startswith(".")):
            seqs = _species_bare_sequences(hdf_path)
            uniq = set(seqs)
            rows.append(
                {
                    "cell": cell_key,
                    "species": hdf_path.stem,
                    "leaked_spectra": len(seqs),
                    "leaked_peptides": len(uniq),
                    "current_retained_spectra": sum(s not in current for s in seqs),
                    "current_retained_peptides": len(uniq - current),
                    "maximal_retained_spectra": sum(s not in maximal for s in seqs),
                    "maximal_retained_peptides": len(uniq - maximal),
                }
            )
            logger.info(f"{cell_key}/{hdf_path.stem}: {rows[-1]}")
    frame = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_csv, index=False)
    logger.info(f"wrote {len(frame)} rows to {out_csv}")


if __name__ == "__main__":
    app()
