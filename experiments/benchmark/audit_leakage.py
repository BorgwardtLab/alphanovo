"""Audit benchmark cells for leaked spectra and for HDF/MGF divergence.

AlphaNovo is scored on a cell's HDF and competitors on its MGF. Nothing
downstream compares the two, so if one path is de-leaked and the other is not,
every metric still looks plausible — the leaked side simply reads as a very
strong model on that species.

Two checks:

* **content** — the bare peptide sets of a cell's HDF and MGF. These must
  broadly agree; if they do not, the two sides were never scored on the same
  population and their recall denominators differ.
* **filter** — per-species row counts against
  ``v0.8/filtered_validation/<species>/filter_summary.json``, whose
  ``validation_rows_before`` is the authoritative *unfiltered* count and
  ``validation_rows_after`` the properly de-leaked one. A deleaked cell sitting
  at ``before`` was never filtered at all.

MGF ``TITLE`` lines are deliberately not used: they are positional
(``TITLE=Index=0,SourceFile=...``), so any two files with equal spectrum counts
show 100% "overlap" regardless of content.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import h5py
import pandas as pd
import typer

from experiments.benchmark.registry import DatasetCell, load_datasets
from experiments.benchmark.staging import normalize_species

CFG = Path("experiments/benchmark/config")
SEQ_KEY = "library/precursor_df/sequence"

# The de-leaking reference. Its filter_summary records, per species, the
# unfiltered row count and the zero-overlap count.
V08_FILTERED = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/filtered_validation")

# The two MGF trees encode modifications differently ("+42.011AAAA" vs "AAAA")
# and at different float precision, so only the bare residues are comparable.
_MOD = re.compile(r"[+-]?\d+\.\d+|\[[^\]]*\]|\([^)]*\)")


def strip_mods(sequence: str) -> str:
    """Reduce a peptide to bare uppercase residues, dropping any modification syntax.

    Example
    -------
    >>> from experiments.benchmark.audit_leakage import strip_mods
    >>> strip_mods("+42.011AAC[+57.021]DK")
    'AACDK'
    """
    return "".join(ch for ch in _MOD.sub("", sequence) if ch.isalpha()).upper()


def hdf_peptides(path: Path) -> set[str]:
    """Bare peptide set of an HDF spectral library."""
    with h5py.File(path, "r") as handle:
        sequences = handle[SEQ_KEY][:]
    return {strip_mods(s.decode() if isinstance(s, bytes) else str(s)) for s in sequences}


def hdf_rows(path: Path) -> int:
    """Row count of an HDF spectral library."""
    with h5py.File(path, "r") as handle:
        return handle[SEQ_KEY].shape[0]


def mgf_peptides(path: Path) -> tuple[set[str], int]:
    """Bare peptide set and spectrum count of an MGF."""
    peptides: set[str] = set()
    spectra = 0
    with path.open() as handle:
        for line in handle:
            if line.startswith("SEQ="):
                peptides.add(strip_mods(line[4:].strip()))
            elif line.startswith("BEGIN IONS"):
                spectra += 1
    return peptides, spectra


def _by_species(directory: Path | None, suffix: str) -> dict[str, Path]:
    if directory is None or not Path(directory).exists():
        return {}
    return {normalize_species(p.stem): p for p in Path(directory).glob(f"*{suffix}")}


def load_filter_reference() -> dict[str, dict[str, int]]:
    """Read v0.8's per-species unfiltered/de-leaked reference counts.

    Returns
    -------
    dict[str, dict[str, int]]
        Species -> ``{"before": unfiltered_rows, "after": deleaked_rows}``.
        Empty if the v0.8 tree is unavailable.
    """
    reference: dict[str, dict[str, int]] = {}
    for summary in V08_FILTERED.glob("*/filter_summary.json"):
        payload = json.loads(summary.read_text())
        reference[normalize_species(summary.parent.name)] = {
            "before": payload["validation_rows_before"],
            "after": payload["validation_rows_after"],
        }
    return reference


def audit_content(cell: DatasetCell) -> list[dict]:
    """Compare the bare peptide sets of a cell's HDF and MGF paths, per species.

    Parameters
    ----------
    cell : DatasetCell
        The cell to audit.

    Returns
    -------
    list[dict]
        One record per species with peptide-set sizes, their Jaccard overlap,
        row counts, and a verdict. ``DIVERGENT`` means AlphaNovo and the
        competitors were not scored on the same peptides.
    """
    hdfs, mgfs = _by_species(cell.hdf_dir, ".hdf"), _by_species(cell.mgf_dir, ".mgf")
    records: list[dict] = []
    for species in sorted(hdfs.keys() & mgfs.keys()):
        hdf_set = hdf_peptides(hdfs[species])
        mgf_set, mgf_n = mgf_peptides(mgfs[species])
        if not hdf_set or not mgf_set:
            continue
        shared = len(hdf_set & mgf_set)
        jaccard = shared / len(hdf_set | mgf_set)
        records.append(
            {
                "cell": cell.key,
                "species": species,
                "hdf_rows": hdf_rows(hdfs[species]),
                "mgf_spectra": mgf_n,
                "hdf_peptides": len(hdf_set),
                "mgf_peptides": len(mgf_set),
                "jaccard": round(jaccard, 4),
                "verdict": "ok" if jaccard >= 0.90 else "DIVERGENT",
            }
        )
    return records


def audit_filtering(cell: DatasetCell, reference: dict[str, dict[str, int]]) -> list[dict]:
    """Check a cell's per-species row counts against the v0.8 de-leaking reference.

    The verdict depends on what the cell claims to be. An unfiltered count is
    exactly right for a ``leaked`` cell and a bug for a ``deleaked`` one, so the
    same observation is only a finding when it contradicts the cell's variant.

    Verdicts for a deleaked cell: ``LEAKED`` when the count equals the unfiltered
    reference (no filtering ran at all), ``ok`` when it equals the zero-overlap
    reference, and ``weaker-filter`` in between — filtering ran, but against a
    narrower training set than v0.8's, so some train overlap survives.

    Parameters
    ----------
    cell : DatasetCell
        The cell to audit.
    reference : dict[str, dict[str, int]]
        Output of :func:`load_filter_reference`.

    Returns
    -------
    list[dict]
        One record per (species, path) with the observed count, the unfiltered
        and de-leaked references, and a variant-aware verdict.
    """
    if not reference:
        return []
    records: list[dict] = []
    paths = {
        "hdf": {s: hdf_rows(p) for s, p in _by_species(cell.hdf_dir, ".hdf").items()},
        "mgf": {s: mgf_peptides(p)[1] for s, p in _by_species(cell.mgf_dir, ".mgf").items()},
    }
    for path_name, counts in paths.items():
        for species, observed in sorted(counts.items()):
            if species not in reference:
                continue
            before, after = reference[species]["before"], reference[species]["after"]
            unfiltered = observed == before
            if not cell.is_deleaked:
                verdict = "ok (leaked by design)" if unfiltered else "partial"
            elif observed == after:
                # Check the de-leaked target first: when a species had zero
                # train overlap, before == after, and a correctly de-leaked cell
                # sits at both counts. Testing "unfiltered" first would then
                # mislabel it LEAKED.
                verdict = "ok"
            elif unfiltered:
                verdict = "LEAKED"
            else:
                verdict = "weaker-filter"
            records.append(
                {
                    "cell": cell.key,
                    "is_deleaked": cell.is_deleaked,
                    "species": species,
                    "path": path_name,
                    "observed": observed,
                    "unfiltered_ref": before,
                    "deleaked_ref": after,
                    "verdict": verdict,
                }
            )
    return records


def main(out_dir: Path = Path("docs"), cells_filter: str = "") -> None:
    """Audit benchmark cells for leakage and HDF/MGF divergence.

    Parameters
    ----------
    out_dir : Path
        Directory for ``leakage_audit_content.csv`` and ``leakage_audit_filter.csv``.
    cells_filter : str
        Comma-separated cell keys to restrict the audit to. Empty means all.
    """
    cells = load_datasets(CFG / "datasets.yaml")
    if cells_filter:
        wanted = {c.strip() for c in cells_filter.split(",")}
        cells = {k: v for k, v in cells.items() if k in wanted}

    reference = load_filter_reference()
    typer.echo(f"de-leaking reference loaded for {len(reference)} species\n")

    content: list[dict] = []
    filtering: list[dict] = []
    for cell in cells.values():
        typer.echo(f"auditing {cell.key} ...")
        content += audit_content(cell)
        filtering += audit_filtering(cell, reference)

    out_dir.mkdir(parents=True, exist_ok=True)
    content_df, filter_df = pd.DataFrame(content), pd.DataFrame(filtering)
    content_df.to_csv(out_dir / "leakage_audit_content.csv", index=False)
    filter_df.to_csv(out_dir / "leakage_audit_filter.csv", index=False)

    typer.echo("\n=== HDF vs MGF peptide content ===")
    typer.echo(content_df.to_string(index=False) if len(content_df) else "nothing comparable")
    typer.echo("\n=== de-leaking vs v0.8 reference ===")
    typer.echo(filter_df.to_string(index=False) if len(filter_df) else "no reference available")

    leaked = filter_df[filter_df["verdict"] == "LEAKED"] if len(filter_df) else filter_df
    if len(leaked):
        typer.echo(f"\n*** {len(leaked)} deleaked (cell, species, path) combination(s) hold UNFILTERED data ***")
        typer.echo(leaked.to_string(index=False))
    weaker = filter_df[filter_df["verdict"] == "weaker-filter"] if len(filter_df) else filter_df
    if len(weaker):
        typer.echo(
            f"\nnote: {len(weaker)} combination(s) were filtered against a narrower training set than "
            f"v0.8's zero-overlap criterion, so some train overlap survives."
        )


if __name__ == "__main__":
    typer.run(main)
