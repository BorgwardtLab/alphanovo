"""Build deliverable tables from Peptide-PRISM FDR-filtered identifications.

Four tables are produced:
1. ``category_breakdown.tsv``  — unique-peptide counts per (target, modality, category).
2. ``canonical_gain.tsv``      — CDS vs non-CDS unique-peptide tally.
3. ``variant_peptides.tsv``    — rows whose category is Substitution or Frameshift.
4. ``dda_vs_dia.tsv``          — per-category DDA-only / DIA-only / both counts.

NOTE: variant-bearing CDS peptides (Substitution / Frameshift landing in CDS) are
not separated in ``canonical_gain``; that distinction requires inspecting
``CategoryInfo`` and is a documented limitation to refine once real data is
available.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import prism_data
import typer
from loguru import logger
from parse_prism_output import read_pep

app = typer.Typer(add_completion=False)

_VARIANT_CATEGORIES = {"Substitution", "Frameshift"}


def category_breakdown(ids_by_run: dict[tuple[str, str], pd.DataFrame]) -> pd.DataFrame:
    """Return unique-peptide counts per (target, modality, category).

    Parameters
    ----------
    ids_by_run : dict[tuple[str, str], pd.DataFrame]
        Maps ``(target, modality)`` to a FDR-filtered identifications DataFrame
        (must have ``category`` and ``Sequence`` columns).

    Returns
    -------
    pd.DataFrame
        Long-format table with columns ``target, modality, category, n_peptides``
        where ``n_peptides`` is the count of distinct ``Sequence`` values per
        (target, modality, category).

    Examples
    --------
    >>> import pandas as pd
    >>> from build_deliverables import category_breakdown
    >>> ids = pd.DataFrame({"category": ["CDS", "CDS"], "Sequence": ["S1", "S1"]})
    >>> result = category_breakdown({("A375", "DDA"): ids})
    >>> int(result["n_peptides"].iloc[0])
    1
    """
    rows: list[pd.DataFrame] = []
    for (target, modality), ids in ids_by_run.items():
        counts = ids.groupby("category")["Sequence"].nunique().rename("n_peptides").reset_index()
        counts.insert(0, "modality", modality)
        counts.insert(0, "target", target)
        rows.append(counts)
    if not rows:
        return pd.DataFrame(columns=["target", "modality", "category", "n_peptides"])
    return pd.concat(rows, ignore_index=True)


def canonical_gain(ids: pd.DataFrame) -> pd.DataFrame:
    """Return a one-row summary of canonical vs non-canonical unique peptides.

    NOTE: variant-bearing CDS peptides (Substitution / Frameshift entries that
    Prism has also annotated as CDS) are not separated here — ``canonical``
    counts all ``category == 'CDS'`` rows. Refine once real ``CategoryInfo``
    content is inspected.

    Parameters
    ----------
    ids : pd.DataFrame
        FDR-filtered identifications with ``category`` and ``Sequence`` columns.

    Returns
    -------
    pd.DataFrame
        One row with columns ``canonical`` (distinct ``Sequence`` where
        ``category == 'CDS'``) and ``gain`` (distinct ``Sequence`` where
        ``category != 'CDS'``).

    Examples
    --------
    >>> import pandas as pd
    >>> from build_deliverables import canonical_gain
    >>> ids = pd.DataFrame({
    ...     "category": ["CDS", "UTR5"],
    ...     "Sequence": ["S1", "S2"],
    ... })
    >>> row = canonical_gain(ids).iloc[0]
    >>> int(row["canonical"]), int(row["gain"])
    (1, 1)
    """
    canonical = ids.loc[ids["category"] == "CDS", "Sequence"].nunique()
    gain = ids.loc[ids["category"] != "CDS", "Sequence"].nunique()
    return pd.DataFrame({"canonical": [canonical], "gain": [gain]})


def variant_peptides(ids: pd.DataFrame) -> pd.DataFrame:
    """Return rows whose category is Substitution or Frameshift.

    NOTE: ``CategoryInfo`` may carry finer variant tags (e.g. specific amino-acid
    substitution type); this filter should be refined once real ``CategoryInfo``
    content is inspected.

    Parameters
    ----------
    ids : pd.DataFrame
        FDR-filtered identifications with a ``category`` column.

    Returns
    -------
    pd.DataFrame
        Subset of ``ids`` where ``category`` is in
        ``{'Substitution', 'Frameshift'}``.

    Examples
    --------
    >>> import pandas as pd
    >>> from build_deliverables import variant_peptides
    >>> ids = pd.DataFrame({
    ...     "category": ["CDS", "Substitution", "Frameshift"],
    ...     "Sequence": ["S1", "S2", "S3"],
    ... })
    >>> variant_peptides(ids)["category"].tolist()
    ['Substitution', 'Frameshift']
    """
    return ids[ids["category"].isin(_VARIANT_CATEGORIES)].reset_index(drop=True)


def dda_vs_dia(dda_ids: pd.DataFrame, dia_ids: pd.DataFrame) -> pd.DataFrame:
    """Return per-category DDA-only, DIA-only, and shared unique-peptide counts.

    Parameters
    ----------
    dda_ids : pd.DataFrame
        FDR-filtered identifications from DDA with ``category`` and ``Sequence``.
    dia_ids : pd.DataFrame
        FDR-filtered identifications from DIA with ``category`` and ``Sequence``.

    Returns
    -------
    pd.DataFrame
        Columns ``category, dda_only, dia_only, both``. Each count reflects
        distinct ``Sequence`` values per category in each compartment.

    Examples
    --------
    >>> import pandas as pd
    >>> from build_deliverables import dda_vs_dia
    >>> dda = pd.DataFrame({"category": ["CDS", "CDS"], "Sequence": ["S1", "S2"]})
    >>> dia = pd.DataFrame({"category": ["CDS"], "Sequence": ["S2"]})
    >>> result = dda_vs_dia(dda, dia)
    >>> row = result[result["category"] == "CDS"].iloc[0]
    >>> int(row["dda_only"]), int(row["dia_only"]), int(row["both"])
    (1, 0, 1)
    """
    all_cats = pd.Index(
        pd.concat(
            [dda_ids[["category"]], dia_ids[["category"]]],
            ignore_index=True,
        )["category"].unique()
    )
    records = []
    for cat in sorted(all_cats):
        dda_seqs = set(dda_ids.loc[dda_ids["category"] == cat, "Sequence"].unique())
        dia_seqs = set(dia_ids.loc[dia_ids["category"] == cat, "Sequence"].unique())
        records.append(
            {
                "category": cat,
                "dda_only": len(dda_seqs - dia_seqs),
                "dia_only": len(dia_seqs - dda_seqs),
                "both": len(dda_seqs & dia_seqs),
            }
        )
    return pd.DataFrame(records, columns=["category", "dda_only", "dia_only", "both"])


def _infer_target_modality(key: str) -> tuple[str, str]:
    """Derive (target, modality) from a PRISM_DIR subdir name like ``a375_dda``.

    Raises
    ------
    ValueError
        If ``key`` does not encode a known target (``a375``/``plasma``) and a
        modality (``dda``/``dia``); fail loud rather than silently mis-bucketing.
    """
    key_lower = key.lower()
    if "dda" in key_lower:
        modality = "DDA"
    elif "dia" in key_lower:
        modality = "DIA"
    else:
        raise ValueError(f"Cannot infer modality (dda/dia) from PRISM subdir {key!r}")
    if key_lower.startswith("a375"):
        target = "A375"
    elif key_lower.startswith("plasma"):
        target = "plasma"
    else:
        raise ValueError(f"Cannot infer target (a375/plasma) from PRISM subdir {key!r}")
    return target, modality


@app.command()
def main(
    prism_dir: Path | None = typer.Option(
        None, "--prism-dir", help="Root dir of PRISM outputs (default: prism_data.PRISM_DIR)."
    ),
    tables_dir: Path | None = typer.Option(
        None, "--tables-dir", help="Output dir for TSV deliverables (default: prism_data.TABLES_DIR)."
    ),
    q: float = typer.Option(0.01, "--q", help="Per-PSM q-value threshold."),
) -> None:
    """Read all ``*.pep.csv.gz`` files and write four deliverable TSVs."""
    root: Path = prism_dir if prism_dir is not None else prism_data.PRISM_DIR
    out_dir: Path = tables_dir if tables_dir is not None else prism_data.TABLES_DIR

    pep_files = sorted(root.rglob("*.pep.csv.gz"))
    if not pep_files:
        raise FileNotFoundError(f"No *.pep.csv.gz files found under {root}")

    ids_by_run: dict[tuple[str, str], pd.DataFrame] = {}
    for pep_path in pep_files:
        key = pep_path.parent.name
        target, modality = _infer_target_modality(key)
        logger.info("Reading {} (target={}, modality={})", pep_path, target, modality)
        ids = read_pep(pep_path, q=q)
        run_key = (target, modality)
        if run_key in ids_by_run:
            ids_by_run[run_key] = pd.concat([ids_by_run[run_key], ids], ignore_index=True)
        else:
            ids_by_run[run_key] = ids

    all_ids = pd.concat(list(ids_by_run.values()), ignore_index=True) if ids_by_run else pd.DataFrame()

    # DDA-vs-DIA is an A375-only comparison (plasma has no DIA); pooling targets
    # would inflate dda_only with non-comparable plasma sequences.
    a375_dda = [df for (tgt, mod), df in ids_by_run.items() if tgt == "A375" and mod == "DDA"]
    a375_dia = [df for (tgt, mod), df in ids_by_run.items() if tgt == "A375" and mod == "DIA"]
    dda_ids = pd.concat(a375_dda, ignore_index=True) if a375_dda else pd.DataFrame(columns=["category", "Sequence"])
    dia_ids = pd.concat(a375_dia, ignore_index=True) if a375_dia else pd.DataFrame(columns=["category", "Sequence"])

    out_dir.mkdir(parents=True, exist_ok=True)

    tbl1 = category_breakdown(ids_by_run)
    tbl1.to_csv(out_dir / "category_breakdown.tsv", sep="\t", index=False)
    logger.info("Wrote category_breakdown.tsv ({} rows)", len(tbl1))

    tbl2 = canonical_gain(all_ids) if not all_ids.empty else pd.DataFrame({"canonical": [0], "gain": [0]})
    tbl2.to_csv(out_dir / "canonical_gain.tsv", sep="\t", index=False)
    logger.info("Wrote canonical_gain.tsv")

    tbl3 = variant_peptides(all_ids) if not all_ids.empty else pd.DataFrame(columns=["category", "Sequence"])
    tbl3.to_csv(out_dir / "variant_peptides.tsv", sep="\t", index=False)
    logger.info("Wrote variant_peptides.tsv ({} rows)", len(tbl3))

    tbl4 = dda_vs_dia(dda_ids, dia_ids)
    tbl4.to_csv(out_dir / "a375_dda_vs_dia.tsv", sep="\t", index=False)
    logger.info("Wrote a375_dda_vs_dia.tsv ({} rows)", len(tbl4))
