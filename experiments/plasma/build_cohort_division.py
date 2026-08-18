"""Roll accepted peptide origins up into the cohort division table.

`cohort_division.tsv` is what the origin panels read, and it had no producer: the frozen copy
came from code that is no longer in the repository, and it carried two strata sourced from a
Peptide-PRISM genome search. That search is not part of this analysis any more - it produced
about nine decoy PSMs per donor, too few to fit its own error model, and no decoys at all for
the antibody track - so the division now reports only what the searched databases support.

Every peptide lands in exactly one stratum, and the strata sum to the accepted total. A
peptide no database explains is *unexplained*, which is a statement about the databases that
were searched, not a claim that the peptide is absent from the genome.
"""

from pathlib import Path

import pandas as pd
import typer
from loguru import logger

app = typer.Typer(add_completion=False)

# (origin, sharing) in peptide_origins.tsv -> stratum name the panels expect.
STRATA: tuple[tuple[tuple[str, str], str], ...] = (
    (("CDS", "shared_reference"), "human canonical (SwissProt reference)"),
    (("CDS_variant", "public"), "human variant - public"),
    (("CDS_variant", "private"), "human variant - private"),
    (("IG", "public"), "IG public"),
    (("IG", "private"), "IG private"),
    (("unassigned", "none"), "unexplained (no searched database)"),
)


def cohort_division(origins: pd.DataFrame) -> pd.DataFrame:
    """Return the stratum table with peptide counts and percentages.

    Parameters
    ----------
    origins : pandas.DataFrame
        `peptide_origins.tsv` contents with `origin` and `sharing` columns.

    Returns
    -------
    pandas.DataFrame
        Columns `stratum`, `peptides`, `%`, in assignment-priority order.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.plasma.build_cohort_division import cohort_division
    >>> origins = pd.DataFrame(
    ...     {
    ...         "origin": ["CDS", "IG", "IG", "unassigned"],
    ...         "sharing": ["shared_reference", "public", "private", "none"],
    ...     }
    ... )
    >>> [row["stratum"] for row in cohort_division(origins).to_dict(orient="records")]
    ['human canonical (SwissProt reference)', 'IG public', 'IG private', 'unexplained (no searched database)']
    """
    counts = origins.groupby(["origin", "sharing"]).size()
    unknown = sorted(set(counts.index) - {source for source, _ in STRATA})
    if unknown:
        raise ValueError(f"peptide origins contain unsupported origin/sharing pairs: {unknown}")

    total = len(origins)
    rows = [
        {"stratum": stratum, "peptides": int(counts.get(source, 0)), "%": round(100 * counts.get(source, 0) / total, 2)}
        for source, stratum in STRATA
    ]
    table = pd.DataFrame(rows)
    table = table.loc[table["peptides"] > 0].reset_index(drop=True)
    if int(table["peptides"].sum()) != total:
        raise ValueError("strata do not sum to the accepted peptide total")
    return table


@app.command()
def run(
    data_root: Path = typer.Option(..., help="Cohort directory holding personal_origins/peptide_origins.tsv."),
    out_tsv: Path = typer.Option(None, help="Destination; defaults to <data-root>/cohort_division.tsv."),
) -> None:
    """Write `cohort_division.tsv` for one finalized cohort.

    Parameters
    ----------
    data_root : pathlib.Path
        Cohort figure-data directory.
    out_tsv : pathlib.Path | None
        Destination table. Defaults to `cohort_division.tsv` beside the origins.
    """
    origins = pd.read_csv(
        data_root / "personal_origins" / "peptide_origins.tsv", sep="\t", usecols=["origin", "sharing"]
    )
    table = cohort_division(origins)
    destination = out_tsv or data_root / "cohort_division.tsv"
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite {destination}")
    table.to_csv(destination, sep="\t", index=False)
    logger.info("Wrote {} ({:,} peptides across {} strata)", destination, int(table["peptides"].sum()), len(table))


if __name__ == "__main__":
    app()
