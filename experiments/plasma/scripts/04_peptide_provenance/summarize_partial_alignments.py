"""Count partially aligned plasma peptides by source and terminal coverage.

The cascade records one source assignment per peptide. MMseqs2 aligns complete
original predictions, and several predictions may represent the same peptide.
Map accepted NCBI hits back to their peptides, retain the longest alignment for
each peptide and count those missing one residue at either end of the query.
If equally long alignments exist, a peptide qualifies if any covers that span.

Run from the repository root with the completed cascade's MMseqs stage and the
accepted hits from its native search::

    uv run python -m experiments.plasma.scripts.04_peptide_provenance.summarize_partial_alignments \\
        output/plasma/analysis/cascade/mmseqs \\
        path/to/accepted_hits.tsv.gz output/plasma/partial_alignments.tsv
"""

from pathlib import Path

import pandas as pd
import typer


def summarize(stage_dir: Path, accepted_hits: Path, output: Path) -> None:
    """Write the number of peptides in each partial-alignment source category.

    Parameters
    ----------
    stage_dir : pathlib.Path
        MMseqs stage holding peptide memberships and query-to-peptide mappings.
    accepted_hits : pathlib.Path
        Filtered ungapped hits for the search recorded by the stage.
    output : pathlib.Path
        Destination TSV. Terminal coverage is counted for NCBI assignments.
    """
    memberships = pd.read_csv(stage_dir / "memberships.tsv", sep="\t", usecols=["peptide", "provenance"])
    queries = pd.read_csv(stage_dir / "queries/query_map.tsv", sep="\t", usecols=["query_id", "peptide"])
    hits = pd.read_csv(accepted_hits, sep="\t", usecols=["query", "target", "alnlen", "qlen", "qstart", "qend"])
    spans = hits.loc[hits.target.str.startswith("ncbi|")].drop(columns="target").drop_duplicates()
    spans = spans.merge(queries, left_on="query", right_on="query_id")
    longest = spans.loc[spans.alnlen.eq(spans.groupby("peptide").alnlen.transform("max"))]
    terminal = (longest.qstart.eq(2) & longest.qend.eq(longest.qlen)) | (
        longest.qstart.eq(1) & longest.qend.eq(longest.qlen - 1)
    )
    assignments = memberships.assign(
        one_terminal_residue_missing=memberships.peptide.isin(longest.loc[terminal, "peptide"])
    )
    counts = assignments.groupby("provenance").agg(
        peptides=("peptide", "size"), one_terminal_residue_missing=("one_terminal_residue_missing", "sum")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(output, sep="\t")


if __name__ == "__main__":
    typer.run(summarize)
