"""Count peptide identifications and empirical-library omissions in the plasma BCR comparison.

For each database search, filter the first and final DIA-NN reports at the observed
run/precursor level. Compare distinct first-pass peptide sequences with the target
sequences in the empirical library used for pass two. Library membership uses the
precursor decoy indicator, independently of fragment flags.

Run from the repository root::

    uv run python -m experiments.plasma.scripts.02_dia_search.pooled_bcr_comparison \
        --reference REF_SEARCH --bcr-relaxed BCR_SEARCH --bcr-disabled BCR_NO_PROT_INF \
        --output output/plasma/bcr_comparison.tsv
"""

import re
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from alphanovo.utils.dia_report import DIAReportPolicy, filter_accepted_report

POLICY = DIAReportPolicy(global_q_value_max=None, pep_value_max=0.01, min_peptide_length=9)


def _accepted_sequences(path: Path) -> pd.Series:
    columns = ["Stripped.Sequence", "Q.Value", "PEP", "Decoy"]
    report = pd.read_parquet(path, columns=columns)
    return filter_accepted_report(report, POLICY)["Stripped.Sequence"]


def search_counts(directory: Path) -> dict[str, int]:
    """Count accepted peptide sequences, final observations and first-pass omissions.

    Parameters
    ----------
    directory : pathlib.Path
        DIA-NN search directory containing the first-pass and final reports,
        empirical library and search log.

    Returns
    -------
    dict[str, int]
        Counts using literal unmodified peptides pooled across all acquisitions.
    """
    first = set(_accepted_sequences(directory / "report-first-pass.parquet"))
    final = _accepted_sequences(directory / "report.parquet")
    library = pd.read_parquet(directory / "report_lib.parquet", columns=["Decoy", "Stripped.Sequence"])
    retained = set(library.loc[library["Decoy"].eq(0), "Stripped.Sequence"])
    log = (directory / "report.log.txt").read_text()
    loaded = re.search(r"Spectral library loaded: .*? and (\d+) precursors", log)
    if loaded is None:
        raise ValueError(f"No predicted precursor count in {directory / 'report.log.txt'}")
    return {
        "predicted_precursors_loaded": int(loaded[1]),
        "first_pass_accepted_peptides": len(first),
        "first_pass_accepted_peptides_omitted": len(first - retained),
        "final_accepted_peptides": final.nunique(),
        "final_accepted_observations": len(final),
    }


def main(
    reference: Annotated[Path, typer.Option()],
    bcr_relaxed: Annotated[Path, typer.Option()],
    bcr_disabled: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
) -> None:
    """Write the plasma reference and pooled BCR search comparisons as a TSV.

    Parameters
    ----------
    reference, bcr_relaxed, bcr_disabled : pathlib.Path
        The reference search, pooled BCR search with relaxed protein inference,
        and pooled BCR search with protein inference disabled.
    output : pathlib.Path
        Destination for the comparison table.
    """
    searches = {"uniprot_relaxed": reference, "bcr_relaxed": bcr_relaxed, "bcr_no_prot_inf": bcr_disabled}
    counts = pd.DataFrame([{"search": label, **search_counts(path)} for label, path in searches.items()])
    output.parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(output, sep="\t", index=False)


if __name__ == "__main__":
    typer.run(main)
