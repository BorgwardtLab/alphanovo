"""Count peptide identifications and empirical-library omissions in the plasma BCR comparison.

For each database search, filter the first and final DIA-NN reports at the observed
run/precursor level. Compare distinct first-pass peptide sequences with the target
sequences in the empirical library used for pass two. Library membership uses the
precursor decoy indicator, independently of fragment flags.

Run from the repository root::

    uv run python -m experiments.plasma.dia_search.pooled_bcr_comparison \
        --reference REF_SEARCH --bcr-relaxed BCR_SEARCH --bcr-disabled BCR_NO_PROT_INF \
        --output output/plasma/bcr_comparison.tsv
"""

import re
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from alphanovo.utils.dia_report import DIAReportPolicy, read_accepted_report
from alphanovo.utils.io import write_tsv_atomic
from experiments.plasma.provenance.provenance_common import load_config


def search_counts(directory: Path, policy: DIAReportPolicy) -> dict[str, int]:
    """Count accepted peptide sequences, final observations and first-pass omissions.

    Parameters
    ----------
    directory : pathlib.Path
        DIA-NN search directory containing the first-pass and final reports,
        empirical library and search log.
    policy : DIAReportPolicy
        Thresholds applied to both reports.

    Returns
    -------
    dict[str, int]
        Counts using literal unmodified peptides pooled across all acquisitions.
    """
    first = set(
        read_accepted_report(directory / "report-first-pass.parquet", policy, ["Stripped.Sequence"])[
            "Stripped.Sequence"
        ]
    )
    final = read_accepted_report(directory / "report.parquet", policy, ["Stripped.Sequence"])["Stripped.Sequence"]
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
    config_path: Path = Path("experiments/plasma/analysis.yaml"),
) -> None:
    """Write the plasma reference and pooled BCR search comparisons as a TSV.

    Parameters
    ----------
    reference, bcr_relaxed, bcr_disabled : pathlib.Path
        The reference search, pooled BCR search with relaxed protein inference,
        and pooled BCR search with protein inference disabled.
    output : pathlib.Path
        Destination for the comparison table.
    config_path : Path
        Analysis configuration supplying the acceptance policy.
    """
    searches = {"uniprot_relaxed": reference, "bcr_relaxed": bcr_relaxed, "bcr_no_prot_inf": bcr_disabled}
    policy = DIAReportPolicy(**load_config(config_path, "acceptance_policy"))
    counts = pd.DataFrame([{"search": label, **search_counts(path, policy)} for label, path in searches.items()])
    write_tsv_atomic(counts, output)


if __name__ == "__main__":
    typer.run(main)
