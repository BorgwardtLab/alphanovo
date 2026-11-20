"""Test whether framework-supported IG observations have lower PEP than direct IG observations.

The input is the accepted DIA observations behind Figure 4d, each with its PEP and provenance.
A one-sided Mann-Whitney U test asks whether PEP is lower for IGs with framework sequence
support (``inferred_airr``) than for direct IG identifications (``airr``). The same peptide is
observed in several runs, so the test is repeated on one median PEP per peptide. The
rank-biserial correlation gives the effect size: the probability that a framework-supported
value is the lower of a random pair, minus the probability that it is the higher one.

Run from the repository root::

    uv run python -m experiments.plasma.figures.compare_pep_distributions
"""

from pathlib import Path

import pandas as pd
import typer
from loguru import logger
from scipy.stats import mannwhitneyu

from experiments.plasma.provenance.provenance_common import load_config


def compare_pep_distributions(hits: pd.DataFrame) -> pd.DataFrame:
    """Test for lower PEP among framework-supported than direct IG hits, per observation and per peptide.

    Parameters
    ----------
    hits : pandas.DataFrame
        Accepted observations with ``peptide``, ``provenance`` and ``PEP``.

    Returns
    -------
    pandas.DataFrame
        For each level, the group sizes and median PEPs, the Mann-Whitney U statistic of the
        framework-supported group, the one-sided P value and the rank-biserial correlation.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.plasma.figures.compare_pep_distributions import compare_pep_distributions
    >>> hits = pd.DataFrame(
    ...     {
    ...         "peptide": ["A", "B", "C", "D", "E", "F"],
    ...         "provenance": ["inferred_airr"] * 3 + ["airr"] * 3,
    ...         "PEP": [0.001, 0.002, 0.003, 0.004, 0.005, 0.006],
    ...     }
    ... )
    >>> compare_pep_distributions(hits)[["level", "u", "rank_biserial"]].to_dict("records")
    [{'level': 'observation', 'u': 0.0, 'rank_biserial': 1.0}, {'level': 'peptide', 'u': 0.0, 'rank_biserial': 1.0}]
    """
    peptides = hits.groupby(["provenance", "peptide"], as_index=False)["PEP"].median()
    rows = []
    for level, frame in (("observation", hits), ("peptide", peptides)):
        framework = frame.loc[frame.provenance.eq("inferred_airr"), "PEP"]
        direct = frame.loc[frame.provenance.eq("airr"), "PEP"]
        result = mannwhitneyu(framework, direct, alternative="less")
        pairs = len(framework) * len(direct)
        rows.append(
            {
                "level": level,
                "framework_n": len(framework),
                "direct_n": len(direct),
                "framework_median_pep": framework.median(),
                "direct_median_pep": direct.median(),
                "u": float(result.statistic),
                "one_sided_p": float(result.pvalue),
                "rank_biserial": float(1 - 2 * result.statistic / pairs),
            }
        )
    return pd.DataFrame(rows)


def main(config_path: Path = typer.Option(Path("experiments/plasma/analysis.yaml"))) -> None:
    """Write the PEP comparison of Figure 4d's accepted hits beside the rendered figure."""
    settings = load_config(config_path, "figure4_layout")
    hits = pd.read_csv(
        Path(settings["pep_distribution_dir"]) / "accepted_hits.tsv.gz",
        sep="\t",
        usecols=["peptide", "provenance", "PEP"],
        float_precision="round_trip",
    )
    results = compare_pep_distributions(hits)
    output = Path(settings["output_dir"]) / "pep_distribution_tests.tsv"
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, sep="\t", index=False)
    logger.info("Wrote {}:\n{}", output, results.to_string(index=False))


if __name__ == "__main__":
    typer.run(main)
