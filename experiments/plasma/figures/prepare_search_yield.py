"""Prepare peptide-level counts from the configured complete DIA reports."""

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import typer

from alphanovo.utils.dia_report import DIAReportPolicy, read_accepted_report
from experiments.plasma.protein_origins import classify_biological_protein_ids, split_entrapment_observations
from experiments.plasma.provenance.provenance_common import load_config


def _alpha_novo_only(protein_ids: pd.Series) -> pd.Series:
    """Identify biological rows without an explicit reference or contaminant identifier."""
    filled = protein_ids.fillna("")
    assignments = {}
    for value in filled.unique():
        ids = classify_biological_protein_ids(value)
        assignments[value] = not (ids.reference or ids.contaminants)
    return filled.map(assignments).astype(bool)


def _count_report(
    report: Path,
    policy: DIAReportPolicy,
) -> tuple[dict[str, int], pd.Series]:
    raw_hits = pq.read_metadata(report).num_rows
    accepted, _ = split_entrapment_observations(
        read_accepted_report(report, policy, ["Protein.Ids", "Stripped.Sequence"])
    )
    is_alpha_novo = _alpha_novo_only(accepted["Protein.Ids"])
    peptide_is_alpha_novo = is_alpha_novo.groupby(accepted["Stripped.Sequence"], sort=True).all()
    total, alpha_novo_only = int(peptide_is_alpha_novo.size), int(peptide_is_alpha_novo.sum())
    accepted_alpha_novo_hits = int(is_alpha_novo.sum())
    result = {
        "reference_or_shared": total - alpha_novo_only,
        "alpha_novo_only": alpha_novo_only,
        "total": total,
        "raw_report_hits": int(raw_hits),
        "raw_accepted_hits": len(accepted),
        "accepted_reference_or_shared_hits": len(accepted) - accepted_alpha_novo_hits,
        "accepted_alpha_novo_only_hits": accepted_alpha_novo_hits,
        "accepted_empty_assignment_hits": int(accepted["Protein.Ids"].fillna("").str.fullmatch(r"[\s;]*").sum()),
    }
    assert result["reference_or_shared"] + result["alpha_novo_only"] == total
    return result, peptide_is_alpha_novo


def run(config: dict) -> None:
    """Count accepted observations and distinct literal peptides in the two search reports."""
    policy = DIAReportPolicy(**config["acceptance_policy"])
    reference, _ = _count_report(Path(config["workflow"]["reference_report"]), policy)
    extended, assignments = _count_report(Path(config["projection"]["report_path"]), policy)
    counts = pd.DataFrame(
        [
            {
                "reference_space": "UniProt",
                "search_space": space,
                "dia_project": config["projection"]["project"],
                "metric": "unique_peptide_sequences",
                **values,
            }
            for space, values in (("Reference", reference), ("+ AlphaNovo", extended))
        ]
    )
    output = Path(config["figure_inputs_dir"]) / "search_yield"
    output.mkdir(parents=True, exist_ok=True)
    counts.to_csv(output / "search_yield_counts.tsv", sep="\t", index=False)
    assignments.rename_axis("peptide").rename("alpha_novo_only").to_csv(
        output / "peptide_search_assignments.tsv", sep="\t"
    )


def main(config_path: Path = typer.Option(Path("experiments/plasma/analysis.yaml"))) -> None:
    """Write the reference and extended search counts for Figure 4."""
    run(load_config(config_path))


if __name__ == "__main__":
    typer.run(main)
