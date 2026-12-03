"""Prepare peptide-level counts from the configured complete DIA reports.

A peptide is AlphaNovo-only when every accepted observation of it lies outside the reference and
contaminant proteins. It is reference-form-only when every accepted observation is a reference
form outside the reference digestion: the reference explains its sequence, but only the forms
``extend_fasta`` read predictions as put it in the library.
"""

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import typer

from alphanovo.utils.dia_report import DIAReportPolicy, read_accepted_report
from experiments.plasma.dia_search.shuffled_entrapment import read_library_reference_forms
from experiments.plasma.protein_origins import classify_biological_protein_ids, split_entrapment_observations
from experiments.plasma.provenance.provenance_common import load_config
from scripts.dia_search.peptide_inputs import library_keys, report_library_keys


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
    outside_digest: set[str],
) -> tuple[dict[str, int], pd.DataFrame]:
    raw_hits = pq.read_metadata(report).num_rows
    accepted, _ = split_entrapment_observations(
        read_accepted_report(report, policy, ["Protein.Ids", "Stripped.Sequence", "Modified.Sequence"])
    )
    is_alpha_novo = _alpha_novo_only(accepted["Protein.Ids"])
    peptides = (
        pd.DataFrame(
            {
                "alpha_novo_only": is_alpha_novo,
                "reference_form_only": report_library_keys(accepted["Modified.Sequence"]).isin(outside_digest),
            }
        )
        .groupby(accepted["Stripped.Sequence"], sort=True)
        .all()
    )
    total = len(peptides)
    alpha_novo_only = int(peptides["alpha_novo_only"].sum())
    reference_form_only = int(peptides["reference_form_only"].sum())
    accepted_alpha_novo_hits = int(is_alpha_novo.sum())
    result = {
        "reference_or_shared": total - alpha_novo_only - reference_form_only,
        "reference_form_only": reference_form_only,
        "alpha_novo_only": alpha_novo_only,
        "total": total,
        "raw_report_hits": int(raw_hits),
        "raw_accepted_hits": len(accepted),
        "accepted_reference_or_shared_hits": len(accepted) - accepted_alpha_novo_hits,
        "accepted_alpha_novo_only_hits": accepted_alpha_novo_hits,
        "accepted_empty_assignment_hits": int(accepted["Protein.Ids"].fillna("").str.fullmatch(r"[\s;]*").sum()),
    }
    if (peptides["alpha_novo_only"] & peptides["reference_form_only"]).any():
        raise ValueError(f"{report} has peptides that are both AlphaNovo-only and reference-form-only")
    return result, peptides


def run(config: dict) -> None:
    """Count accepted observations and distinct literal peptides in the two search reports."""
    policy = DIAReportPolicy(**config["acceptance_policy"])
    forms = read_library_reference_forms(Path(config["projection"]["library_reference_forms"]))
    outside_digest = set(library_keys(forms.loc[~forms["in_digest"]]))
    reference, _ = _count_report(Path(config["workflow"]["reference_report"]), policy, outside_digest)
    extended, assignments = _count_report(Path(config["projection"]["report_path"]), policy, outside_digest)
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
    assignments.rename_axis("peptide").to_csv(output / "peptide_search_assignments.tsv", sep="\t")


def main(config_path: Path = typer.Option(Path("experiments/plasma/analysis.yaml"))) -> None:
    """Write the reference and extended search counts for Figure 4."""
    run(load_config(config_path))


if __name__ == "__main__":
    typer.run(main)
