"""Prepare peptide-level counts from the configured complete DIA reports."""

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import typer

from alphanovo.utils.dia_report import (
    DIAReportPolicy,
    accepted_biological_observations,
    classify_biological_protein_ids,
)


def _load_accepted_identifications(report_path: Path, policy: DIAReportPolicy) -> pd.DataFrame:
    """Filter complete-report observations before any literal-peptide collapse.

    Disabled confidence columns are not loaded. Run and precursor identities are
    retained when present; repeated observations are never deduplicated here.
    """
    schema = pq.read_schema(report_path)
    columns = ["Stripped.Sequence", "Protein.Ids", *policy.enabled_thresholds]
    missing = set(columns) - set(schema.names)
    if missing:
        raise ValueError(f"DIA report lacks required columns {sorted(missing)}: {report_path}")
    columns.extend(name for name in ("Run", "Precursor.Id", "Decoy") if name in schema.names)
    accepted = accepted_biological_observations(pq.read_table(report_path, columns=columns).to_pandas(), policy)
    if accepted["Stripped.Sequence"].isna().any() or accepted["Stripped.Sequence"].eq("").any():
        raise ValueError(f"Accepted DIA report contains missing literal peptide identities: {report_path}")
    return accepted


def _alpha_novo_only(protein_ids: pd.Series) -> pd.Series:
    """Identify biological rows without an explicit reference or contaminant identifier."""
    filled = protein_ids.fillna("")
    assignments = {}
    for value in filled.unique():
        ids = classify_biological_protein_ids(value)
        assignments[value] = not (ids.reference or ids.contaminants)
    return filled.map(assignments).astype(bool)


def _canonical_inputs(cascade_manifest: Path) -> tuple[DIAReportPolicy, set[str]]:
    cascade = json.loads(cascade_manifest.read_text())
    policy = DIAReportPolicy(**cascade["acceptance_policy"])
    if policy.enabled_thresholds != {"Q.Value": 0.01, "PEP": 0.01} or policy.min_peptide_length != 9:
        raise ValueError("Require canonical Q.Value/PEP <=0.01, length >=9, and disabled Global/Lib filters")
    universe = pd.read_csv(
        cascade_manifest.parent / "peptide_provenance.tsv",
        sep="\t",
        usecols=["workflow", "peptide"],
        dtype=str,
        keep_default_na=False,
    )
    if (
        not universe.workflow.eq("uniprot").all()
        or universe.peptide.eq("").any()
        or universe.peptide.duplicated().any()
    ):
        raise ValueError("Require one canonical UniProt assignment per literal peptide")
    return policy, set(universe.peptide)


def _count_report(
    report: Path,
    policy: DIAReportPolicy,
) -> tuple[dict[str, int], pd.Series]:
    raw_hits = pq.read_metadata(report).num_rows
    accepted = _load_accepted_identifications(report, policy)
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


def prepare(
    reference_report: Path,
    extended_report: Path,
    project: str,
    output_dir: Path,
    cascade_manifest: Path,
) -> pd.DataFrame:
    """Count accepted literal peptides in the configured UniProt search pair.

    Parameters
    ----------
    reference_report, extended_report : pathlib.Path
        Complete DIA-NN reports for the reference and expanded searches.
    project : str
        DIA project recorded in the output counts.
    output_dir : pathlib.Path
        Destination outside the source report directories.
    cascade_manifest : pathlib.Path
        Canonical acceptance policy and extended-search peptide universe.

    Returns
    -------
    pandas.DataFrame
        Reference and expanded search counts with observations and literal peptides
        retained as separate counting units.
    """
    if not project or project in (".", "..") or Path(project).name != project:
        raise ValueError("Project must be one explicit directory component")
    reference_report = reference_report.resolve(strict=True)
    extended_report = extended_report.resolve(strict=True)
    if reference_report == extended_report:
        raise ValueError("Reference and extended reports must be distinct")
    output = output_dir.resolve()
    cascade_manifest = cascade_manifest.resolve(strict=True)
    if "pool-mann-projects" in output.parts or any(
        output.is_relative_to(report.parent) for report in (reference_report, extended_report)
    ):
        raise ValueError("Write search-yield outputs outside the source report directories")
    policy, universe = _canonical_inputs(cascade_manifest)
    reference_counts, _ = _count_report(reference_report, policy)
    extended_counts, assignments = _count_report(extended_report, policy)
    if set(assignments.index) != universe:
        raise ValueError("Accepted extended-report literal peptides differ from the canonical universe")
    records, report_records = [], []
    for search_space, report, counts in (
        ("Reference", reference_report, reference_counts),
        ("+ AlphaNovo", extended_report, extended_counts),
    ):
        records.append(
            {
                "workflow": "uniprot",
                "reference_space": "UniProt",
                "search_space": search_space,
                "dia_project": project,
                "metric": "unique_peptide_sequences",
                **counts,
            }
        )
        report_records.append({"search_space": search_space, "path": str(report), **counts})
    frame = pd.DataFrame.from_records(records)
    output.mkdir(parents=True, exist_ok=True)
    assignments.rename_axis("peptide").rename("alpha_novo_only").reset_index().assign(workflow="uniprot").to_csv(
        output / "peptide_search_assignments.tsv", sep="\t", index=False
    )
    table_path = output / "search_yield_counts.tsv"
    frame.to_csv(table_path, sep="\t", index=False)
    manifest = {
        "kind": "canonical_fig4_search_yield",
        "project": project,
        "cascade_dir": str(cascade_manifest.parent),
        "acceptance_policy": policy.to_dict(),
        "canonical_peptide_count": len(universe),
        "definition": {
            "metric": "unique_peptide_sequences",
            "filters": [[column, "<=", maximum] for column, maximum in policy.enabled_thresholds.items()],
            "decoy_filter": "Decoy == 0 when the column is present; malformed values rejected",
            "peptide_identity": "Literal DIA-NN Stripped.Sequence; modifications and repeat detections share that identity",
            "length_filter": f"Literal Stripped.Sequence length >= {policy.min_peptide_length}",
            "sequence_normalization": "None; no I/L collapse",
            "alpha_novo_only": "No accepted occurrence has a reference/contaminant ID; empty IDs count as de novo",
            "reference_or_shared": "Any accepted reference/contaminant assignment wins across occurrences of a peptide",
            "assignment": "Trim semicolon-delimited Protein.Ids; case-insensitive AlphaNovo marker; CRAP/CONT_ are contaminants",
            "reference_compatibility": "Postsearch compatibility is not a search-report assignment and is not used",
            "scope": "One requested DIA project, explicitly configured complete UniProt reference and extended reports",
            "denominators": "raw_report_hits before filtering; raw_accepted_hits after filtering; total unique literal peptides",
        },
        "reports": report_records,
    }
    (output / "search_yield_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return frame


def main(
    reference_report: Path = typer.Option(..., exists=True, dir_okay=False),
    extended_report: Path = typer.Option(..., exists=True, dir_okay=False),
    project: str = typer.Option(...),
    cascade_manifest: Path = typer.Option(..., exists=True, dir_okay=False),
    output_dir: Path = typer.Option(Path("output/fig4_canonical_rebuild/search_yield")),
) -> None:
    """Write canonical-policy search-yield counts and input paths."""
    print(prepare(reference_report, extended_report, project, output_dir, cascade_manifest).to_string(index=False))


if __name__ == "__main__":
    typer.run(main)
