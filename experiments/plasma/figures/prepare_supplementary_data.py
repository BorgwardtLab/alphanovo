"""Prepare Supplementary Data 1 for the plasma cohort.

Figure 4 preparation supplies peptide assignments and distinct peptide-framework
associations. The complete repertoire matches add evidence for each donor,
including peptides detected only in another donor's plasma. The dedicated
framework-null and entrapment stages supply the search controls. The adjacent
data summary records source multiplicities quoted in the supplementary text.
"""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import typer

from experiments.plasma.provenance import airr_inputs
from experiments.plasma.provenance.provenance_common import load_config


def main(
    config_path: Path = typer.Option(..., exists=True, dir_okay=False),
    figure_data_dir: Path = typer.Option(..., exists=True, file_okay=False),
    output_dir: Path = typer.Option(..., file_okay=False),
) -> None:
    """Export the seven plasma data tables and their source multiplicity summary.

    Parameters
    ----------
    config_path : Path
        Figure preparation paths and the completed framework and entrapment data.
    figure_data_dir : Path
        Tables written by ``prepare_figure_data``.
    output_dir : Path
        New directory for Supplementary Data 1.
    """
    run(load_config(config_path), figure_data_dir, output_dir)


def run(config: dict, figure_dir: Path, output_dir: Path) -> None:
    """Export the supplementary tables and manuscript source multiplicities."""
    if output_dir.exists():
        raise typer.BadParameter("Supplementary data directory must not already exist", param_hint="--output-dir")
    figure = config["figure4"]
    data = config["supplementary_data"]
    supplement = figure_dir / "supplementary"
    matching = Path(figure["ig_input_dir"])
    copies = _read_tsv(supplement / "inferred_peptide_framework_copy_counts.tsv")
    frameworks = _read_tsv(supplement / "inferred_framework_sequence_distribution.tsv").drop(columns="match_groups")
    associations = _read_tsv(supplement / "peptide_framework_associations.tsv")
    # Framework matching names regions FR1-FR4; the supplementary tables use the manuscript's FWR.
    for table in (frameworks, associations):
        table["framework_region"] = table.framework_region.str.replace("FR", "FWR", regex=False)
    peptides = (
        _read_tsv(figure_dir / "peptide_evidence.tsv")[["peptide", "provenance"]]
        .merge(
            copies[
                [
                    "peptide",
                    "framework_support",
                    "distinct_framework_copy_records",
                    "distinct_literal_framework_sequences",
                ]
            ],
            on="peptide",
            how="left",
            validate="one_to_one",
        )
        .rename(
            columns={
                "distinct_framework_copy_records": "distinct_framework_records",
                "distinct_literal_framework_sequences": "distinct_framework_sequences",
            }
        )
    )
    observations = _read_tsv(matching / "observations.tsv")
    support = _read_tsv(matching / "airr_support.tsv")
    direct = support.loc[support.evidence.eq("direct")].rename(columns={"airr_donor": "donor"})
    donor_evidence = _donor_evidence(observations, direct)
    entrapment = _pooled_entrapment(Path(data["entrapment_counts"]), set(observations.plasma_donor))
    summary = _data_summary(peptides, frameworks, direct, Path(figure["cascade_dir"]) / "ncbi/matches.tsv")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        destination = Path(temporary) / output_dir.name
        destination.mkdir()
        for name, table in (
            ("peptide_results", peptides),
            ("framework_sequences", frameworks),
            ("peptide_framework_associations", associations),
            ("donor_evidence", donor_evidence),
            ("plasma_entrapment_counts", entrapment),
        ):
            table.to_csv(destination / f"{name}.tsv", sep="\t", index=False)
        for name in ("framework_match_rates", "framework_library_by_donor"):
            shutil.copyfile(data[name], destination / f"{name}.tsv")
        (destination / "data_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        destination.rename(output_dir)


def _read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", keep_default_na=False)


def _donor_evidence(observations: pd.DataFrame, direct: pd.DataFrame) -> pd.DataFrame:
    keys = ["peptide", "donor"]
    columns = ["match_methods", "supporting_reads", "candidate_targets"]
    donors = observations.rename(columns={"plasma_donor": "donor"})[keys].assign(detected_in_plasma=True)
    for field in ("sequence_aa", "sequence_alignment_aa"):
        evidence = direct.loc[direct.sequence_field.eq(field), [*keys, *columns]]
        evidence = evidence.rename(columns={column: f"{field}_{column}" for column in columns})
        donors = donors.merge(evidence, on=keys, how="outer", validate="one_to_one")
    donors["detected_in_plasma"] = donors.detected_in_plasma.notna()
    return donors.sort_values(keys)


def _pooled_entrapment(path: Path, plasma_donors: set[str]) -> pd.DataFrame:
    counts = _read_tsv(path)
    counts = counts.loc[counts.panel.eq("alphanovo")]
    donors = set(counts.loc[counts.scope.eq("run"), "Run"].map(airr_inputs.donor_from_run))
    if donors != plasma_donors:
        raise ValueError(f"Entrapment runs and plasma observations differ by donor: {sorted(donors ^ plasma_donors)}")
    (pooled,) = counts.loc[counts.scope.eq("pooled")].itertuples(index=False)
    return pd.DataFrame(
        [
            {
                "plasma_donors": len(donors),
                "eligible_target_control_pairs": int(pooled.database_targets),
                "distinct_target_peptides_observed": int(pooled.N_T),
                "distinct_shuffled_entrapment_peptides_observed": int(pooled.N_E),
            }
        ]
    )


def _data_summary(
    peptides: pd.DataFrame, frameworks: pd.DataFrame, direct: pd.DataFrame, ncbi_matches_path: Path
) -> dict:
    # Each donor and repertoire field has its own FASTA. candidate_targets
    # counts distinct matched records in that FASTA, independently of read copies.
    assigned = peptides.loc[peptides.provenance.eq("airr"), "peptide"]
    airr = direct.loc[direct.peptide.isin(assigned)].groupby("peptide").candidate_targets.sum()
    record_keys = ["peptide", "source_fasta", "accession", "sequence_id"]
    ncbi = pd.read_csv(ncbi_matches_path, sep="\t", usecols=record_keys, keep_default_na=False)
    ncbi = ncbi.loc[ncbi.peptide.isin(peptides.loc[peptides.provenance.isin(("ncbi_ig", "ncbi_other")), "peptide"])]
    source_counts = {"airr": airr, "ncbi": ncbi.drop_duplicates().groupby("peptide").size()}
    copies = peptides.distinct_framework_records.dropna()
    return {
        "source_multiplicity": {
            stage: {"total": len(counts), "single": int(counts.eq(1).sum()), "multiple": int(counts.gt(1).sum())}
            for stage, counts in source_counts.items()
        },
        "framework_records": len(frameworks),
        "framework_associations": int(frameworks.distinct_peptides.sum()),
        "framework_multiple": int(copies.gt(1).sum()),
        "framework_min": int(copies.min()),
        "framework_max": int(copies.max()),
        "direct_repertoire_peptides": direct.peptide.nunique(),
        "direct_repertoire_pairs": len(direct[["peptide", "donor"]].drop_duplicates()),
    }


if __name__ == "__main__":
    typer.run(main)
