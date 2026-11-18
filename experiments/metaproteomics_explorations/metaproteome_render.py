"""Render Figure 5 and its consolidated supplement from completed scientific tables."""

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from alphanovo.utils.figures.figure import apply_panel_style
from alphanovo.utils.io import json2dict
from experiments.metaproteomics_explorations import metaproteome_plotting as plotting
from experiments.metaproteomics_explorations import metaproteome_taxonomy as taxonomy
from experiments.metaproteomics_explorations import metaproteome_validation_plotting as validation
from experiments.metaproteomics_explorations.metaproteome_composition import genus_psm_braycurtis
from experiments.metaproteomics_explorations.metaproteome_taxonomy_wheel import build_taxonomy_tree

LAYOUT = json2dict(Path(__file__).with_name("metaproteome_layout.json"))


def render_main(root: Path, output: Path) -> None:
    """Render the lettered main figure and its composition tables.

    Parameters
    ----------
    root : Path
        Figure 5 run root holding the inputs, reporting and taxonomy stages.
    output : Path
        Destination for the main figure.
    """
    summary = root / "reporting" / "summary"
    lca = pd.read_parquet(root / "taxonomy" / "data" / "fig5_peptide_lca.parquet")
    micro = lca.loc[lca["status"].eq("complete_hit")]
    foods = _food_display(pd.read_csv(root / "taxonomy" / "data" / "food_counts.csv"), LAYOUT["food_named"])
    cohort = pd.read_csv(root / "inputs" / "cohort.csv", usecols=["sample", "group", "injection"])
    injections = cohort.set_index("sample").injection
    folds = {
        fold: sorted(int(injections[sample]) for sample in split["heldout"])
        for fold, split in json2dict(root / "inputs" / "COMPLETE.json")["folds"].items()
    }
    pairs, coverage = genus_psm_braycurtis(summary / "pooled_observations.parquet", lca, cohort[["sample", "group"]])
    output.mkdir(parents=True)
    plotting.render(
        output,
        json2dict(summary / "pooled_endpoints.json"),
        json2dict(summary / "reinjection_yields.json"),
        folds,
        pairs,
        plotting.rank_assignments(micro),
        len(micro),
        foods,
        build_taxonomy_tree(micro),
        LAYOUT["main"],
    )
    pairs.to_csv(output / "genus_braycurtis_pairs.csv", index=False, float_format="%.17g")
    coverage.to_csv(output / "genus_psm_coverage.csv", index=False, float_format="%.17g")


def render_validation(root: Path, output: Path) -> None:
    """Draw the consolidated supplement from held-out recovery, clustering and taxonomy evidence.

    Parameters
    ----------
    root : Path
        Figure 5 run root holding the inputs, taxonomy and validation stages.
    output : Path
        Destination for the supplement and the tables it draws.
    """
    lca = pd.read_parquet(root / "taxonomy" / "data" / "fig5_peptide_lca.parquet")
    per_fold = root / "validation" / "reinjection" / "per_fold.csv"
    population_flow = root / "validation" / "pooled" / "summary" / "population_flow.csv"
    example_data = root / "validation" / "pooled" / "summary" / "example_data.json"
    source_counts = taxonomy.source_counts(lca)
    mapping_counts = taxonomy.mapping_summary(lca)
    data = output / "data"
    data.mkdir(parents=True)
    shutil.copyfile(per_fold, data / "per_fold.csv")
    shutil.copyfile(population_flow, data / "population_flow.csv")
    shutil.copyfile(example_data, data / "example_data.json")
    source_counts.to_csv(data / "source_assignments.csv", index=False)
    mapping_counts.to_csv(data / "mapping_coverage.csv", index=False)
    selected = json2dict(example_data)
    example, pair = selected["example"], selected["pairs"]
    start, end = int(selected["loci"]["alignment_start0"]), int(selected["loci"]["alignment_end0"])
    alignment = {
        "accepted_sequence": example["source_sequence"],
        "member_sequence": pair["member_alignment"][start:end],
        "representative_sequence": pair["representative_alignment"][start:end],
    }
    validation.render(
        output / "artwork",
        validation.recovery_rows(pd.read_csv(per_fold)),
        example,
        alignment,
        validation.clustering_values(pd.read_csv(population_flow)),
        validation.attribution_rows(source_counts),
        validation.mapping_rows(mapping_counts),
        len(lca),
        LAYOUT["supplement"],
    )


def render(root: Path, output: Path) -> None:
    """Render the main figure and the supplement into ``output/main`` and ``output/supplement``.

    Parameters
    ----------
    root : Path
        Figure 5 run root.
    output : Path
        Artwork directory.
    """
    plt.switch_backend("Agg")
    apply_panel_style()
    render_main(root, output / "main")
    render_validation(root, output / "supplement")


def _food_display(rows: pd.DataFrame, named: dict[str, list[list]]) -> list[dict]:
    """Count appended peptides for the reviewed named food species.

    Parameters
    ----------
    rows : pandas.DataFrame
        Counts for the FoodOn-associated species catalogue, one row per species.
    named : dict of str to list
        Displayed ``[food_name, species_taxid]`` pairs of each food group.

    Returns
    -------
    list of dict
        Food group, name, species and appended-peptide count of each displayed species.
    """
    counts = rows.set_index("species_taxid")["appended_peptides"]
    return [
        {"food_group": group, "food_name": name, "species_taxid": taxid, "appended_peptides": int(counts[taxid])}
        for group, species in named.items()
        for name, taxid in species
    ]
