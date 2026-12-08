"""Render Figure 5, its consolidated supplement and the standalone taxonomy wheel from completed tables."""

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from alphanovo.utils.figures.figure import apply_panel_style
from alphanovo.utils.io import json2dict
from experiments.metaproteomics_explorations import metaproteome_plotting as plotting
from experiments.metaproteomics_explorations import metaproteome_taxonomy as taxonomy
from experiments.metaproteomics_explorations import metaproteome_taxonomy_wheel as taxonomy_wheel
from experiments.metaproteomics_explorations import metaproteome_validation_plotting as validation
from experiments.metaproteomics_explorations.metaproteome_composition import genus_psm_braycurtis

LAYOUT = json2dict(Path(__file__).with_name("metaproteome_layout.json"))


def render_main(root: Path, output: Path) -> None:
    """Render the lettered main figure and save its composition table.

    Panel a pairs reference reproducibility and AlphaNovo yield for each held-out fold.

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
    pairs = genus_psm_braycurtis(summary / "pooled_observations.parquet", lca, cohort[["sample", "group"]])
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
        LAYOUT["main"],
    )
    pairs.to_csv(output / "genus_braycurtis_pairs.csv", index=False, float_format="%.17g")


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
    example = selected["example"]
    alignment = {"accepted_sequence": example["source_sequence"], **selected["alignment"]}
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


def render_taxonomy_wheel(root: Path, output: Path) -> None:
    """Draw the supplementary wheel from peptides with completed UniRef100 hits.

    Parameters
    ----------
    root : Path
        Figure 5 run root holding the taxonomy stage.
    output : Path
        Destination for the standalone wheel.
    """
    lca = pd.read_parquet(root / "taxonomy" / "data" / "fig5_peptide_lca.parquet")
    tree = taxonomy_wheel.build_taxonomy_tree(lca.loc[lca["status"].eq("complete_hit")])
    taxonomy_wheel.render(output, tree, LAYOUT["taxonomy_wheel"])


def render(root: Path, output: Path) -> None:
    """Render the main figure, consolidated supplement and taxonomy wheel in their artwork directories.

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
    render_taxonomy_wheel(root, output / "taxonomy_wheel")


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
