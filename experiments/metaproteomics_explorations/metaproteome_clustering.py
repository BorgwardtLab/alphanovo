"""Explain additional peptides through UHGP protein clustering.

Accepted peptide-spectrum matches of both pooled searches are collected into
``population/``. Peptides credited only to appended AlphaNovo entries are
searched exactly in the UHGP-100 protein FASTA, and their presence in the
searched baseline is read from the taxonomy stage (``mapping/``).
UHGP-100 proteins that carry a peptide absent from the baseline are linked to
their UHGP-90 representatives through the membership TSVs (``linkage/``), the
two proteins are aligned (``alignments/``) and the peptide's location is
classified as a substitution, an indel or a missing terminus (``summary/``).

A peptide counts as an AlphaNovo addition only when no accepted match of the
expanded search credits it to a reference protein.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from alphanovo.utils.io import json2dict
from experiments.metaproteomics_explorations import uhgp_clustering_align as alignment
from experiments.metaproteomics_explorations import uhgp_clustering_links as linkage
from experiments.metaproteomics_explorations import uhgp_clustering_mapping as mapping
from experiments.metaproteomics_explorations import uhgp_clustering_report as report

SEARCH_LABELS = {"augmented": "AN+", "standard": "AN-"}
FLAGS = (
    "appended_assignment",
    "full_length_appended_literal",
    "full_length_appended_normalized",
    "appended_subsequence",
)
OBSERVATION_COLUMNS = [
    "observation_id",
    "search",
    "run",
    "scan",
    "charge",
    "spectrum",
    "norm",
    "sequence",
    "assigned_modifications",
    "calculated_mass",
    "observed_mass",
    "precursor_mz",
    "retention",
    *FLAGS,
    "protein_ids",
]
PEPTIDE_COLUMNS = [
    "norm",
    "accepted_an_minus",
    "accepted_an_plus",
    "an_plus_exclusive",
    *FLAGS,
    "accepted_psms_an_minus",
    "accepted_psms_an_plus",
    "literal_sequences",
]


def pooled_population(source: Path, candidates: pd.DataFrame, output: Path) -> None:
    """Write the accepted pooled observations and their distinct peptides.

    Parameters
    ----------
    source : Path
        Accepted target PSMs of both pooled searches, from the search report tables.
    candidates : pandas.DataFrame
        Appended AlphaNovo entries with ``protein_id`` and ``sequence``.
    output : Path
        Directory receiving ``observations.parquet`` and ``peptides.parquet``.
        A PSM is a full-length recovery when an appended entry it maps to equals
        its literal or I/L-normalized sequence, and a subsequence otherwise.
    """
    columns = [name for name in OBSERVATION_COLUMNS if name not in (*FLAGS, "norm")]
    rows = pd.read_parquet(source, columns=[*columns, "normalized_sequence", "appended_assignment"])
    rows = rows.rename(columns={"normalized_sequence": "norm"})
    rows["search"] = rows["search"].map(SEARCH_LABELS)
    rows["protein_ids"] = rows["protein_ids"].map(json.loads)
    appended = rows.loc[rows["appended_assignment"], ["sequence", "norm", "protein_ids"]].explode("protein_ids")
    parents = candidates.set_index("protein_id")["sequence"].loc[appended["protein_ids"]].to_numpy()
    literal = pd.Series(parents == appended["sequence"].to_numpy(), index=appended.index)
    normalized = pd.Series(parents == appended["norm"].to_numpy(), index=appended.index)
    rows["full_length_appended_literal"] = literal.groupby(level=0).any().reindex(rows.index, fill_value=False)
    rows["full_length_appended_normalized"] = normalized.groupby(level=0).any().reindex(rows.index, fill_value=False)
    rows["appended_subsequence"] = rows["appended_assignment"] & ~rows["full_length_appended_normalized"]
    rows[OBSERVATION_COLUMNS].to_parquet(output / "observations.parquet", index=False)
    plus = rows["search"].eq("AN+")
    grouped = rows.assign(
        plus=plus.astype(np.int64),
        minus=(~plus).astype(np.int64),
        plus_reference=plus & ~rows["appended_assignment"],
    ).groupby("norm", sort=True)
    peptides = grouped[list(FLAGS)].any()
    counts = grouped[["plus", "minus", "plus_reference"]].agg({"plus": "sum", "minus": "sum", "plus_reference": "any"})
    peptides["appended_assignment"] &= ~counts["plus_reference"]
    peptides["accepted_psms_an_minus"] = counts["minus"]
    peptides["accepted_psms_an_plus"] = counts["plus"]
    peptides["accepted_an_minus"] = counts["minus"] > 0
    peptides["accepted_an_plus"] = counts["plus"] > 0
    peptides["an_plus_exclusive"] = peptides["accepted_an_plus"] & ~peptides["accepted_an_minus"]
    peptides["literal_sequences"] = grouped["sequence"].agg(lambda values: sorted(set(values)))
    peptides.reset_index()[PEPTIDE_COLUMNS].to_parquet(output / "peptides.parquet", index=False)


def run(config: dict, inputs: dict, output: Path | None = None) -> Path:
    """Locate peptide sequences absent from the searched UHGP90 proteins.

    Parameters
    ----------
    config : dict
        Input paths, UHGP membership TSVs, worker settings and the supplement's example.
    inputs : dict
        Acquisition records linking each sample to its mzML file.
    output : Path, optional
        Destination; ``validation/pooled`` under the analysis directory by default.

    Returns
    -------
    Path
        Directory containing peptide matches, clustering evidence and the example.
    """
    run_root = Path(config["paths"]["output_dir"])
    root = run_root / "validation/pooled" if output is None else output
    workers = config["workflow"]["stages"]["validation"]["cpus_per_task"]
    prepared = json2dict(run_root / "PREPARED.json")
    candidates = pd.read_parquet(prepared["candidate_populations"]["pooled"]["retention"])
    (root / "population").mkdir(parents=True)
    pooled_population(run_root / "reporting/summary/pooled_observations.parquet", candidates, root / "population")
    mapping.run(
        root=root, taxonomy=run_root / "taxonomy", uhgp100=Path(config["references"]["uhgp100"]), workers=workers
    )
    linkage.extract_links(
        hits=root / "mapping/uhgp100_hits.parquet",
        eligible=root / "mapping/eligible.parquet",
        membership90=Path(config["linkage"]["uhgp90"]),
        membership100=Path(config["linkage"]["uhgp100"]),
        fasta90=Path(config["references"]["microbial"]),
        output=root / "linkage/extracted",
    )
    alignment.run(root, workers=workers, max_alignment_cells=25_000_000)
    report.run(
        root,
        config["validation"]["example"],
        mzml={row["run"]: Path(row["mzml"]) for row in inputs["runs"]},
        fragger_params=run_root / "searches/pooled_augmented/fragger.params",
    )
    return root
