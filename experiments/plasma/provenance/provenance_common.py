"""Shared strict peptide-table handling for the plasma provenance stages."""

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pyprojroot import here

from alphanovo.utils.mass_equivalent import MassEquivalentSearchOptions, build_swap_table, variant_map
from alphanovo.utils.peptides import normalize_peptide_sequence


def load_config(path: Path, section: str | None = None) -> dict:
    """Read resolved workflow settings from the selected configuration section.

    Parameters
    ----------
    path : pathlib.Path
        Hydra profile or resolved YAML file.
    section : str, optional
        Selected workflow section. Omit to return all settings.

    Returns
    -------
    dict
        Resolved settings supplied by the user.
    """
    config = OmegaConf.load(path)
    if "defaults" in config:
        group = path.parent.resolve()
        # The override replaces the search configs' own path, which holds the dataset profiles the cohort selects.
        search_paths = json.dumps(list(dict.fromkeys([f"file://{group.parent}", f"file://{here() / 'experiments'}"])))
        with initialize_config_dir(version_base="1.3", config_dir=str(here() / "config")):
            config = compose(
                config_name=config.search_config,
                overrides=[f"hydra.searchpath={search_paths}", f"+{group.name}={path.stem}"],
            )
    return OmegaConf.to_container(config if section is None else config[section], resolve=True)


def mass_equivalent_sequences(
    peptides: tuple[str, ...],
    peptide_to_modified: dict[str, set[str]],
    options: MassEquivalentSearchOptions,
) -> dict[str, set[str]]:
    """Map each peptide to the I/L-normalized sequences that the selection's relation reaches from it.

    The relation is :func:`~alphanovo.utils.mass_equivalent.variant_map`, which ``extend_fasta``
    uses to decide whether the reference explains a prediction, so attribution and selection agree.

    Parameters
    ----------
    peptides : tuple of str
        Peptides to expand.
    peptide_to_modified : dict of str to set of str
        Modified prediction strings keyed by I/L-normalized peptide, as ``prediction_sequences``
        records them. They give the pyroglutamate reading and, without alkylation, the
        carbamidomethyl-cysteine spellings.
    options : MassEquivalentSearchOptions
        Substitution depth, whether to include the peptide itself and whether the sample is alkylated.

    Returns
    -------
    dict of str to set of str
        Sequences reached from each peptide.
    """
    modified = {
        peptide: peptide_to_modified[normalized]
        for peptide in peptides
        if (normalized := normalize_peptide_sequence(peptide)) in peptide_to_modified
    }
    sequences = {peptide: set() for peptide in peptides}
    for variant, sources in variant_map(list(peptides), build_swap_table(), modified, options).items():
        for peptide in sources:
            sequences[peptide].add(variant)
    return sequences


def sequence_id(sequence: str) -> str:
    """Hash the exact ungapped sequence used for model inference."""
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


@dataclass(frozen=True)
class PeptideMappingEvidence:
    """Concrete and ambiguous sequence evidence for one peptide.

    Parameters
    ----------
    mass_equivalents, anchor_bags : tuple[str, ...]
        Concrete sequences and patterns supported at peptide coordinates.
    alpha_representatives : tuple[str, ...]
        Linked parents and original predictions, separate from concrete query variants.
    """

    mass_equivalents: tuple[str, ...]
    anchor_bags: tuple[str, ...]
    alpha_representatives: tuple[str, ...]


def read_mapping_evidence(
    path: Path,
    peptides: tuple[str, ...],
) -> dict[str, PeptideMappingEvidence]:
    """Read JSON-encoded mass-equivalent and anchor-bag evidence.

    Parameters
    ----------
    path : pathlib.Path
        Stage-one peptide evidence table.
    peptides : tuple[str, ...]
        Peptides that must have evidence rows.

    Returns
    -------
    dict[str, PeptideMappingEvidence]
        Requested peptides mapped to their sequence evidence.
    """
    if not path.is_file():
        raise FileNotFoundError(f"peptide mapping evidence not found: {path}")
    requested = set(peptides)
    evidence = {}
    seen = set()
    csv.field_size_limit(max(csv.field_size_limit(), path.stat().st_size))
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {
            "peptide",
            "mass_equivalents",
            "anchor_bags",
            "alpha_representatives",
        }
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} lacks required columns: {sorted(missing)}")
        for row in reader:
            peptide = row["peptide"]
            if peptide in seen:
                raise ValueError(f"{path} contains duplicate peptide evidence rows")
            seen.add(peptide)
            if peptide not in requested:
                continue
            values = {
                name: tuple(json.loads(row[name]))
                for name in (
                    "mass_equivalents",
                    "anchor_bags",
                    "alpha_representatives",
                )
            }
            if any(not isinstance(value, str) or not value for value in values["mass_equivalents"]):
                raise ValueError(f"{path} has invalid mass-equivalent evidence for {peptide}")
            evidence[peptide] = PeptideMappingEvidence(**values)
    missing_peptides = requested - set(evidence)
    if missing_peptides:
        raise ValueError(f"{path} lacks peptide evidence: {sorted(missing_peptides)[:5]}")
    return evidence


def read_peptides(path: Path) -> tuple[str, ...]:
    """Read unique peptide sequences without collapsing isoleucine and leucine.

    Parameters
    ----------
    path : pathlib.Path
        Tab-separated table containing a ``peptide`` column.

    Returns
    -------
    tuple[str, ...]
        Sorted, unique, uppercase peptide sequences.
    """
    if not path.is_file():
        raise FileNotFoundError(f"residual peptide table not found: {path}")
    frame = pd.read_csv(path, sep="\t", dtype={"peptide": "string"})
    if "peptide" not in frame.columns:
        raise ValueError(f"residual peptide table lacks a peptide column: {path}")
    if frame["peptide"].isna().any():
        raise ValueError(f"residual peptide table contains null peptides: {path}")
    peptides = tuple(sorted({str(value).strip().upper() for value in frame["peptide"]}))
    invalid = [peptide for peptide in peptides if not peptide or not peptide.isascii() or not peptide.isalpha()]
    if invalid:
        raise ValueError(f"residual peptide table contains invalid sequences: {invalid[:5]}")
    return peptides
