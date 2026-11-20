"""Shared strict peptide-table handling for the plasma provenance stages."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf


def load_config(path: Path, section: str) -> dict:
    """Read resolved workflow settings from the selected configuration section.

    Parameters
    ----------
    path : pathlib.Path
        Plasma workflow configuration.
    section : str
        Required section containing paths and scientific settings.

    Returns
    -------
    dict
        Resolved settings supplied by the user.
    """
    return OmegaConf.to_container(OmegaConf.load(path)[section], resolve=True)


@dataclass(frozen=True)
class PeptideMappingEvidence:
    """Concrete and ambiguous sequence evidence for one peptide.

    Parameters
    ----------
    mass_equivalents, anchor_bags : tuple[str, ...]
        Concrete sequences and patterns supported at peptide coordinates.
    alpha_representatives, original_predictions : tuple[str, ...]
        Linked parents and original predictions, separate from concrete query variants.
    anchor_bag_representation : str
        ``raw`` patterns require one expansion. ``projected_complete`` patterns
        already contain every permitted variant and must not expand again.
    """

    mass_equivalents: tuple[str, ...]
    anchor_bags: tuple[str, ...]
    alpha_representatives: tuple[str, ...]
    original_predictions: tuple[str, ...]
    anchor_bag_representation: str = "raw"

    def __post_init__(self) -> None:
        if self.anchor_bag_representation not in {"raw", "projected_complete"}:
            raise ValueError(f"Unknown anchor-bag representation: {self.anchor_bag_representation}")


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
            "original_predictions",
            "anchor_bag_representation",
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
                    "original_predictions",
                )
            }
            if any(not isinstance(value, str) or not value for value in values["mass_equivalents"]):
                raise ValueError(f"{path} has invalid mass-equivalent evidence for {peptide}")
            evidence[peptide] = PeptideMappingEvidence(
                **values, anchor_bag_representation=row["anchor_bag_representation"]
            )
    missing_peptides = requested - set(evidence)
    if missing_peptides:
        raise ValueError(f"{path} lacks peptide evidence: {sorted(missing_peptides)[:5]}")
    return evidence


def read_json(path: Path) -> dict[str, object]:
    """Read a required JSON object.

    Parameters
    ----------
    path : pathlib.Path
        JSON file path.

    Returns
    -------
    dict[str, object]
        Parsed object.
    """
    if not path.is_file():
        raise FileNotFoundError(f"provenance manifest not found: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"provenance manifest must contain an object: {path}")
    return value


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
