"""Materialize validation-only benchmark inputs with explicit species exclusions."""

import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from experiments.benchmark.staging import normalize_species

__all__ = [
    "ValidationInputView",
    "filename_belongs_to_excluded_species",
    "materialize_validation_input_view",
]

_HDF_SHARD = re.compile(r"_(\d+)$")


@dataclass(frozen=True)
class ValidationInputView:
    """Immutable audit of one filtered validation-input directory."""

    source: Path
    destination: Path
    included_filenames: tuple[str, ...]
    included_targets: tuple[Path, ...]
    excluded_filenames: tuple[str, ...]
    excluded_targets: tuple[Path, ...]
    normalized_exclusions: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        """Return the audit in a JSON-serializable representation.

        Returns
        -------
        dict[str, object]
            Canonical paths and deterministic filename/target lists.
        """
        return {
            "source": str(self.source),
            "destination": str(self.destination),
            "included_filenames": list(self.included_filenames),
            "included_targets": [str(path) for path in self.included_targets],
            "excluded_filenames": list(self.excluded_filenames),
            "excluded_targets": [str(path) for path in self.excluded_targets],
            "normalized_exclusions": list(self.normalized_exclusions),
        }


def _canonical_species(value: str | os.PathLike[str]) -> str:
    """Apply the suite's canonical species normalization case-insensitively."""
    return normalize_species(os.fspath(value).lower())


def filename_belongs_to_excluded_species(
    filename: str | os.PathLike[str],
    excluded_species: Iterable[str],
) -> bool:
    """Return whether a filename belongs to one of the excluded species.

    Numbered HDF shards additionally map ``Species_0.hdf`` to ``Species``. The
    shard rule is deliberately limited to HDF files so a genuinely numbered
    MGF species is not truncated.

    Parameters
    ----------
    filename : str or os.PathLike[str]
        Input filename, with or without a directory component.
    excluded_species : iterable of str
        Species names in any spelling accepted by :func:`normalize_species`.

    Returns
    -------
    bool
        Whether the filename belongs to an excluded canonical species.
    """
    exclusions = frozenset(_canonical_species(species) for species in excluded_species)
    name = Path(filename).name
    normalized = _canonical_species(name)
    if normalized in exclusions:
        return True
    if Path(name.lower()).suffix != ".hdf":
        return False
    match = _HDF_SHARD.search(normalized)
    return match is not None and normalized[: match.start()] in exclusions


def _normalize_exclusions(excluded_species: Iterable[str]) -> tuple[str, ...]:
    supplied = tuple(excluded_species)
    normalized = tuple(_canonical_species(species) for species in supplied)
    if any(not species for species in normalized):
        raise ValueError("excluded species must have a non-empty canonical name")
    if len(normalized) != len(set(normalized)):
        raise ValueError("duplicate canonical species exclusions")
    return tuple(sorted(normalized))


def materialize_validation_input_view(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    excluded_species: Iterable[str],
) -> ValidationInputView:
    """Create a fresh symlink view omitting validation-only species.

    Every visible regular source file is represented by an absolute symlink.
    Validation completes before the destination is created, so a rejected view
    cannot stage a partial or excluded input set.

    Parameters
    ----------
    source : str or os.PathLike[str]
        Existing directory containing benchmark input files.
    destination : str or os.PathLike[str]
        Fresh directory to create as the filtered view.
    excluded_species : iterable of str
        Canonicalizable species names that must be present and excluded.

    Returns
    -------
    ValidationInputView
        Immutable audit of included and excluded files.

    Raises
    ------
    FileNotFoundError
        If ``source`` is not an existing directory.
    FileExistsError
        If ``destination`` already exists.
    ValueError
        If exclusions are invalid or absent, or filtering empties the view.
    """
    source_path = Path(source).expanduser()
    if not source_path.is_dir():
        raise FileNotFoundError(f"validation input source directory not found: {source_path}")
    source_path = source_path.resolve(strict=True)

    requested_destination = Path(destination).expanduser()
    if requested_destination.exists() or requested_destination.is_symlink():
        raise FileExistsError(f"validation input destination must be fresh: {requested_destination}")
    destination_path = requested_destination.resolve(strict=False)

    normalized_exclusions = _normalize_exclusions(excluded_species)
    visible_files = tuple(
        sorted(
            (path for path in source_path.iterdir() if not path.name.startswith(".") and path.is_file()),
            key=lambda path: path.name,
        )
    )
    excluded = tuple(
        path for path in visible_files if filename_belongs_to_excluded_species(path.name, normalized_exclusions)
    )
    excluded_set = set(excluded)
    included = tuple(path for path in visible_files if path not in excluded_set)

    matched_species = {
        species
        for species in normalized_exclusions
        if any(filename_belongs_to_excluded_species(path.name, (species,)) for path in visible_files)
    }
    missing_exclusions = sorted(set(normalized_exclusions) - matched_species)
    if missing_exclusions:
        raise ValueError(f"excluded species absent from validation input source: {missing_exclusions}")
    if not included:
        raise ValueError("validation input view would contain no included files")
    source_has_mgf = any(path.suffix.lower() == ".mgf" for path in visible_files)
    if source_has_mgf and not any(path.suffix.lower() == ".mgf" for path in included):
        raise ValueError("validation input view would contain no included MGF files")

    included_targets = tuple(path.resolve(strict=True) for path in included)
    excluded_targets = tuple(path.resolve(strict=True) for path in excluded)
    destination_path.mkdir(parents=True, exist_ok=False)
    for filename, target in zip((path.name for path in included), included_targets, strict=True):
        (destination_path / filename).symlink_to(target)

    return ValidationInputView(
        source=source_path,
        destination=destination_path,
        included_filenames=tuple(path.name for path in included),
        included_targets=included_targets,
        excluded_filenames=tuple(path.name for path in excluded),
        excluded_targets=excluded_targets,
        normalized_exclusions=normalized_exclusions,
    )
