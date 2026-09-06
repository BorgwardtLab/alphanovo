"""CLI to merge the ``extend_fasta`` outputs of several prediction tracks into one FASTA.

Each track is one ``extend_fasta`` run over the same reference. Its
``<stem>.extend_manifest.json`` names every appended entry with the sequence that was
written, the de novo spelling behind it, its class and the non-canonical reference entries
it reached. The merge unions those entries across tracks and collapses them into
mass-equivalence groups: two entries share a group when their I/L-normalised sequences are
identical or one reaches the other through the swap-table variants of
:func:`alphanovo.utils.mass_equivalent.generate_variants`, taken as connected components.
One FASTA entry is written per group, ``{prefix}_novel_g{n}`` for novel groups and
``{prefix}_nc_g{n}`` for groups with a non-canonical-supported member, and a manifest
records which tracks contributed to each group and what each of them contributed.
"""

import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import typer
from loguru import logger

from alphanovo.cli.extend_fasta import (
    AppendedPeptide,
    FastaEntry,
    _absorb,
    _append_to_fasta,
    _noncanonical_tag,
    _samples_annotation,
    load_contaminants,
    read_fasta_records,
)
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants
from alphanovo.utils.peptides import normalize_peptide_sequence

MERGED_FASTA_NAME = "extended.fasta"
MERGED_MANIFEST_NAME = "merged_manifest.json"


@dataclass(slots=True)
class TrackMember:
    """One appended entry of one track.

    Parameters
    ----------
    track : str
        Track label given on the command line.
    accession : str
        Accession of the entry in the track's own extended FASTA.
    entry : AppendedPeptide
        The entry as recorded in the track's extend manifest.
    """

    track: str
    accession: str
    entry: AppendedPeptide


@dataclass(slots=True)
class MergedGroup:
    """One mass-equivalence group of appended entries across tracks.

    Parameters
    ----------
    entry : AppendedPeptide
        Representative entry: the sequence written to the merged FASTA, with samples,
        scores, spectrum counts and non-canonical support folded in from every member.
    models : list[str]
        Sorted labels of the tracks contributing a member.
    per_track : dict[str, list[TrackMember]]
        Members grouped by track label, in ``models`` order.
    """

    entry: AppendedPeptide
    models: list[str]
    per_track: dict[str, list[TrackMember]]


def parse_track(spec: str) -> tuple[str, Path]:
    """Split a ``LABEL=PATH`` track specification.

    Parameters
    ----------
    spec : str
        Track label and extend-manifest path joined by ``=``.

    Returns
    -------
    tuple[str, pathlib.Path]
        Label and manifest path.

    Raises
    ------
    ValueError
        If either side of the ``=`` is missing.

    Example
    -------
    >>> from alphanovo.cli.merge_extended import parse_track
    >>> parse_track("old=/runs/old/extended.extend_manifest.json")
    ('old', PosixPath('/runs/old/extended.extend_manifest.json'))
    """
    label, separator, path = spec.partition("=")
    if not separator or not label or not path:
        raise ValueError(f"Track must be given as LABEL=PATH, got {spec!r}")
    return label, Path(path)


def parse_tracks(specs: Sequence[str]) -> dict[str, Path]:
    """Parse ``LABEL=PATH`` specifications into a label-to-path mapping with unique labels.

    Parameters
    ----------
    specs : Sequence[str]
        Track specifications in command-line order.

    Returns
    -------
    dict[str, pathlib.Path]
        Label to manifest path, in the given order.

    Raises
    ------
    ValueError
        If a specification is malformed or a label is repeated.
    """
    parsed = [parse_track(spec) for spec in specs]
    duplicates = sorted(label for label, count in Counter(label for label, _ in parsed).items() if count > 1)
    if duplicates:
        raise ValueError(f"Track labels must be unique, repeated: {', '.join(duplicates)}")
    return dict(parsed)


def load_track_manifest(path: Path) -> dict[str, AppendedPeptide]:
    """Read one ``extend_fasta`` manifest back into entries keyed by accession.

    Parameters
    ----------
    path : pathlib.Path
        ``<stem>.extend_manifest.json`` written by ``extend_fasta``.

    Returns
    -------
    dict[str, AppendedPeptide]
        Entries keyed by their accession in the track's extended FASTA.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Extend manifest not found: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return {
        accession: AppendedPeptide(
            sequence=fields["sequence"],
            predicted_sequence=fields["predicted_sequence"],
            matched_protein=fields["matched_protein"],
            samples=set(fields["samples"]),
            best_score=float(fields["best_score"]),
            best_beam_rank=int(fields["best_beam_rank"]),
            n_spectra=int(fields["n_spectra"]),
            noncanonical_layer=fields["noncanonical_layer"],
            noncanonical_proteins=list(fields["noncanonical_proteins"]),
            bag_pattern=fields["bag_pattern"],
            n_bagged_spectra=int(fields["n_bagged_spectra"]),
        )
        for accession, fields in manifest.items()
    }


def load_tracks(tracks: Mapping[str, Path]) -> list[TrackMember]:
    """Load every track manifest into one member list.

    Parameters
    ----------
    tracks : Mapping[str, pathlib.Path]
        Track label to extend-manifest path.

    Returns
    -------
    list[TrackMember]
        Members of all tracks, in track order.
    """
    members: list[TrackMember] = []
    for label, path in tracks.items():
        entries = load_track_manifest(path)
        kinds = Counter(entry.entry_class for entry in entries.values())
        logger.info(
            f"Track {label}: {len(entries):,} entries "
            f"(novel={kinds['novel']:,}, noncanonical={kinds['noncanonical']:,}) from {path}"
        )
        members.extend(TrackMember(label, accession, entry) for accession, entry in entries.items())
    return members


def mass_equivalence_groups(members: Sequence[TrackMember], max_substitutions: int) -> list[list[TrackMember]]:
    """Group members into connected components under I/L identity and mass-equivalent variants.

    Parameters
    ----------
    members : Sequence[TrackMember]
        Entries of every track.
    max_substitutions : int
        Swap-table substitutions a variant may compose, forwarded to
        :func:`alphanovo.utils.mass_equivalent.generate_variants`.

    Returns
    -------
    list[list[TrackMember]]
        One member list per group, members in input order.
    """
    normalized = [normalize_peptide_sequence(member.entry.sequence) for member in members]
    parent = {sequence: sequence for sequence in normalized}

    def find(sequence: str) -> str:
        root = sequence
        while parent[root] != root:
            root = parent[root]
        while parent[sequence] != root:
            parent[sequence], sequence = root, parent[sequence]
        return root

    swap_table = build_swap_table()
    for sequence in sorted(parent):
        for variant in generate_variants(sequence, swap_table, max_substitutions):
            if variant in parent:
                parent[find(variant)] = find(sequence)

    groups: dict[str, list[TrackMember]] = defaultdict(list)
    for member, sequence in zip(members, normalized, strict=True):
        groups[find(sequence)].append(member)
    return list(groups.values())


def _member_rank(member: TrackMember) -> tuple[bool, float, str, str, str]:
    """Sort key placing non-canonical members first, then the highest score."""
    entry = member.entry
    return (entry.entry_class != "noncanonical", -entry.best_score, entry.sequence, member.track, member.accession)


def merge_group(members: Sequence[TrackMember]) -> MergedGroup:
    """Fold the members of one group into a representative entry.

    The representative is the non-canonical-supported member with the highest score when
    the group has one, else the highest-scoring member overall, so the written sequence is a
    reference spelling whenever a reference entry supports the group. Every other member is
    folded in with :func:`alphanovo.cli.extend_fasta._absorb`: samples and non-canonical
    entries are unioned, the best score and beam rank kept, spectra summed, and the earliest
    non-canonical layer wins.

    Parameters
    ----------
    members : Sequence[TrackMember]
        Members of one mass-equivalence group.

    Returns
    -------
    MergedGroup
        The folded group.
    """
    ranked = sorted(members, key=_member_rank)
    representative = ranked[0].entry
    entry = replace(
        representative,
        samples=set(representative.samples),
        noncanonical_proteins=list(representative.noncanonical_proteins),
    )
    for member in ranked[1:]:
        _absorb(entry, member.entry)
    by_track: dict[str, list[TrackMember]] = defaultdict(list)
    for member in members:
        by_track[member.track].append(member)
    models = sorted(by_track)
    per_track = {
        label: sorted(by_track[label], key=lambda member: (member.entry.sequence, member.accession)) for label in models
    }
    return MergedGroup(entry=entry, models=models, per_track=per_track)


def merged_fasta_entries(groups: Sequence[MergedGroup], prefix: str) -> list[FastaEntry]:
    """Assign accessions to merged groups, one counter per entry kind.

    Parameters
    ----------
    groups : Sequence[MergedGroup]
        Groups in output order.
    prefix : str
        Accession prefix; novel groups become ``{prefix}_novel_g{n}``, non-canonical ones
        ``{prefix}_nc_g{n}``.

    Returns
    -------
    list[FastaEntry]
        Records aligned with ``groups``, annotated with the contributing tracks, the
        samples and the non-canonical tag.
    """
    counters = {"novel": 0, "noncanonical": 0}
    entries: list[FastaEntry] = []
    for merged in groups:
        kind = merged.entry.entry_class
        counters[kind] += 1
        stem = f"{prefix}_novel_g" if kind == "novel" else f"{prefix}_nc_g"
        annotation = (
            f" models={','.join(merged.models)}"
            + _samples_annotation(merged.entry.samples)
            + _noncanonical_tag(merged.entry)
        )
        entries.append(FastaEntry(f"{stem}{counters[kind]}", merged.entry.sequence, annotation))
    return entries


def _track_contribution(members: Sequence[TrackMember]) -> dict:
    entries = [member.entry for member in members]
    return {
        "score": max(entry.best_score for entry in entries),
        "best_beam_rank": min(entry.best_beam_rank for entry in entries),
        "n_spectra": sum(entry.n_spectra for entry in entries),
        "samples": sorted(set().union(*(entry.samples for entry in entries))),
        "members": [
            {
                "accession": member.accession,
                "sequence": member.entry.sequence,
                "predicted_sequence": member.entry.predicted_sequence,
                "bag_pattern": member.entry.bag_pattern,
                "n_spectra": member.entry.n_spectra,
                "n_bagged_spectra": member.entry.n_bagged_spectra,
            }
            for member in members
        ],
    }


def write_merged_manifest(
    path: Path, tracks: Sequence[str], groups: Sequence[MergedGroup], entries: Sequence[FastaEntry]
) -> None:
    """Write the merged manifest: track labels and one record per group keyed by accession.

    Parameters
    ----------
    path : pathlib.Path
        Destination JSON file.
    tracks : Sequence[str]
        Track labels in command-line order.
    groups : Sequence[MergedGroup]
        Groups in output order.
    entries : Sequence[FastaEntry]
        FASTA records aligned with ``groups``.
    """
    payload = {
        "tracks": list(tracks),
        "groups": {
            fasta_entry.accession: {
                "sequence": merged.entry.sequence,
                "class": merged.entry.entry_class,
                "models": merged.models,
                "per_track": {label: _track_contribution(members) for label, members in merged.per_track.items()},
                "noncanonical_layer": merged.entry.noncanonical_layer,
                "noncanonical_proteins": merged.entry.noncanonical_proteins,
                "matched_protein": merged.entry.matched_protein,
            }
            for merged, fasta_entry in zip(groups, entries, strict=True)
        },
    }
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def _log_summary(groups: Sequence[MergedGroup]) -> None:
    kinds = Counter(merged.entry.entry_class for merged in groups)
    logger.info(f"Groups: total={len(groups):,} | novel={kinds['novel']:,} | noncanonical={kinds['noncanonical']:,}")
    shared = Counter(len(merged.models) for merged in groups)
    for count in sorted(shared):
        logger.info(f"Groups shared by {count} track(s): {shared[count]:,}")


def merge_extended(  # noqa: PLR0913
    tracks: Mapping[str, Path],
    reference: Path,
    output_dir: Path,
    contaminant_paths: Sequence[Path] = (),
    max_substitutions: int = 1,
    prefix: str = "alphanovo",
) -> list[MergedGroup]:
    """Merge the extend manifests of several tracks into one extended FASTA and manifest.

    Novel groups precede non-canonical ones in the output; within a kind, groups are
    ordered by their representative sequence, so accessions are reproducible.

    Parameters
    ----------
    tracks : Mapping[str, pathlib.Path]
        Track label to ``extend_manifest.json`` path; at least two tracks.
    reference : pathlib.Path
        Reference FASTA every track was extended from; copied first into the output.
    output_dir : pathlib.Path
        Directory receiving ``extended.fasta`` and ``merged_manifest.json``.
    contaminant_paths : Sequence[pathlib.Path]
        Contaminant FASTAs written after the reference, deduplicated against it.
    max_substitutions : int
        Swap-table substitutions a mass-equivalent variant may compose.
    prefix : str
        Accession prefix.

    Returns
    -------
    list[MergedGroup]
        Groups in output order.
    """
    if len(tracks) < 2:
        raise ValueError(f"At least two tracks are required, got {len(tracks)}")
    if not reference.is_file():
        raise FileNotFoundError(f"Reference FASTA not found: {reference}")

    members = load_tracks(tracks)
    groups = sorted(
        (merge_group(members_of_group) for members_of_group in mass_equivalence_groups(members, max_substitutions)),
        key=lambda merged: (merged.entry.entry_class != "novel", merged.entry.sequence),
    )
    entries = merged_fasta_entries(groups, prefix)

    reference_ids = [header.split(maxsplit=1)[0] for header, _ in read_fasta_records(reference)]
    contaminants, _ = load_contaminants(contaminant_paths, reference_ids)

    output_dir.mkdir(parents=True, exist_ok=True)
    _append_to_fasta(reference, output_dir / MERGED_FASTA_NAME, entries, contaminants=contaminants)
    write_merged_manifest(output_dir / MERGED_MANIFEST_NAME, list(tracks), groups, entries)
    _log_summary(groups)
    logger.info(f"Wrote {output_dir / MERGED_FASTA_NAME} and {output_dir / MERGED_MANIFEST_NAME}")
    return groups


app = typer.Typer()


@app.command()
def main(  # noqa: PLR0913
    track: list[str] = typer.Option(
        ...,
        help="LABEL=PATH of one track's extend_manifest.json. Repeat the flag once per track; at least two.",
    ),
    reference: Path = typer.Option(..., help="Reference FASTA every track was extended from."),
    output_dir: Path = typer.Option(..., help="Directory receiving extended.fasta and merged_manifest.json."),
    contaminants: list[Path] = typer.Option(
        [],
        help="Contaminant FASTA files written after the reference, deduplicated against it. Repeat per file.",
    ),
    mass_equiv_max_substitutions: int = typer.Option(
        1, help="Swap-table substitutions a mass-equivalent variant may compose when joining entries into a group."
    ),
    prefix: str = typer.Option(
        "alphanovo",
        help="Accession prefix. Novel groups are written as >a|{prefix}_novel_g{n}|{prefix}_novel_g{n}, "
        "non-canonical-supported ones as >a|{prefix}_nc_g{n}|{prefix}_nc_g{n}.",
    ),
) -> None:
    """Merge several tracks' appended peptides into one FASTA of mass-equivalence groups."""
    resolved_output = output_dir.resolve()
    resolved_output.mkdir(parents=True, exist_ok=True)
    configure_logging(resolved_output / "merge_extended.log")
    try:
        merge_extended(
            parse_tracks(track),
            reference.resolve(),
            resolved_output,
            contaminant_paths=[path.resolve() for path in contaminants],
            max_substitutions=mass_equiv_max_substitutions,
            prefix=prefix,
        )
    except (FileNotFoundError, ValueError) as error:
        logger.error(str(error))
        raise typer.Exit(code=1) from error


if __name__ == "__main__":
    app()
