"""Exhaustive owned-cohort joins over immutable compact peptide catalogs.

Mass and native-fragment joins are conservative prefilters only. The existing
full-chemistry/package verifier remains the authority for every surviving route.
"""

import sqlite3
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import reinjection_catalog as catalog
from . import reinjection_fragment_index as fragment_index
from . import reinjection_screen as screen

BATCH_SIZE = 4096


def _merge_windows(windows: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    merged = []
    for low, high in sorted(windows):
        if merged and low <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(high, merged[-1][1]))
        else:
            merged.append((low, high))
    return merged


def _base_windows(
    windows: Iterable[tuple[float, float]], settings: screen.ScreenSettings
) -> tuple[list[tuple[float, float]], float]:
    # gamma_n bounds the summation error for n floating point operations.
    # Base chemistry and modified chemistry each sum <= max_length fixed
    # modifications + max_variable_mods variable modifications. Four gamma_n
    # bounds cover both sums and the forward/inverse mass shifts. nextafter
    # additionally rounds each SQL bound outwards. Residue masses are identical
    # in both paths and cancel; scale bounds their mass and modification sums.
    count = settings.max_length + settings.max_variable_mods + 8
    mass_scale = max((abs(bound) for window in windows for bound in window), default=0.0)
    scale = (
        mass_scale
        + settings.max_length * abs(screen.MOD_MASS[screen.CAM_MODIFICATION])
        + settings.max_variable_mods * (abs(screen.MOD_MASS[screen.OXIDATION]) + abs(screen.MOD_MASS[screen.ACETYL]))
    )
    epsilon = np.finfo(np.float64).eps
    margin = 4 * count * epsilon / (1 - count * epsilon) * scale
    shifted = []
    for acetyl in (0, 1):
        for oxidation in range(settings.max_variable_mods - acetyl + 1):
            delta = acetyl * screen.MOD_MASS[screen.ACETYL] + oxidation * screen.MOD_MASS[screen.OXIDATION]
            shifted.extend(
                (float(np.nextafter(low - delta - margin, -np.inf)), float(np.nextafter(high - delta + margin, np.inf)))
                for low, high in windows
            )
    return _merge_windows(shifted), margin


def _catalog_batches(
    connection: sqlite3.Connection, windows: Iterable[tuple[float, float]], settings: screen.ScreenSettings, stats: dict
) -> Iterator[list[tuple]]:
    base_windows, margin = _base_windows(windows, settings)
    stats["base_union_windows"] += len(base_windows)
    stats["base_window_rounding_margin_da"] = margin
    lowers = tuple(low for low, _ in windows)
    pending = []
    for _, peptide_id, sequence, terminal in catalog.catalog_rows(connection, base_windows):
        stats["catalog_rows"] += 1
        for form in screen.enumerate_reference_forms(
            str(peptide_id), sequence, protein_nterm=bool(terminal), settings=settings
        ):
            stats["enumerated_forms"] += 1
            mods, sites, mass = screen._chemistry(
                sequence, form.mods, form.mod_sites, settings, protein_nterm=bool(terminal)
            )
            index = bisect_right(lowers, mass) - 1
            # Native digest eligibility belongs to the completed source catalog,
            # before variable modifications, not to the modified neutral mass.
            if index < 0 or mass > windows[index][1]:
                continue
            pending.append((mass, peptide_id, mods, sites, sequence, len(sequence), screen.ACETYL in mods.split(";")))
            if len(pending) == BATCH_SIZE:
                yield pending
                pending = []
    if pending:
        yield pending


def _prepare(
    observations: Iterable[screen.ScreenObservation], settings: screen.ScreenSettings
) -> tuple[list, list, list]:
    prepared, owner_windows, initial = [], [], []
    for owner, observation in enumerate(observations):
        # Use the authority's validation, including ownership and native charge.
        # Invalid/no-fragment owners cannot interrupt any other owner domain.
        result = screen.screen_complete_pairwise(observation, (), settings)
        initial.append(result)
        if not result["status"].startswith("complete"):
            prepared.append(None)
            continue
        mods, sites, _ = screen._chemistry(
            observation.sequence,
            observation.mods,
            observation.mod_sites,
            settings,
            protein_nterm=observation.protein_nterm,
        )
        constraints = screen._constraints(observation, mods, sites, settings)
        prepared.append(screen._fragment_constraint_arrays(constraints))
        owner_windows.extend(
            (low, high, owner) for low, high in _merge_windows(screen.precursor_neutral_windows(observation, settings))
        )
    return prepared, owner_windows, initial


def _join(  # noqa: PLR0913 -- explicit scientific inputs and resource controls
    batches: Iterable[list[tuple]],
    source: sqlite3.Connection,
    prepared: list,
    owner_windows: list,
    settings: screen.ScreenSettings,
    matches: list,
    stats: dict,
) -> None:
    lowers = np.asarray([low for low, _, _ in owner_windows], dtype=np.float64)
    uppers = np.asarray([high for _, high, _ in owner_windows], dtype=np.float64)
    for batch in batches:
        batch.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
        masses = np.asarray([row[0] for row in batch], dtype=np.float64)
        lengths = np.asarray([row[5] - 1 for row in batch], dtype=np.int64)
        stops = np.cumsum(lengths)
        starts = np.concatenate((np.asarray([0], dtype=np.int64), stops[:-1]))
        arrays = fragment_index._package_matrix(batch, max(settings.max_charge, fragment_index.MAX_FRAGMENT_CHARGE))
        matrix = np.concatenate(arrays)
        stats["distinct_candidate_forms"] += len(batch)
        stats["native_fragment_bytes"] += matrix.nbytes
        stats["max_batch_forms"] = max(stats["max_batch_forms"], len(batch))
        left = np.searchsorted(masses, lowers, side="left")
        right = np.searchsorted(masses, uppers, side="right")
        forms_by_row, occurrences_by_peptide = {}, {}
        for window in np.flatnonzero(left < right):
            owner = owner_windows[window][2]
            begin, end = int(left[window]), int(right[window])
            observed, columns, offsets = prepared[owner]
            admitted = screen.compatible_fragment_rows(
                matrix, starts[begin:end], stops[begin:end], observed, columns, offsets, settings.fragment_ppm
            )
            stats["candidate_owner_visits"] += end - begin
            for index in np.flatnonzero(admitted) + begin:
                if index not in forms_by_row:
                    _, peptide_id, mods, sites, sequence, _, terminal_only = batch[index]
                    if peptide_id not in occurrences_by_peptide:
                        occurrences_by_peptide[peptide_id] = source.execute(
                            "SELECT reference_id,start0,end0,protein_nterm FROM occurrences "
                            "WHERE peptide_id=? ORDER BY reference_id,start0,end0",
                            (peptide_id,),
                        ).fetchall()
                        stats["occurrence_queries"] += 1
                    forms_by_row[index] = [
                        screen.ReferenceForm(reference_id, sequence, mods, sites, start, end_, bool(terminal))
                        for reference_id, start, end_, terminal in occurrences_by_peptide[peptide_id]
                        if not terminal_only or terminal
                    ]
                matches[owner].extend(forms_by_row[index])
        stats["batches"] += 1


def screen_cohort(
    observations: Iterable[screen.ScreenObservation], reference: screen.ReferenceIndex, settings: screen.ScreenSettings
) -> tuple[list[dict], dict]:
    """Screen all owners against every catalog before permitting complete absence.

    Returns same-order scientific results and a separate computational counter
    dictionary. Missing/changed catalog bindings raise before querying any peptide
    domain; interrupted query streams preserve positive witnesses but never report
    complete negatives. Catalog contexts close before this function returns;
    their physical identities also remain bound to the reference's final barrier.
    """
    observations = tuple(observations)
    partitions = reference.metadata.get("partitions")
    if (
        not partitions
        or reference.metadata.get("status") != "complete"
        or not reference.connections
        or asdict(settings) != reference.metadata["settings"]
    ):
        raise ValueError("Cohort screening requires an open complete composite with identical settings")
    if any(not all(key in part for key in ("catalog", "catalog_completion", "catalog_state")) for part in partitions):
        raise ValueError("Catalog coverage is partial")
    sources = {}
    for connection in reference.connections:
        path = connection.execute("PRAGMA database_list").fetchone()[2]
        sources[str(Path(path).resolve())] = connection
    expected = [str(Path(part["index"]["path"]).resolve()) for part in partitions]
    if len(set(expected)) != len(expected) or set(sources) != set(expected):
        raise ValueError("Catalogs do not cover occurrence partitions exactly")
    stats = dict.fromkeys(
        (
            "catalog_rows",
            "enumerated_forms",
            "distinct_candidate_forms",
            "native_fragment_bytes",
            "max_batch_forms",
            "candidate_owner_visits",
            "occurrence_queries",
            "batches",
            "base_union_windows",
            "partitions_exhausted",
        ),
        0,
    )
    matches = [[] for _ in observations]
    failure = None
    with ExitStack() as stack:
        catalogs = [
            stack.enter_context(catalog.open_catalog(part, identities=reference._identities)) for part in partitions
        ]
        prepared, owner_windows, initial = _prepare(observations, settings)
        windows = _merge_windows((low, high) for low, high, _ in owner_windows)
        stats.update(
            owners=len(observations),
            active_owners=sum(item is not None for item in prepared),
            owner_windows=len(owner_windows),
            union_windows=len(windows),
            reference_partitions=len(partitions),
        )
        try:
            for connection, source_path in zip(catalogs, expected, strict=True):
                _join(
                    _catalog_batches(connection, windows, settings, stats),
                    sources[source_path],
                    prepared,
                    owner_windows,
                    settings,
                    matches,
                    stats,
                )
                stats["partitions_exhausted"] += 1
        except (ValueError, TypeError, KeyError, OverflowError, MemoryError, OSError, sqlite3.Error) as error:
            failure = f"cohort_domain_interrupted: {error}"
        results = []
        for owner, observation in enumerate(observations):
            result = (
                initial[owner]
                if prepared[owner] is None
                else screen.screen_complete_pairwise(observation, matches[owner], settings)
            )
            result["coverage"].update(
                reference_proteins=reference.metadata["proteins"],
                reference_occurrences=reference.metadata["occurrences"],
                reference_partitions=len(partitions),
            )
            if failure and prepared[owner] is not None:
                result.update(
                    status="incomplete", reason=failure, chemical_domain_exhausted=False, package_status="incomplete"
                )
                result["coverage"].update(domain_exhausted=False, failure_reason=failure)
                result["package_coverage"]["domain_exhausted"] = False
            results.append(result)
        stats["physical_candidate_owner_occurrences"] = sum(map(len, matches))
        stats["domain_exhausted"] = failure is None
    return results, stats
