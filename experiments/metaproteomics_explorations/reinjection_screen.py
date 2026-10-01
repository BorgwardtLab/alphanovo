"""Observation-owned, depth-free reference and pairwise reinjection screening."""

import hashlib
import itertools
import json
import os
import re
import sqlite3
import tempfile
import time
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from types import TracebackType
from typing import Self

import numpy as np
import pandas as pd
import torch
from alphabase.constants import _const as base_constants
from alphabase.constants import aa as aa_constants
from alphabase.constants import atom, modification
from alphabase.constants.atom import MASS_H2O, MASS_PROTON
from alphabase.constants.modification import MOD_MASS
from alphabase.peptide import fragment, mass_calc
from alphabase.peptide.fragment import FRAGMENT_TYPES as PACKAGE_FRAGMENT_TYPES
from alphabase.peptide.fragment import UNANNOTATED_TYPE, create_fragment_mz_dataframe, flatten_fragments
from alphabase.spectral_library import annotate
from alphabase.spectral_library.annotate import annotate_spectrum
from pyteomics import fasta, parser

from alphanovo.utils import (
    composition_reachability,
    fragment_constraint_batch,
    mass_equivalent,
    peptides,
    window_scoring,
)
from alphanovo.utils.composition_reachability import CompositionReachability, ReachabilityResult
from alphanovo.utils.fragment_constraint_batch import compatible_fragment_rows
from alphanovo.utils.mass_equivalent import AA_MASS, CAM_MODIFICATION, generate_modified_mass_equivalent_variants
from alphanovo.utils.peptides import normalize_peptide_sequence
from alphanovo.utils.window_scoring import compute_isotope_adjusted_precursor_bounds
from experiments.metaproteomics_explorations.validation import require as _require

OXIDATION = "Oxidation@M"
ACETYL = "Acetyl@Protein_N-term"
FRAGMENT_TYPES = ("b_z1", "b_z2", "y_z1", "y_z2")
PHYSICAL_AA_MASS = AA_MASS | {aa: float(mass) for aa, mass in zip("OU", aa_constants.calc_AA_masses("OU"), strict=True)}


@dataclass(frozen=True)
class ScreenSettings:
    """Frozen chemical and spectrum constraints, independent of observations.

    Notes
    -----
    ``min_charge`` and ``max_charge`` are the frozen MSFragger guessing range
    for missing charges. With ``override_charge=false``, known positive native
    charges are retained even outside that range.

    ``min_mass`` and ``max_mass`` bound the native engine's bare-residue
    digestion accumulator, before water, fixed or variable modifications.
    They are not a final modified-neutral-mass filter.
    """

    precursor_ppm: float = 20.0
    fragment_ppm: float = 20.0
    isotope_min: int = 0
    isotope_max: int = 3
    min_length: int = 7
    max_length: int = 50
    min_mass: float = 500.0
    max_mass: float = 5000.0
    missed_cleavages: int = 2
    max_variable_mods: int = 3
    enzyme_rule: str = "Trypsin/P"
    min_charge: int = 1
    max_charge: int = 4


@dataclass(frozen=True)
class ScreenObservation:
    """One physical spectrum and its independently owned source hypothesis."""

    observation_id: str
    fold: str
    run: str
    scan: int
    sequence: str
    mods: str
    mod_sites: str
    precursor_mz: float
    charge: int
    peak_mz: object
    peak_intensity: object
    protein_nterm: bool = False


@dataclass(frozen=True)
class ReferenceForm:
    """One alternative peptidoform at one zero-based half-open occurrence."""

    reference_id: str
    sequence: str
    mods: str = ""
    mod_sites: str = ""
    start0: int = 0
    end0: int | None = None
    protein_nterm: bool = False


@lru_cache(maxsize=65536)
def _chemistry(
    sequence: str, mods: str, sites: str, settings: ScreenSettings, *, protein_nterm: bool
) -> tuple[str, str, float]:
    _require(sequence and (not set(sequence) - set(PHYSICAL_AA_MASS)), "Unsupported residue alphabet")
    names = mods.split(";") if mods else []
    positions = [int(x) for x in sites.split(";")] if sites else []
    _require(
        len(names) == len(positions) and len(set(positions)) == len(positions),
        "Modification localization is missing or duplicated",
    )
    assigned = {}
    for assigned_name, site in zip(names, positions, strict=True):
        name = ACETYL if assigned_name == "Acetyl@Any_N-term" and protein_nterm else assigned_name
        valid = (
            (name == CAM_MODIFICATION and 1 <= site <= len(sequence) and sequence[site - 1] == "C")
            or (name == OXIDATION and 1 <= site <= len(sequence) and sequence[site - 1] == "M")
            or (name == ACETYL and site == 0 and protein_nterm)
        )
        if not valid:
            raise ValueError(f"Unsupported chemical form: {name}@{site}")
        assigned[site] = name
    for site, aa in enumerate(sequence, 1):
        if aa == "C":
            _require(
                site not in assigned or assigned[site] == CAM_MODIFICATION,
                "Fixed CAM conflicts with assigned modification",
            )
            assigned[site] = CAM_MODIFICATION
    _require(
        not sum(name != CAM_MODIFICATION for name in assigned.values()) > settings.max_variable_mods,
        "Variable modification count exceeds frozen domain",
    )
    ordered = sorted(assigned.items())
    mass = sum(PHYSICAL_AA_MASS[aa] for aa in sequence) + MASS_H2O + sum(MOD_MASS[name] for _, name in ordered)
    return ";".join(name for _, name in ordered), ";".join(str(site) for site, _ in ordered), mass


@lru_cache(maxsize=1024)
def _flat_fragments(sequence: str, mods: str, sites: str, charge: int) -> pd.DataFrame:
    frame = pd.DataFrame(
        [{"sequence": sequence, "mods": mods, "mod_sites": sites, "nAA": len(sequence), "charge": charge}]
    )
    fragments = create_fragment_mz_dataframe(frame, list(FRAGMENT_TYPES))
    _, flat = flatten_fragments(
        frame, fragments, pd.DataFrame(), keep_top_k_fragments=max(1, (len(sequence) - 1) * len(FRAGMENT_TYPES))
    )
    return flat


@lru_cache(maxsize=1024)
def _fragments(sequence: str, mods: str, sites: str, charge: int = 2) -> dict[str, np.ndarray]:
    flat = _flat_fragments(sequence, mods, sites, charge)
    return {
        kind: np.sort(
            flat.loc[
                (flat["type"] == PACKAGE_FRAGMENT_TYPES[kind[0]].series_id) & (flat["charge"] == int(kind[-1])), "mz"
            ].to_numpy()
        )
        for kind in FRAGMENT_TYPES
    }


def _annotate(peaks: Iterable[float] | np.ndarray, flat: pd.DataFrame, ppm: float) -> tuple[np.ndarray, ...]:
    return annotate_spectrum(
        np.asarray(peaks, dtype=np.float64),
        flat["mz"].to_numpy(),
        flat["type"].to_numpy(),
        flat["loss_type"].to_numpy(),
        flat["charge"].to_numpy(),
        flat["number"].to_numpy(),
        flat["position"].to_numpy(),
        mass_error_ppm=ppm,
    )


def _constraints(
    observation: ScreenObservation, mods: str, sites: str, settings: ScreenSettings
) -> tuple[tuple[str, float], ...]:
    peaks = np.asarray(observation.peak_mz, dtype=np.float64)
    intensity = np.asarray(observation.peak_intensity, dtype=np.float64)
    _require(
        peaks.ndim == 1 and peaks.shape == intensity.shape and len(peaks),
        "Missing or malformed raw peak arrays",
    )
    _require(
        np.isfinite(peaks).all()
        and np.isfinite(intensity).all()
        and (not (peaks <= 0).any())
        and (not (intensity < 0).any()),
        "Nonphysical raw spectrum values",
    )
    peaks = np.sort(peaks[intensity > 0])
    flat = _flat_fragments(observation.sequence, mods, sites, observation.charge)
    types, _, charges, _, _, _ = _annotate(peaks, flat, settings.fragment_ppm)
    names = {PACKAGE_FRAGMENT_TYPES[name].series_id: name for name in ("b", "y")}
    constraints = {
        (f"{names[int(kind)]}_z{int(charge)}", float(mz))
        for kind, charge, mz in zip(types, charges, peaks, strict=True)
        if kind != UNANNOTATED_TYPE
    }
    return tuple(sorted(constraints))


def _fragment_differences(  # noqa: PLR0913 -- explicit scientific inputs and resource controls
    constraints: Iterable[tuple[str, float]], sequence: str, mods: str, sites: str, charge: int, ppm: float
) -> list[dict] | None:
    flat = _flat_fragments(sequence, mods, sites, charge)
    differences = []
    for kind in sorted({kind for kind, _ in constraints}):
        observed = np.asarray([mz for ion, mz in constraints if ion == kind], dtype=np.float64)
        subset = flat[(flat["type"] == PACKAGE_FRAGMENT_TYPES[kind[0]].series_id) & (flat["charge"] == int(kind[-1]))]
        types, _, _, numbers, _, _ = _annotate(observed, subset, ppm)
        if (types == UNANNOTATED_TYPE).any():
            return None
        theoretical = dict(zip(subset["number"], subset["mz"], strict=True))
        differences.extend(
            {"ion_type": kind, "observed_mz": float(mz), "delta_mz": float(theoretical[int(number)]) - float(mz)}
            for mz, number in zip(observed, numbers, strict=True)
        )
    return differences


def _precursor_bounds(observation: ScreenObservation, settings: ScreenSettings) -> tuple[tuple[float, float], ...]:
    _require(not observation.charge <= 0 and int(observation.charge) == observation.charge, "Invalid precursor charge")
    low, high = compute_isotope_adjusted_precursor_bounds(
        torch.tensor([[0.0, observation.charge, observation.precursor_mz]], dtype=torch.float64),
        None,
        settings.precursor_ppm,
        (settings.isotope_min, settings.isotope_max),
        "ppm",
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    return tuple(zip(low[0].tolist(), high[0].tolist(), strict=True))


def _source_seeds(observation: ScreenObservation, mods: str, sites: str) -> tuple[str, ...]:
    assigned = dict(zip((int(x) for x in sites.split(";")), mods.split(";"), strict=True)) if mods else {}
    representatives = {"": ""}
    for index, aa in enumerate(observation.sequence, 1):
        alternatives = {aa}
        if assigned.get(index) == CAM_MODIFICATION:
            alternatives.update(generate_modified_mass_equivalent_variants(f"[{assigned[index]}]"))
        following = {}
        for prefix in representatives.values():
            for suffix in sorted(alternatives):
                sequence = normalize_peptide_sequence(prefix + suffix)
                key = _rewrite_signature(sequence)
                previous = following.get(key)
                if previous is None or sequence < previous:
                    following[key] = sequence
        representatives = following
    return tuple(sorted(representatives.values()))


@lru_cache(maxsize=1)
def _engine() -> CompositionReachability:
    return CompositionReachability(allow_deamidation=False)


def _rewrite_signature(sequence: str) -> tuple[str, ...]:
    return tuple("".join(sorted(part)) for part in re.split("([OU])", normalize_peptide_sequence(sequence)))


def _rewrite_compare(source: str, target: str, *, deadline: float | None) -> ReachabilityResult:
    # The package has no rule containing U/O. They separate independently
    # rewritable canonical blocks; treating them as freely permutable is unsound.
    source_parts, target_parts = re.split("([OU])", source), re.split("([OU])", target)
    if source_parts[1::2] != target_parts[1::2]:
        return ReachabilityResult("complete_no_hit", 0, reason="inert_residues_differ")
    visited, rules = 0, []
    for left, right in zip(source_parts[::2], target_parts[::2], strict=True):
        if not left or not right:
            if left != right:
                return ReachabilityResult("complete_no_hit", visited, reason="empty_canonical_block")
            continue
        decision = _engine().compare(left, right, deadline=deadline)
        visited += decision.visited_states
        if decision.status != "complete_hit":
            return ReachabilityResult(decision.status, visited, reason=decision.reason)
        rules.extend(decision.rules)
    return ReachabilityResult("complete_hit", visited, tuple(rules))


@lru_cache(maxsize=65536)
def _nominal_sequence_mass(sequence: str) -> int:
    return sum(round(PHYSICAL_AA_MASS[aa]) for aa in sequence)


def _fragment_constraint_arrays(constraints: Iterable[tuple[str, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    columns = np.asarray(sorted({FRAGMENT_TYPES.index(kind) for kind, _ in constraints}), dtype=np.int64)
    groups = [[mz for kind, mz in constraints if kind == FRAGMENT_TYPES[column]] for column in columns]
    observed = np.asarray([mz for group in groups for mz in group], dtype=np.float64)
    offsets = np.asarray([0, *itertools.accumulate(len(group) for group in groups)], dtype=np.int64)
    return observed, columns, offsets


def _verified_forms(  # noqa: PLR0913 -- explicit scientific inputs and resource controls
    forms: Iterable[ReferenceForm],
    observation: ScreenObservation,
    settings: ScreenSettings,
    bounds: Iterable[tuple[float, float]],
    constraints: Iterable[tuple[str, float]],
    coverage: dict,
    deadline: float | None,
    nominal_masses: set[int] | None,
) -> Iterator[tuple[ReferenceForm, str, str, float, float, list[int]]]:
    iterator = iter(forms)
    observed, columns, offsets = _fragment_constraint_arrays(constraints)
    while batch := list(itertools.islice(iterator, 1024)):
        _require(deadline is None or not time.monotonic() >= deadline, "screen_deadline", error=TimeoutError)
        coverage["forms_examined"] += len(batch)
        candidates, unique = [], {}
        for form in batch:
            mods, sites, mass = _chemistry(
                form.sequence, form.mods, form.mod_sites, settings, protein_nterm=form.protein_nterm
            )
            if not settings.min_length <= len(form.sequence) <= settings.max_length:
                continue
            mz = mass / observation.charge + MASS_PROTON
            isotopes = [settings.isotope_min + i for i, (low, high) in enumerate(bounds) if low <= mz <= high]
            if not isotopes:
                continue
            coverage["forms_compatible_precursor"] += 1
            if nominal_masses is not None and _nominal_sequence_mass(form.sequence) not in nominal_masses:
                continue
            coverage["forms_compatible_nominal"] += 1
            key = (form.sequence, mods, sites)
            ordinal = unique.setdefault(key, len(unique))
            candidates.append((ordinal, form, mods, sites, mass, mz, isotopes))
        if not candidates:
            continue
        frame = pd.DataFrame(
            [
                {
                    "sequence": sequence,
                    "mods": mods,
                    "mod_sites": sites,
                    "charge": observation.charge,
                    "nAA": len(sequence),
                    "query_ordinal": ordinal,
                }
                for (sequence, mods, sites), ordinal in unique.items()
            ]
        )
        frame.sort_values("nAA", inplace=True, ignore_index=True)
        matrix = create_fragment_mz_dataframe(frame, list(FRAGMENT_TYPES))
        _require(
            set(frame.query_ordinal) == set(range(len(unique))),
            "Package fragment batching lost alternative ownership",
        )
        compatible = compatible_fragment_rows(
            matrix.to_numpy(),
            frame.frag_start_idx.to_numpy(dtype=np.int64),
            frame.frag_stop_idx.to_numpy(dtype=np.int64),
            observed,
            columns,
            offsets,
            settings.fragment_ppm,
        )
        admitted = set(frame.loc[compatible, "query_ordinal"])
        for ordinal, form, mods, sites, mass, mz, isotopes in candidates:
            if ordinal in admitted:
                yield form, mods, sites, mass, mz, isotopes


def _validate_observation_ownership(observation: ScreenObservation) -> None:
    _require(
        observation.observation_id and observation.fold and observation.run and (not observation.scan < 0),
        "Missing observation ownership",
    )
    _require(not observation.charge < 1, "Nonpositive native precursor charge")


def screen_pairwise(
    observation: ScreenObservation,
    forms: Iterable[ReferenceForm],
    settings: ScreenSettings = ScreenSettings(),
    *,
    deadline: float | None = None,
) -> dict:
    """Verify every supplied alternative, keeping partial coverage explicit.

    Parameters
    ----------
    observation : ScreenObservation
        Raw peaks and source form owned by this observation only.
    forms : iterable of ReferenceForm
        Exhaustive caller-declared comparison domain; no sequence clustering.
    settings : ScreenSettings
        Shared frozen spectrum and chemistry constraints.
    deadline : float | None
        Absolute monotonic deadline. A stopped comparison remains incomplete.
    """
    result = {
        "observation_id": observation.observation_id,
        "fold": observation.fold,
        "run": observation.run,
        "scan": observation.scan,
        "status": "invalid",
        "witnesses": [],
        "reason": "",
        "coverage": {
            "forms_examined": 0,
            "forms_compatible_precursor": 0,
            "graph_states": 0,
            "forms_compatible_nominal": 0,
            "fragment_constraints": 0,
            "domain_exhausted": False,
        },
    }
    coverage = result["coverage"]
    try:
        _validate_observation_ownership(observation)
        mods, sites, source_mass = _chemistry(
            observation.sequence,
            observation.mods,
            observation.mod_sites,
            settings,
            protein_nterm=observation.protein_nterm,
        )
        bounds = _precursor_bounds(observation, settings)
        constraints = _constraints(observation, mods, sites, settings)
        coverage["fragment_constraints"] = len(constraints)
        if not constraints:
            result.update(status="incomplete", reason="no_observed_source_fragments")
            return result
        seeds = _source_seeds(observation, mods, sites)
        nominal_masses = {_nominal_sequence_mass(seed) for seed in seeds}
        decisions = {}
        incomplete = False
        for form, target_mods, target_sites, target_mass, target_mz, isotopes in _verified_forms(
            forms, observation, settings, bounds, constraints, coverage, deadline, nominal_masses
        ):
            deltas = _fragment_differences(
                constraints, form.sequence, target_mods, target_sites, observation.charge, settings.fragment_ppm
            )
            _require(deltas is not None, "Native/scalar package fragment verification disagrees", error=RuntimeError)
            target = normalize_peptide_sequence(form.sequence)
            key = _rewrite_signature(target)
            if key not in decisions:
                alternatives = []
                for seed in seeds:
                    decision = _rewrite_compare(seed, target, deadline=deadline)
                    coverage["graph_states"] += decision.visited_states
                    alternatives.append((seed, decision))
                    if decision.status == "complete_hit":
                        break
                decisions[key] = alternatives
            alternatives = decisions[key]
            selected = next(((seed, d) for seed, d in alternatives if d.status == "complete_hit"), None)
            if selected is None:
                incomplete |= any(d.status == "incomplete" for _, d in alternatives)
                continue
            seed, decision = selected
            result["witnesses"].append(
                {
                    "reference_id": form.reference_id,
                    "start0": form.start0,
                    "end0": form.end0 if form.end0 is not None else form.start0 + len(form.sequence),
                    "literal_sequence": form.sequence,
                    "normalized_sequence": target,
                    "mods": target_mods,
                    "mod_sites": target_sites,
                    "mode": "exact"
                    if form.sequence == observation.sequence and (mods, sites) == (target_mods, target_sites)
                    else "package_composed_spectrum_compatible",
                    "source_seed": seed,
                    "rewrite_rules": decision.rules,
                    "neutral_mass_difference_da": target_mass - source_mass,
                    "isotope_errors": isotopes,
                    "precursor_delta_mz": target_mz - observation.precursor_mz,
                    "fragment_differences": deltas,
                }
            )
        coverage["domain_exhausted"] = not incomplete
        result["witnesses"] = sorted(
            result["witnesses"], key=lambda x: (x["reference_id"], x["start0"], x["end0"], x["mods"], x["mod_sites"])
        )
        result["status"] = "incomplete" if incomplete else "complete_hit" if result["witnesses"] else "complete_no_hit"
        result["reason"] = "rewrite_deadline" if incomplete else ""
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        result.update(status="invalid", reason=str(error))
    except (MemoryError, OSError, sqlite3.Error) as error:
        result.update(status="incomplete", reason=f"resource_or_input_failure: {error}")
    return result


def chemical_candidates(
    observation: ScreenObservation,
    forms: Iterable[ReferenceForm],
    settings: ScreenSettings = ScreenSettings(),
    *,
    deadline: float | None = None,
) -> tuple[list[tuple[ReferenceForm, dict]], dict]:
    """Verify the full frozen-chemistry domain independently of backbone rewrites.

    Parameters
    ----------
    observation : ScreenObservation
        Source hypothesis and raw peaks belonging to one physical observation.
    forms : iterable of ReferenceForm
        Complete caller-declared reference peptidoform domain.
    settings : ScreenSettings
        Frozen precursor, fragment and chemical constraints.
    deadline : float | None
        Absolute monotonic deadline; interrupted coverage remains incomplete.

    Returns
    -------
    matches : list of tuple[ReferenceForm, dict]
        Verified forms and every physical occurrence witness.
    coverage : dict
        Enumeration counters, completion state and any interruption reason.
    """
    mods, sites, source_mass = _chemistry(
        observation.sequence,
        observation.mods,
        observation.mod_sites,
        settings,
        protein_nterm=observation.protein_nterm,
    )
    constraints = _constraints(observation, mods, sites, settings)
    _require(bool(constraints), "no_observed_source_fragments")
    coverage = {
        "forms_examined": 0,
        "forms_compatible_precursor": 0,
        "forms_compatible_nominal": 0,
        "fragment_constraints": len(constraints),
        "domain_exhausted": False,
    }
    matches = []
    try:
        for form, target_mods, target_sites, target_mass, target_mz, isotopes in _verified_forms(
            forms,
            observation,
            settings,
            _precursor_bounds(observation, settings),
            constraints,
            coverage,
            deadline,
            None,
        ):
            differences = _fragment_differences(
                constraints,
                form.sequence,
                target_mods,
                target_sites,
                observation.charge,
                settings.fragment_ppm,
            )
            _require(
                differences is not None, "Package batched/scalar fragment verification disagrees", error=RuntimeError
            )
            matches.append(
                (
                    form,
                    {
                        "reference_id": form.reference_id,
                        "start0": form.start0,
                        "end0": form.end0 if form.end0 is not None else form.start0 + len(form.sequence),
                        "literal_sequence": form.sequence,
                        "normalized_sequence": normalize_peptide_sequence(form.sequence),
                        "mods": target_mods,
                        "mod_sites": target_sites,
                        "mode": "frozen_chemistry_spectrum_compatible",
                        "neutral_mass_difference_da": target_mass - source_mass,
                        "isotope_errors": isotopes,
                        "precursor_delta_mz": target_mz - observation.precursor_mz,
                        "fragment_differences": differences,
                    },
                )
            )
        _require(deadline is None or not time.monotonic() >= deadline, "screen_deadline", error=TimeoutError)
        coverage["domain_exhausted"] = True
    except (ValueError, TypeError, KeyError, OverflowError, MemoryError, OSError, sqlite3.Error) as error:
        coverage["failure_reason"] = f"chemical_domain_interrupted: {error}"
    return matches, coverage


def screen_complete_pairwise(
    observation: ScreenObservation,
    forms: Iterable[ReferenceForm],
    settings: ScreenSettings = ScreenSettings(),
    *,
    deadline: float | None = None,
) -> dict:
    """Assess reference explanations using full chemistry and separate rewrite evidence.

    Parameters
    ----------
    observation : ScreenObservation
        Independently owned source form and measured spectrum.
    forms : iterable of ReferenceForm
        Exhaustive caller-declared comparison domain.
    settings : ScreenSettings
        Frozen chemical, precursor and fragment constraints.
    deadline : float | None
        Absolute monotonic deadline; never converts unfinished work to absence.

    Returns
    -------
    dict
        Observation identity, status, full-chemistry witnesses and coverage.
        ``package_status``, ``package_witnesses`` and ``package_coverage``
        retain backbone-rewrite decisions separately. Known positive witnesses
        survive incomplete enumeration.
    """
    matches = []
    chemical_coverage = {"domain_exhausted": False}
    attempted = False

    def compatible_forms() -> Iterator[ReferenceForm]:
        nonlocal matches, chemical_coverage, attempted
        attempted = True
        matches, chemical_coverage = chemical_candidates(observation, forms, settings, deadline=deadline)
        yield from (form for form, _ in matches)

    result = screen_pairwise(observation, compatible_forms(), settings, deadline=deadline)
    package_status = result["status"]
    package_witnesses = result["witnesses"]
    package_coverage = result["coverage"]
    result.update(
        package_status=package_status,
        package_witnesses=package_witnesses,
        package_coverage=package_coverage,
        chemical_domain_exhausted=chemical_coverage["domain_exhausted"],
    )
    if not attempted:
        return result

    def key(witness: dict) -> tuple[str, int, int, str, str]:
        return (
            witness["reference_id"],
            witness["start0"],
            witness["end0"],
            witness["mods"],
            witness["mod_sites"],
        )

    package_by_key = {key(witness): witness for witness in package_witnesses}
    witnesses = []
    for _, witness in matches:
        matching = package_by_key.get(key(witness))
        if matching is not None:
            combined = witness | matching | {"package_reachable": True}
        else:
            combined = witness | {"package_reachable": False if package_status.startswith("complete") else None}
        witnesses.append(combined)
    result["witnesses"] = sorted(witnesses, key=key)
    result["coverage"] = chemical_coverage | {
        "domain_exhausted": chemical_coverage["domain_exhausted"] and package_coverage["domain_exhausted"],
        "graph_states": package_coverage["graph_states"],
        "reference_domain": "full_frozen_chemistry_with_separate_backbone_rewrite_evidence",
    }
    if package_status == "invalid":
        return result
    if not result["coverage"]["domain_exhausted"]:
        result.update(status="incomplete", reason=chemical_coverage.get("failure_reason", result["reason"]))
    else:
        result.update(status="complete_hit" if witnesses else "complete_no_hit", reason="")
    return result


def observation_from_evidence(record: dict, fold: str, raw_spectrum: dict) -> ScreenObservation:
    """Join existing accepted evidence to its independently retrieved raw peaks."""
    return ScreenObservation(
        str(record["observation_id"] if "observation_id" in record else record["spectrum"]),
        fold,
        record["sample"],
        int(record["native_scan"]),
        record["sequence"],
        record["mods"],
        record["mod_sites"],
        float(
            record["precursor_mz"]
            if "precursor_mz" in record
            else record["observed_neutral_mass"] / record["charge"] + MASS_PROTON
        ),
        int(record["charge"]),
        raw_spectrum["peak_mz"],
        raw_spectrum["peak_intensity"],
        bool(record.get("protein_nterm", False)),
    )


def enumerate_reference_forms(
    reference_id: str,
    sequence: str,
    *,
    start0: int = 0,
    protein_nterm: bool = False,
    settings: ScreenSettings = ScreenSettings(),
) -> Iterator[ReferenceForm]:
    """Yield every frozen chemical form of a concrete full-length alternative."""
    methionines = [i for i, aa in enumerate(sequence, 1) if aa == "M"]
    for acetyl in range(int(protein_nterm) + 1):
        for count in range(settings.max_variable_mods - acetyl + 1):
            for oxidized in itertools.combinations(methionines, count):
                assigned = [(i, OXIDATION) for i in oxidized] + ([(0, ACETYL)] if acetyl else [])
                assigned.sort()
                yield ReferenceForm(
                    reference_id,
                    sequence,
                    ";".join(name for _, name in assigned),
                    ";".join(str(site) for site, _ in assigned),
                    start0,
                    start0 + len(sequence),
                    protein_nterm,
                )


def form_neutral_mass(form: ReferenceForm, settings: ScreenSettings = ScreenSettings()) -> float:
    """Return a validated form's package-derived neutral mass in daltons."""
    return _chemistry(form.sequence, form.mods, form.mod_sites, settings, protein_nterm=form.protein_nterm)[2]


def precursor_neutral_windows(
    observation: ScreenObservation, settings: ScreenSettings = ScreenSettings()
) -> tuple[tuple[float, float], ...]:
    """Return outward-rounded inclusive neutral-mass prefilter windows."""
    return tuple(
        (
            float(np.nextafter((low - MASS_PROTON) * observation.charge, -np.inf)),
            float(np.nextafter((high - MASS_PROTON) * observation.charge, np.inf)),
        )
        for low, high in _precursor_bounds(observation, settings)
    )


def _file_identity(path: Path | str) -> dict[str, str | int]:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return {"path": str(Path(path).resolve()), "size": Path(path).stat().st_size, "sha256": digest.hexdigest()}


def validate_native_digest(definition: dict, settings: ScreenSettings) -> None:
    """Validate the engine-generated digestion predicate used by an index.

    Parameters
    ----------
    definition : dict
        Native residue masses and arithmetic exported from the bound engine.
    settings : ScreenSettings
        Frozen digestion limits.
    """
    _require(
        definition["status"] == "complete"
        and definition["arithmetic"] == "sequential_float64_sum_of_native_float32_residue_masses"
        and (definition["lower_inclusive"] is False)
        and (definition["upper_inclusive"] is True)
        and (definition["includes_fixed_modifications"] is False)
        and (definition["includes_water"] is False)
        and (definition["includes_variable_modifications"] is False)
        and (definition["mass_lower"] == settings.min_mass)
        and (definition["mass_upper"] == settings.max_mass)
        and (not settings.min_mass >= settings.max_mass)
        and (set(definition["residue_masses"]) == set(PHYSICAL_AA_MASS))
        and definition["origin"],
        "Incomplete or incompatible native digestion definition",
    )
    _require(
        not any(
            not np.isfinite(value) or value <= 0 or float(np.float32(value)) != value
            for value in definition["residue_masses"].values()
        ),
        "Native digestion masses must be exact positive float32 values",
    )


def native_digest_eligible(sequence: str, settings: ScreenSettings, definition: dict) -> bool:
    """Apply native digestion bounds before water and all modifications.

    Parameters
    ----------
    sequence : str
        Canonical, enzyme-compatible peptide sequence.
    settings : ScreenSettings
        Frozen length and bare-residue mass limits.
    definition : dict
        Previously validated engine-generated digestion definition.

    Returns
    -------
    bool
        Whether the native digestion mass and length predicates admit the peptide.
    """
    if not settings.min_length <= len(sequence) <= settings.max_length:
        return False
    mass = 0.0
    for residue in sequence:
        # Python sum uses compensated accumulation; native MSFragger uses ordered dadd.
        mass += definition["residue_masses"][residue]
    return settings.min_mass < mass <= settings.max_mass


def current_scientific_definitions() -> dict:
    """Materialize package-generated numerical rules for provenance comparison."""
    return {
        "amino_acid_masses": dict(sorted(AA_MASS.items())),
        "physical_amino_acid_masses": dict(sorted(PHYSICAL_AA_MASS.items())),
        "rewrite_inert_residues": "OU; ordered barriers between canonical rewrite blocks",
        "modification_masses": {
            name: MOD_MASS[name] for name in (CAM_MODIFICATION, OXIDATION, ACETYL, "Acetyl@Any_N-term")
        },
        "swap_table": {key: list(value) for key, value in sorted(mass_equivalent.build_swap_table().items())},
        "local_mass_tolerance_da": mass_equivalent.MASS_TOL,
        "water_mass": MASS_H2O,
        "proton_mass": MASS_PROTON,
        "isotope_mass": atom.MASS_ISOTOPE,
        "fragment_types": {
            kind: {
                "series": PACKAGE_FRAGMENT_TYPES[kind[0]].series_id,
                "loss": PACKAGE_FRAGMENT_TYPES[kind[0]].loss_id,
                "charge": int(kind[-1]),
            }
            for kind in FRAGMENT_TYPES
        },
        "fragment_dtype": np.dtype(fragment.PEAK_MZ_DTYPE).str,
        "digestion_rule": parser.psims_rules["Trypsin/P"],
        "digest_mass_selection": "native float32 bare-residue masses accumulated sequentially in float64; lower exclusive, upper inclusive; before water, fixed and variable modifications",
        "defaults": asdict(ScreenSettings()),
        "deamidation_enabled": False,
        "cam_expansion": "all independently chosen site subsets, quotiented by canonical block composition with U/O barriers preserved",
        "fragment_annotation": "alphabase.annotate_spectrum, theoretical-mz ppm denominator, inclusive, native tie behavior",
    }


def reference_index_scientific_definitions(definitions: dict) -> dict:
    """Select mass/digestion definitions used by the occurrence index.

    Parameters
    ----------
    definitions : dict
        Recorded or current complete scientific definitions.

    Returns
    -------
    dict
        Required mass and digestion definitions. Index settings are bound
        separately; fragment representation is not stored in this index.
    """
    return {
        key: definitions[key]
        for key in (
            "amino_acid_masses",
            "physical_amino_acid_masses",
            "modification_masses",
            "water_mass",
            "digestion_rule",
            "digest_mass_selection",
        )
    }


def scientific_producer_paths() -> list[Path]:
    """List actual loaded scientific source files, including dependency code."""
    modules = (
        aa_constants,
        atom,
        modification,
        base_constants,
        fragment,
        mass_calc,
        annotate,
        parser,
        mass_equivalent,
        peptides,
        window_scoring,
        composition_reachability,
        fragment_constraint_batch,
    )
    paths = {str(Path(module.__file__).resolve()) for module in modules}
    paths.add(str(Path(base_constants.CONST_FILE_FOLDER, "common_constants.yaml").resolve()))
    paths.add(str(Path(__file__).resolve()))
    return sorted(paths)


def _insert_reference_batch(db: sqlite3.Connection, rows: list[tuple]) -> None:
    db.executemany("INSERT INTO staged VALUES (?,?,?,?,?,?)", rows)
    db.execute("INSERT OR IGNORE INTO peptides(sequence,base_mass) SELECT DISTINCT sequence,base_mass FROM staged")
    db.execute("""INSERT INTO occurrences
        SELECT p.id,s.reference_id,s.start0,s.end0,s.protein_nterm
        FROM staged s JOIN peptides p ON p.sequence=s.sequence""")
    db.execute("DELETE FROM staged")
    db.commit()
    rows.clear()


def _backup_reference_index(db: sqlite3.Connection, destination: Path) -> None:
    """Stream SQLite pages to private experiment-root storage without serialization."""
    with closing(sqlite3.connect(destination)) as output:
        output.execute("PRAGMA journal_mode=MEMORY")
        output.execute("PRAGMA synchronous=OFF")
        db.backup(output)


@contextmanager
def _unpublished_reference_index(
    index_path: Path,
    max_index_bytes: int | None,
    *,
    compact: bool = False,
) -> Iterator[sqlite3.Connection]:
    """Publish durable bytes, optionally packing key-adjacent rows before writing."""
    directory = Path(tempfile.mkdtemp(dir=index_path.parent, prefix=f".{index_path.name}."))
    temporary = directory / "index.sqlite"
    with closing(sqlite3.connect(":memory:")) as db:
        # Keep failure artifacts private; only successful, durable bytes publish.
        db.execute("PRAGMA page_size=32768")
        if max_index_bytes is not None:
            page_size = db.execute("PRAGMA page_size").fetchone()[0]
            _require(not max_index_bytes < page_size, "RAM index budget must accommodate at least one SQLite page")
            db.execute(f"PRAGMA max_page_count={max_index_bytes // page_size}")
        db.execute("PRAGMA journal_mode=MEMORY")
        db.execute("PRAGMA synchronous=OFF")
        try:
            yield db
        except BaseException as error:
            try:
                db.rollback()
                _backup_reference_index(db, temporary)
            except (sqlite3.Error, OSError) as backup_error:
                error.add_note(f"Private partial index backup failed at {temporary}: {backup_error}")
            raise
        if compact:
            db.execute("VACUUM INTO ?", (str(temporary),))
        else:
            _backup_reference_index(db, temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    descriptor = os.open(index_path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        published = _index_file_state(temporary)[:4]
        index_path.hardlink_to(temporary)
        try:
            temporary.unlink()
            directory.rmdir()
            os.fsync(descriptor)
        except BaseException as error:
            try:
                if _index_file_state(index_path)[:4] == published:
                    index_path.unlink()
                    os.fsync(descriptor)
                else:
                    error.add_note("Published path changed before rollback; the replacement was not removed")
            except OSError as rollback_error:
                error.add_note(f"Publication rollback could not be durably confirmed: {rollback_error}")
            raise
    finally:
        os.close(descriptor)


def build_reference_index(
    fasta_paths: Iterable[Path],
    index_path: Path,
    settings: ScreenSettings = ScreenSettings(),
    *,
    native_digest: Path,
    max_index_bytes: int | None = None,
) -> dict:
    """Build a tryptic reference occurrence index in RAM and publish it durably.

    Every protein occurrence and initiator-methionine clipping route is retained.
    A completion marker is committed only after every input protein is consumed.
    The private database is closed and fsynced before exclusive publication;
    interrupted builds never expose a completed index at the destination.

    Parameters
    ----------
    fasta_paths : sequence of pathlib.Path
        Complete reference partitions to enumerate.
    index_path : pathlib.Path
        Exclusive destination for the completed SQLite index.
    settings : ScreenSettings
        Frozen search chemistry and digestion limits.
    native_digest : Path
        Bound native-engine residue masses and exact digestion arithmetic.
    max_index_bytes : int or None
        Upper bound on main-database pages during the RAM build. Temporary
        sorting, SQLite bookkeeping and Python memory require additional job
        memory. Exceeding the page budget fails without publishing an index.
    """
    index_path = Path(index_path)
    if index_path.exists():
        raise FileExistsError(index_path)
    inputs = [_file_identity(path) for path in fasta_paths]
    digest_identity = _file_identity(native_digest)
    digest_definition = json.loads(Path(native_digest).read_text())
    validate_native_digest(digest_definition, settings)
    with _unpublished_reference_index(index_path, max_index_bytes) as db:
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("PRAGMA cache_size=-262144")
        db.executescript("""CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
            CREATE TABLE peptides(id INTEGER PRIMARY KEY,sequence TEXT UNIQUE,base_mass REAL NOT NULL);
            CREATE TABLE occurrences(peptide_id INTEGER NOT NULL,reference_id TEXT NOT NULL,start0 INTEGER NOT NULL,
                end0 INTEGER NOT NULL,protein_nterm INTEGER NOT NULL);
            CREATE TEMP TABLE staged(sequence TEXT,base_mass REAL,reference_id TEXT,start0 INTEGER,end0 INTEGER,protein_nterm INTEGER);""")
        pending = []
        proteins = occurrences = 0
        excluded_intervals = nonstandard_proteins = 0
        unsupported_residues = set()
        for source, path in enumerate(fasta_paths):
            with fasta.read(str(path)) as records:
                for description, sequence in records:
                    proteins += 1
                    unsupported = set(sequence) - set(PHYSICAL_AA_MASS)
                    unsupported_residues.update(unsupported)
                    nonstandard_proteins += bool(unsupported)
                    intervals = set(
                        parser.icleave(
                            sequence,
                            parser.psims_rules[settings.enzyme_rule],
                            missed_cleavages=settings.missed_cleavages,
                            min_length=settings.min_length,
                            max_length=settings.max_length,
                        )
                    )
                    if sequence.startswith("M"):
                        intervals.update(
                            (start + 1, peptide)
                            for start, peptide in parser.icleave(
                                sequence[1:],
                                parser.psims_rules[settings.enzyme_rule],
                                missed_cleavages=settings.missed_cleavages,
                                min_length=settings.min_length,
                                max_length=settings.max_length,
                            )
                            if start == 0
                        )
                    for start, peptide in sorted(intervals):
                        if set(peptide) - set(PHYSICAL_AA_MASS):
                            excluded_intervals += 1
                            continue
                        if not native_digest_eligible(peptide, settings, digest_definition):
                            continue
                        mass = _chemistry(peptide, "", "", settings, protein_nterm=False)[2]
                        pending.append(
                            (
                                peptide,
                                mass,
                                f"{source}:{description.split()[0]}",
                                start,
                                start + len(peptide),
                                int(start == 0 or (start == 1 and sequence.startswith("M"))),
                            )
                        )
                        occurrences += 1
                    if len(pending) >= 32768:
                        _insert_reference_batch(db, pending)
        if pending:
            _insert_reference_batch(db, pending)
        db.executescript("""CREATE INDEX peptide_mass ON peptides(base_mass);
            CREATE INDEX occurrence_peptide ON occurrences(peptide_id);""")
        _require(
            _file_identity(native_digest) == digest_identity,
            "Native digestion definition changed during reference construction",
        )
        metadata = {
            "inputs": inputs,
            "settings": asdict(settings),
            "proteins": proteins,
            "occurrences": occurrences,
            "status": "complete",
            "native_digest": digest_definition,
            "native_digest_input": digest_identity,
            "scientific_definitions": reference_index_scientific_definitions(current_scientific_definitions()),
            "declared_alphabet": "".join(sorted(PHYSICAL_AA_MASS)),
            "nonstandard_proteins": nonstandard_proteins,
            "excluded_nonstandard_intervals": excluded_intervals,
            "unsupported_reference_residues": sorted(unsupported_residues),
            "storage": {
                name: db.execute(f"PRAGMA {name}").fetchone()[0]
                for name in ("page_size", "max_page_count", "journal_mode", "synchronous", "cache_size", "temp_store")
            },
            "storage_backend": "memory_with_private_file_backup",
            "publication": "private_close_fsync_exclusive_hardlink_directory_fsync",
        }
        db.execute("INSERT INTO metadata VALUES ('completion',?)", (json.dumps(metadata, sort_keys=True),))
        db.commit()
        return metadata


def _fragment_filtered_routes(
    routes: dict,
    observation: ScreenObservation,
    settings: ScreenSettings,
    constraints: Iterable[tuple[str, float]],
    deadline: float | None,
) -> Iterator[tuple]:
    observed, columns, offsets = _fragment_constraint_arrays(constraints)
    iterator = iter(routes)
    while batch := list(itertools.islice(iterator, 1024)):
        _require(deadline is None or not time.monotonic() >= deadline, "screen_deadline", error=TimeoutError)
        records = []
        for ordinal, (_, sequence, acetyl, mods, sites) in enumerate(batch):
            canonical_mods, canonical_sites, _ = _chemistry(
                sequence,
                mods,
                sites,
                settings,
                protein_nterm=bool(acetyl),
            )
            records.append(
                {
                    "sequence": sequence,
                    "mods": canonical_mods,
                    "mod_sites": canonical_sites,
                    "charge": observation.charge,
                    "nAA": len(sequence),
                    "query_ordinal": ordinal,
                }
            )
        frame = pd.DataFrame(records).sort_values("nAA", ignore_index=True)
        matrix = create_fragment_mz_dataframe(frame, list(FRAGMENT_TYPES))
        _require(
            set(frame.query_ordinal) == set(range(len(batch))),
            "Package fragment prefilter lost indexed form ownership",
        )
        compatible = compatible_fragment_rows(
            matrix.to_numpy(),
            frame.frag_start_idx.to_numpy(dtype=np.int64),
            frame.frag_stop_idx.to_numpy(dtype=np.int64),
            observed,
            columns,
            offsets,
            settings.fragment_ppm,
        )
        admitted = set(frame.loc[compatible, "query_ordinal"])
        for ordinal, route in enumerate(batch):
            if ordinal in admitted:
                yield route


def _indexed_routes(
    db: sqlite3.Connection, observation: ScreenObservation, settings: ScreenSettings
) -> Iterator[tuple]:
    routes = {}
    for neutral_low, neutral_high in precursor_neutral_windows(observation, settings):
        for acetyl in (0, 1):
            for oxidations in range(settings.max_variable_mods - acetyl + 1):
                delta = acetyl * MOD_MASS[ACETYL] + oxidations * MOD_MASS[OXIDATION]
                rows = db.execute(
                    "SELECT id FROM peptides WHERE base_mass BETWEEN ? AND ?",
                    (
                        float(np.nextafter(neutral_low - delta, -np.inf)),
                        float(np.nextafter(neutral_high - delta, np.inf)),
                    ),
                )
                for (peptide_id,) in rows:
                    routes.setdefault(peptide_id, set()).add((acetyl, oxidations))
    for identifiers in itertools.batched(sorted(routes), 512, strict=False):
        placeholders = ",".join("?" for _ in identifiers)
        rows = db.execute(
            f"SELECT id,sequence FROM peptides WHERE id IN ({placeholders}) ORDER BY id",  # noqa: S608 -- fixed SQL identifiers or escaped file paths; query values are bound
            identifiers,
        )
        for peptide_id, sequence in rows:
            methionines = [i for i, aa in enumerate(sequence, 1) if aa == "M"]
            for acetyl, oxidations in sorted(routes[peptide_id]):
                for oxidized in itertools.combinations(methionines, oxidations):
                    assignments = [(i, OXIDATION) for i in oxidized] + ([(0, ACETYL)] if acetyl else [])
                    assignments.sort()
                    mods = ";".join(name for _, name in assignments)
                    sites = ";".join(str(site) for site, _ in assignments)
                    yield peptide_id, sequence, acetyl, mods, sites


def _indexed_forms(
    db: sqlite3.Connection,
    observation: ScreenObservation,
    settings: ScreenSettings,
    fragment_constraints: Iterable[tuple[str, float]] | None,
    deadline: float | None,
) -> Iterator[ReferenceForm]:
    routes = _indexed_routes(db, observation, settings)
    if fragment_constraints is not None:
        routes = _fragment_filtered_routes(routes, observation, settings, fragment_constraints, deadline)
    for peptide_id, sequence, acetyl, mods, sites in routes:
        for reference_id, start, end, terminal in db.execute(
            "SELECT reference_id,start0,end0,protein_nterm FROM occurrences WHERE peptide_id=? ORDER BY reference_id,start0,end0",
            (peptide_id,),
        ):
            if not acetyl or terminal:
                yield ReferenceForm(reference_id, sequence, mods, sites, start, end, bool(terminal))


def _unique_fragment_rows(fetched: list[tuple], seen: set[tuple]) -> list[tuple]:
    batch = []
    for row in fetched:
        key = row[1], row[2], row[3]
        if key not in seen:
            seen.add(key)
            batch.append(row)
    return batch


def _fragment_indexed_forms(  # noqa: PLR0913 -- explicit scientific inputs and resource controls
    db: sqlite3.Connection,
    cached: sqlite3.Connection,
    dtype: np.dtype,
    observation: ScreenObservation,
    settings: ScreenSettings,
    constraints: Iterable[tuple[str, float]] | None,
    deadline: float | None,
) -> Iterator[ReferenceForm]:
    packed = _fragment_constraint_arrays(constraints) if constraints is not None else None
    seen = set()
    for low, high in precursor_neutral_windows(observation, settings):
        _require(deadline is None or not time.monotonic() >= deadline, "screen_deadline", error=TimeoutError)
        cursor = cached.execute(
            "SELECT neutral_mass,peptide_id,mods,mod_sites,sequence,nAA,protein_nterm,fragments "
            "FROM forms WHERE neutral_mass BETWEEN ? AND ?",
            (low, high),
        )
        while fetched := cursor.fetchmany(1024):
            _require(deadline is None or not time.monotonic() >= deadline, "screen_deadline", error=TimeoutError)
            batch = _unique_fragment_rows(fetched, seen)
            if not batch:
                continue
            if packed is None:
                admitted = itertools.repeat(True)  # noqa: FBT003 -- repeated data value, not a flag
            else:
                lengths = np.asarray([row[5] - 1 for row in batch], dtype=np.int64)
                stops = np.cumsum(lengths)
                starts = np.concatenate((np.asarray([0], dtype=np.int64), stops[:-1]))
                matrix = np.concatenate(
                    [np.frombuffer(row[7], dtype=dtype).reshape(row[5] - 1, len(FRAGMENT_TYPES)) for row in batch]
                )
                observed, columns, offsets = packed
                admitted = compatible_fragment_rows(
                    matrix,
                    starts,
                    stops,
                    observed,
                    columns,
                    offsets,
                    settings.fragment_ppm,
                )
            for row, compatible in zip(batch, admitted, strict=False):
                if not compatible:
                    continue
                _, peptide_id, mods, sites, sequence, _, requires_terminal, _ = row
                for reference_id, start, end, terminal in db.execute(
                    "SELECT reference_id,start0,end0,protein_nterm FROM occurrences "
                    "WHERE peptide_id=? ORDER BY reference_id,start0,end0",
                    (peptide_id,),
                ):
                    if not requires_terminal or terminal:
                        yield ReferenceForm(reference_id, sequence, mods, sites, start, end, bool(terminal))


def _validate_reference_domain(metadata: dict, settings: ScreenSettings, label: str) -> None:
    if not {"native_digest", "scientific_definitions"}.issubset(metadata):
        raise ValueError(f"{label} lacks a completed native digestion domain")
    validate_native_digest(metadata["native_digest"], settings)
    if metadata["scientific_definitions"] != reference_index_scientific_definitions(current_scientific_definitions()):
        raise ValueError(f"{label} uses an incomplete or different digestion domain")


def reference_index_metadata(path: Path | str) -> dict:
    """Read completed SQLite or composite reference-index coverage metadata."""
    path = Path(path)
    if path.suffix == ".json":
        metadata = json.loads(path.read_text())
        partitions = metadata["partitions"]
        _require(
            [part["shard"] for part in partitions] == list(range(len(partitions))) and partitions,
            "Reference partition ownership is missing, duplicated or reordered",
        )
        for field in ("proteins", "occurrences"):
            _require(
                sum(part["metadata"][field] for part in partitions) == metadata[field],
                "Composite reference coverage totals disagree",
            )
        for part in partitions:
            _validate_reference_domain(part["metadata"], ScreenSettings(**metadata["settings"]), "Reference partition")
            _require(
                part["metadata"]["native_digest"] == metadata["native_digest"],
                "Reference partitions disagree on native digestion",
            )
    else:
        with closing(sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)) as db:
            row = db.execute("SELECT value FROM metadata WHERE key='completion'").fetchone()
        _require(row is not None, "Reference index has no completion record")
        metadata = json.loads(row[0])
        _validate_reference_domain(metadata, ScreenSettings(**metadata["settings"]), "Reference index")
    _require(metadata["status"] == "complete", "Reference index is incomplete")
    return metadata


def _index_file_state(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class ReferenceIndex:
    """Keep immutable completed reference shards open across owned observations.

    Parameters
    ----------
    path : pathlib.Path
        A complete SQLite index or the parent's provenance-bound composite
        manifest. Workflow validation verifies full digests before execution;
        this context additionally checks shard identities and actual metadata.
    immutable : bool
        Skip SQLite filesystem locking for immutable published artifacts.
        Physical file identities are rechecked on successful context exit;
        callers must publish results only after the context closes.
    fragment_indexes : dict[str, dict] | None
        Optional globally validated cache descriptors, keyed by canonical
        occurrence-index path. A composite may instead bind ``fragment_index``
        on every partition. Partial attachment is rejected, never a fallback.
    """

    def __init__(
        self, path: Path | str, *, immutable: bool = False, fragment_indexes: dict[str, dict] | None = None
    ) -> None:
        self.path = Path(path)
        self.immutable = immutable
        self._identities = {self.path: _index_file_state(self.path)}
        self.metadata = reference_index_metadata(self.path)
        self.connections = []
        self.fragment_indexes = fragment_indexes
        self.fragment_connections = []
        self.stack = ExitStack()
        self._verify_unchanged()

    def _verify_unchanged(self) -> None:
        for path, expected in self._identities.items():
            if _index_file_state(path) != expected:
                raise ValueError(f"Reference index changed while open: {path}")

    def _open_fragment_index(self, source: Path, expected: dict, identity: dict) -> tuple[sqlite3.Connection, np.dtype]:
        path = Path(identity["path"])
        state = _index_file_state(path)
        fields = ("inode", "size", "mtime_ns", "ctime_ns")
        _require(
            dict(zip(fields, state[1:], strict=True)) == identity["physical_state"]
            and state[2] == identity["size"]
            and (state[3] == identity["mtime_ns"]),
            "Fragment index identity changed",
        )
        self._identities.setdefault(path, state)
        cached = self.stack.enter_context(
            closing(
                sqlite3.connect(
                    f"{path.resolve().as_uri()}?mode=ro&immutable=1",
                    uri=True,
                )
            )
        )
        row = cached.execute("SELECT value FROM metadata WHERE key='completion'").fetchone()
        _require(row is not None, "Fragment index has no completed chemical domain")
        metadata = json.loads(row[0])
        source_state = dict(zip(fields, _index_file_state(source)[1:], strict=True))
        _require(
            metadata["status"] == "complete"
            and metadata["source"]["path"] == str(source.resolve())
            and (metadata["source"]["size"] == source_state["size"])
            and (metadata["source_portable_state"] == source_state)
            and (metadata["source_completion"] == expected)
            and (metadata["settings"] == expected["settings"])
            and (metadata["scientific_definitions"] == current_scientific_definitions())
            and (metadata["fragment_columns"] == list(FRAGMENT_TYPES))
            and (metadata["fragment_dtype"] == np.dtype(fragment.PEAK_MZ_DTYPE).str)
            and (metadata["fragment_order"] == "C")
            and (
                metadata["fragment_charge"]
                == max(expected["settings"]["max_charge"], *(int(kind.rsplit("_z", 1)[1]) for kind in FRAGMENT_TYPES))
            )
            and (metadata["candidate_prefilter_only"] is True),
            "Fragment index source, chemistry or representation changed",
        )
        cached.execute("PRAGMA cache_size=-8192")
        return cached, np.dtype(metadata["fragment_dtype"])

    def _entries_and_caches(self) -> tuple[list[tuple[Path, dict]], dict | None]:
        partitions = self.metadata.get("partitions")
        entries = (
            [(self.path, self.metadata)]
            if partitions is None
            else [(Path(part["index"]["path"]), part["metadata"]) for part in partitions]
        )
        caches = self.fragment_indexes
        if caches is None and partitions is not None and any("fragment_index" in part for part in partitions):
            _require(bool(all("fragment_index" in part for part in partitions)), "Fragment index coverage is partial")
            caches = {str(Path(part["index"]["path"]).resolve()): part["fragment_index"] for part in partitions}
        _require(
            caches is None or set(caches) == {str(path.resolve()) for path, _ in entries},
            "Fragment indexes do not cover the occurrence partitions exactly",
        )
        return entries, caches

    def _open_occurrence_index(self, path: Path, expected: dict, ordinal: int) -> sqlite3.Connection:
        _require(expected["status"] == "complete", "Reference shard is incomplete")
        current_identity = _index_file_state(path)
        partitions = self.metadata.get("partitions")
        if partitions is not None:
            identity = partitions[ordinal]["index"]
            stat = path.stat()
            _require(
                stat.st_size == identity["size"]
                and ("mtime_ns" not in identity or stat.st_mtime_ns == identity["mtime_ns"]),
                "Reference shard identity changed",
            )
        uri = f"{path.resolve().as_uri()}?mode=ro"
        if self.immutable:
            uri += "&immutable=1"
        db = self.stack.enter_context(closing(sqlite3.connect(uri, uri=True)))
        row = db.execute("SELECT value FROM metadata WHERE key='completion'").fetchone()
        _require(
            row is not None and json.loads(row[0]) == expected and (expected["settings"] == self.metadata["settings"]),
            "Reference shard coverage/settings changed",
        )
        self._identities.setdefault(path, current_identity)
        return db

    def __enter__(self) -> Self:
        _require(not self.connections, "Reference index context is already open")
        self._verify_unchanged()
        try:
            entries, caches = self._entries_and_caches()
            for ordinal, (path, expected) in enumerate(entries):
                self.connections.append(self._open_occurrence_index(path, expected, ordinal))
                self.fragment_connections.append(
                    None if caches is None else self._open_fragment_index(path, expected, caches[str(path.resolve())])
                )
            self._verify_unchanged()
        except BaseException:
            self.stack.close()
            self.connections.clear()
            self.fragment_connections.clear()
            raise
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None
    ) -> None:
        try:
            if self.immutable or any(self.fragment_connections):
                self._verify_unchanged()
        except (OSError, ValueError) as error:
            if exc_value is None:
                raise
            exc_value.add_note(f"Reference integrity check also failed: {error}")
        finally:
            self.stack.close()
            self.connections.clear()
            self.fragment_connections.clear()

    def forms(
        self,
        observation: ScreenObservation,
        settings: ScreenSettings,
        *,
        fragment_constraints: Iterable[tuple[str, float]] | None = None,
        deadline: float | None = None,
    ) -> Iterator[ReferenceForm]:
        """Stream precursor forms, optionally filtering fragments before occurrence reads.

        Parameters
        ----------
        observation : ScreenObservation
            Independently owned precursor and source spectrum.
        settings : ScreenSettings
            Frozen index and chemical constraints.
        fragment_constraints : sequence of tuple[str, float] | None
            Owned observed ions in package format. If supplied, reject routes
            by full frozen chemistry before fetching their protein locations;
            no nominal-mass or rewrite restriction is applied here.
        deadline : float | None
            Absolute monotonic deadline; exhaustion after it is not absence.

        Yields
        ------
        ReferenceForm
            Every physical occurrence of each surviving chemical form.
        """
        _require(
            self.connections and asdict(settings) == self.metadata["settings"],
            "Reference index is closed or settings differ",
        )
        for db, cached in zip(self.connections, self.fragment_connections, strict=True):
            _require(deadline is None or not time.monotonic() >= deadline, "screen_deadline", error=TimeoutError)
            if cached is None:
                yield from _indexed_forms(db, observation, settings, fragment_constraints, deadline)
            else:
                connection, dtype = cached
                yield from _fragment_indexed_forms(
                    db,
                    connection,
                    dtype,
                    observation,
                    settings,
                    fragment_constraints,
                    deadline,
                )
        _require(deadline is None or not time.monotonic() >= deadline, "screen_deadline", error=TimeoutError)

    def screen(
        self,
        observation: ScreenObservation,
        settings: ScreenSettings = ScreenSettings(),
        *,
        deadline: float | None = None,
        full_chemistry: bool = False,
    ) -> dict:
        """Screen one owner, optionally including chemical bridges outside backbone rewrites.

        Parameters
        ----------
        observation : ScreenObservation
            Independently owned source hypothesis and spectrum.
        settings : ScreenSettings
            Frozen index and screening settings.
        deadline : float | None
            Absolute monotonic deadline.
        full_chemistry : bool
            Include all frozen chemical explanations for reference-absence
            decisions. False evaluates the package backbone-rewrite domain.

        Returns
        -------
        dict
            Verified occurrence witnesses and explicit domain coverage.
        """
        _require(
            self.connections and asdict(settings) == self.metadata["settings"],
            "Reference index is closed or settings differ",
        )

        def compatible_forms() -> Iterator[ReferenceForm]:
            mods, sites, _ = _chemistry(
                observation.sequence,
                observation.mods,
                observation.mod_sites,
                settings,
                protein_nterm=observation.protein_nterm,
            )
            constraints = _constraints(observation, mods, sites, settings)
            yield from self.forms(observation, settings, fragment_constraints=constraints, deadline=deadline)

        compare = screen_complete_pairwise if full_chemistry else screen_pairwise
        result = compare(observation, compatible_forms(), settings, deadline=deadline)
        result["coverage"].update(
            reference_proteins=self.metadata["proteins"],
            reference_occurrences=self.metadata["occurrences"],
            reference_partitions=len(self.connections),
        )
        return result


def screen_index(
    observation: ScreenObservation,
    index_path: Path | str | ReferenceIndex,
    settings: ScreenSettings = ScreenSettings(),
    *,
    deadline: float | None = None,
) -> dict:
    """Screen SQLite/composite indexes, optionally reusing an open context."""
    try:
        if isinstance(index_path, ReferenceIndex):
            return index_path.screen(observation, settings, deadline=deadline)
        with ReferenceIndex(index_path) as index:
            return index.screen(observation, settings, deadline=deadline)
    except (ValueError, OSError, sqlite3.Error) as error:
        return {
            "observation_id": observation.observation_id,
            "fold": observation.fold,
            "run": observation.run,
            "scan": observation.scan,
            "status": "incomplete",
            "witnesses": [],
            "coverage": {"domain_exhausted": False},
            "reason": f"reference_index_unavailable: {error}",
        }
