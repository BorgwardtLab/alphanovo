"""Peptide-level, observation-owned reduction of matched reinjection searches."""

import csv
import hashlib
import inspect
import json
import math
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import matplotlib.pyplot as plt
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from alphanovo.utils.entrapment import ACCEPT_PROBABILITY, passes_percolator_probability
from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import dda_verification as dda
from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations import reinjection_raw_cache as raw_cache
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations import reinjection_screen_workflow as screen_workflow
from experiments.metaproteomics_explorations.manuscript import manuscript_style
from experiments.metaproteomics_explorations.pooled_comparison import _validated_manifest
from experiments.metaproteomics_explorations.reinjection_crossfit import ACCEPTANCE, retain_candidates
from experiments.metaproteomics_explorations.reinjection_index import (
    finalize_reference,
    reference_metadata,
    screen_complete_cohort,
)
from experiments.metaproteomics_explorations.reinjection_provenance import start_workspace, validate_screen_proof
from experiments.metaproteomics_explorations.reinjection_runtime import validate_search_runtime
from experiments.metaproteomics_explorations.reinjection_search_space import (
    BOUNDARY,
    searchable_product_forms,
    validate_search_construction,
)
from experiments.metaproteomics_explorations.validation import require as _require
from outputs import anchor_mapping_evidence as evidence
from scripts.dda_search import peptide_inputs

app = typer.Typer(no_args_is_help=True, add_completion=False)
STATES = frozenset({"complete_hit", "complete_no_hit", "incomplete", "invalid"})
FOLD_NUMBERS = {"A": {1, 4, 7, 10}, "B": {2, 5, 8, 11}, "C": {3, 6, 9, 12}}
ASSESSMENT_COLUMNS = (
    "reference_state",
    "comparison_state",
    "recovery_state",
    "same_spectrum_alternative",
    "elsewhere_alternative",
)
SUPPORT_COLUMNS = ("fold", "candidate_id", "observation_id", "state", "full_length", "witness")
SUPPORT_SCHEMA = pa.schema([(name, pa.bool_() if name == "full_length" else pa.string()) for name in SUPPORT_COLUMNS])
JOIN_POLICY = {
    "reported_psm_probability_minimum": ACCEPT_PROBABILITY,
    "probability_comparator": ">=",
    "probability_field": "Probability",
    "probability_aggregation": "inclusive reported PSM Probability >= 0.99 in every target search condition before counting or peptide deduplication",
    "psm": "target membership in independently Philosopher-filtered psm.tsv with reported Probability >= 0.99",
    "peptide": "literal Peptide membership in independently Philosopher-filtered peptide.tsv",
    "ion": "literal sequence, modified form and charge membership in independently Philosopher-filtered ion.tsv",
    "thresholds": {"psm": 0.01, "ion": 0.01, "peptide": 0.01},
    "target_only": True,
    "spectrum_unit": "acquisition run plus integer native scan; charge excluded",
}
SOURCE_POLICY = {
    "fields": ["Protein", "Mapped Proteins", "Assigned Modifications"],
    "assignment_report": "accepted PSM rows; peptide and ion reports establish independent acceptance, not assignments borrowed across observations",
    "accessions": "exact identifiers in bound target FASTA components; AN support additionally requires the intact I/L-normalized parent and an actually offered localized chemical form",
    "rejected_an_assignments": "reported AN accessions with no intact offered form are retained in the audit and excluded from AN support; valid reference alternatives retain reference support",
    "completeness": "Mapped Proteins column required; empty means no alternatives reported, missing cell remains unresolved; no claim of unreported biological provenance",
    "aggregation": "target observations passing the inclusive reported PSM Probability >= 0.99 threshold and the frozen report intersection, within fold/condition and declared literal or I/L-normalized sequence unit",
    "categories": "reference_shared if any reference; otherwise an_only if explicit AN and no unresolved assignment; otherwise unresolved",
    "shared_audit": "any accepted reference assignment AND any accepted AN assignment, including separate observations",
}


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _record(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _rows(path: Path, required: set[str]) -> Iterator[dict[str, str]]:
    csv.field_size_limit(sys.maxsize)
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if required - set(reader.fieldnames or ()):
            raise ValueError(f"{path}: missing fields {sorted(required - set(reader.fieldnames or ()))}")
        yield from reader


def _proteins(row: dict) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            part.strip().split()[0]
            for value in (row["Protein"], row["Mapped Proteins"])
            for part in (value or "").split(",")
            if part.strip()
        )
    )


def _target(row: dict) -> bool:
    return not (row["Protein"] or "").startswith(dda.DECOY_PREFIX)


def _ion_key(row: dict, *, psm: bool) -> tuple[str, str, int]:
    sequence = row["Peptide" if psm else "Peptide Sequence"]
    modified = row["Modified Peptide" if psm else "Modified Sequence"] or sequence
    charge = int(row["Charge"])
    _require(not charge < 1, "Nonpositive ion charge")
    return sequence, modified, charge


def _spectrum_owner(row: dict, runs: set[str]) -> tuple[str, int, int]:
    parts = row["Spectrum"].rsplit(".", 3)
    if len(parts) != 4:
        raise ValueError(f"Malformed Spectrum {row['Spectrum']}")
    run, first, last, charge = parts
    if run not in runs or not all(part.isdigit() for part in (first, last, charge)):
        raise ValueError(f"Unexpected run/scan/charge {row['Spectrum']}")
    scan, final_scan, charge = int(first), int(last), int(charge)
    if scan < 1 or scan != final_scan or charge != int(row["Charge"]):
        raise ValueError(f"Unexpected run/scan/charge {row['Spectrum']}")
    return run, scan, charge


def _appended_form_inventory(
    products: pd.DataFrame, appended_accessions: set[str], settings: screen.ScreenSettings
) -> dict[str, set[tuple[str, str, str]]]:
    owners = products[["candidate_id", "protein_id", "parent_sequence"]].rename(columns={"parent_sequence": "sequence"})
    validate_candidate_products(products, owners)
    _require(
        bool(set(products.protein_id) <= appended_accessions),
        "Offered AN forms have accessions outside the bound additions",
    )
    inventory = {protein: set() for protein in appended_accessions}
    for product in products.to_dict("records"):
        for form in searchable_product_forms(product, settings):
            mods, sites, _ = screen._chemistry(form.sequence, form.mods, form.mod_sites, settings, protein_nterm=False)
            inventory[product["protein_id"]].add((normalize_peptide_sequence(form.sequence), mods, sites))
    return inventory


@lru_cache(maxsize=65536)
def _reported_form(sequence: str, assigned_modifications: str, settings: screen.ScreenSettings) -> tuple[str, str, str]:
    translator = evidence.MSFraggerModificationTranslator(list(evidence.MOD_UNITS), 0.0001, {})
    translated = translator.translate(pd.DataFrame([{"_tmp_mods": assigned_modifications}])).iloc[0]
    mods, sites, _ = screen._chemistry(sequence, translated.mods, translated.mod_sites, settings, protein_nterm=True)
    return normalize_peptide_sequence(sequence), mods, sites


def _source_assignments(
    row: dict, reference_accessions: set[str], offered_forms: dict, settings: screen.ScreenSettings
) -> dict:
    proteins = _proteins(row)
    reference = any(protein in reference_accessions for protein in proteins)
    reported = [protein for protein in proteins if protein in offered_forms]
    supported = []
    if reported:
        form = _reported_form(row["Peptide"], row["Assigned Modifications"], settings)
        supported = [protein for protein in reported if form in offered_forms[protein]]
    rejected = [protein for protein in reported if protein not in supported]
    unknown = [protein for protein in proteins if protein not in reference_accessions and protein not in offered_forms]
    unresolved = not row["Protein"] or row["Mapped Proteins"] is None or bool(unknown) or not (reference or supported)
    return {
        "appended_assignment": bool(supported),
        "protein_ids": json.dumps(proteins),
        "appended_protein_ids": json.dumps(supported),
        "rejected_appended_protein_ids": json.dumps(rejected),
        "reference_assignment": reference,
        "unresolved_assignment": unresolved,
        "unresolved_protein_ids": json.dumps(unknown),
        "mapped_proteins_complete": row["Mapped Proteins"] is not None,
    }


def accepted_observations(  # noqa: PLR0913 -- explicit scientific inputs and resource controls
    psm: Path,
    ion: Path,
    peptide: Path,
    runs: set[str],
    fold: str,
    arm: str,
    *,
    reference_accessions: set[str],
    appended_accessions: set[str],
    searchable_products: pd.DataFrame,
    settings: screen.ScreenSettings,
) -> pd.DataFrame:
    """Intersect independently accepted peptide, ion and PSM reports before normalization.

    Report membership, not rounded Probability, implements the frozen nominal
    filters. A peptide-level row alone cannot create a spectrum or run owner.
    Original report rows preserve scores, modifications and all source assignments.

    Parameters
    ----------
    psm, ion, peptide : Path
        Independently filtered Philosopher reports.
    runs : set of str
        Held-out acquisition owners.
    fold, arm : str
        Matched search ownership.
    reference_accessions, appended_accessions : set of str
        Identifiers from the bound target FASTA components.
    searchable_products : pandas.DataFrame
        Bound intact AN inventory, including native localized modification forms.
        The standard search uses an empty table with the same schema.
    settings : ScreenSettings
        Frozen chemistry and search limits.

    Returns
    -------
    pandas.DataFrame
        Report-owned observations, acceptance flags and audited source support.
    """
    offered_forms = _appended_form_inventory(searchable_products, appended_accessions, settings)
    peptides = defaultdict(list)
    for row in _rows(peptide, {"Peptide", "Protein", "Probability"}):
        if _target(row):
            peptides[row["Peptide"]].append(row)
    ions = defaultdict(list)
    for row in _rows(ion, {"Peptide Sequence", "Modified Sequence", "Charge", "Protein", "Probability"}):
        if _target(row):
            ions[_ion_key(row, psm=False)].append(row)
    output = []
    seen = set()
    for ordinal, row in enumerate(
        _rows(
            psm,
            {
                "Spectrum",
                "Peptide",
                "Modified Peptide",
                "Assigned Modifications",
                "Charge",
                "Protein",
                "Mapped Proteins",
                "Probability",
            },
        )
    ):
        owner = _spectrum_owner(row, runs)
        run, scan, charge = owner
        if owner in seen:
            raise ValueError(f"Duplicate spectrum-charge identity {owner}")
        seen.add(owner)
        sequence, modified, charge = _ion_key(row, psm=True)
        target = _target(row)
        peptide_pass = sequence in peptides
        ion_pass = (sequence, modified, charge) in ions
        _require(
            arm != "standard" or not target or (not any(protein in appended_accessions for protein in _proteins(row))),
            "AN- report contains appended assignment",
        )
        assignments = _source_assignments(row, reference_accessions, offered_forms, settings)
        output.append(
            {
                "observation_id": f"{fold}:{arm}:{run}:{scan}:{charge}",
                "fold": fold,
                "arm": arm,
                "run": run,
                "scan": scan,
                "charge": charge,
                "spectrum": row["Spectrum"],
                "sequence": sequence,
                "normalized_sequence": normalize_peptide_sequence(sequence),
                "modified_form": modified,
                "target": target,
                "psm_report_member": True,
                "peptide_pass": peptide_pass,
                "ion_pass": ion_pass,
                "accepted": target and peptide_pass and ion_pass and passes_percolator_probability(row["Probability"]),
                **assignments,
                "primary_protein": row["Protein"],
                "psm_report_row": ordinal + 2,
                "psm_raw": json.dumps(row, sort_keys=True),
                "ion_raw": json.dumps(ions.get((sequence, modified, charge), []), sort_keys=True),
                "peptide_raw": json.dumps(peptides.get(sequence, []), sort_keys=True),
            }
        )
    columns = [
        "observation_id",
        "fold",
        "arm",
        "run",
        "scan",
        "charge",
        "spectrum",
        "sequence",
        "normalized_sequence",
        "modified_form",
        "target",
        "psm_report_member",
        "peptide_pass",
        "ion_pass",
        "accepted",
        "appended_assignment",
        "protein_ids",
        "primary_protein",
        "psm_report_row",
        "psm_raw",
        "ion_raw",
        "peptide_raw",
        "reference_assignment",
        "unresolved_assignment",
        "unresolved_protein_ids",
        "mapped_proteins_complete",
        "appended_protein_ids",
        "rejected_appended_protein_ids",
    ]
    return pd.DataFrame(output, columns=columns)


def source_summary(observations: pd.DataFrame, unit: str) -> pd.DataFrame:
    """Partition accepted peptide identities while retaining overlapping source flags."""
    _require(
        unit in {"sequence", "normalized_sequence"},
        "Source counting unit must be literal or I/L-normalized sequence",
    )
    flags = ["reference_assignment", "appended_assignment", "unresolved_assignment"]
    accepted = observations.loc[observations.accepted]
    grouped = accepted.groupby(["fold", "arm", unit], as_index=False)[flags].any()
    grouped["shared_source"] = grouped.reference_assignment & grouped.appended_assignment
    grouped["source_category"] = "unresolved"
    grouped.loc[grouped.appended_assignment & ~grouped.unresolved_assignment, "source_category"] = "an_only"
    grouped.loc[grouped.reference_assignment, "source_category"] = "reference_shared"
    return grouped


def source_counts(observations: pd.DataFrame, fold: str, run: str | None = None) -> dict:
    frame = observations.loc[observations.fold.eq(fold)]
    if run is not None:
        frame = frame.loc[frame.run.eq(run)]
    counts = {}
    for unit, label in (("sequence", "literal"), ("normalized_sequence", "normalized")):
        sources = source_summary(frame, unit)
        for arm, name in (("standard", "an_minus"), ("augmented", "an_plus")):
            part = sources.loc[sources.arm.eq(arm)]
            for category in ("reference_shared", "an_only", "unresolved"):
                counts[f"{name}_{label}_{category}"] = int(part.source_category.eq(category).sum())
            counts[f"{name}_{label}_shared_source_audit"] = int(part.shared_source.sum())
            counts[f"{name}_{label}_unresolved_assignment_audit"] = int(part.unresolved_assignment.sum())
    return counts


def combine_states(states: Iterable[str]) -> str:
    """Require complete coverage before publishing a negative explanation."""
    values = list(states)
    _require(not any(value not in STATES for value in values), "Unknown matching completion state")
    if "invalid" in values:
        return "invalid"
    if "incomplete" in values or not values:
        return "incomplete"
    return "complete_hit" if "complete_hit" in values else "complete_no_hit"


def conventional_summary(observations: pd.DataFrame, fold: str, run: str | None = None) -> dict:
    frame = observations.loc[observations["accepted"] & observations["fold"].eq(fold)]
    if run is not None:
        frame = frame.loc[frame["run"].eq(run)]
    minus = frame.loc[frame["arm"].eq("standard")]
    plus = frame.loc[frame["arm"].eq("augmented")]
    a, b = set(minus.normalized_sequence), set(plus.normalized_sequence)
    result = {
        "fold": fold,
        "run": run,
        "shared_sequences": len(a & b),
        "gains": len(b - a),
        "losses": len(a - b),
        "net_change": len(b) - len(a),
    }
    literal_minus, literal_plus = set(minus.sequence), set(plus.sequence)
    result.update(
        literal_shared_sequences=len(literal_minus & literal_plus),
        literal_gains=len(literal_plus - literal_minus),
        literal_losses=len(literal_minus - literal_plus),
        literal_net_change=len(literal_plus) - len(literal_minus),
    )
    for label, part in (("an_minus", minus), ("an_plus", plus)):
        result.update(
            {
                f"{label}_accepted_psms": len(part),
                f"{label}_distinct_spectra": len(part[["run", "scan"]].drop_duplicates()),
                f"{label}_sequences": part.normalized_sequence.nunique(),
                f"{label}_literal_sequences": part.sequence.nunique(),
                f"{label}_appended_sequences": part.loc[part.appended_assignment, "normalized_sequence"].nunique(),
            }
        )
        appended = part.loc[part.appended_assignment]
        result[f"{label}_appended_psms"] = len(appended)
        result[f"{label}_appended_distinct_spectra"] = len(appended[["run", "scan"]].drop_duplicates())
    return result


def candidate_recovery(candidates: pd.DataFrame, observations: pd.DataFrame, support: pd.DataFrame) -> pd.DataFrame:
    """Count each frozen intact candidate once; literal and ambiguous support remain separate.

    Pairwise support rows contain candidate_id, observation_id, state, full_length
    and witnesses. Exact recovery is literal full-length sequence identity, not
    I/L-normalized identity or a native substring accession annotation.
    """
    _require(not candidates[["fold", "candidate_id"]].duplicated().any(), "Duplicate frozen candidate ID")
    accepted = observations.loc[observations.accepted & observations.arm.eq("augmented")].set_index("observation_id")
    candidate_owners = set(zip(candidates.fold, candidates.candidate_id, strict=True))
    support_owners = set(zip(support.fold, support.candidate_id, strict=True))
    _require(
        set(support.observation_id) <= set(accepted.index) and support_owners <= candidate_owners,
        "Recovery support has unknown candidate/fold or unaccepted observation",
    )
    _require(bool(support.full_length.eq(other=True).all()), "Candidate recovery supports only intact offered AN forms")
    groups = dict(iter(support.groupby(["fold", "candidate_id"])))
    rows = []
    for candidate in candidates.to_dict("records"):
        matches = groups.get((candidate["fold"], candidate["candidate_id"]), support.iloc[:0])
        exact, ambiguous, absent = set(), set(), set()
        states = []
        for pair in matches.to_dict("records"):
            observation = accepted.loc[pair["observation_id"]]
            _require(observation["fold"] == candidate["fold"], "Recovery support crosses folds")
            states.append(pair["state"])
            if pair["state"] != "complete_hit":
                continue
            run = observation["run"]
            literal_forms = json.loads(candidate["literal_sequences"])
            if observation["sequence"] in literal_forms:
                exact.add(run)
            else:
                ambiguous.add(run)
            if observation.get("reference_state") == "complete_no_hit":
                absent.add(run)
        coverage = recovery_coverage_state([candidate.get("recovery_coverage_state", "incomplete")])
        state = combine_states([coverage, *states])
        rows.append(
            {
                **candidate,
                "support_state": state,
                "exact_full_length_recovered": bool(exact),
                "ambiguous_full_length_support": bool(ambiguous),
                "full_length_recovered_at_least_once": bool(exact | ambiguous),
                "fully_screened_reference_absent_recovery": bool(absent),
                "exact_runs": json.dumps(sorted(exact)),
                "ambiguous_runs": json.dumps(sorted(ambiguous)),
                "reference_absent_runs": json.dumps(sorted(absent)),
            }
        )
    columns = [
        *candidates.columns,
        "support_state",
        "exact_full_length_recovered",
        "ambiguous_full_length_support",
        "full_length_recovered_at_least_once",
        "fully_screened_reference_absent_recovery",
        "exact_runs",
        "ambiguous_runs",
        "reference_absent_runs",
    ]
    return pd.DataFrame(rows, columns=columns)


def recovery_coverage_state(states: Iterable[str]) -> str:
    """Propagate exhausted coverage without borrowing another candidate's hit."""
    state = combine_states(states)
    return "complete_no_hit" if state == "complete_hit" else state


def searchable_candidate_forms(
    products: pd.DataFrame, settings: screen.ScreenSettings
) -> Iterator[screen.ReferenceForm]:
    """Use the intact candidate forms actually offered by the native index."""
    _require(
        bool(products.full_length.eq(other=True).all()), "Candidate form inventory contains non-intact AN products"
    )
    for product in products.loc[products.searchable].to_dict("records"):
        yield from searchable_product_forms(product, settings)


def _validate_intact_product(product: dict, parent: dict) -> None:
    _require(
        parent["protein_id"] == product["protein_id"] and parent["sequence"] == product["parent_sequence"],
        "Intact AN product changed its frozen parent candidate",
    )
    start, end = product["parent_start0"], product["parent_end0"]
    _require(
        start == 0 and end == len(parent["sequence"]) and (product["sequence"] == parent["sequence"]),
        "Intact AN product changed its complete parent sequence or interval",
    )
    _require(
        product["search_start0"] == len(BOUNDARY) and product["search_end0"] == len(BOUNDARY) + end,
        "Intact AN product has incompatible encoded search coordinates",
    )


def validate_candidate_products(products: pd.DataFrame, candidates: pd.DataFrame) -> None:
    """Validate intact native products against frozen candidate ownership.

    Parameters
    ----------
    products : pandas.DataFrame
        Native product inventory with complete parent and encoded intervals.
    candidates : pandas.DataFrame
        Frozen candidate identifiers, accessions and complete parent sequences.

    Raises
    ------
    ValueError
        A product is partial, has artificial terminal chemistry or changes its
        frozen parent identity or encoded search interval.
    """
    required = {
        "candidate_id",
        "protein_id",
        "parent_sequence",
        "sequence",
        "parent_start0",
        "parent_end0",
        "search_start0",
        "search_end0",
        "protein_nterm",
        "full_length",
        "searchable",
    }
    _require(
        not required - set(products.columns), "Intact AN products lack candidate, interval or searchability provenance"
    )
    _require(
        not candidates.candidate_id.duplicated().any() and (not candidates.protein_id.duplicated().any()),
        "Frozen candidates have ambiguous candidate/accession owners",
    )
    _require(
        bool(products[["protein_nterm", "full_length", "searchable"]].isin([True, False]).all().all()),
        "Intact AN product flags are missing or invalid",
    )
    _require(not products.protein_nterm.any(), "Artificial AN entries cannot establish biological protein N-termini")
    owners = candidates.set_index("candidate_id").to_dict("index")
    _require(bool(products.full_length.all()), "AN products must be intact full-length parent candidates")
    _require(
        not products.duplicated(["candidate_id", "protein_id"]).any(), "Intact AN product repeats a parent candidate"
    )
    for product in products.to_dict("records"):
        parent = owners.get(product["candidate_id"])
        _require(parent is not None, "Intact AN product changed its frozen parent candidate")
        _validate_intact_product(product, parent)


def _validated_search_database(completed: dict, database: dict, stage: Path) -> dict:
    reference = database["outputs"]["decoys"]
    if completed["arm"] == "standard" and "search_database" not in completed["outputs"]:
        return reference
    private = completed["outputs"]["search_database"]
    dda._validate_file_identity(private, "private search database")
    _require(
        Path(private["path"]).resolve().is_relative_to(stage)
        and (not any(private[key] != reference[key] for key in ("sha256", "size"))),
        "Private search database differs from its bound target/decoy input",
    )
    identity = completed["outputs"]["intact_index_proofs"]
    proof_path = stage / "intact_index_proofs.json"
    dda._validate_file_identity(identity, "searched intact index proofs")
    _require(
        Path(identity["path"]).resolve() == proof_path, "Intact index proofs belong to a different search workspace"
    )
    peptide_inputs.validate_index_proof_manifest(
        stage,
        completed["command"],
        stage / "fragger.params",
        private,
        int(completed["settings"]["workflow"]["msfragger.misc.slice-db"]),
    )
    return private


def _validate_search_batch(  # noqa: PLR0913 -- explicit scientific inputs and stage state
    *,
    arm: str,
    completions: list[dict],
    constructions: dict,
    fold: str,
    heldout: set[str],
    preflight: dict,
    preflight_path: Path,
    root: Path,
    runs: list[dict],
    runtime: dict,
    settings: list[dict],
) -> None:
    path = root / f"searches/{fold}/{arm}/COMPLETE.json"
    completed = _json(path)
    dda._validate_file_identity(completed["runtime"], "executed search runtime")
    _require(
        completed["runtime"] == runtime and completed["binding"]["runtime"] == runtime,
        "Matched searches use different or stale enabled runtimes",
    )
    if completed["fold"] != fold or completed["arm"] != arm or set(completed["heldout_runs"]) != heldout:
        raise ValueError(f"Invalid completed search ownership {path}")
    dda._validate_file_identity(completed["inputs"], "search preflight")
    _require(
        Path(completed["inputs"]["path"]).resolve() == preflight_path,
        "Search uses another experiment preflight",
    )
    for key in ("database", "workflow", "manifest"):
        dda._validate_file_identity(completed[key], key)
    db_path = root / f"databases/{fold}/{arm}/COMPLETE.json"
    _require(
        Path(completed["database"]["path"]).resolve() == db_path,
        "Search database belongs to another fold or arm",
    )
    db = _json(db_path)
    _require(db["binding"]["fold"] == fold and db["binding"]["arm"] == arm, "Database ownership differs")
    constructions[arm] = validate_search_construction(db, preflight["settings"])
    for identity in db["outputs"].values():
        dda._validate_file_identity(identity, "database output")
    search_database = _validated_search_database(completed, db, path.parent)
    actual_workflow = dict(
        line.split("=", 1)
        for line in Path(completed["workflow"]["path"]).read_text().splitlines()
        if line and not line.startswith("#") and "=" in line
    )
    expected_workflow = dict(preflight["settings"]["workflow"])
    expected_workflow["database.db-path"] = search_database["path"]
    _require(actual_workflow == expected_workflow, "Executed workflow differs from frozen scientific settings")
    manifest = _validated_manifest(
        Path(completed["manifest"]["path"]),
        {row["run"]: (row["mzml"]["sha256"], row["mzml"]["size"]) for row in runs if row["run"] in heldout},
    )
    _require(
        not any(value != [dda.EXPERIMENT_NAME, "", "DDA"] for value in manifest.values()),
        "Held-out rescoring population was split or changed",
    )
    _require(
        arm != "standard"
        or not any(db["outputs"]["fasta"][key] != preflight["basis"][key] for key in ("sha256", "size")),
        "AN- FASTA differs from the frozen baseline",
    )
    for key in ("psm", "ion", "peptide", "filter_log", "raw_scores"):
        identity = completed["outputs"][key]
        dda._validate_file_identity(identity, key)
        _require(
            bool(Path(identity["path"]).resolve().is_relative_to(path.parent)),
            "Search output outside its matched batch",
        )
    raw_scores = _json(Path(completed["outputs"]["raw_scores"]["path"]))
    _require(bool(raw_scores["files"]), "Target/decoy score population is missing")
    for identity in raw_scores["files"]:
        dda._validate_file_identity(identity, "raw target/decoy scores")
        _require(
            bool(Path(identity["path"]).resolve().is_relative_to(path.parent)),
            "Raw scores belong to another search",
        )
    settings.append(completed["settings"])
    completions.append(completed)


def _validate_discovery_fold(  # noqa: PLR0913 -- explicit scientific inputs and stage state
    *,
    candidates: list[pd.DataFrame],
    fold: str,
    numbers: tuple[int, ...],
    ownership: dict,
    preflight: dict,
    preflight_path: Path,
    products: list[pd.DataFrame],
    root: Path,
) -> tuple:
    split = preflight["folds"][fold]
    heldout, discovery = set(split["heldout"]), set(split["discovery"])
    expected = {run for run, number in ownership.items() if number in numbers}
    if (
        heldout != expected
        or discovery != set(ownership) - expected
        or len(split["heldout"]) != 4
        or len(split["discovery"]) != 8
    ):
        raise ValueError(f"Invalid discovery/heldout split {fold}")
    frozen_path = root / f"discovery/{fold}/COMPLETE.json"
    frozen = _json(frozen_path)
    dda._validate_file_identity(frozen["binding"]["preflight"], "discovery preflight")
    _require(
        Path(frozen["binding"]["preflight"]["path"]).resolve() == preflight_path and frozen["binding"]["fold"] == fold,
        "Discovery uses another preflight or fold",
    )
    if set(frozen["discovery_runs"]) != discovery:
        raise ValueError(f"Candidate provenance leaks into fold {fold}")
    for key in ("candidates", "observations"):
        dda._validate_file_identity(frozen["outputs"][key], f"frozen {fold} {key}")
        _require(
            bool(Path(frozen["outputs"][key]["path"]).resolve().is_relative_to(root)),
            "Historical candidate artifact cannot enter crossfit",
        )
    owners = pd.read_parquet(frozen["outputs"]["observations"]["path"])
    if not set(owners["run"]) <= discovery:
        raise ValueError(f"Candidate observation leakage {fold}")
    database = _json(root / f"databases/{fold}/augmented/COMPLETE.json")
    dda._validate_file_identity(database["outputs"]["candidates"], "frozen candidate denominator")
    all_candidates = pd.read_parquet(database["outputs"]["candidates"]["path"])
    for key in ("discovery", "screen"):
        dda._validate_file_identity(database["binding"][key], f"database {key}")
    screening = _json(Path(database["binding"]["screen"]["path"]))
    proof = validate_screen_proof(root)
    dda._validate_file_identity(screening["validation"], "discovery scientific validation")
    _require(
        screening["validation"] == proof and database["binding"]["validation"] == proof,
        "Discovery screening or augmented database uses stale scientific validation",
    )
    _require(
        screening["discovery"] == dda._file_identity(frozen_path)
        and screening["preflight"] == dda._file_identity(preflight_path),
        "Discovery screening uses another input lineage",
    )
    _require(
        screening["reference"] == preflight["basis"]
        and screening["settings"] == asdict(screen_workflow.settings(preflight)),
        "Discovery screening uses incompatible reference or scientific settings",
    )
    dda._validate_file_identity(screening["outputs"]["observations"], "discovery screen outcomes")
    statuses = pd.read_parquet(screening["outputs"]["observations"]["path"])
    retained = retain_candidates(owners, statuses).set_index("candidate_id").retained
    actual = all_candidates.set_index("candidate_id").retained
    _require(
        bool(actual.sort_index().equals(retained.sort_index())),
        "Frozen candidate retention differs from discovery screening",
    )
    table = all_candidates.loc[all_candidates.retained].copy()
    literals = owners.groupby("candidate_id").sequence.agg(lambda values: json.dumps(sorted(set(values))))
    table["literal_sequences"] = table.candidate_id.map(literals)
    table["fold"] = fold
    _require(bool(set(table.candidate_id) <= set(owners.candidate_id)), "Frozen candidate lacks discovery observation")
    product_identity = database["outputs"]["searchable_products"]
    dda._validate_file_identity(product_identity, "discovery-only intact AN products")
    product_table = pd.read_parquet(product_identity["path"])
    validate_candidate_products(product_table, table)
    product_table["fold"] = fold
    products.append(product_table)
    full_length = product_table.loc[product_table.full_length & product_table.searchable, "candidate_id"]
    table["full_length_searchable"] = table.candidate_id.isin(full_length)
    candidates.append(table)
    return heldout, discovery, table, statuses, all_candidates, product_table


def validate_experiment(root: Path) -> tuple[dict, list[dict], pd.DataFrame, pd.DataFrame, dict]:
    """Reject missing batches, settings drift and acquisition leakage before reading outcomes."""
    root = root.resolve()
    preflight_path = root / "preflight/COMPLETE.json"
    preflight = _json(preflight_path)
    _require(Path(preflight["root"]).resolve() == root, "Preflight belongs to another experiment root")
    runtime = validate_search_runtime(root)
    dda._validate_file_identity(preflight["basis"], "frozen baseline")
    for row in preflight["runs"]:
        for key in ("prediction", "mzml"):
            dda._validate_file_identity(row[key], f"frozen acquisition {key}")
    runs = preflight["runs"]
    ownership = {row["run"]: int(row["injection"]) for row in runs}
    _require(
        len(runs) == 12 and len(ownership) == 12 and (set(ownership.values()) == set(range(1, 13))),
        "Expected twelve unique technical acquisitions numbered 1..12",
    )
    _require(
        preflight["settings"]["acceptance"] == ACCEPTANCE,
        "Acceptance differs from the frozen three-report intersection",
    )
    completions, candidates, products, audit = [], [], [], {"experiment_root": str(root), "folds": {}}
    for fold, numbers in FOLD_NUMBERS.items():
        heldout, discovery, table, statuses, all_candidates, product_table = _validate_discovery_fold(
            candidates=candidates,
            fold=fold,
            numbers=numbers,
            ownership=ownership,
            preflight=preflight,
            preflight_path=preflight_path,
            products=products,
            root=root,
        )
        settings = []
        constructions = {}
        for arm in ("standard", "augmented"):
            _validate_search_batch(
                arm=arm,
                completions=completions,
                constructions=constructions,
                fold=fold,
                heldout=heldout,
                preflight=preflight,
                preflight_path=preflight_path,
                root=root,
                runs=runs,
                runtime=runtime,
                settings=settings,
            )
        _require(
            settings[0] == settings[1] and settings[0] == preflight["settings"],
            "Search/rescoring/acceptance mismatch between matched batches",
        )
        audit["folds"][fold] = {
            "heldout": sorted(heldout),
            "discovery": sorted(discovery),
            "candidate_count": len(table),
            "disjoint": True,
            "discovery_screen_states": statuses.status.value_counts().to_dict(),
            "eligible_candidates_before_screen": len(all_candidates),
            "excluded_candidates": int((~all_candidates.retained).sum()),
            "full_length_searchable_candidates": int(table.full_length_searchable.sum()),
            "searchable_intact_products": int(product_table.searchable.sum()),
            "search_construction": constructions,
        }
    audit["every_injection_tested_once"] = True
    audit["candidate_selection_uses_heldout_evidence"] = False
    return (
        preflight,
        completions,
        pd.concat(candidates, ignore_index=True),
        pd.concat(products, ignore_index=True),
        audit,
    )


def peptide_table(observations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    accepted = observations.loc[observations.accepted]
    rows.extend(
        {
            "fold": fold,
            "arm": arm,
            "normalized_sequence": norm,
            "literal_sequences": json.dumps(sorted(set(group.sequence))),
            "modified_forms": json.dumps(sorted(set(group.modified_form))),
            "runs": json.dumps(sorted(set(group.run))),
            "accepted_psms": len(group),
            "distinct_spectra": len(group[["run", "scan"]].drop_duplicates()),
            "appended_assignment": bool(group.appended_assignment.any()),
            "reference_state": combine_states(group.reference_state),
            "comparison_state": combine_states(group.comparison_state),
            "same_spectrum_alternative": bool(group.same_spectrum_alternative.any()),
            "elsewhere_alternative": bool(group.elsewhere_alternative.any()),
        }
        for ((fold, arm, norm), group) in accepted.groupby(["fold", "arm", "normalized_sequence"])
    )
    return pd.DataFrame(rows)


def make_figures(summary: pd.DataFrame, recovery: pd.DataFrame, output: Path) -> list[Path]:
    """Emit compact descriptive panels and a separate key using current manuscript style."""
    output.mkdir(parents=True, exist_ok=True)
    files = []
    color = BASELINE_COLORS["AlphaNovo"]
    with manuscript_style():
        fig, ax = plt.subplots(figsize=(plot_settings.preset_sizes["0.4"] / 25.4, 45 / 25.4))
        for i, row in enumerate(summary.to_dict("records")):
            ax.bar(i - 0.2, row["gains"], 0.4, color=color)
            ax.bar(i + 0.2, -row["losses"], 0.4, color=plot_settings.na_color)
            ax.plot(i, row["net_change"], "k_", markersize=plot_settings.marker_sizes["small"])
        ax.axhline(0, color="black", linewidth=plot_settings.linewidths["small"])
        ax.set(
            xticks=range(len(summary)),
            xticklabels=summary.fold,
            xlabel="Held-out fold",
            ylabel="Distinct normalized sequences",
        )
        fig.tight_layout(pad=0.3)
        for suffix in ("pdf", "svg", "png"):
            path = output / f"gains_losses.{suffix}"
            fig.savefig(path, dpi=plot_settings.resolution["dpi"])
            files.append(path)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(plot_settings.preset_sizes["0.4"] / 25.4, 45 / 25.4))
        for i, fold in enumerate(FOLD_NUMBERS):
            group = recovery.loc[recovery.fold.eq(fold)]
            n = len(group)
            exact = int(group.exact_full_length_recovered.sum())
            ambiguous = int((~group.exact_full_length_recovered & group.ambiguous_full_length_support).sum())
            ax.bar(i, exact, color=color)
            ax.bar(i, ambiguous, bottom=exact, color=plot_settings.na_color)
            ax.text(
                i,
                exact + ambiguous,
                f"{exact + ambiguous}/{n}",
                ha="center",
                va="bottom",
                fontsize=plot_settings.font_sizes["small"],
            )
        ax.set(
            xticks=range(3),
            xticklabels=["A", "B", "C"],
            xlabel="Held-out fold",
            ylabel="Full-length recovered / frozen candidates",
        )
        ax.margins(y=0.2)
        fig.tight_layout(pad=0.3)
        for suffix in ("pdf", "svg", "png"):
            path = output / f"heldout_recovery.{suffix}"
            fig.savefig(path, dpi=plot_settings.resolution["dpi"])
            files.append(path)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(plot_settings.preset_sizes["0.5"] / 25.4, 15 / 25.4))
        ax.axis("off")
        legend = ax.legend(
            handles=[
                Patch(color=color, label="Gains / exact full-length recovery"),
                Patch(color=plot_settings.na_color, label="Losses / ambiguous-only full-length support"),
                Line2D([], [], color="black", marker="_", linestyle="none", label="Net change (gains minus losses)"),
            ],
            loc="center",
            frameon=False,
            borderpad=0,
            fontsize=plot_settings.legend["font_size"],
        )
        fig.canvas.draw()
        box = legend.get_window_extent(fig.canvas.get_renderer())
        width_mm = min(
            width for width in plot_settings.preset_sizes.values() if width >= box.width / fig.dpi * 25.4 + 0.4
        )
        fig.set_size_inches(width_mm / 25.4, box.height / fig.dpi)
        ax.set_position((0, 0, 1, 1))
        for suffix in ("pdf", "svg", "png"):
            path = output / f"reinjection_legend.{suffix}"
            fig.savefig(path, dpi=plot_settings.resolution["dpi"])
            files.append(path)
        plt.close(fig)
    return files


def accepted_mass_diagnostics(observations: pd.DataFrame, minimum: float, maximum: float) -> dict:
    """Audit reported modified neutral masses without changing accepted membership."""
    selected = observations.loc[observations.accepted]
    low, high = math.inf, -math.inf
    finite = below = above = 0
    outside, invalid = [], []
    for owner, raw in selected[["observation_id", "psm_raw"]].itertuples(index=False, name=None):
        try:
            mass = float(json.loads(raw)["Calculated Peptide Mass"])
        except (KeyError, TypeError, ValueError):
            invalid.append(owner)
            continue
        if not math.isfinite(mass):
            invalid.append(owner)
            continue
        finite += 1
        low, high = min(low, mass), max(high, mass)
        below += mass < minimum
        above += mass > maximum
        if not minimum <= mass <= maximum:
            outside.append(owner)
    return {
        "report_field": "Calculated Peptide Mass",
        "unit": "neutral daltons",
        "configured_numeric_bounds": [minimum, maximum],
        "diagnostic_bounds_inclusive": True,
        "accepted_psms": len(selected),
        "finite_masses": finite,
        "minimum": low if finite else None,
        "maximum": high if finite else None,
        "below_minimum": below,
        "above_maximum": above,
        "reported_modified_mass_outside_numeric_bounds": len(outside),
        "outside_observation_ids": outside,
        "invalid_mass_observation_ids": invalid,
        "interpretation": "diagnostic only, never search eligibility: final modified neutral report masses compared to configured numeric bounds; native digestion sequentially sums native float32 bare-residue masses in float64 before fixed/variable modifications, excludes water, and uses a strict lower bound",
    }


@app.command()
def prepare(root: Path) -> None:
    """Reduce all six completed reports using the pre-frozen acceptance intersection."""
    preflight, batches, candidates, products, audit = validate_experiment(root)
    output = root / "results/accepted"
    output.mkdir(exist_ok=False)
    reference_accessions = {
        header.split()[0] for header, _ in dda._read_fasta_entries(Path(preflight["basis"]["path"]))
    }
    settings = screen_workflow.settings(preflight)
    tables, source_bindings = [], {}
    for batch in batches:
        database = _json(Path(batch["database"]["path"]))
        fasta = database["outputs"]["fasta"]
        fold, arm = batch["fold"], batch["arm"]
        appended_accessions = (
            set(candidates.loc[candidates.fold.eq(fold), "protein_id"]) if arm == "augmented" else set()
        )
        if arm == "augmented":
            actual = {header.split()[0] for header, _ in dda._read_fasta_entries(Path(fasta["path"]))}
            _require(
                actual == reference_accessions | appended_accessions,
                "Bound AN+ FASTA identifiers differ from the reference plus frozen additions",
            )
            dda._validate_file_identity(fasta, "source attribution target FASTA")
        source_bindings[f"{fold}/{arm}"] = {
            "target_fasta": fasta,
            "reference": preflight["basis"],
            "reference_accessions": len(reference_accessions),
            "an_accessions": len(appended_accessions),
        }
        if arm == "augmented":
            source_bindings[f"{fold}/{arm}"]["searchable_products"] = database["outputs"]["searchable_products"]
        fold_products = products.loc[products.fold.eq(fold)] if arm == "augmented" else products.iloc[:0]
        tables.append(
            accepted_observations(
                Path(batch["outputs"]["psm"]["path"]),
                Path(batch["outputs"]["ion"]["path"]),
                Path(batch["outputs"]["peptide"]["path"]),
                set(batch["heldout_runs"]),
                fold,
                arm,
                reference_accessions=reference_accessions,
                appended_accessions=appended_accessions,
                searchable_products=fold_products,
                settings=settings,
            )
        )
    dda._validate_file_identity(preflight["basis"], "source attribution reference FASTA")
    observations = pd.concat(tables, ignore_index=True)
    source_tables = {}
    for unit in ("sequence", "normalized_sequence"):
        table = source_summary(observations, unit)
        table.to_parquet(output / f"sources_{unit}.parquet", index=False)
        source_tables[unit] = [
            {
                "fold": fold,
                "arm": arm,
                "accepted_peptides": len(group),
                "categories": group.source_category.value_counts().to_dict(),
                "shared_source": int(group.shared_source.sum()),
                "unresolved_assignment": int(group.unresolved_assignment.sum()),
            }
            for (fold, arm), group in table.groupby(["fold", "arm"])
        ]
    field_coverage = [
        {
            "fold": fold,
            "arm": arm,
            "required_psm_fields_present": SOURCE_POLICY["fields"],
            "psm_report_rows": len(group),
            "accepted_psms": int(group.accepted.sum()),
            "missing_mapped_cells": int((~group.mapped_proteins_complete).sum()),
            "accepted_missing_primary": int((group.accepted & group.primary_protein.fillna("").eq("")).sum()),
            "accepted_rejected_appended_assignments": int(
                (group.accepted & group.rejected_appended_protein_ids.ne("[]")).sum()
            ),
            "accepted_unresolved_assignment": int((group.accepted & group.unresolved_assignment).sum()),
        }
        for (fold, arm), group in observations.groupby(["fold", "arm"])
    ]
    _record(
        output / "source_audit.json",
        {
            "policy": SOURCE_POLICY,
            "bindings": source_bindings,
            "field_coverage": field_coverage,
            "counts": source_tables,
        },
    )
    observations.to_parquet(output / "observations.parquet", index=False)
    candidates.to_parquet(output / "candidates.parquet", index=False)
    products.to_parquet(output / "searchable_products.parquet", index=False)
    _record(output / "leakage_audit.json", audit)
    workflow = preflight["settings"]["workflow"]
    minimum = float(workflow["msfragger.misc.fragger.digest-mass-lo"])
    maximum = float(workflow["msfragger.misc.fragger.digest-mass-hi"])
    _record(
        output / "mass_diagnostics.json",
        {
            f"{fold}/{arm}": accepted_mass_diagnostics(
                observations.loc[observations.fold.eq(fold) & observations.arm.eq(arm)], minimum, maximum
            )
            for fold in FOLD_NUMBERS
            for arm in ("standard", "augmented")
        },
    )
    _record(
        output / "COMPLETE.json",
        {
            "preflight": dda._file_identity(root / "preflight/COMPLETE.json"),
            "searches": [
                dda._file_identity(root / f"searches/{fold}/{arm}/COMPLETE.json")
                for fold in FOLD_NUMBERS
                for arm in ("standard", "augmented")
            ],
            "acceptance": preflight["settings"]["acceptance"],
            "joins": JOIN_POLICY,
            "psm_probability": dda._file_identity(Path(sys.modules[passes_percolator_probability.__module__].__file__)),
            "outputs": {
                name: dda._file_identity(output / f"{name}.parquet")
                for name in ("observations", "candidates", "searchable_products")
            }
            | {name: dda._file_identity(output / f"{name}.json") for name in ("mass_diagnostics", "source_audit")}
            | {
                f"sources_{unit}": dda._file_identity(output / f"sources_{unit}.parquet")
                for unit in ("sequence", "normalized_sequence")
            },
            "leakage_audit": dda._file_identity(output / "leakage_audit.json"),
            "producer": dda._file_identity(Path(__file__)),
            "command": sys.argv,
        },
    )


def validate_psm_precursor(
    raw_fields: dict, raw_spectrum: dict, observation: screen.ScreenObservation, settings: screen.ScreenSettings
) -> None:
    """Validate native ownership and both source masses in frozen raw/isotope windows."""
    _require(
        raw_spectrum["charge"] == int(raw_fields["Charge"]) and observation.charge == raw_spectrum["charge"],
        "Accepted PSM/native precursor charge mismatch",
    )
    _require(observation.scan == int(raw_spectrum["scan"]), "Accepted PSM/native scan mismatch")
    _require(
        observation.precursor_mz == float(raw_spectrum["precursor_mz"]),
        "Observation does not use its native precursor",
    )
    reported = float(raw_fields["Observed M/Z"])
    _require(math.isfinite(reported) and math.isfinite(observation.precursor_mz), "Nonfinite accepted precursor")
    bounds = screen._precursor_bounds(observation, settings)
    source = screen.ReferenceForm(
        "source", observation.sequence, observation.mods, observation.mod_sites, protein_nterm=observation.protein_nterm
    )
    source_mz = screen.form_neutral_mass(source, settings) / observation.charge + screen.MASS_PROTON
    _require(
        bool(any(low <= reported <= high for low, high in bounds)),
        "Reported precursor outside frozen raw precursor/isotope windows",
    )
    _require(
        bool(any(low <= source_mz <= high for low, high in bounds)),
        "Accepted source form outside frozen raw precursor/isotope windows",
    )


def _translated(frame: pd.DataFrame) -> dict:
    rows = []
    for item in frame.to_dict("records"):
        raw = json.loads(item["psm_raw"])
        rows.append(
            {
                "observation_id": item["observation_id"],
                "sample": item["run"],
                "native_scan": item["scan"],
                "spectrum": item["spectrum"],
                "charge": item["charge"],
                "sequence": item["sequence"],
                "norm": item["normalized_sequence"],
                "_tmp_mods": raw["Assigned Modifications"],
                "observed_neutral_mass": float(raw["Calibrated Observed Mass"]),
                "calculated_neutral_mass": float(raw["Calculated Peptide Mass"]),
                "precursor_mz": float(raw["Calibrated Observed M/Z"]),
                "rt": float(raw["Retention"]) / 60,
                "protein_nterm": True,
            }
        )
    if not rows:
        return {}
    translator = evidence.MSFraggerModificationTranslator(list(evidence.MOD_UNITS), 0.0001, {})
    return {row["observation_id"]: row for row in evidence.translate_batch(rows, translator)}


class FormIndex:
    """Mass-only acceleration of a declared pairwise domain; engine verifies every hit."""

    def __init__(
        self,
        forms: Iterable[screen.ReferenceForm],
        settings: screen.ScreenSettings,
        *,
        prepared_masses: list[float] | None = None,
    ) -> None:
        self.settings = settings
        if prepared_masses is not None:
            self.forms = list(forms)
            self.masses = prepared_masses
            _require(len(self.forms) == len(self.masses), "Prepared pairwise masses differ from declared forms")
            return
        values = []
        for form in forms:
            mass = screen.form_neutral_mass(form, settings)
            values.append((mass, form))
        values.sort(key=lambda item: item[0])
        self.masses = [mass for mass, _ in values]
        self.forms = [form for _, form in values]

    def compare(self, observation: screen.ScreenObservation) -> dict:
        indices = set()
        for low, high in screen.precursor_neutral_windows(observation, self.settings):
            lower, upper = math.nextafter(low, -math.inf), math.nextafter(high, math.inf)
            indices.update(range(bisect_left(self.masses, lower), bisect_right(self.masses, upper)))
        result = screen.screen_complete_pairwise(observation, (self.forms[i] for i in sorted(indices)), self.settings)
        result["coverage"].update(
            declared_forms=len(self.forms),
            precursor_index_selected=len(indices),
            precursor_index_rejected=len(self.forms) - len(indices),
        )
        return result


def _validate_science(validation: Path) -> dict:
    root = validation.resolve().parents[1]
    _require(
        validation.resolve() == root / "provenance/SCREEN_VALIDATION.json",
        "Use the experiment's canonical scientific validation record",
    )
    return validate_screen_proof(root)


QUERY_SCHEMA = pa.schema(
    [
        ("observation_id", pa.string()),
        ("neutral_mass", pa.float64()),
        ("owner_block", pa.int64()),
        ("original", pa.string()),
        ("observation", pa.string()),
        ("invalid", pa.string()),
    ]
)


def assign_mass_blocks(queries: pa.Table, block_size: int) -> pa.Table:
    """Sort whole physical owners globally and assign contiguous bounded blocks.

    Parameters
    ----------
    queries : pyarrow.Table
        Complete owner records with unique observation IDs and finite sorting masses.
    block_size : int
        Maximum whole owners in a block, independent of run or fold.

    Returns
    -------
    pyarrow.Table
        Owners sorted by neutral mass and identity, with typed block membership.
    """
    _require(block_size > 0, "Assessment block size must be positive")
    ordered = queries.sort_by([("neutral_mass", "ascending"), ("observation_id", "ascending")])
    identifiers = ordered.column("observation_id").to_pylist()
    _require(len(set(identifiers)) == len(identifiers), "Prepared query owners repeat")
    blocks = pa.array([index // block_size for index in range(len(ordered))], type=pa.int64())
    return ordered.set_column(ordered.schema.get_field_index("owner_block"), "owner_block", blocks)


def publish_mass_blocks(source: Path, destination: Path, block_size: int) -> int:
    """Sort staged physical owners with bounded RAM and publish one row group per block."""
    _require(block_size > 0, "Assessment block size must be positive")
    with TemporaryDirectory(prefix="assessment-owner-sort-") as scratch:
        ordered = files.external_sort(
            source,
            Path(scratch) / "sorted.parquet",
            ("neutral_mass", "observation_id"),
            schema=QUERY_SCHEMA,
            memory_bytes=256 * 1024**2,
            scratch_root=Path(scratch),
        )
        offset = 0
        previous = None
        with pq.ParquetWriter(destination, QUERY_SCHEMA, compression="zstd") as writer:
            pending = []
            for row in (
                row for batch in files.scan_batches(ordered, batch_size=block_size) for row in batch.to_pylist()
            ):
                key = row["neutral_mass"], row["observation_id"]
                _require(key != previous, "Prepared query owners repeat")
                previous = key
                row["owner_block"] = offset // block_size
                pending.append(row)
                offset += 1
                if len(pending) == block_size:
                    writer.write_table(pa.Table.from_pylist(pending, schema=QUERY_SCHEMA))
                    pending.clear()
            if pending:
                writer.write_table(pa.Table.from_pylist(pending, schema=QUERY_SCHEMA))
    return (offset + block_size - 1) // block_size


def prepared_query_rows(path: Path, shard: int, block_size: int) -> list[tuple]:
    """Read one whole-owner block directly from its sorted Parquet row group."""
    _require(shard >= 0 and block_size > 0, "Invalid prepared owner block")
    with pq.ParquetFile(path) as parquet:
        _require(parquet.schema_arrow.equals(QUERY_SCHEMA), "Prepared owner file schema changed")
        _require(
            parquet.num_row_groups == (parquet.metadata.num_rows + block_size - 1) // block_size,
            "Prepared owner row-group boundaries changed",
        )
        _require(shard < parquet.num_row_groups, "Prepared owner block is outside its file")
        batch = parquet.read_row_group(shard, use_threads=False)
        _require(batch.num_rows <= block_size, "Prepared owner block exceeds its resource bound")
        rows = batch.to_pylist()
    _require(all(row["owner_block"] == shard for row in rows), "Prepared owner block ordering changed")
    return [(row["original"], row["observation"], row["invalid"]) for row in rows]


def _accepted_inputs(root: Path, *, validate_outputs: bool = True) -> tuple[dict, pd.DataFrame, dict]:
    root = root.resolve()
    accepted_path = root / "results/accepted/COMPLETE.json"
    accepted = _json(accepted_path)
    for identity in [accepted["preflight"], accepted["producer"], *accepted["searches"]]:
        dda._validate_file_identity(identity, "accepted assessment input")
    if validate_outputs:
        for identity in accepted["outputs"].values():
            dda._validate_file_identity(identity, "accepted assessment output")
    _require(
        Path(accepted["preflight"]["path"]).resolve() == root / "preflight/COMPLETE.json",
        "Accepted population belongs to another preflight",
    )
    expected_searches = {
        root / f"searches/{fold}/{arm}/COMPLETE.json" for fold in FOLD_NUMBERS for arm in ("standard", "augmented")
    }
    _require(
        len(accepted["searches"]) == 6
        and {Path(value["path"]).resolve() for value in accepted["searches"]} == expected_searches,
        "Accepted population does not bind exactly six held-out searches",
    )
    for name in ("observations", "candidates", "searchable_products"):
        _require(
            Path(accepted["outputs"][name]["path"]).resolve() == root / f"results/accepted/{name}.parquet",
            "Accepted table belongs to another experiment",
        )
    preflight = _json(Path(accepted["preflight"]["path"]))
    _require(Path(preflight["root"]).resolve() == root, "Accepted preflight belongs to another experiment")
    return preflight, accepted, dda._file_identity(accepted_path)


def _cache_binding(preflight: dict, accepted_identity: dict, observations: pd.DataFrame, run: str) -> dict:
    sources = {row["run"]: row["mzml"] for row in preflight["runs"]}
    _require(run in sources, "Raw cache acquisition is outside the frozen cohort")
    scans = {
        int(scan)
        for scan in observations.loc[
            observations.accepted & observations.arm.eq("augmented") & observations.run.eq(run), "scan"
        ]
    }
    return {
        "accepted": accepted_identity,
        "run": run,
        "source": sources[run],
        "scan_digest": raw_cache._scan_digest(scans),
        "observations": len(scans),
        "producer": dda._file_identity(Path(__file__)),
        "raw_producers": [dda._file_identity(Path(path)) for path in raw_cache.scientific_producer_paths()],
    }


@app.command("cache-assessment")
def cache_assessment(*, root: Path, run: Annotated[str, typer.Option()], resume: bool = False) -> None:
    """Cache every accepted AN+ spectrum in one acquisition, without de novo eligibility cuts."""
    root = root.resolve()
    preflight, accepted, accepted_identity = _accepted_inputs(root)
    observations = pd.read_parquet(
        accepted["outputs"]["observations"]["path"], columns=["run", "scan", "accepted", "arm"]
    )
    binding = _cache_binding(preflight, accepted_identity, observations, run)
    output = root / "results/raw" / run
    if _completed_assessment_stage(output, binding):
        _assessment_caches(root, preflight, accepted_identity, observations, {run})
        return
    start_workspace(output, root, binding, resume=resume)
    scans = {
        int(scan)
        for scan in observations.loc[
            observations.accepted & observations.arm.eq("augmented") & observations.run.eq(run), "scan"
        ]
    }
    metadata = raw_cache.build_cache(Path(binding["source"]["path"]), scans, output / "spectra.json")
    _require(
        not any(metadata[key] != binding[key] for key in ("source", "scan_digest", "observations"))
        and metadata["producers"] == binding["raw_producers"],
        "Raw cache changed acquisition, accepted population or producer bindings",
    )
    dda._validate_file_identity(accepted_identity, "accepted cache population")
    dda._validate_file_identity(accepted["outputs"]["observations"], "accepted cache observations")
    cache_identity = dda._file_identity(output / "spectra.json")
    validated_binding = raw_cache.validate_cache_binding(output / "spectra.json", cache_identity)
    _record(
        output / "COMPLETE.json",
        {
            "binding": binding,
            "coverage": metadata,
            "command": sys.argv,
            "outputs": {"cache": cache_identity},
            "validated_cache_binding": validated_binding,
        },
    )


def _assessment_caches(
    root: Path, preflight: dict, accepted_identity: dict, observations: pd.DataFrame, runs: set[str]
) -> dict:
    caches = {}
    for run in sorted(runs):
        marker = root / "results/raw" / run / "COMPLETE.json"
        completed = _json(marker)
        binding = _cache_binding(preflight, accepted_identity, observations, run)
        _require(completed["binding"] == binding, "Raw cache uses another accepted population or acquisition")
        identity = completed["outputs"]["cache"]
        path = root / "results/raw" / run / "spectra.json"
        _require(Path(identity["path"]).resolve() == path, "Raw cache belongs to another acquisition workspace")
        validated_binding = completed["validated_cache_binding"]
        metadata = raw_cache.cache_metadata(path, identity, validated_binding=validated_binding)
        _require(
            metadata == completed["coverage"]
            and (not any(metadata[key] != binding[key] for key in ("source", "scan_digest", "observations")))
            and (metadata["producers"] == binding["raw_producers"]),
            "Raw cache coverage or scientific producers differ",
        )
        caches[run] = {
            "completion": dda._file_identity(marker),
            "cache": identity,
            "validated_binding": validated_binding,
        }
    return caches


def _translation_producers() -> list[dict]:
    paths = {Path(evidence.__file__).resolve()}
    paths.update(
        Path(inspect.getfile(cls)).resolve()
        for cls in evidence.MSFraggerModificationTranslator.__mro__
        if cls.__module__ != "builtins"
    )
    return [dda._file_identity(path) for path in sorted(paths)]


def _assessment_inputs(
    root: Path, index: Path, validation: Path, block_size: int, *, prepared_inputs: bool = False
) -> tuple[dict, pd.DataFrame, screen.ScreenSettings, dict]:
    _require(not block_size < 1, "Assessment block size must be positive")
    root = root.resolve()
    _require(
        index.resolve().is_relative_to(root) and validation.resolve() == root / "provenance/SCREEN_VALIDATION.json",
        "Assessment inputs must belong to this experiment",
    )
    proof = _validate_science(validation)
    preflight, accepted, accepted_identity = _accepted_inputs(root, validate_outputs=not prepared_inputs)
    settings = screen_workflow.settings(preflight)
    metadata = reference_metadata(index)
    _require(
        metadata["status"] == "complete" and metadata["settings"] == asdict(settings),
        "Incomplete or incompatible baseline index",
    )
    _require(
        metadata["partitions"]
        and (
            not any(
                not part.get("catalog") or not part.get("catalog_completion") or (not part.get("catalog_state"))
                for part in metadata["partitions"]
            )
        ),
        "Production assessment requires completed covering catalogs for every reference partition",
    )
    _require(
        len(metadata["inputs"]) == 1
        and (not any(metadata["inputs"][0][key] != preflight["basis"][key] for key in ("path", "size", "sha256"))),
        "Baseline index does not bind the frozen baseline",
    )
    binding = {
        "accepted": accepted_identity,
        "validation": proof,
        "index": dda._file_identity(index),
        "settings": asdict(settings),
        "producer": dda._file_identity(Path(__file__)),
        "block_size": block_size,
        "translation_producers": _translation_producers(),
    }
    return preflight, accepted, settings, binding


def _assessment_defaults(observations: pd.DataFrame) -> pd.DataFrame:
    frame = observations.copy()
    for name in ("reference_state", "comparison_state", "recovery_state"):
        frame[name] = "incomplete"
    for name in ("same_spectrum_alternative", "elsewhere_alternative"):
        frame[name] = False
    return frame


def _completed_assessment_stage(output: Path, binding: dict) -> bool:
    marker = output / "COMPLETE.json"
    if not marker.exists():
        return False
    completed = _json(marker)
    _require(completed["binding"] == binding, "Completed assessment has incompatible provenance or partitioning")
    for identity in completed["outputs"].values():
        dda._validate_file_identity(identity, "completed assessment output")
    return True


def _physical_state(path: Path) -> list[int]:
    state = path.stat()
    return [state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns]


def _prepared_assessment(root: Path, common_binding: dict) -> tuple[dict, dict]:
    marker = root / "results/assessment_inputs/COMPLETE.json"
    prepared = _json(marker)
    _require(
        prepared["binding"] == common_binding,
        "Prepared assessment uses another accepted population or scientific contract",
    )
    _guard_prepared(prepared)
    return prepared, dda._file_identity(marker)


def _guard_prepared(prepared: dict) -> None:
    for name, identity in prepared["outputs"].items():
        _require(
            _physical_state(Path(identity["path"])) == prepared["physical_states"][name],
            "Prepared assessment inputs changed physical state",
        )
    for path, state in prepared["source_states"].items():
        _require(_physical_state(Path(path)) == state, "Prepared assessment accepted sources changed physical state")


def _write_assessment_pools(
    *, observations: pd.DataFrame, output: Path, outputs: dict, products: pd.DataFrame, settings: screen.ScreenSettings
) -> None:
    for fold in FOLD_NUMBERS:
        minus = observations.loc[observations.accepted & observations.arm.eq("standard") & observations.fold.eq(fold)]
        translated = _translated(minus)
        forms, owners = {}, defaultdict(set)
        for row in minus.to_dict("records"):
            value = translated[row["observation_id"]]
            key = (value["sequence"], value["mods"], value["mod_sites"])
            if key not in forms:
                form_id = "AN-:" + hashlib.sha256(json.dumps(key, separators=(",", ":")).encode("utf-8")).hexdigest()
                forms[key] = screen.ReferenceForm(form_id, *key, protein_nterm=True)
            owners[forms[key].reference_id].add((row["run"], row["scan"], row["observation_id"]))
        minus_index = FormIndex(forms.values(), settings)
        fold_products = products.loc[products.fold.eq(fold)]
        candidate_index = FormIndex(searchable_candidate_forms(fold_products, settings), settings)
        pool = {
            "fold": fold,
            "minus_forms": [asdict(form) for form in minus_index.forms],
            "minus_masses": minus_index.masses,
            "candidate_masses": candidate_index.masses,
            "minus_owners": {key: sorted(value) for key, value in owners.items()},
            "candidate_forms": [asdict(form) for form in candidate_index.forms],
        }
        _record(output / f"pool_{fold}.json", pool)
        outputs[f"pool_{fold}"] = dda._file_identity(output / f"pool_{fold}.json")


def _stage_assessment_queries(
    queries: pd.DataFrame, caches: dict, settings: screen.ScreenSettings, staged: Path
) -> None:
    records = []
    writer = pq.ParquetWriter(staged, QUERY_SCHEMA, compression="zstd")
    try:
        for run, group in queries.groupby("run"):
            translated = _translated(group)
            by_scan = {int(scan): rows for scan, rows in group.groupby("scan")}
            cache = caches[run]
            seen = set()
            for raw_spectrum in raw_cache.read_cached(
                Path(cache["cache"]["path"]),
                set(by_scan),
                expected=cache["cache"],
                validated_binding=cache["validated_binding"],
            ):
                scan = raw_spectrum["scan"]
                _require(scan not in seen and scan in by_scan, "Raw cache repeated or changed accepted scan ownership")
                seen.add(scan)
                for row in by_scan[scan].to_dict("records"):
                    value = translated[row["observation_id"]]
                    value["precursor_mz"] = raw_spectrum["precursor_mz"]
                    observation = screen.observation_from_evidence(value, row["fold"], raw_spectrum)
                    invalid = None
                    try:
                        validate_psm_precursor(json.loads(row["psm_raw"]), raw_spectrum, observation, settings)
                    except (ValueError, KeyError) as error:
                        invalid = {
                            "observation_id": row["observation_id"],
                            "fold": row["fold"],
                            "run": run,
                            "scan": int(scan),
                            "status": "invalid",
                            "witnesses": [],
                            "coverage": {"domain_exhausted": False},
                            "reason": f"accepted_source_raw_validation: {error}",
                        }
                    mass = (observation.precursor_mz - screen.MASS_PROTON) * observation.charge
                    if not math.isfinite(mass):
                        # Invalid owners remain explicit and sort after every finite-mass owner.
                        mass = sys.float_info.max
                    serialized = asdict(observation)
                    serialized["peak_mz"] = list(map(float, observation.peak_mz))
                    serialized["peak_intensity"] = list(map(float, observation.peak_intensity))
                    records.append(
                        {
                            "observation_id": observation.observation_id,
                            "neutral_mass": mass,
                            "owner_block": None,
                            "original": json.dumps(row),
                            "observation": json.dumps(serialized),
                            "invalid": json.dumps(invalid) if invalid is not None else None,
                        }
                    )
                    if len(records) >= 512:
                        writer.write_table(pa.Table.from_pylist(records, schema=QUERY_SCHEMA))
                        records.clear()
            _require(seen == set(by_scan), "Raw cache omitted accepted scan owners")
        if records:
            writer.write_table(pa.Table.from_pylist(records, schema=QUERY_SCHEMA))
    finally:
        writer.close()


@app.command("prepare-assessment")
def prepare_assessment(
    *, root: Path, index: Path, validation: Path, block_size: int = 2048, resume: bool = False
) -> None:
    """Read acquisitions once and freeze global mass blocks plus fold-specific pools."""
    root = root.resolve()
    preflight, accepted, settings, binding = _assessment_inputs(root, index, validation, block_size)
    output = root / "results/assessment_inputs"
    if _completed_assessment_stage(output, binding):
        _prepared_assessment(root, binding)
        return
    start_workspace(output, root, binding, resume=resume)
    observations = pd.read_parquet(accepted["outputs"]["observations"]["path"])
    _require(
        not observations.observation_id.duplicated().any(), "Accepted population has duplicate observation identities"
    )
    queries = observations.loc[observations.accepted & observations.arm.eq("augmented")]
    products = pd.read_parquet(accepted["outputs"]["searchable_products"]["path"])
    caches = _assessment_caches(root, preflight, binding["accepted"], observations, set(queries.run))
    outputs = {}
    _write_assessment_pools(
        observations=observations, output=output, outputs=outputs, products=products, settings=settings
    )
    with TemporaryDirectory(prefix="assessment-owner-stage-") as scratch:
        path = output / "queries.parquet"
        staged = Path(scratch) / "unsorted.parquet"
        _stage_assessment_queries(queries, caches, settings, staged)
        blocks = publish_mass_blocks(staged, path, block_size)
        _require(
            pq.ParquetFile(path).metadata.num_rows == len(queries),
            "Prepared query population differs from accepted AN+ owners",
        )
    outputs["queries"] = dda._file_identity(path)
    finalize_reference(index)
    for cache in caches.values():
        raw_cache.validate_cache_unchanged(Path(cache["cache"]["path"]))
        dda._validate_file_identity(cache["completion"], "prepared raw cache completion")
    for identity in [binding["accepted"], *accepted["outputs"].values(), *binding["translation_producers"]]:
        dda._validate_file_identity(identity, "prepared assessment source")
    _record(
        output / "COMPLETE.json",
        {
            "binding": binding,
            "raw_caches": caches,
            "blocks": blocks,
            "observations": len(queries),
            "columns": list(observations.columns),
            "outputs": outputs,
            "physical_states": {name: _physical_state(Path(identity["path"])) for name, identity in outputs.items()},
            "source_states": {
                identity["path"]: _physical_state(Path(identity["path"])) for identity in accepted["outputs"].values()
            },
            "ownership": "global raw neutral mass then observation_id; whole owners; fold projected after reference screening",
            "command": sys.argv,
        },
    )


@app.command()
def assess(  # noqa: PLR0913 -- explicit scientific inputs and resource controls
    *, root: Path, index: Path, validation: Path, shard: int = 0, block_size: int = 2048, resume: bool = False
) -> None:
    """Screen one globally mass-contiguous owner block, retaining fold-specific pools."""
    root = root.resolve()
    _, _, settings, common_binding = _assessment_inputs(root, index, validation, block_size, prepared_inputs=True)
    prepared, prepared_identity = _prepared_assessment(root, common_binding)
    _require(bool(0 <= shard < prepared["blocks"]), "Assessment shard is outside the prepared global blocks")
    binding = common_binding | {"shard": shard, "prepared": prepared_identity}
    output = root / f"results/assessment_parts/{shard}"
    if _completed_assessment_stage(output, binding):
        return
    start_workspace(output, root, binding, resume=resume)
    query_path = Path(prepared["outputs"]["queries"]["path"])
    records = prepared_query_rows(query_path, shard, block_size)
    observations = _assessment_defaults(
        pd.DataFrame([json.loads(row[0]) for row in records], columns=prepared["columns"])
    )
    valid = [
        (number, screen.ScreenObservation(**json.loads(row[1]))) for number, row in enumerate(records) if row[2] is None
    ]
    references, resources = screen_complete_cohort([observation for _, observation in valid], index)
    _require(len(references) == len(valid), "Reference cohort changed query ownership")
    reference_by_row = {}
    for (number, observation), reference in zip(valid, references, strict=True):
        _require(
            reference["observation_id"] == observation.observation_id, "Reference cohort reordered physical owners"
        )
        reference_by_row[number] = (observation, reference)
    pools = {}
    for fold in observations.fold.unique():
        pool = _json(Path(prepared["outputs"][f"pool_{fold}"]["path"]))
        _require(pool["fold"] == fold, "Prepared alternative pool crosses folds")
        pools[fold] = (
            FormIndex(
                (screen.ReferenceForm(**form) for form in pool["minus_forms"]),
                settings,
                prepared_masses=pool["minus_masses"],
            ),
            FormIndex(
                (screen.ReferenceForm(**form) for form in pool["candidate_forms"]),
                settings,
                prepared_masses=pool["candidate_masses"],
            ),
            pool["minus_owners"],
        )
    support = []
    with (output / "witnesses.jsonl").open("x") as witness_file:
        for number, row in observations.iterrows():
            if records[number][2] is not None:
                invalid = json.loads(records[number][2])
                for name in ("reference", "comparison", "recovery"):
                    observations.loc[number, f"{name}_state"] = "invalid"
                    witness_file.write(json.dumps({"purpose": name, **invalid}, sort_keys=True) + "\n")
                continue
            observation, reference = reference_by_row[number]
            minus_index, candidate_index, minus_owners = pools[row.fold]
            comparison = minus_index.compare(observation)
            recovery = candidate_index.compare(observation)
            for name, result in (("reference", reference), ("comparison", comparison), ("recovery", recovery)):
                observations.loc[number, f"{name}_state"] = result["status"]
                witness_file.write(json.dumps({"purpose": name, **result}, sort_keys=True) + "\n")
            for witness in comparison["witnesses"]:
                owners = minus_owners[witness["reference_id"]]
                observations.loc[number, "same_spectrum_alternative"] |= any(
                    tuple(owner[:2]) == (row.run, row.scan) for owner in owners
                )
                observations.loc[number, "elsewhere_alternative"] |= any(
                    tuple(owner[:2]) != (row.run, row.scan) for owner in owners
                )
                witness_file.write(
                    json.dumps(
                        {
                            "purpose": "comparison_ownership",
                            "observation_id": row.observation_id,
                            "reference_id": witness["reference_id"],
                            "accepted_an_minus_owners": owners,
                        }
                    )
                    + "\n"
                )
            support.extend(
                {
                    "fold": row.fold,
                    "candidate_id": witness["reference_id"],
                    "observation_id": row.observation_id,
                    "state": recovery["status"],
                    "full_length": True,
                    "witness": json.dumps(witness, sort_keys=True),
                }
                for witness in recovery["witnesses"]
            )
    finalize_reference(index)
    _guard_prepared(prepared)
    dda._validate_file_identity(prepared_identity, "consumed prepared assessment")
    observations.to_parquet(output / "observations.parquet", index=False)
    pq.write_table(
        pa.Table.from_pylist(support, schema=SUPPORT_SCHEMA), output / "recovery_support.parquet", compression="zstd"
    )
    _record(
        output / "COMPLETE.json",
        {
            "binding": binding,
            **common_binding,
            "shard": shard,
            "prepared": prepared_identity,
            "observations": len(observations),
            "resources": resources,
            "command": sys.argv,
            "outputs": {
                name: dda._file_identity(output / f"{name}.parquet") for name in ("observations", "recovery_support")
            }
            | {"witnesses": dda._file_identity(output / "witnesses.jsonl")},
        },
    )


def merge_assessment_rows(
    original: pd.DataFrame, parts: Iterable[pd.DataFrame], ownership: dict[str, int], shards: int
) -> pd.DataFrame:
    """Require exact disjoint query ownership while preserving every original report row."""
    _require(
        not shards < 0 and (not original.observation_id.duplicated().any()),
        "Invalid block count or duplicate accepted-population owner",
    )
    result = _assessment_defaults(original).set_index("observation_id", drop=False)
    eligible = original.loc[original.accepted & original.arm.eq("augmented")]
    _require(
        set(ownership) == set(eligible.observation_id) and set(ownership.values()) == set(range(shards)),
        "Prepared blocks do not cover exactly the accepted query population",
    )
    expected = defaultdict(set)
    for owner, block in ownership.items():
        expected[block].add(owner)
    seen = set()
    for shard, table in parts:
        _require(shard not in seen and 0 <= shard < shards, "Duplicate or out-of-range assessment partition")
        seen.add(shard)
        _require(
            not table.observation_id.duplicated().any() and set(table.observation_id) == expected[shard],
            "Assessment partition has missing, extra or duplicate query owners",
        )
        _require(
            set(table.columns) == set(original.columns) | set(ASSESSMENT_COLUMNS),
            "Assessment partition has incompatible observation columns",
        )
        source = (
            original.loc[original.observation_id.isin(expected[shard])]
            .sort_values("observation_id")
            .reset_index(drop=True)
        )
        emitted = table[list(original.columns)].sort_values("observation_id").reset_index(drop=True)
        _require(bool(source.equals(emitted)), "Assessment partition changed immutable accepted observations")
        _require(
            bool(table[list(ASSESSMENT_COLUMNS[:3])].isin(STATES).all().all()),
            "Assessment partition has missing or unknown completion states",
        )
        _require(
            bool(table[list(ASSESSMENT_COLUMNS[3:])].isin([True, False]).all().all()),
            "Assessment partition has invalid alternative flags",
        )
        if not table.empty:
            indexed = table.set_index("observation_id", drop=False)
            for column in ASSESSMENT_COLUMNS:
                result.loc[indexed.index, column] = indexed[column]
    _require(seen == set(range(shards)), "Missing assessment partition")
    return result.reset_index(drop=True)


def _merge_witnesses(path: Path, table: pd.DataFrame, minus_owners: dict, destination: Path | None) -> None:
    owners = table.set_index("observation_id").to_dict("index")
    coverage = dict.fromkeys(owners, 0)
    purposes = {"reference": 1, "comparison": 2, "recovery": 4}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            owner = row["observation_id"]
            _require(owner in owners, "Witness belongs to another query partition")
            observation = owners[owner]
            purpose = row["purpose"]
            if purpose in purposes:
                bit = purposes[purpose]
                _require(not coverage[owner] & bit, "Duplicate observation/purpose witness result")
                coverage[owner] |= bit
                _require(
                    not any(row[key] != observation[key] for key in ("fold", "run", "scan")),
                    "Witness physical observation identity changed",
                )
                _require(
                    row["status"] == observation[f"{purpose}_state"],
                    "Witness and observation completion states differ",
                )
                if row["status"] in {"complete_hit", "complete_no_hit"}:
                    _require(
                        row["coverage"]["domain_exhausted"] is True,
                        "Complete witness result lacks exhausted domain coverage",
                    )
                    _require(
                        bool(row["witnesses"]) == (row["status"] == "complete_hit"),
                        "Complete hit/no-hit result contradicts its witnesses",
                    )
            elif purpose == "comparison_ownership":
                _require(bool(row["accepted_an_minus_owners"]), "Compatible AN- form has no accepted observation owner")
                for run, scan, minus_id in row["accepted_an_minus_owners"]:
                    _require(
                        minus_owners.get(minus_id) == (observation["fold"], run, scan),
                        "AN- alternative owner is unaccepted or crosses folds",
                    )
            else:
                raise ValueError("Unknown assessment witness purpose")
            destination.write(line if line.endswith("\n") else line + "\n")
    _require(not any(mask != 7 for mask in coverage.values()), "Missing reference/comparison/recovery witness result")


def _validate_assessment_parts(
    *, common_binding: dict, prepared_identity: dict, root: Path, shards: dict
) -> list[tuple]:
    partitions = []
    for shard in range(shards):
        directory = root / f"results/assessment_parts/{shard}"
        marker = directory / "COMPLETE.json"
        completed = _json(marker)
        expected = common_binding | {"shard": shard, "prepared": prepared_identity}
        _require(
            completed["binding"] == expected and completed["shard"] == shard,
            "Assessment partition scientific/input/producer bindings differ",
        )
        for name, suffix in (("observations", "parquet"), ("recovery_support", "parquet"), ("witnesses", "jsonl")):
            identity = completed["outputs"][name]
            _require(
                Path(identity["path"]).resolve() == directory / f"{name}.{suffix}",
                "Assessment output belongs to another partition",
            )
            dda._validate_file_identity(identity, "assessment partition output")
        partitions.append((dda._file_identity(marker), completed))
    return partitions


@app.command("merge-assessment")
def merge_assessment(
    *, root: Path, index: Path, validation: Path, block_size: int = 2048, resume: bool = False
) -> None:
    """Publish assessment only after every global owner block and its witnesses validate."""
    root = root.resolve()
    preflight, accepted, _, common_binding = _assessment_inputs(root, index, validation, block_size)
    prepared, prepared_identity = _prepared_assessment(root, common_binding)
    shards = prepared["blocks"]
    original = pd.read_parquet(accepted["outputs"]["observations"]["path"])
    queries = original.loc[original.accepted & original.arm.eq("augmented")]
    caches = _assessment_caches(root, preflight, common_binding["accepted"], original, set(queries.run))
    query_path = Path(prepared["outputs"]["queries"]["path"])
    owners = pq.read_table(query_path, columns=["observation_id", "owner_block"])
    ownership = dict(zip(owners.column(0).to_pylist(), owners.column(1).to_pylist(), strict=True))
    partitions = _validate_assessment_parts(
        common_binding=common_binding, prepared_identity=prepared_identity, root=root, shards=shards
    )
    binding = common_binding | {
        "partitions": [identity for identity, _ in partitions],
        "raw_caches": caches,
        "prepared": prepared_identity,
    }
    output = root / "results/assessment"
    if _completed_assessment_stage(output, binding):
        return
    start_workspace(output, root, binding, resume=resume)
    candidates = pd.read_parquet(accepted["outputs"]["candidates"]["path"])
    candidate_owners = set(zip(candidates.fold, candidates.candidate_id, strict=True))
    minus = original.loc[original.accepted & original.arm.eq("standard")]
    minus_owners = {row["observation_id"]: (row["fold"], row["run"], row["scan"]) for row in minus.to_dict("records")}
    with (
        (output / "witnesses.jsonl").open("x") as witness_file,
        pq.ParquetWriter(output / "recovery_support.parquet", SUPPORT_SCHEMA, compression="zstd") as support_writer,
    ):

        def tables() -> Iterator[pd.DataFrame]:
            for shard, (identity, completed) in enumerate(partitions):
                table = pd.read_parquet(completed["outputs"]["observations"]["path"])
                _require(len(table) == completed["observations"], "Assessment partition observation count differs")
                _merge_witnesses(Path(completed["outputs"]["witnesses"]["path"]), table, minus_owners, witness_file)
                support = pq.read_table(completed["outputs"]["recovery_support"]["path"], schema=SUPPORT_SCHEMA)
                observation_owners = table.set_index("observation_id").to_dict("index")
                for row in support.to_pylist():
                    observation = observation_owners.get(row["observation_id"])
                    _require(
                        observation is not None
                        and observation["fold"] == row["fold"]
                        and ((row["fold"], row["candidate_id"]) in candidate_owners),
                        "Recovery support has unknown or cross-fold owners",
                    )
                    _require(
                        row["state"] in STATES and row["full_length"] is True,
                        "Recovery support has invalid completion or extent",
                    )
                    _require(
                        row["state"] == observation["recovery_state"],
                        "Full-length recovery state differs from exhaustive query result",
                    )
                    json.loads(row["witness"])
                support_writer.write_table(support)
                yield shard, table
                dda._validate_file_identity(identity, "consumed assessment partition")
                for record in completed["outputs"].values():
                    dda._validate_file_identity(record, "consumed assessment output")

        observations = merge_assessment_rows(original, tables(), ownership, shards)
    finalize_reference(index)
    _guard_prepared(prepared)
    dda._validate_file_identity(prepared_identity, "merged prepared assessment")
    for producer in common_binding["translation_producers"]:
        dda._validate_file_identity(producer, "merged held-out modification translator")
    for cache in caches.values():
        raw_cache.validate_cache_unchanged(Path(cache["cache"]["path"]))
        dda._validate_file_identity(cache["completion"], "merged raw cache completion")
    observations.to_parquet(output / "observations.parquet", index=False)
    _record(
        output / "COMPLETE.json",
        {
            "binding": binding,
            **common_binding,
            "partitions": binding["partitions"],
            "raw_caches": caches,
            "prepared": prepared_identity,
            "command": sys.argv,
            "outputs": {
                name: dda._file_identity(output / f"{name}.parquet") for name in ("observations", "recovery_support")
            }
            | {"witnesses": dda._file_identity(output / "witnesses.jsonl")},
        },
    )


def comparison_counts(observations: pd.DataFrame, fold: str, run: str | None = None) -> dict:
    """Count direct pairwise explanation of conventional gains, without clustering."""
    selected = observations.loc[observations.accepted & observations.fold.eq(fold)]
    if run is not None:
        selected = selected.loc[selected.run.eq(run)]
    minus = set(selected.loc[selected.arm.eq("standard"), "normalized_sequence"])
    plus = selected.loc[selected.arm.eq("augmented")]
    gains = plus.loc[~plus.normalized_sequence.isin(minus)]
    compatible, same, elsewhere, unexplained, incomplete = set(), set(), set(), set(), set()
    for norm, group in gains.groupby("normalized_sequence"):
        state = combine_states(group.comparison_state)
        if state in {"incomplete", "invalid"}:
            incomplete.add(norm)
        elif state == "complete_no_hit":
            unexplained.add(norm)
        else:
            compatible.add(norm)
        if group.same_spectrum_alternative.any():
            same.add(norm)
        if group.elsewhere_alternative.any():
            elsewhere.add(norm)
    absent = {
        norm
        for norm, group in plus.groupby("normalized_sequence")
        if combine_states(group.reference_state) == "complete_no_hit"
    }
    return {
        "gains_with_compatible_an_minus": len(compatible),
        "gains_with_same_spectrum_alternative": len(same),
        "gains_with_elsewhere_alternative": len(elsewhere),
        "gains_unexplained_after_full_comparison": len(unexplained),
        "gains_incomplete_or_invalid": len(incomplete),
        "accepted_reference_absent_sequences": len(absent),
        **{
            f"an_plus_{stage}_{state}_psms": int(plus[f"{stage}_state"].eq(state).sum())
            for stage in ("reference", "comparison", "recovery")
            for state in ("incomplete", "invalid")
        },
        **{
            f"an_plus_{stage}_{state}_sequences": int(
                plus.loc[plus[f"{stage}_state"].eq(state), "normalized_sequence"].nunique()
            )
            for stage in ("reference", "comparison", "recovery")
            for state in ("incomplete", "invalid")
        },
    }


def _summarize_injections(*, observations: pd.DataFrame, preflight: dict, recovery: dict) -> tuple:
    folds, injections = [], []
    for fold in FOLD_NUMBERS:
        folds.append(
            conventional_summary(observations, fold)
            | comparison_counts(observations, fold)
            | source_counts(observations, fold)
        )
        injections.extend(
            conventional_summary(observations, fold, run)
            | comparison_counts(observations, fold, run)
            | source_counts(observations, fold, run)
            for run in preflight["folds"][fold]["heldout"]
        )
    fold_summary, injection_summary = pd.DataFrame(folds), pd.DataFrame(injections)
    for table in (fold_summary, injection_summary):
        for i, row in table.iterrows():
            candidates_in_fold = recovery.loc[recovery.fold.eq(row["fold"])]
            run = row["run"]
            table.loc[i, "frozen_candidate_denominator"] = len(candidates_in_fold)
            table.loc[i, "full_length_searchable_candidate_denominator"] = int(
                candidates_in_fold.full_length_searchable.sum()
            )
            for name, runs_field in (
                ("exact_full_length_recovered", "exact_runs"),
                ("ambiguous_full_length_support", "ambiguous_runs"),
                ("fully_screened_reference_absent_recovery", "reference_absent_runs"),
            ):
                table.loc[i, name] = (
                    int(candidates_in_fold[name].sum())
                    if pd.isna(run)
                    else sum(run in json.loads(value) for value in candidates_in_fold[runs_field])
                )
            table.loc[i, "full_length_recovered_at_least_once"] = (
                int(candidates_in_fold.full_length_recovered_at_least_once.sum())
                if pd.isna(run)
                else sum(
                    run in (set(json.loads(exact)) | set(json.loads(ambiguous)))
                    for exact, ambiguous in zip(
                        candidates_in_fold.exact_runs, candidates_in_fold.ambiguous_runs, strict=True
                    )
                )
            )
    return fold_summary, injection_summary


@app.command()
def report(root: Path) -> None:
    """Publish descriptive tables only after all assessment coverage barriers pass."""
    root = root.resolve()
    preflight, _, _, _, audit = validate_experiment(root)
    accepted_path = root / "results/accepted/COMPLETE.json"
    accepted = _json(accepted_path)
    for identity in [accepted["preflight"], accepted["producer"], *accepted["searches"], *accepted["outputs"].values()]:
        dda._validate_file_identity(identity, "accepted report binding")
    assessment_path = root / "results/assessment/COMPLETE.json"
    assessment = _json(assessment_path)
    dda._validate_file_identity(assessment["accepted"], "assessment inputs")
    _require(
        Path(assessment["accepted"]["path"]).resolve() == accepted_path.resolve(),
        "Assessment uses another accepted population",
    )
    for identity in assessment["outputs"].values():
        dda._validate_file_identity(identity, "assessment output")
    for key in ("validation", "index", "producer"):
        dda._validate_file_identity(assessment[key], f"assessment {key}")
    _require(
        assessment["translation_producers"] == _translation_producers(),
        "Held-out modification translation producers changed",
    )
    _validate_science(Path(assessment["validation"]["path"]))
    finalize_reference(Path(assessment["index"]["path"]))
    observations = pd.read_parquet(assessment["outputs"]["observations"]["path"])
    candidates = pd.read_parquet(accepted["outputs"]["candidates"]["path"])
    support = pd.read_parquet(assessment["outputs"]["recovery_support"]["path"])
    original = pd.read_parquet(accepted["outputs"]["observations"]["path"])
    cache_runs = set(original.loc[original.accepted & original.arm.eq("augmented"), "run"])
    caches = _assessment_caches(root, preflight, dda._file_identity(accepted_path), original, cache_runs)
    _require(
        assessment["raw_caches"] == caches and assessment["binding"]["raw_caches"] == caches,
        "Assessment raw acquisition cache bindings differ",
    )
    _require(
        not observations.observation_id.duplicated().any()
        and set(observations.observation_id) == set(original.observation_id),
        "Assessment changed observation ownership",
    )
    immutable = list(original.columns)
    _require(
        bool(
            original.sort_values("observation_id")
            .reset_index(drop=True)
            .equals(observations[immutable].sort_values("observation_id").reset_index(drop=True))
        ),
        "Assessment changed accepted observations",
    )
    plus = observations.loc[observations.accepted & observations.arm.eq("augmented")]
    states = plus[["reference_state", "comparison_state", "recovery_state"]]
    _require(bool(states.isin(STATES).all().all()), "Assessment contains missing or unknown states")
    coverage = {fold: recovery_coverage_state(group.recovery_state) for fold, group in plus.groupby("fold")}
    candidates["recovery_coverage_state"] = candidates.fold.map(coverage).fillna("complete_no_hit")
    recovery = candidate_recovery(candidates, observations, support)
    fold_summary, injection_summary = _summarize_injections(
        observations=observations, preflight=preflight, recovery=recovery
    )
    output = root / "results/report"
    output.mkdir(exist_ok=False)
    observations.to_parquet(output / "observations.parquet", index=False)
    peptide_table(observations).to_parquet(output / "peptides.parquet", index=False)
    for unit in ("sequence", "normalized_sequence"):
        source_summary(observations, unit).to_parquet(output / f"sources_{unit}.parquet", index=False)
    _record(output / "source_audit.json", _json(Path(accepted["outputs"]["source_audit"]["path"])))
    recovery.to_parquet(output / "candidate_recovery.parquet", index=False)
    fold_summary.to_csv(output / "per_fold.csv", index=False)
    injection_summary.to_csv(output / "per_injection.csv", index=False)
    _record(output / "leakage_audit.json", audit)
    complete = not states.isin({"incomplete", "invalid"}).any().any()
    figure_paths = make_figures(fold_summary, recovery, root / "figures") if complete else []
    text = (
        "# Technical-reinjection crossfit report\n\n"
        f"Experiment root: `{root.resolve()}`.\n\n"
        f"Status: {'complete' if complete else 'incomplete — no exhaustive negative claims for incomplete cases'}.\n\n"
        "Twelve technical acquisitions of one digest were evaluated once each in three matched four-injection search batches per arm. "
        "Folds share discovery injections; all summaries are descriptive, not independent biological replication. "
        "Global nominal filtering does not establish subset-specific FDR or 1% error among additions.\n\n"
        "Primary acceptance intersects separately filtered peptide.tsv, ion.tsv and psm.tsv and requires reported PSM Probability >= 0.99 inclusively in every target search condition before counting or peptide aggregation; peptide joins are literal and ion joins use literal sequence, modified form and charge. "
        "Target and decoy PSM rows, original scores, assigned modifications and source assignments remain in the observation table; qualifying target intersections contribute to counts and support peptide identities. "
        "A spectrum is (acquisition, native scan), independent of charge. Conventional peptide counts normalize I/L with the current package. "
        "Fold counts are set unions, not sums of per-injection counts.\n\n"
        "Literal gains/losses are also tabulated separately from I/L-normalized gains/losses. "
        "Appended-entry PSM, spectrum and sequence counts are separate counting units. "
        "Source flags use exact bound FASTA identifiers from primary Protein and required Mapped Proteins report fields, "
        "not a primary-only or non-AN-prefix inference. Empty alternatives mean none reported; unknown/missing source assignments remain audited. "
        "AN source support requires whole I/L-normalized parent identity and localized chemistry present in the offered native index inventory. "
        "Native substring alternatives and unoffered modified forms are excluded from AN support and retained in a rejected-accession audit; valid reference assignments remain counted. "
        "After acceptance, flags aggregate across observations at both literal and I/L-normalized peptide units. "
        "Reference/shared has precedence; AN-only requires explicit AN, no reference and no unresolved assignments. "
        "The remaining bucket is unresolved. Underlying shared-source and unresolved-assignment counts remain separate audits; "
        "these three source categories are disjoint and do not imply biological source exclusivity.\n\n"
        "Held-out reference queries use globally mass-contiguous disjoint whole-owner blocks and complete covering catalogs. "
        "All isotope windows remain owner-specific; fold-specific accepted AN−/candidate pools are prepared once and reused. "  # noqa: RUF001 -- mathematical minus in the AN condition label
        "Native scan and charge establish ownership; reported and theoretical source masses must fit the frozen raw precursor/isotope windows. "
        "Calibrated m/z is retained as an annotation, not used as raw-spectrum identity.\n\n"
        "Every apparent gain is compared directly to all accepted AN− forms in its held-out fold under its own precursor and fragment evidence. "  # noqa: RUF001 -- mathematical minus in the AN condition label
        "Same-spectrum competing assignments and forms identified elsewhere are separate, potentially overlapping witness properties. "
        "No transitive closure or mass-only clustering is used. A peptide remains unexplained only when all its observations have complete negative pairwise screens. "
        "Appended assignment, AN+ exclusivity and baseline-reference absence are independent properties.\n\n"
        "Reference and accepted-AN− comparisons cover the full frozen chemistry, including allowed modification bridges outside the bare package rewrite graph. "  # noqa: RUF001 -- mathematical minus in the AN condition label
        "Candidate comparisons use only full-length products and chemical forms actually offered by the matched search construction, "
        "with no biological protein-Nterm privilege from artificial FASTA entry starts. "
        "Witnesses retain package-reachability annotations; graph-only negatives cannot establish reference absence. "
        "A source lacking usable observed fragment constraints remains explicitly incomplete.\n\n"
        "The recovery denominator is the frozen retained candidate set before held-out search; the full-length-searchable denominator is also reported separately, without changing retention. "
        "Recovery in any one held-out injection is sufficient. "
        "Exact recovery requires a full-length literal discovery form; I/L-only or other compatible support remains ambiguous. "
        "All intact parent links and encoded/search coordinates remain in the product sidecar and support witnesses. "
        "Negative recovery requires completed comparison coverage, including zero-hit candidates.\n\n"
        "Reused components: dda_verification file identities and decoy/source conventions; package normalize_peptide_sequence; "
        "anchor_mapping_evidence MSFragger modification translation; reinjection_screen package-defined complete matching; "
        "reinjection_spectra acquisition-owned raw spectra; current manuscript_style and plot_settings. "
        "Matching model, coverage, package boundary and resource validation are bound in the assessment completion record. "
        "Historical pooled searches contribute neither observations nor recovery results.\n\n"
        "## Discovery screening exclusions\n\n"
        + json.dumps({fold: audit["folds"][fold] for fold in FOLD_NUMBERS}, indent=2)
        + "\n\n"
        "## Fold summaries\n\n" + fold_summary.to_csv(index=False)
    )
    (output / "report.md").write_text(text)
    payload = {
        "status": "complete" if complete else "incomplete",
        "assessment": dda._file_identity(assessment_path),
        "accepted": dda._file_identity(accepted_path),
        "acceptance": JOIN_POLICY,
        "source_policy": SOURCE_POLICY,
        "psm_probability": dda._file_identity(Path(sys.modules[passes_percolator_probability.__module__].__file__)),
        "producer": dda._file_identity(Path(__file__)),
        "outputs": [dda._file_identity(path) for path in sorted(output.iterdir()) if path.is_file()]
        + [dda._file_identity(path) for path in figure_paths],
        "command": sys.argv,
    }
    for cache in caches.values():
        raw_cache.validate_cache_unchanged(Path(cache["cache"]["path"]))
        dda._validate_file_identity(cache["completion"], "reported raw cache completion")
    _record(output / ("COMPLETE.json" if complete else "INCOMPLETE.json"), payload)


if __name__ == "__main__":
    app()
