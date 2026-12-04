"""Add shuffled controls to the searched plasma FASTA and score their DIA-NN hits.

Two panels share one shuffling pass. AlphaNovo targets are the appended peptides, and their
controls replace nothing in the reference. Reference-form targets are the reference spellings
``extend_fasta`` explains predictions by, in the forms the predictions are read as. Their controls
are appended as ``entrap_reference_form`` records carrying the same forms, and only forms the
reference digestion leaves out of the library count.
"""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import typer
from Bio.SeqIO.FastaIO import SimpleFastaParser
from loguru import logger

from alphanovo.entrapment.controls import group_patterns, matching_patterns, prediction_universe
from alphanovo.entrapment.estimators import estimate_panel, flag_entrapment_hits, panel_pairs, panel_sides
from alphanovo.entrapment.panels import SHUFFLED_SEED, build_shuffled_pairs, unexplained_by_reference
from alphanovo.utils.dia_report import DIAReportPolicy, filter_accepted_report, read_diann_report
from alphanovo.utils.fasta_mapping import parse_fasta
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.entrapment.intact import (
    FORMS_NAME,
    form_rows,
    predicted_forms,
    requires_n_terminus,
    searchable_forms,
    transfer_forms,
)
from experiments.plasma.provenance.provenance_common import load_config
from scripts.dia_search.peptide_inputs import FORM_COLUMNS, library_keys, report_library_keys

FASTA_NAME = "uniprot_contaminants_an_shuffled.fasta"
REFERENCE_FORM_PAIRS_NAME = "reference_form_pairs.tsv"
PAIR_SIDES = ("target", "control")
app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class ControlPreparationOptions:
    """Library length and resource settings for paired plasma controls.

    Parameters
    ----------
    min_length, max_length : int
        Library peptide-length bounds.
    mass_equiv_chunk_size : int or None
        Candidate batch size for reference mass-equivalence screening.
    mass_equiv_batch_workers : int
        Concurrent candidate batches, each expanding variants and scanning the
        full reference with one process.
    workers : int
        Processes scanning reference slices for exact and bag matching, also used
        by mass-equivalence matching when mass_equiv_batch_workers is one.
    """

    min_length: int
    max_length: int
    mass_equiv_chunk_size: int | None = None
    mass_equiv_batch_workers: int = 1
    workers: int = 1


def supported_target_forms(
    peptides: list[str], prediction_paths: list[Path]
) -> tuple[dict[str, set[tuple[tuple[int, str], ...]]], pd.DataFrame]:
    """Collect the predicted forms DIA-NN can search, retaining literal FASTA sequence identities.

    Parameters
    ----------
    peptides : list[str]
        Literal target peptides from the searched FASTA.
    prediction_paths : list[pathlib.Path]
        Plasma prediction tables supplying modification forms.

    Returns
    -------
    tuple[dict[str, set[tuple[tuple[int, str], ...]]], pandas.DataFrame]
        Searchable target modification sets and targets left without a searchable form.
    """
    predicted = predicted_forms(prediction_paths, set(peptides), min_score=None, use_exported_names=True)
    kept, unsearchable = searchable_forms(pd.DataFrame(form_rows(dict.fromkeys(peptides, "target"), predicted)))
    supported = defaultdict(set)
    for row in kept.itertuples(index=False):
        names = row.mods.split(";") if row.mods else []
        sites = [int(site) for site in row.mod_sites.split(";")] if row.mod_sites else []
        supported[row.sequence].add(tuple(zip(sites, names, strict=True)))
    return dict(supported), unsearchable


def n_terminal_residue_targets(forms: dict[str, set[tuple[tuple[int, str], ...]]]) -> frozenset[str]:
    """Return targets with a form whose modification AlphaBase defines only on the first residue.

    Example
    -------
    >>> from experiments.plasma.dia_search.shuffled_entrapment import n_terminal_residue_targets
    >>> sorted(n_terminal_residue_targets({
    ...     "QAMSK": {((1, "Gln->pyro-Glu@Q^Any_N-term"),)},
    ...     "MAQSK": {((1, "Oxidation@M"),), ((0, "Acetyl@Any_N-term"),)},
    ... }))
    ['QAMSK']
    """
    return frozenset(
        target
        for target, target_forms in forms.items()
        if any(requires_n_terminus(name) for form in target_forms for _, name in form)
    )


def reference_form_targets(path: Path, min_length: int, max_length: int) -> dict[str, set[tuple[tuple[int, str], ...]]]:
    """Collect the reference forms within the library length bounds by I/L-normalized spelling.

    Parameters
    ----------
    path : pathlib.Path
        ``extended.reference_forms.tsv`` written by ``extend_fasta``, in AlphaBase notation.
    min_length, max_length : int
        Library peptide-length bounds.

    Returns
    -------
    dict[str, set[tuple[tuple[int, str], ...]]]
        Modification sets keyed by normalized spelling. Spellings that differ only by I and L
        share one target with the union of their forms.
    """
    table = pd.read_csv(path, sep="\t", usecols=FORM_COLUMNS, dtype=str, keep_default_na=False)
    forms = defaultdict(set)
    for row in table.itertuples(index=False):
        if min_length <= len(row.sequence) <= max_length:
            names = row.mods.split(";") if row.mods else []
            sites = [int(site) for site in row.mod_sites.split(";")] if row.mod_sites else []
            forms[normalize_peptide_sequence(row.sequence)].add(tuple(sorted(zip(sites, names, strict=True))))
    return dict(forms)


def reference_form_pairs(
    pairs: list[tuple[str, str]], forms: dict[str, set[tuple[tuple[int, str], ...]]]
) -> pd.DataFrame:
    """List every reference form beside the form its control carries.

    Parameters
    ----------
    pairs : list[tuple[str, str]]
        Normalized reference spellings and their shuffles.
    forms : dict[str, set[tuple[tuple[int, str], ...]]]
        Reference forms by normalized spelling, as :func:`reference_form_targets` returns them.

    Returns
    -------
    pandas.DataFrame
        One row per form, with ``sequence``, ``mods`` and ``mod_sites`` of the target and of the
        control, each prefixed by its side. A form whose modifications cannot move into the shuffle
        leaves both sides.
    """
    rows = [
        _form_values(target, form) + _form_values(control, moved)
        for target, control in pairs
        for form in sorted(forms[target])
        for moved in transfer_forms(target, control, {form})
    ]
    return pd.DataFrame(rows, columns=[f"{side}_{column}" for side in PAIR_SIDES for column in FORM_COLUMNS])


def _form_values(sequence: str, form: tuple[tuple[int, str], ...]) -> list[str]:
    return [sequence, ";".join(name for _, name in form), ";".join(str(site) for site, _ in form)]


def _panel_members(
    pairs: list[tuple[str, str]], unpaired: list[str], panel: dict
) -> tuple[list[tuple[str, str]], list[str]]:
    """Keep the pairs and unpaired targets of one panel from the shared shuffling pass."""
    return [(target, control) for target, control in pairs if target in panel], [
        target for target in unpaired if target in panel
    ]


def _write_reference_form_pairs(
    output_dir: Path, pairs: list[tuple[str, str]], forms: dict[str, set[tuple[tuple[int, str], ...]]]
) -> pd.DataFrame:
    """Write the reference form pairs and return the distinct control forms."""
    table = reference_form_pairs(pairs, forms)
    table.to_csv(output_dir / REFERENCE_FORM_PAIRS_NAME, sep="\t", index=False)
    logger.info("Wrote {} reference forms of {} pairs", len(table), len(pairs))
    return _side_forms(table, "control").drop_duplicates()


def _write_augmented_fasta(
    source_fasta: Path, destination: Path, excluded: set[str], controls: list[str], reference_form_controls: list[str]
) -> None:
    with source_fasta.open() as source, destination.open("x") as output:
        for header, sequence in SimpleFastaParser(source):
            if header.split(maxsplit=1)[0] not in excluded:
                output.write(f">{header}\n{sequence}\n")
        for index, control in enumerate(controls, start=1):
            output.write(f">a|entrap_{index}|entrap_{index}\n{control}\n")
        for index, control in enumerate(reference_form_controls, start=1):
            output.write(f">a|entrap_reference_form_{index}|entrap_reference_form_{index}\n{control}\n")


def _shuffled_controls(
    target_forms: dict[str, set[tuple[tuple[int, str], ...]]],
    universe: set[str],
    patterns: set[str],
    reference: dict[str, str],
    options: ControlPreparationOptions,
) -> tuple[list[tuple[str, str]], list[dict[str, object]], list[str]]:
    """Pair targets with shuffles, recording each pass's bag collisions in the plasma receipt.

    Shuffles are screened against every prediction's bag patterns, then against
    the reference. Only original predictions, not earlier draws, exclude
    mass-equivalent shuffles. Shuffles of targets with an N-terminal residue modification keep
    that residue, so the control carries the modification.
    """
    ambiguity = group_patterns(patterns)
    screens = []

    def screen(drawn: list[tuple[str, str]]) -> set[str]:
        sequences = {sequence for _, sequence in drawn}
        collisions = matching_patterns(sequences, ambiguity)
        screens.append(
            {
                "ambiguity_rejected": len(collisions),
                "prediction_bag_collisions": {
                    target: {"shuffle": sequence, "pattern": collisions[sequence]}
                    for target, sequence in drawn
                    if sequence in collisions
                },
            }
        )
        return unexplained_by_reference(
            sequences - collisions.keys(),
            reference,
            options.workers,
            mass_equiv_chunk_size=options.mass_equiv_chunk_size,
            mass_equiv_batch_workers=options.mass_equiv_batch_workers,
        )

    pairs, iterations, dropped = build_shuffled_pairs(
        sorted(target_forms),
        universe,
        screen,
        exclude_previous_draw_variants=False,
        fixed_n_terminal_targets=n_terminal_residue_targets(target_forms),
    )
    passes = iter(screens)
    for iteration in iterations:
        iteration["filter"] = next(passes) if iteration["screened_candidate_count"] else {}
    return pairs, iterations, dropped


def prepare_panel(  # noqa: PLR0913
    source_fasta: Path,
    prediction_paths: list[Path],
    output_dir: Path,
    *,
    form_prediction_paths: list[Path],
    reference_forms: Path,
    options: ControlPreparationOptions,
) -> dict:
    """Append controls for supported targets, preserving retained FASTA identifiers and sequence spelling.

    Parameters
    ----------
    source_fasta : pathlib.Path
        Existing UniProt, contaminants and AlphaNovo FASTA.
    prediction_paths : list[pathlib.Path]
        All plasma prediction CSVs, used without score filtering for collision checks.
    output_dir : pathlib.Path
        Fresh directory for the augmented FASTA, appended forms and pairing receipt.
    form_prediction_paths : list[pathlib.Path]
        Per-acquisition predictions retained by the selected score thresholds.
    reference_forms : pathlib.Path
        ``extended.reference_forms.tsv`` of the source FASTA. Every reference spelling within the
        library length bounds is paired with a shuffle in the same pass as the AlphaNovo targets.
    options : ControlPreparationOptions
        Form selection, library length bounds and screening batch size.

    Returns
    -------
    dict
        Pairing receipt containing literal sequences and the shared filter audit.

    Raises
    ------
    ValueError
        If no usable pairs remain, required prediction evidence is missing, or a reference
        spelling is also an AlphaNovo target.
    """
    records = parse_fasta(source_fasta)
    targets = {header: sequence for header, sequence in records.items() if header.startswith("a|alphanovo_")}
    reference = {header: sequence for header, sequence in records.items() if not header.startswith("a|")}
    if not targets or not reference or len(targets) + len(reference) != len(records):
        raise ValueError("Expected reference proteins and only AlphaNovo appended records in the source FASTA")
    if not prediction_paths:
        raise ValueError("No plasma prediction CSVs found")
    outside_length = {
        header: sequence
        for header, sequence in targets.items()
        if not options.min_length <= len(sequence) <= options.max_length
    }
    peptides = sorted({sequence for header, sequence in targets.items() if header not in outside_length})
    universe, prediction_bags = prediction_universe(prediction_paths, required_bag_lengths=set(map(len, peptides)))

    output_dir.mkdir(parents=True, exist_ok=False)
    configure_logging(output_dir / "prepare.log")
    target_forms, unsearchable = supported_target_forms(peptides, form_prediction_paths)
    excluded = set(unsearchable["sequence"])
    excluded_records = {header: sequence for header, sequence in targets.items() if sequence in excluded}
    peptides = sorted(target_forms)
    unsearchable.to_csv(output_dir / "unsearchable_targets.tsv", sep="\t", index=False)
    if not peptides:
        raise ValueError("No targets have a searchable predicted form")
    reference_targets = reference_form_targets(reference_forms, options.min_length, options.max_length)
    shared = sorted(set(reference_targets) & set(map(normalize_peptide_sequence, peptides)))
    if shared:
        raise ValueError(f"{len(shared)} reference spellings are also AlphaNovo targets, e.g. {shared[:5]}")
    all_forms = target_forms | reference_targets
    fixed_n_terminal = n_terminal_residue_targets(all_forms)
    logger.info("Keeping the N-terminal residue in the shuffles of {} targets", len(fixed_n_terminal))
    logger.info(
        "Pairing {} AlphaNovo targets and {} reference spellings against {} predictions and {} reference records",
        len(peptides),
        len(reference_targets),
        len(universe),
        len(reference),
    )
    shuffled, audit, unpaired = _shuffled_controls(all_forms, universe, prediction_bags, reference, options)
    pairs, dropped = _panel_members(shuffled, unpaired, target_forms)
    reference_pairs, reference_dropped = _panel_members(shuffled, unpaired, reference_targets)
    unpaired_records = {header: sequence for header, sequence in targets.items() if sequence in set(dropped)}
    pd.DataFrame(
        [
            {"record": header, "sequence": sequence, "reason": reason}
            for reason, removed in (
                ("outside_library_length", outside_length),
                ("no_searchable_form", excluded_records),
                ("no_accepted_shuffle", unpaired_records),
            )
            for header, sequence in removed.items()
        ],
        columns=["record", "sequence", "reason"],
    ).to_csv(output_dir / "excluded_targets.tsv", sep="\t", index=False)
    receipt = {
        "complete": False,
        "target": "plasma",
        "entrap": "shuffled",
        "shuffle_seed": SHUFFLED_SEED,
        "n_target_requested": len(peptides),
        "n_target": len(pairs),
        "n_entrap": len(pairs),
        "T_A": [target for target, _ in pairs],
        "E_A": [control for _, control in pairs],
        "pairs": pairs,
        "unpaired_targets": dropped,
        "unpaired_records": unpaired_records,
        "excluded_length_records": outside_length,
        "excluded_unsearchable_records": excluded_records,
        "fixed_n_terminal_targets": sorted(fixed_n_terminal),
        "library_length_bounds": {"min": options.min_length, "max": options.max_length},
        "reference_forms": {
            "path": str(reference_forms),
            "n_target_requested": len(reference_targets),
            "pairs": reference_pairs,
            "unpaired_targets": reference_dropped,
            "pairs_table": str(output_dir / REFERENCE_FORM_PAIRS_NAME),
        },
        "shuffle_filter_iterations": audit,
        "inputs": {
            "source_fasta": str(source_fasta),
            "prediction_paths": [str(path) for path in prediction_paths],
            "prediction_universe_peptides": len(universe),
            "prediction_bag_patterns": len(prediction_bags),
            "reference_records": len(reference),
            "target_records": len(targets),
        },
        "prediction_bag_screen": "all rows; full sequence; symbolic unordered bags; I/L-normalized",
    }
    receipt_path = output_dir / "entrapment_sets.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    if not pairs:
        raise ValueError(f"No usable target/control pairs remain; see {receipt_path}")

    controls = {control: transfer_forms(target, control, target_forms[target]) for target, control in pairs}
    reference_controls = _write_reference_form_pairs(output_dir, reference_pairs, reference_targets)
    forms = pd.concat(
        [
            pd.DataFrame(
                form_rows({target: "target" for target, _ in pairs}, target_forms)
                + form_rows(dict.fromkeys(controls, "entrapment"), controls)
            ),
            reference_controls.assign(side="reference_form_control"),
        ],
        ignore_index=True,
    )
    forms.to_csv(output_dir / FORMS_NAME, sep="\t", index=False)
    receipt["appended_forms"] = {
        "path": str(output_dir / FORMS_NAME),
        "prediction_paths": [str(path) for path in form_prediction_paths],
        "target_forms": int((forms["side"] == "target").sum()),
        "control_forms": int((forms["side"] == "entrapment").sum()),
        "reference_form_control_forms": int((forms["side"] == "reference_form_control").sum()),
    }
    _write_augmented_fasta(
        source_fasta,
        output_dir / FASTA_NAME,
        set(outside_length) | set(excluded_records) | set(unpaired_records),
        receipt["E_A"],
        list(dict.fromkeys(reference_controls["sequence"])),
    )
    receipt["complete"] = True
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    logger.info("Excluded {} targets without an accepted shuffle", len(dropped))
    logger.info("Paired {} of {} reference spellings", len(reference_pairs), len(reference_targets))
    logger.info("Wrote {} complete target/control pairs to {}", len(pairs), output_dir)
    return receipt


def write_selected_predictions(source: Path, prediction_paths: list[Path], directory: Path) -> list[Path]:
    """Recover original prediction rows selected by acquisition, spectrum and beam.

    Parameters
    ----------
    source : pathlib.Path
        Pooled candidate CSV of the DDA selection containing raw_name, spec_idx and beam_rank.
    prediction_paths : list[pathlib.Path]
        Original prediction tables, including the exported modified sequences.
    directory : pathlib.Path
        Fresh prediction directory used by forms and peptide projection.

    Returns
    -------
    list[pathlib.Path]
        Per-acquisition prediction tables.
    """
    frame = pd.read_csv(source, keep_default_na=False, na_values=[""])
    originals = {path.stem.removesuffix("_predictions"): path for path in prediction_paths}
    directory.mkdir(parents=True, exist_ok=False)
    paths = []
    keys = ["spec_idx", "beam_rank"]
    for raw_name, group in frame.groupby("raw_name", sort=False):
        original = pd.read_csv(originals[raw_name], keep_default_na=False, na_values=[""])
        selected = original.set_index(keys, drop=False, verify_integrity=True).loc[
            pd.MultiIndex.from_frame(group[keys])
        ]
        selected = selected.reset_index(drop=True).assign(raw_name=raw_name, group=group["group"].to_numpy())
        path = directory / f"{raw_name}_predictions.csv"
        selected.to_csv(path, index=False)
        paths.append(path)
    return paths


def read_library_reference_forms(path: Path) -> pd.DataFrame:
    """Read ``speclib.reference_forms.tsv``, the reference forms in the library with ``in_digest``."""
    return pd.read_csv(
        path, sep="\t", dtype=dict.fromkeys(FORM_COLUMNS, str) | {"in_digest": bool}, keep_default_na=False
    )


def _side_forms(pairs: pd.DataFrame, side: str) -> pd.DataFrame:
    return pairs[[f"{side}_{column}" for column in FORM_COLUMNS]].set_axis(FORM_COLUMNS, axis=1)


def reference_form_hits(
    accepted: pd.DataFrame, pairs: pd.DataFrame, library_forms: pd.DataFrame, min_length: int, max_length: int
) -> tuple[pd.DataFrame, set[str], set[str], list[tuple[str, str]]]:
    """Flag accepted precursors of the reference forms outside the digest and of their controls.

    A sequence can be in the reference digest unmodified and outside it in a predicted form, so
    both sides are matched by peptidoform, the sequence with its UniMod accessions by site. A form
    counts when the library holds it and no I/L spelling of it comes from the reference digestion.

    Parameters
    ----------
    accepted : pandas.DataFrame
        Accepted report rows with ``Modified.Sequence`` and ``Stripped.Sequence``.
    pairs : pandas.DataFrame
        ``reference_form_pairs.tsv`` of the preparation.
    library_forms : pandas.DataFrame
        Output of :func:`read_library_reference_forms`.
    min_length, max_length : int
        Counted peptide-length range.

    Returns
    -------
    tuple
        Hits with ``peptide``, ``is_novel`` (target form) and ``is_entrap`` (control form), then the
        counted target and control sequences and their pairs, I/L-normalized.
    """
    target_keys = library_keys(_side_forms(pairs, "target"))
    control_keys = library_keys(_side_forms(pairs, "control"))
    normalized = library_forms.assign(sequence=library_forms["sequence"].map(normalize_peptide_sequence))
    in_digest = normalized["in_digest"].groupby(library_keys(normalized)).any()
    counted = target_keys.map(in_digest).eq(other=False) & pairs["target_sequence"].str.len().between(
        min_length, max_length
    )
    keys = report_library_keys(accepted["Modified.Sequence"]).str.split("|", n=1)
    keys = keys.str[0].map(normalize_peptide_sequence) + "|" + keys.str[1]
    hits = accepted.assign(
        is_novel=keys.isin(set(target_keys[counted])),
        is_entrap=keys.isin(set(control_keys[counted])),
        peptide=accepted["Stripped.Sequence"].map(normalize_peptide_sequence),
    )
    selected = pairs.loc[counted]
    return (
        hits.loc[hits["is_novel"] | hits["is_entrap"]],
        set(selected["target_sequence"]),
        set(selected["control_sequence"]),
        sorted(set(zip(selected["target_sequence"], selected["control_sequence"], strict=True))),
    )


def summarize_report(  # noqa: PLR0913
    frame: pd.DataFrame,
    receipt: dict,
    policy: DIAReportPolicy,
    max_length: int,
    reference_pairs: pd.DataFrame,
    library_forms: pd.DataFrame,
) -> pd.DataFrame:
    """Apply plasma acceptance and shared FDP estimators to pooled and per-run hits of both panels.

    Parameters
    ----------
    frame : pandas.DataFrame
        Complete DIA-NN report, including Run, Protein.Ids, Stripped.Sequence and Modified.Sequence.
    receipt : dict
        Completed preparation receipt.
    policy : DIAReportPolicy
        Observation-level acceptance policy with a minimum peptide length.
    max_length : int
        Longest counted intact peptide.
    reference_pairs : pandas.DataFrame
        ``reference_form_pairs.tsv`` of the preparation.
    library_forms : pandas.DataFrame
        Reference forms in the library, from :func:`read_library_reference_forms`.

    Returns
    -------
    pandas.DataFrame
        Counted database populations, distinct I/L-normalized discoveries and FDP percentages,
        with ``panel`` ``alphanovo`` or ``reference_forms``. Each peptide is ranked by its lowest
        accepted PEP.
    """
    if not receipt["complete"]:
        raise ValueError("Cannot analyze an incompletely paired panel")
    if policy.min_peptide_length is None:
        raise ValueError("A minimum peptide length is required")
    targets, controls = panel_sides(receipt, policy.min_peptide_length, max_length)
    pairs = panel_pairs(receipt, policy.min_peptide_length, max_length)
    if not targets or not controls:
        raise ValueError("No target/control pairs in the counted length range")
    accepted = filter_accepted_report(frame, policy)
    accepted = accepted.loc[accepted["Stripped.Sequence"].str.len() <= max_length]
    panels = [
        (
            "alphanovo",
            flag_entrapment_hits(
                accepted, accepted["Protein.Ids"], accepted["Stripped.Sequence"], policy.min_peptide_length
            ),
            targets,
            controls,
            pairs,
        ),
        (
            "reference_forms",
            *reference_form_hits(accepted, reference_pairs, library_forms, policy.min_peptide_length, max_length),
        ),
    ]
    runs = sorted(frame["Run"].unique())
    rows = []
    for panel, hits, panel_targets, panel_controls, panel_pairs_ in panels:
        subsets = [("pooled", "", hits), *(("run", run, hits.loc[hits["Run"] == run]) for run in runs)]
        for scope, run, subset in subsets:
            rows.append(
                {
                    "panel": panel,
                    "scope": scope,
                    "Run": run,
                    "counting_unit": "distinct I/L-normalized peptide",
                    "database_targets": len(panel_targets),
                    "database_controls": len(panel_controls),
                    "min_length": policy.min_peptide_length,
                    "max_length": max_length,
                    "q_value_max": policy.q_value_max,
                    "pep_value_max": policy.pep_value_max,
                    **estimate_panel(
                        subset, panel_targets, panel_controls, panel_pairs_, "PEP", higher_is_better=False
                    ),
                }
            )
    return pd.DataFrame(rows)


def prepare(config: dict) -> None:
    """Prepare one accepted control per retained plasma target and record all exclusions.

    Parameters
    ----------
    config : dict
        Resolved plasma configuration; the stage reads its ``shuffled_entrapment`` section.
    """
    settings = config["shuffled_entrapment"]
    prediction_paths = sorted(Path(settings["prediction_dir"]).glob(settings["prediction_pattern"]))
    form_paths = write_selected_predictions(
        Path(settings["selected_predictions_csv"]), prediction_paths, Path(settings["form_prediction_dir"])
    )
    prepare_panel(
        Path(settings["source_fasta"]),
        prediction_paths,
        Path(settings["target_dir"]),
        form_prediction_paths=form_paths,
        reference_forms=Path(settings["reference_forms"]),
        options=ControlPreparationOptions(
            min_length=settings["library_min_length"],
            max_length=settings["library_max_length"],
            mass_equiv_chunk_size=settings["mass_equiv_chunk_size"],
            mass_equiv_batch_workers=settings["mass_equiv_batch_workers"],
            workers=settings["workers"],
        ),
    )


def analyze(settings: dict) -> None:
    """Write pooled and per-run FDP percentages and their counted populations.

    Parameters
    ----------
    settings : dict
        Resolved plasma configuration with the ``shuffled_entrapment`` and ``acceptance_policy`` sections.
    """
    config = settings["shuffled_entrapment"]
    policy = DIAReportPolicy(**settings["acceptance_policy"])
    report_path = Path(config["report"])
    columns = [
        "Run",
        "Protein.Ids",
        "Stripped.Sequence",
        "Modified.Sequence",
        "PEP",
        "Decoy",
        *policy.enabled_thresholds,
    ]
    frame, _ = read_diann_report(report_path, columns)
    receipt = json.loads(Path(config["receipt"]).read_text())
    summary = summarize_report(
        frame,
        receipt,
        policy,
        config["library_max_length"],
        pd.read_csv(receipt["reference_forms"]["pairs_table"], sep="\t", dtype=str, keep_default_na=False),
        read_library_reference_forms(Path(config["library_reference_forms"])),
    )
    output_dir = Path(config["analysis_dir"])
    output_dir.mkdir(parents=True, exist_ok=False)
    configure_logging(output_dir / "analysis.log")
    summary.to_csv(output_dir / "fdp.tsv", sep="\t", index=False)
    logger.info("Wrote FDP summaries to {}\n{}", output_dir, summary.to_string(index=False))


def count_peptidoforms(library: Path, library_forms: pd.DataFrame, chunksize: int = 5_000_000) -> dict:
    """Count the searched library's distinct peptidoforms by origin.

    A peptidoform is one ``ModifiedPeptide`` collapsed over charge. A form whose every ``ProteinID``
    accession is an appended entry (``alphanovo_``) was added by AlphaNovo, one whose every accession
    is a shuffled control (``entrap_``) is a control, and every other form is reference. AlphaNovo
    also added the reference forms outside the reference digestion, so the reference before
    AlphaNovo leaves them out, and both additions are reported as shares of it.

    Parameters
    ----------
    library : pathlib.Path
        DIA-NN TSV library of the expanded search.
    library_forms : pandas.DataFrame
        Reference forms in the library, from :func:`read_library_reference_forms`.
    chunksize : int
        Library rows read at once.

    Returns
    -------
    dict
        Distinct peptidoforms, forms added from appended entries, control forms, reference forms
        outside the digestion, reference forms before AlphaNovo, and the two additions and their
        sum as percentages of the reference before AlphaNovo.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> import pandas as pd
    >>> from experiments.plasma.dia_search.shuffled_entrapment import count_peptidoforms
    >>> library = Path(tempfile.mkdtemp()) / "speclib.tsv"
    >>> _ = library.write_text(
    ...     "ModifiedPeptide\\tProteinID\\n_AAAAK_\\tsp|P1|A\\n_AAAAK_\\tsp|P1|A\\n_SIINFEKL_\\talphanovo_1\\n"
    ...     "_LKEFNIIS_\\tentrap_1\\n_AAAAKL_\\tsp|P1|A\\n"
    ... )
    >>> counts = count_peptidoforms(library, pd.DataFrame({"in_digest": [True, False]}))
    >>> counts["added"], counts["controls"], counts["reference_outside_digest"], counts["reference_before_alphanovo"]
    (1, 1, 1, 1)
    >>> counts["total_percent_of_reference"]
    200.0
    """
    forms: dict[str, str] = {}
    columns = ["ModifiedPeptide", "ProteinID"]
    for chunk in pd.read_csv(library, sep="\t", usecols=columns, dtype=str, chunksize=chunksize):
        for modified, proteins in chunk.drop_duplicates("ModifiedPeptide").itertuples(index=False):
            forms.setdefault(modified, proteins)
        logger.info("{} distinct peptidoforms so far", len(forms))
    accessions = [proteins.split(";") for proteins in forms.values()]
    added = sum(all("alphanovo_" in accession for accession in ids) for ids in accessions)
    controls = sum(all("entrap_" in accession for accession in ids) for ids in accessions)
    outside = int((~library_forms["in_digest"]).sum())
    reference = len(forms) - added - controls - outside
    return {
        "peptidoforms": len(forms),
        "added": added,
        "controls": controls,
        "reference_outside_digest": outside,
        "reference_before_alphanovo": reference,
        "added_percent_of_reference": 100 * added / reference,
        "reference_outside_digest_percent_of_reference": 100 * outside / reference,
        "total_percent_of_reference": 100 * (added + outside) / reference,
    }


@app.command("prepare")
def prepare_command(config_path: Path = typer.Option(..., exists=True, dir_okay=False)) -> None:
    """Prepare the shuffled controls from a plasma configuration file."""
    prepare(load_config(config_path))


@app.command("analyze")
def analyze_command(config_path: Path = typer.Option(..., exists=True, dir_okay=False)) -> None:
    """Summarize the entrapment search from a plasma configuration file."""
    analyze(load_config(config_path))


@app.command("peptidoforms")
def peptidoforms_command(
    config_path: Path = typer.Option(..., exists=True, dir_okay=False),
    output: Path = typer.Option(..., help="JSON file for the counts"),
) -> None:
    """Count the expanded library's peptidoforms by origin from a plasma configuration file."""
    settings = load_config(config_path)
    configure_logging(output.with_suffix(".log"))
    library = Path(settings["paths"]["spectral_library"])
    library_forms = read_library_reference_forms(Path(settings["shuffled_entrapment"]["library_reference_forms"]))
    counts = {"library": str(library), **count_peptidoforms(library, library_forms)}
    output.write_text(json.dumps(counts, indent=2) + "\n")
    logger.info("{}", counts)


if __name__ == "__main__":
    app()
