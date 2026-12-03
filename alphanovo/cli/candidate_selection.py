"""Select de novo predictions by their calibrated scores, pooled or by group, and optionally extend a FASTA.

The calibrated score is the confidence head's probability that a prediction is right, so 1 - score is its
predicted error. The cutoff of a population accepts its predictions from the highest calibrated score down while
their mean predicted error stays at or below ``predicted_error``. Labels from a reference-only search do not set
the cutoff. They remove accepted predictions that contradict them and give the reported agreement.
"""

import re
from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from alphabase.psm_reader.msfragger_reader import MSFraggerModificationTranslator
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from alphanovo.cli.dda_search import DDASearchStep, find_psm_reports, run_dda_search
from alphanovo.cli.extend_fasta import FilterOptions, extend_fasta
from alphanovo.cli.search import submit_stages
from alphanovo.constants import MODIFICATION_NAMES
from alphanovo.constants.search import APPENDED_PREFIX
from alphanovo.entrapment.accepted_psms import iter_accepted_psms
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data import (
    PREDICTION_COLUMN_BAGS,
    PREDICTION_COLUMN_CALIBRATED_SCORE,
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    PREDICTION_COLUMN_UNCALIBRATED_SCORE,
    canonicalize_predictions,
)
from alphanovo.utils.data_tensors import coerce_token_sequences
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants
from alphanovo.utils.metrics import MassRecallAtFDR
from alphanovo.utils.peptides import normalize_peptide_sequence

PRECURSOR_MZ_TOLERANCE = 0.01
BAG_PATTERN = re.compile(r"\[([A-Z]+)\]|[A-Z]")
PREDICTION_COLUMNS = [
    "spec_idx",
    PREDICTION_COLUMN_UNCALIBRATED_SCORE,
    PREDICTION_COLUMN_CALIBRATED_SCORE,
    "beam_rank",
    "prec_mz",
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    PREDICTION_COLUMN_BAGS,
]


class Filtering(StrEnum):
    """Threshold applied to each prediction: the pooled one or that of its group."""

    POOLED = "pooled"
    GROUP = "group"


def translate_modifications(assigned: pd.Series) -> pd.DataFrame:
    """Translate each distinct MSFragger modification string once into repository names and sites.

    Parameters
    ----------
    assigned : pandas.Series
        FragPipe ``Assigned Modifications`` strings.

    Returns
    -------
    pandas.DataFrame
        One row per distinct string with ``Assigned Modifications``, ``mods`` and ``mod_sites``,
        the modifications ordered by site.

    Raises
    ------
    ValueError
        If a string places several modifications on one residue.
    """
    translator = MSFraggerModificationTranslator(
        mass_mapped_mods=list(MODIFICATION_NAMES), mod_mass_tol=0.0001, rev_mod_mapping={}
    )
    modifications = translator.translate(pd.DataFrame({"_tmp_mods": assigned.unique()}))
    ordered = []
    for assignment, mods, mod_sites in modifications[["_tmp_mods", "mods", "mod_sites"]].itertuples(index=False):
        pairs = sorted(zip(map(int, mod_sites.split(";")), mods.split(";"), strict=True)) if mod_sites else []
        if len({site for site, _ in pairs}) != len(pairs):
            raise ValueError(f"Several modifications on one residue are not supported: {assignment}")
        names = ";".join(mod for _, mod in pairs)
        ordered.append((names, ";".join(str(site) for site, _ in pairs)))
    modifications[["mods", "mod_sites"]] = pd.DataFrame(
        ordered, index=modifications.index, columns=["mods", "mod_sites"]
    )
    return modifications.rename(columns={"_tmp_mods": "Assigned Modifications"})


def _read_labels(reports: Iterable[str | Path], alphabet: Alphabet) -> pd.DataFrame:
    """Read accepted reference labels with the shared PSM acceptance rule.

    Retain actual scan numbers and acquisition names containing dots. Reject labels on appended
    entries, unsupported tokens and conflicting labels for one scan.
    """
    columns = ["Spectrum", "Peptide", "Assigned Modifications", "Observed M/Z"]
    rows = []
    for match, targets in iter_accepted_psms(reports, columns):
        appended = [protein for protein in targets if protein.startswith(APPENDED_PREFIX)]
        if appended:
            raise ValueError(
                f"Labels must come from a reference-only search: {match['Spectrum']} maps to {appended[0]}"
            )
        rows.append([match[column] for column in columns])
    labels = pd.DataFrame(rows, columns=columns)
    labels = labels.merge(translate_modifications(labels["Assigned Modifications"]), on="Assigned Modifications")

    peptidoform_columns = ["Peptide", "mods", "mod_sites"]
    encoded = {}
    for peptidoform in labels[peptidoform_columns].drop_duplicates().itertuples(index=False, name=None):
        target = alphabet.encode(*peptidoform)
        encoded[peptidoform] = tuple(target)
    labels["target"] = [encoded[key] for key in labels[peptidoform_columns].itertuples(index=False, name=None)]

    spectrum = labels.Spectrum.str.rsplit(".", n=3)
    labels["raw_name"] = spectrum.str[0]
    labels["spec_idx"] = spectrum.str[1].astype(int)
    labels["observed_mz"] = labels["Observed M/Z"].astype(float)
    labels["label_sequence"] = labels.Peptide.map(normalize_peptide_sequence)
    labels = labels[["raw_name", "spec_idx", "target", "label_sequence", "observed_mz"]].drop_duplicates(
        ["raw_name", "spec_idx", "target"]
    )
    conflicts = labels[labels.duplicated(["raw_name", "spec_idx"], keep=False)]
    if len(conflicts):
        scans = sorted(set(zip(conflicts.raw_name, conflicts.spec_idx, strict=True)))
        raise ValueError(f"Conflicting labels for {len(scans)} scans, for example {scans[:5]}")
    return labels


def _read_predictions(acquisitions: DictConfig) -> pd.DataFrame:
    """Read each acquisition's CSV and keep its top prediction per scan, which must have a calibrated score."""
    frames = []
    for raw_name, path in acquisitions.items():
        predictions = canonicalize_predictions(pd.read_csv(path, usecols=PREDICTION_COLUMNS, engine="pyarrow"))
        missing = predictions[PREDICTION_COLUMN_CALIBRATED_SCORE].isna()
        if missing.any():
            raise ValueError(
                f"{int(missing.sum())} top predictions in {path} have no {PREDICTION_COLUMN_CALIBRATED_SCORE}"
            )
        frames.append(predictions.assign(raw_name=raw_name))
    return pd.concat(frames, ignore_index=True)


def _encode_predictions(sequences: pd.Series, alphabet: Alphabet) -> list[list[int]]:
    """Encode detokenized predictions with the current alphabet.

    Token IDs stored at inference follow the alphabet of that time, so the token names are read instead.
    """
    token_pattern = re.compile("|".join(map(re.escape, sorted(alphabet.tok_to_idx, key=len, reverse=True))))
    encoded = {}
    for sequence in sequences.unique():
        tokens = token_pattern.findall(sequence)
        if sum(map(len, tokens)) != len(sequence):
            raise ValueError(f"Prediction contains tokens outside the alphabet: {sequence}")
        encoded[sequence] = [alphabet.tok_to_idx[token] for token in tokens]
    return [encoded[sequence] for sequence in sequences]


def _sort_bag_tokens(
    label: list[int], prediction: list[int], sequence_with_bags: str, alphabet: Alphabet
) -> tuple[list[int], list[int]]:
    """Order label and prediction tokens by mass inside each anchor bag of the prediction.

    Residue order inside a bag is unresolved, so it is not compared with the label. Bags are placed
    on the residues between the terminal modification tokens of each sequence. Tokens stay as they
    are when the bag string does not cover those residues.
    """
    lengths = [len(bag) or 1 for bag in BAG_PATTERN.findall(sequence_with_bags)]
    n_terminal = set(alphabet.possible_n_term_mod_tokens.tolist())
    c_terminal = set(alphabet.possible_c_term_mod_tokens.tolist())
    ordered = []
    for tokens in (list(label), list(prediction)):
        start = sum(token in n_terminal for token in tokens)
        if len(tokens) - start - sum(token in c_terminal for token in tokens) != sum(lengths):
            return label, prediction
        for length in lengths:
            if length > 1:
                tokens[start : start + length] = sorted(
                    tokens[start : start + length], key=alphabet.idx_to_mass.__getitem__
                )
            start += length
        ordered.append(tokens)
    return ordered[0], ordered[1]


def _join_labels(predictions: pd.DataFrame, labels: pd.DataFrame, acquisitions: Iterable[str]) -> pd.DataFrame:
    """Attach labels to predictions and require every acquisition to have labels with matching precursors."""
    missing = sorted(set(acquisitions) - set(labels.raw_name))
    if missing:
        raise ValueError(f"No accepted labels for configured acquisitions: {missing}")
    predictions = predictions.merge(labels, on=["raw_name", "spec_idx"], how="left")
    offset = (predictions.prec_mz - predictions.observed_mz).abs() > PRECURSOR_MZ_TOLERANCE
    if offset.any():
        first = predictions[offset].iloc[0]
        raise ValueError(
            f"{int(offset.sum())} labelled scans differ from their prediction precursor by more than "
            f"{PRECURSOR_MZ_TOLERANCE} m/z, for example {first.raw_name} scan {first.spec_idx}"
        )
    return predictions.drop(columns="observed_mz")


def _isobaric_agreement(predictions: pd.DataFrame, max_substitutions: int) -> np.ndarray:
    """Compare unmodified sequences as candidates are screened against a reference.

    A prediction agrees when it reaches its label through the isobaric substitutions of the swap
    table, with I and L treated as equivalent.
    """
    swap_table = build_swap_table()
    pairs = list(
        zip(
            predictions[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED].map(normalize_peptide_sequence),
            predictions.label_sequence,
            strict=True,
        )
    )
    agreement = {
        (prediction, label): label in generate_variants(prediction, swap_table, max_substitutions)
        for prediction, label in set(pairs)
    }
    return np.array([agreement[pair] for pair in pairs], dtype=bool)


def _calibrated_score_cutoff(scores: np.ndarray, predicted_error: float) -> float:
    """Lowest calibrated score of the predictions accepted from the highest score down while their mean
    predicted error, 1 - score, stays at or below ``predicted_error``; infinite when none qualifies."""
    ordered = np.sort(scores)[::-1]
    mean_error = np.cumsum(1.0 - ordered) / np.arange(1, len(ordered) + 1)
    within = np.flatnonzero(mean_error <= predicted_error)
    return float(ordered[within[-1]]) if len(within) else float("inf")


def _select_thresholds(
    predictions: pd.DataFrame,
    metric: MassRecallAtFDR,
    groups: DictConfig,
    predicted_error: float,
    max_substitutions: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Match labelled spectra once, then calculate pooled and group cutoffs and counts."""
    scores = predictions[PREDICTION_COLUMN_CALIBRATED_SCORE].to_numpy()
    labelled = predictions.target.notna().to_numpy()
    matches = np.zeros(len(predictions), dtype=bool)
    if labelled.any():
        targets = predictions.target[labelled].tolist()
        encoded = _encode_predictions(predictions[PREDICTION_COLUMN_PEPTIDE_MODIFIED][labelled], metric.alphabet)
        bags = predictions[PREDICTION_COLUMN_BAGS][labelled]
        for index in np.flatnonzero(bags.str.contains("[", regex=False, na=False)):
            targets[index], encoded[index] = _sort_bag_tokens(
                targets[index], encoded[index], bags.iloc[index], metric.alphabet
            )
        matches[labelled] = metric.get_peptide_matches(coerce_token_sequences(targets), coerce_token_sequences(encoded))
        if max_substitutions:
            disagreeing = labelled & ~matches
            matches[disagreeing] = _isobaric_agreement(predictions[disagreeing], max_substitutions)
    group_indices = predictions.groupby("group", sort=False).indices
    rows = []
    for group in ["pooled", *groups]:
        indices = slice(None) if group == "pooled" else group_indices[group]
        group_scores = scores[indices]
        group_matches = matches[indices]
        group_labelled = labelled[indices]
        threshold = _calibrated_score_cutoff(group_scores, predicted_error)
        accepted_labelled = (group_scores >= threshold) & group_labelled
        rows.append(
            {
                "group": group,
                "threshold": threshold,
                "total": len(group_scores),
                "labelled": int(group_labelled.sum()),
                "accepted": int(((group_scores >= threshold) & ~(group_labelled & ~group_matches)).sum()),
                "accepted_labelled": int(accepted_labelled.sum()),
                "agreement": group_matches[accepted_labelled].mean() if accepted_labelled.any() else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("group"), matches


def _validate_config(config: DictConfig) -> None:
    """Reject inconsistent settings before any search is submitted."""
    members = [name for acquisitions in config.groups.values() for name in acquisitions]
    if config.groups and (len(members) != len(set(members)) or set(members) != set(config.acquisitions)):
        raise ValueError("Groups must partition the configured acquisitions exactly once")
    if "pooled" in config.groups:
        raise ValueError("Group name 'pooled' is reserved for the combined calculation")
    if Filtering(config.filtering) is Filtering.GROUP and not config.groups:
        raise ValueError("Group filtering requires configured groups")
    if config.search is not None:
        if "psm_reports" in config:
            raise ValueError("Reports come from the configured search; remove psm_reports")
        if Path(config.search.paths.output_dir).resolve() == Path(config.paths.output_dir).resolve():
            raise ValueError("The search and candidate selection output directories must differ")


def _label_reports(config: DictConfig) -> Iterable[str | Path]:
    """Return the configured reports, or run the configured search and return its reports."""
    if config.search is None:
        return config.psm_reports
    scratch_root = config.search.paths.scratch_root
    run_dda_search(config.search, scratch_root=None if scratch_root is None else Path(scratch_root))
    return find_psm_reports(Path(config.search.paths.output_dir))


def _run_candidate_selection(config: DictConfig) -> None:
    """Run the configured search, select calibrated score cutoffs and optionally extend the FASTA."""
    output = Path(config.paths.output_dir)
    configure_logging(output / "candidate_selection.log")
    alphabet = Alphabet()
    metric = MassRecallAtFDR(alphabet)
    predictions = _read_predictions(config.acquisitions)
    labels = _read_labels(_label_reports(config), alphabet)
    predictions = _join_labels(predictions, labels, config.acquisitions)
    group_names = {name: group for group, acquisitions in config.groups.items() for name in acquisitions}
    predictions["group"] = predictions.raw_name.map(group_names)
    summary, matches = _select_thresholds(
        predictions, metric, config.groups, config.predicted_error, config.mass_equiv_max_substitutions
    )
    thresholds = (
        predictions.group.map(summary.threshold)
        if Filtering(config.filtering) is Filtering.GROUP
        else summary.threshold["pooled"]
    )
    contradicted = predictions.target.notna().to_numpy() & ~matches
    accepted = predictions[(predictions[PREDICTION_COLUMN_CALIBRATED_SCORE] >= thresholds) & ~contradicted].drop(
        columns=["target", "label_sequence"]
    )
    accepted.to_csv(output / "accepted_predictions.csv", index=False)
    summary.to_csv(output / "thresholds.csv")
    OmegaConf.save(config, output / "candidate_selection.yaml", resolve=True)
    logger.info("{}\nAccepted {} predictions using {} thresholds", summary.to_string(), len(accepted), config.filtering)
    if "extend_fasta" in config:
        extension = config.extend_fasta
        result = extend_fasta(
            [str(output / "accepted_predictions.csv")],
            [Path(path) for path in extension.reference_fastas],
            output / "extended.fasta",
            FilterOptions(**extension.options),
            workers=extension.workers,
        )
        logger.info("Appended {} peptides to {}", result.stats.appended, output / "extended.fasta")


def run(config: DictConfig | dict) -> None:
    """Run candidate selection and optional FASTA extension.

    Parameters
    ----------
    config : omegaconf.DictConfig or dict
        Acquisitions, PSM reports or search, groups, ``predicted_error`` and output directory.
    """
    defaults = {
        "predicted_error": 0.05,
        "filtering": Filtering.POOLED.value,
        "groups": {},
        "search": None,
        "mass_equiv_max_substitutions": 0,
    }
    configuration = OmegaConf.merge(defaults, config)
    if configuration.search is not None:
        configuration.search = OmegaConf.to_container(OmegaConf.load(configuration.search), resolve=True)
    _validate_config(configuration)
    if configuration.search is None:
        _run_candidate_selection(configuration)
    else:
        configuration.workflow = configuration.search.workflow
        submit_stages(
            configuration,
            (DDASearchStep.SEARCH,),
            {"search": (_run_candidate_selection, ())},
            "candidate_selection_jobs.json",
        )


def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    """Run candidate selection on the settings of a YAML file; see :func:`run`."""
    run(OmegaConf.load(config))


if __name__ == "__main__":
    typer.run(main)
