"""PTM-aware, same-spectrum Novor scoring on frozen HLA reference cohorts."""

import ast
import math
from pathlib import Path

import pandas as pd

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.metrics import mass_aa_match_count
from experiments.immunopeptidomics.shared import denovo_spectra as ds
from experiments.immunopeptidomics.shared import input_evidence as ie
from experiments.immunopeptidomics.shared.deleak import BENCHMARKS
from experiments.immunopeptidomics.shared.external_to_predictions import resolved_backbone
from external_model_evals.alphanovo import load_alphabet_contract, parse_alphanovo_prediction
from external_model_evals.peptide import (
    UNRESOLVED_MODIFICATION,
    _canonicalize_reference_row,
    evaluation_alphabet,
    parse_prediction,
)

_KEYS = ["rawbase", "scan"]
METRIC_ENDPOINT = "ptm_aware_novor"


def _unique_keys(frame: pd.DataFrame, context: str) -> None:
    keys = ie.spectrum_keys(frame)
    if len(keys) != len(frame):
        raise ValueError(f"{context} repeats spectrum keys")
    frame["scan"] = pd.to_numeric(frame["scan"], errors="raise").astype("int64")


def _source_text(values: list, path: Path, column: str) -> list[str]:
    result = []
    for value in values:
        text = value.decode() if isinstance(value, bytes) else value
        if not isinstance(text, str):
            raise TypeError(f"{path}: missing or non-string reference {column}")
        result.append(text)
    return result


def _encoded_masses(fields: list[tuple[str, str, str]], *, reference: bool) -> list[list[float]]:
    alphabet = evaluation_alphabet([mods for _sequence, mods, _sites in fields])
    rows = []
    for sequence, mods, sites in fields:
        masses = alphabet.get_residue_masses(alphabet.encode(sequence, mods, sites))
        if reference and (not masses or not all(math.isfinite(mass) for mass in masses)):
            raise ValueError(f"reference chemistry is not completely resolved: {(sequence, mods, sites)!r}")
        rows.append(masses)
    return rows


def _reference_frame(gt: str, cohort_path: str) -> pd.DataFrame:
    labels = ie.cohort_labels(gt, cohort_path)
    _unique_keys(labels, "curated reference labels")
    return _encode_reference(labels, Path(gt))


def _encode_reference(labels: pd.DataFrame, path: Path) -> pd.DataFrame:
    required = {"sequence", "mods", "mod_sites"}
    if not required <= set(labels):
        raise ValueError(f"{path} lacks reference chemistry columns {sorted(required - set(labels))}")
    for column in required:
        labels[column] = pd.Series(
            _source_text(labels[column].tolist(), path, column), index=labels.index, dtype=object
        )
    if not labels["sequence"].eq(labels["peptide_unmod"].str.upper()).all():
        raise ValueError("reference chemistry sequences disagree with frozen ground-truth backbones")
    lengths = labels["sequence"].str.len()
    if "nAA" in labels and not pd.to_numeric(labels["nAA"], errors="raise").eq(lengths).all():
        raise ValueError("reference lengths disagree with peptide sequences")
    labels["nAA"] = lengths
    fields = [
        (sequence, *_canonicalize_reference_row(sequence, mods, sites))
        for sequence, mods, sites in labels[["sequence", "mods", "mod_sites"]].itertuples(index=False, name=None)
    ]
    labels["_masses_gt"] = _encoded_masses(fields, reference=True)
    labels["pep_gt"] = labels["sequence"].str.replace("I", "L", regex=False)
    if "allele" not in labels:
        labels["allele"] = labels["sample"].astype(str) if "sample" in labels else "all"
    if "score" in labels:
        labels = labels.rename(columns={"score": "reference_score"})
    return labels


def _native_prediction(value: object, alphabet: Alphabet) -> tuple[list[float], bool, bool, str]:
    if value is None or (isinstance(value, str) and not value.strip()):
        return [], False, False, ""
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError) as error:
            raise ValueError(f"malformed AlphaNovo token IDs: {value!r}") from error
    if not isinstance(value, (list, tuple)):
        raise TypeError("AlphaNovo predictions require a list or tuple of saved token IDs")
    sequence, annotations, _sites = parse_alphanovo_prediction(value, alphabet)
    emitted = bool(sequence or annotations)
    valid = resolved_backbone(sequence, annotations)
    # The native parser ends emission at the first EOS; resolve masses only for that prefix.
    end = value.index(alphabet.eos_idx) if alphabet.eos_idx in value else len(value)
    # Primary native benchmark remapping treats MASK as an unknown residue, not framing.
    tokens = [alphabet.unk_idx if alphabet.idx_to_tok[token] == "<mask>" else token for token in value[:end]]
    return alphabet.get_residue_masses(tokens), emitted, valid, sequence.replace("I", "L") if valid else ""


def _external_predictions(values: pd.Series) -> tuple[list[list[float]], list[bool], list[bool], list[str]]:
    fields, emitted, valid, backbones = [], [], [], []
    for value in values:
        raw = "" if value is None or pd.isna(value) else str(value).strip()
        emitted.append(bool(raw))
        try:
            sequence, annotations, sites = parse_prediction(raw)
        except (ValueError, KeyError):
            sequence, annotations, sites = "", [UNRESOLVED_MODIFICATION], [0]
        valid.append(resolved_backbone(sequence, annotations))
        backbones.append(sequence.replace("I", "L") if valid[-1] else "")
        fields.append((sequence, ";".join(annotations), ";".join(map(str, sites))))
    return _encoded_masses(fields, reference=False), emitted, valid, backbones


def _prediction_frame(
    pred_dir: str, contract: str | Path | None, runs: set[str], reference_keys: pd.MultiIndex
) -> pd.DataFrame:
    files = sorted(str(path) for path in Path(pred_dir).glob("*_predictions.csv"))
    observed = {Path(path).name.removesuffix("_predictions.csv") for path in files}
    if observed != runs:
        raise ValueError(
            f"prediction run set differs from configured cohort: missing={sorted(runs - observed)}, extra={sorted(observed - runs)}"
        )
    predictions = ds._read_prediction_csvs(files).rename(columns={"spec_idx": "scan"})
    if "beam_rank" in predictions:
        predictions = predictions[pd.to_numeric(predictions["beam_rank"], errors="coerce").eq(0)].copy()
    _unique_keys(predictions, f"{pred_dir} top-beam predictions")
    predictions = predictions.loc[pd.MultiIndex.from_frame(predictions[_KEYS]).isin(reference_keys)].copy()
    native_columns = [column for column in ("peptide_prediction", "predicted_0") if column in predictions]
    if contract is not None:
        if not native_columns:
            raise ValueError("AlphaNovo prediction table requires saved native token IDs")
        alphabet = load_alphabet_contract(Path(contract))
        parsed = [_native_prediction(value, alphabet) for value in predictions[native_columns[0]]]
        masses = [row[0] for row in parsed]
        emitted = [row[1] for row in parsed]
        valid = [row[2] for row in parsed]
        backbones = [row[3] for row in parsed]
    else:
        if native_columns or "prediction_raw" not in predictions:
            raise ValueError("external predictions require adapted prediction_raw, never lossy display strings")
        masses, emitted, valid, backbones = _external_predictions(predictions["prediction_raw"])
    for column, flags in (("prediction_emitted", emitted), ("prediction_valid", valid)):
        if column in predictions:
            declared = predictions[column].astype(str).str.strip().str.lower()
            if not declared.isin(["true", "false"]).all() or not declared.eq("true").eq(flags).all():
                raise ValueError(f"{column} disagrees with parsed prediction content; regenerate adapter output")
    predictions["_masses_pred"], predictions["emitted"] = masses, emitted
    predictions["valid"], predictions["pep_pred"] = valid, backbones
    predictions["score"] = pd.to_numeric(predictions["score"], errors="coerce")
    return predictions[[*_KEYS, "_masses_pred", "emitted", "valid", "pep_pred", "score"]]


def _score_frame(labels: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    frame = labels.merge(predictions, on=_KEYS, how="left", validate="one_to_one")
    frame["emitted"] = frame["emitted"].eq(other=True)
    frame["valid"] = frame["valid"].eq(other=True)
    frame["pep_pred"] = frame["pep_pred"].fillna("")
    frame["mass_valid"] = pd.Series(
        [
            bool(emitted and prediction and all(math.isfinite(mass) for mass in prediction))
            for prediction, emitted in frame[["_masses_pred", "emitted"]].itertuples(index=False, name=None)
        ],
        index=frame.index,
        dtype=bool,
    )
    target_counts, prediction_counts, matches, peptide_matches = [], [], [], []
    for target, prediction, emitted in frame[["_masses_gt", "_masses_pred", "emitted"]].itertuples(
        index=False, name=None
    ):
        n_target = len(target)
        n_prediction = len(prediction) if emitted else 0
        n_match = mass_aa_match_count(target, prediction) if emitted else 0
        target_counts.append(n_target)
        prediction_counts.append(n_prediction)
        matches.append(n_match)
        peptide_matches.append(bool(emitted and n_target == n_prediction == n_match))
    frame["n_targ_aa"], frame["n_pred_aa"], frame["n_match_aa"] = target_counts, prediction_counts, matches
    frame["novor_match"] = pd.Series(peptide_matches, index=frame.index, dtype=bool)
    return frame.drop(columns=["_masses_gt", "_masses_pred"])


def score_predictions(
    pred_dir: str, gt: str, cohort_path: str, *, alphabet_contract: str | Path | None = None
) -> pd.DataFrame:
    """Score every frozen reference PSM using PTM-aware Novor mass alignment.

    Parameters
    ----------
    pred_dir : str
        Directory of native or adapted per-run prediction CSVs.
    gt : str
        Curated reference parquet with sequence, mods and mod_sites.
    cohort_path : str
        Frozen cohort manifest defining the denominator independently of predictions.
    alphabet_contract : str or pathlib.Path, optional
        Saved native vocabulary; required for native token IDs.

    Returns
    -------
    pandas.DataFrame
        Reference metadata and same-spectrum Novor matches, AA counts, confidence,
        and emission flags. Missing predictions remain recall misses. ``valid`` and
        ``pep_pred`` describe resolved backbones; ``mass_valid`` identifies finite
        scoreable chemistry. Correctness uses PTM-aware mass matching.
    """
    labels = _reference_frame(gt, cohort_path)
    predictions = _prediction_frame(
        pred_dir, alphabet_contract, set(ie.load_cohort(cohort_path)["runs"]), pd.MultiIndex.from_frame(labels[_KEYS])
    )
    return _score_frame(labels, predictions)


def load_scored_frames(benchmark_key: str, gt: str, models: list[str]) -> dict[str, pd.DataFrame]:
    """Score registered models while encoding reference chemistry only once.

    Parameters
    ----------
    benchmark_key : str
        Registered benchmark key.
    gt : str
        Complete or source-managed heldout reference.
    models : list[str]
        Registered model keys, including their saved native alphabets.

    Returns
    -------
    dict[str, pandas.DataFrame]
        One full frozen-cohort scored frame per model.
    """
    bench = BENCHMARKS[benchmark_key]
    labels = _reference_frame(gt, bench.cohort_path)
    runs = set(ie.load_cohort(bench.cohort_path)["runs"])
    reference_keys = pd.MultiIndex.from_frame(labels[_KEYS])
    return {
        model: _score_frame(
            labels, _prediction_frame(bench.pred_dirs[model], bench.alphabet_contract(model), runs, reference_keys)
        )
        for model in models
    }


def summarize(frame: pd.DataFrame) -> dict:
    """Aggregate peptide counts and micro-averaged Novor amino-acid counts.

    Parameters
    ----------
    frame : pandas.DataFrame
        Full cohort or a reference-defined subset returned by ``score_predictions``.

    Returns
    -------
    dict
        Counts, peptide/AA recall and precision, and the PTM-aware endpoint marker.
        A nonempty reference with no emissions has precision one; empty references
        have undefined rates. Invalid mass emissions remain precision errors;
        unresolved descriptive backbones are counted separately.
    """
    labeled = len(frame)
    emitted = int(frame["emitted"].sum())
    matched = int(frame["novor_match"].sum())
    n_target = int(frame["n_targ_aa"].sum())
    n_prediction = int(frame["n_pred_aa"].sum())
    n_match = int(frame["n_match_aa"].sum())
    unranked = int((frame["emitted"] & frame["score"].isna()).sum())
    return {
        "n_labeled": labeled,
        "n_predicted": emitted,
        "n_matched": matched,
        "n_invalid_emitted": int((frame["emitted"] & ~frame["mass_valid"]).sum()),
        "n_unresolved_backbone_emitted": int((frame["emitted"] & ~frame["valid"]).sum()),
        "n_abstained": labeled - emitted,
        "n_unranked_emitted": unranked,
        "n_targ_aa": n_target,
        "n_pred_aa": n_prediction,
        "n_match_aa": n_match,
        "coverage": emitted / labeled if labeled else math.nan,
        "peptide_recall": matched / labeled if labeled else math.nan,
        "peptide_precision": (matched / emitted if emitted else 1.0) if labeled else math.nan,
        "aa_recall": n_match / n_target if n_target else math.nan,
        "aa_precision": (n_match / n_prediction if n_prediction else 1.0) if labeled else math.nan,
        "confidence_curve_status": "missing_confidence" if unranked else ("ok" if emitted else "no_emissions"),
        "metric_endpoint": METRIC_ENDPOINT,
    }


def per_length(frame: pd.DataFrame, lengths: list[int]) -> pd.DataFrame:
    """Summarize accuracy for each requested reference peptide length.

    Parameters
    ----------
    frame : pandas.DataFrame
        Scored reference PSMs.
    lengths : list[int]
        Requested reference lengths, in plotting order.

    Returns
    -------
    pandas.DataFrame
        ``nAA``, ``n_labeled``, ``n_predicted``, ``recall``, ``precision`` and
        ``metric_endpoint``. Rates follow ``summarize``, including empty bins.
    """
    rows = []
    for length in lengths:
        summary = summarize(frame.loc[frame["nAA"].eq(length)])
        rows.append(
            {
                "nAA": length,
                "n_labeled": summary["n_labeled"],
                "n_predicted": summary["n_predicted"],
                "recall": summary["peptide_recall"],
                "precision": summary["peptide_precision"],
                "metric_endpoint": METRIC_ENDPOINT,
            }
        )
    return pd.DataFrame(rows, columns=["nAA", "n_labeled", "n_predicted", "recall", "precision", "metric_endpoint"])
