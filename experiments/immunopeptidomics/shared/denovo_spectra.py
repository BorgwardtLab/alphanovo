"""Backbone tables for HLA motif, binding and novelty analyses.

Sequencing accuracy is scored by ``shared.novor`` against reference chemistry;
the normalized backbones here cannot certify a correct spectrum assignment.
"""

import concurrent.futures
import glob
import hashlib
import os
import tempfile
from pathlib import Path

import pandas as pd
from loguru import logger

from alphanovo.tokenizers import Alphabet
from experiments.immunopeptidomics.shared.external_to_predictions import (
    normalize_alphanovo_prediction,
    normalize_prediction,
)
from external_model_evals.alphanovo import load_alphabet_contract

# A decoder can emit its special tokens inside the peptide string (``AAAA<MASK>``, ``<UNK>GHVVLK``). Those
# are not sequences: they must never be counted as a peptide the model found, and no predictor can score
# them. ``I`` is allowed because ground-truth peptides are kept raw while de novo output is I/L-merged.
AA_ONLY = r"^[ACDEFGHIKLMNPQRSTVWY]+$"

# Cache normalized backbones for motif and binder analyses. The key records input
# paths and schema, so refresh=True is required after replacing predictions.
CACHE_ROOT = Path(
    os.environ.get("DENOVO_SPECTRA_CACHE", "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/cache/top_beam")
)
CACHE_SCHEMA_VERSION = 1

# The cold read is filesystem-latency bound, not CPU bound, so worker threads overlap rather than contend.
READ_WORKERS = 8

# The benchmark tree is group-shared and its prediction files are 0664. tempfile.mkstemp creates 0600,
# so without this a cache entry would be readable only by whoever rendered first -- and because the
# lookup tests existence before reading, the next person would hit PermissionError rather than a miss.
CACHE_MODE = 0o664


def load_labels(gt_parquet: str) -> pd.DataFrame:
    """One row per labelled spectrum.

    Parameters
    ----------
    gt_parquet : str
        Ground-truth parquet with ``rawbase``, ``scan``, ``peptide_unmod``, ``sample``.

    Returns
    -------
    pd.DataFrame
        Columns ``rawbase``, ``scan``, ``sample``, ``peptide_unmod`` (raw GT sequence, needed to join
        binding-predictor tables), ``pep_gt`` (I/L-merged, for grouping) and ``nAA``.
    """
    gt = pd.read_parquet(gt_parquet)
    gt["pep_gt"] = gt["peptide_unmod"].fillna("").astype(str).str.upper().str.replace("I", "L", regex=False)
    lab = gt.drop_duplicates(["rawbase", "scan"])[["rawbase", "scan", "sample", "peptide_unmod", "pep_gt"]].copy()
    lab["nAA"] = lab["pep_gt"].str.len()
    return lab


def has_predictions(pred_dir: str) -> bool:
    """Whether ``pred_dir`` holds any prediction CSVs for :func:`load_top_beam` to read.

    Staging creates a model's output directory before its inference job writes into it, so the directory
    existing is not evidence that the model has run: a mid-flight model must be skipped, not loaded.
    """
    return bool(glob.glob(os.path.join(pred_dir, "*_predictions.csv")))


def _read_prediction_csvs(files: list[str]) -> pd.DataFrame:
    """Concatenate prediction CSVs, tagging each row with the raw file it came from."""

    def one(f: str) -> pd.DataFrame:
        d = pd.read_csv(f, keep_default_na=False)
        d["rawbase"] = os.path.basename(f)[: -len("_predictions.csv")]
        return d

    with concurrent.futures.ThreadPoolExecutor(max_workers=READ_WORKERS) as pool:
        frames = list(pool.map(one, files))
    return pd.concat(frames, ignore_index=True)


def _normalise_top_beam(preds: pd.DataFrame, *, alphabet: Alphabet | None = None) -> pd.DataFrame:
    """Normalize native or adapter CSVs to the shared unmodified-backbone endpoint.

    Native AlphaNovo IDs require the saved alphabet; detokenized columns are never
    authoritative. External adapters supply preprocessed generic ``prediction_raw``.
    """
    preds = preds.rename(columns={"spec_idx": "scan"}).copy()
    if "beam_rank" in preds:
        preds = preds[pd.to_numeric(preds["beam_rank"], errors="coerce") == 0].copy()
    native_columns = [column for column in ("peptide_prediction", "predicted_0") if column in preds]
    if alphabet is not None:
        if not native_columns:
            raise ValueError("AlphaNovo prediction table requires saved native token IDs")
        parsed_values = [normalize_alphanovo_prediction(value, alphabet) for value in preds[native_columns[0]]]
    else:
        if native_columns:
            raise ValueError("AlphaNovo native token IDs require an explicit saved alphabet contract")
        if "prediction_raw" not in preds:
            raise ValueError("external prediction table requires adapted prediction_raw; detokenized fields are lossy")
        parsed_values = [normalize_prediction(value) for value in preds["prediction_raw"]]
    parsed = pd.DataFrame(
        parsed_values,
        index=preds.index,
        columns=["raw", "pep_pred", "emitted", "valid"],
    )
    for column, flag in (("prediction_emitted", "emitted"), ("prediction_valid", "valid")):
        if column in preds:
            declared = preds[column].map(lambda value: str(value).strip().lower() if pd.notna(value) else None)
            present = declared.notna()
            if (~declared[present].isin(["true", "false"])).any():
                raise ValueError(f"{column} must contain explicit boolean values")
            if (declared[present].eq("true") != parsed.loc[present, flag]).any():
                raise ValueError(f"{column} disagrees with parsed prediction content; regenerate adapter output")
    preds["pep_pred"] = parsed["pep_pred"].str.replace("I", "L", regex=False)
    preds["emitted"], preds["valid"] = parsed["emitted"], parsed["valid"]
    preds["score"] = pd.to_numeric(preds["score"], errors="coerce")
    return preds.drop_duplicates(["rawbase", "scan"])[["rawbase", "scan", "pep_pred", "score", "emitted", "valid"]]


def _cache_path(pred_dir: str, files: list[str], alphabet_contract: str | Path | None = None) -> Path:
    """Locate a cache by input paths, saved alphabet path, and normalization schema."""
    tail = pred_dir.strip("/").replace("/", "_")[-60:].lstrip("_")
    where = hashlib.sha256(str(Path(pred_dir).resolve()).encode()).hexdigest()[:8]
    paths = [str(Path(path).resolve()) for path in sorted(files)]
    paths.append(str(Path(alphabet_contract).resolve()) if alphabet_contract is not None else "")
    key = hashlib.sha256("\0".join(paths).encode()).hexdigest()[:24]
    return CACHE_ROOT / f"{tail}-{where}-v{CACHE_SCHEMA_VERSION}-{key}.parquet"


def _store(cache: Path, frame: pd.DataFrame) -> None:
    """Publish a cache entry atomically, then drop the entries it supersedes.

    Renders run concurrently against these paths, so the parquet is written to a sibling temp file and
    renamed: a reader sees either the previous entry or the complete new one, never a partial file. The
    temp file must be a sibling because os.replace is only atomic within a filesystem, and these
    targets are on GPFS while a node's /tmp is local.

    mkstemp creates 0600, which in this group-shared tree would publish a cache only its author can
    read, so the mode is widened to match the prediction files beside it. A cache is an optimisation,
    not a requirement: an unwritable root warns and recomputes rather than failing a figure.
    """
    tmp = None
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=cache.parent, suffix=".parquet")
        os.close(fd)
        frame.to_parquet(tmp, index=False)
        os.chmod(tmp, CACHE_MODE)
        os.replace(tmp, cache)
    except OSError as exc:
        if tmp is not None:
            Path(tmp).unlink(missing_ok=True)
        logger.warning(f"could not cache {cache.name}: {exc}; every call will re-read the CSVs")
        return
    stem = cache.name.rsplit("-", 1)[0]
    for old in cache.parent.glob(f"{stem}-*.parquet"):
        if old != cache:
            old.unlink(missing_ok=True)


def load_top_beam(pred_dir: str, *, alphabet_contract: str | Path | None = None, refresh: bool = False) -> pd.DataFrame:
    """Top-beam prediction per spectrum for one model, cached across processes.

    The saved vocabulary is loaded on every call. Cached normalization is not
    authenticated; request refresh after replacing predictions or saved alphabets.

    Parameters
    ----------
    pred_dir : str
        Directory of ``*_predictions.csv``, one per raw file.
    alphabet_contract : str or Path, optional
        Saved inference alphabet for native AlphaNovo IDs; required for native tables.
    refresh : bool
        Recompute and replace the cache instead of reusing a schema-valid entry.

    Returns
    -------
    pd.DataFrame
        ``rawbase``, ``scan``, I/L-merged ``pep_pred``, model confidence ``score``, and
        boolean ``emitted``/``valid``. Invalid emissions have no matchable backbone.
    """
    files = sorted(glob.glob(os.path.join(pred_dir, "*_predictions.csv")))
    if not files:
        raise FileNotFoundError(f"no *_predictions.csv under {pred_dir}")
    alphabet = load_alphabet_contract(Path(alphabet_contract)) if alphabet_contract is not None else None
    cache = _cache_path(pred_dir, files, alphabet_contract)
    if cache.exists() and not refresh:
        try:
            frame = pd.read_parquet(cache)
        except (OSError, ValueError) as exc:
            # An entry written by another user before the mode fix is readable only by them, and a
            # truncated one survives from any writer that did not rename into place. Neither is worth
            # failing a figure over when the CSVs are still there.
            logger.warning(f"ignoring unreadable cache {cache.name}: {exc}")
        else:
            expected = {"rawbase", "scan", "pep_pred", "score", "emitted", "valid"}
            if set(frame.columns) == expected and not frame.duplicated(["rawbase", "scan"]).any():
                return frame
            logger.warning(f"ignoring invalid normalized prediction cache {cache.name}")
    frame = _normalise_top_beam(_read_prediction_csvs(files), alphabet=alphabet)
    _store(cache, frame)
    return frame


def novel_on_unidentified(
    preds: pd.DataFrame, lab: pd.DataFrame, length_range: tuple[int, int] | None = None
) -> pd.DataFrame:
    """Predictions that go beyond the search engine: unidentified scan, peptide the search never reported.

    Three filters, all necessary. The scan must carry no ground-truth PSM, because a peptide missing from the
    ground truth on an *identified* spectrum is a sequencing error rather than a discovery. The peptide must
    be absent from the whole ground-truth peptide set, so re-detecting a known peptide on another scan does
    not count as new. And it must be a real sequence: decoder tokens leak into the peptide string on exactly
    these noisy spectra (11.7% of AlphaNovo's predictions here), and a ``<UNK>`` is not a discovery.

    Restricted to raw files the search actually processed: a run nobody searched cannot support a claim
    about what the search missed.

    Parameters
    ----------
    preds : pd.DataFrame
        Output of :func:`load_top_beam`, covering every spectrum the model was run on.
    lab : pd.DataFrame
        Output of :func:`load_labels`.
    length_range : tuple[int, int] | None
        Inclusive peptide-length window, e.g. ``(8, 11)`` for class I. Pass it whenever the yield is compared
        against a binding predictor: the predictors only score the ligand window, so an unrestricted count
        would be measured over a wider population than its validated subset.

    Returns
    -------
    pd.DataFrame
        ``rawbase``, ``scan``, ``pep_pred``, ``score`` and the ``sample`` the raw file belongs to (needed to
        know which genotype a peptide should be scored against). Empty when the model only ever saw labelled
        spectra, which is the case for every model run on ``mgf_labeled/``.
    """
    rawbase_sample = lab.drop_duplicates("rawbase").set_index("rawbase")["sample"]
    labelled_scans = set(zip(lab["rawbase"], lab["scan"], strict=True))
    made = preds[preds["rawbase"].isin(set(rawbase_sample.index)) & (preds["pep_pred"] != "")]
    scan_keys = pd.MultiIndex.from_arrays([made["rawbase"], made["scan"]])
    unidentified = made[~scan_keys.isin(labelled_scans)]
    novel = unidentified[~unidentified["pep_pred"].isin(set(lab["pep_gt"]))]
    sequences = novel["pep_pred"].str.match(AA_ONLY)
    if not sequences.all():
        logger.info(
            f"dropping {(~sequences).sum():,}/{len(novel):,} novel predictions "
            f"({novel.loc[~sequences, 'pep_pred'].nunique():,} peptides) carrying decoder tokens"
        )
    novel = novel[sequences].copy()
    if length_range is not None:
        lo, hi = length_range
        novel = novel[novel["pep_pred"].str.len().between(lo, hi)]
    novel["sample"] = novel["rawbase"].map(rawbase_sample)
    return novel
