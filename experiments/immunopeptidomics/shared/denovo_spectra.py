"""Per-spectrum de novo tables for the PXD006939 figures: labelled spectra, top-beam predictions, metrics.

One loader per concept so the pooled length figure, the per-allele length grid and any future
spectrum-level panel share a single matching convention instead of re-deriving it. Matching follows
``shared/eval_model.py``: I/L-merged peptides, modifications stripped, top beam only, and the labelled set
restricted to the raw files a model actually produced predictions for (a skipped spectrum is a miss, not an
exclusion).
"""

import concurrent.futures
import glob
import hashlib
import os
import tempfile
from pathlib import Path

import pandas as pd
from loguru import logger

from experiments.immunopeptidomics.shared import eval as ev

# A decoder can emit its special tokens inside the peptide string (``AAAA<MASK>``, ``<UNK>GHVVLK``). Those
# are not sequences: they must never be counted as a peptide the model found, and no predictor can score
# them. ``I`` is allowed because ground-truth peptides are kept raw while de novo output is I/L-merged.
AA_ONLY = r"^[ACDEFGHIKLMNPQRSTVWY]+$"

# Reading prediction CSVs dominates every panel that recomputes per-spectrum metrics: for one model on
# PXD006939 HLA-I, 51 files cost 14.7 s of a 16.7 s load, and captan/abelin carry ~200 files per model
# across twelve models. The normalised top-beam frame is cached as parquet, which reads back in 0.54 s,
# keyed on a stat-only fingerprint of the source CSVs so a stale cache cannot outlive its inputs.
CACHE_ROOT = Path(
    os.environ.get("DENOVO_SPECTRA_CACHE", "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/cache/top_beam")
)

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
        binding-predictor tables), ``pep_gt`` (I/L-merged, for matching) and ``nAA``.
    """
    gt = pd.read_parquet(gt_parquet)
    gt["pep_gt"] = gt["peptide_unmod"].map(ev.il)
    lab = gt.drop_duplicates(["rawbase", "scan"])[["rawbase", "scan", "sample", "peptide_unmod", "pep_gt"]].copy()
    lab["nAA"] = lab["pep_gt"].str.len()
    return lab


def has_predictions(pred_dir: str) -> bool:
    """Whether ``pred_dir`` holds any prediction CSVs for :func:`load_top_beam` to read.

    Staging creates a model's output directory before its inference job writes into it, so the directory
    existing is not evidence that the model has run: a mid-flight model must be skipped, not loaded.
    """
    return bool(glob.glob(os.path.join(pred_dir, "*_predictions.csv")))


def _fingerprint(files: list[str]) -> str:
    """Stat-only fingerprint of a prediction directory: name, size and mtime of every CSV.

    Costs ~2 ms for 51 files, so it is affordable on every call, and it changes whenever a file is added,
    removed, replaced or rewritten in place -- the ways a model's output actually changes.
    """
    parts = []
    for f in files:
        st = os.stat(f)
        parts.append(f"{os.path.basename(f)}:{st.st_size}:{st.st_mtime_ns}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def _read_prediction_csvs(files: list[str]) -> pd.DataFrame:
    """Concatenate prediction CSVs, tagging each row with the raw file it came from."""

    def one(f: str) -> pd.DataFrame:
        d = pd.read_csv(f)
        d["rawbase"] = os.path.basename(f)[: -len("_predictions.csv")]
        return d

    with concurrent.futures.ThreadPoolExecutor(max_workers=READ_WORKERS) as pool:
        frames = list(pool.map(one, files))
    return pd.concat(frames, ignore_index=True)


def _normalise_top_beam(preds: pd.DataFrame) -> pd.DataFrame:
    """Reduce raw prediction rows to one top-beam row per spectrum with I/L-merged peptides."""
    pep_col = next(c for c in preds.columns if "detokenized_unmodified" in c)
    preds = preds.rename(columns={"spec_idx": "scan"})
    preds["pep_pred"] = preds[pep_col].map(ev.il)
    preds["score"] = pd.to_numeric(preds["score"], errors="coerce")
    if "beam_rank" in preds:
        preds = preds[preds["beam_rank"] == 0]
    return preds.drop_duplicates(["rawbase", "scan"])[["rawbase", "scan", "pep_pred", "score"]]


def _cache_path(pred_dir: str, files: list[str]) -> Path:
    """Cache path for one prediction directory: readable tail, full-path hash, content fingerprint.

    The tail is for humans reading ``ls``; the path hash is what makes the name unique. Truncating the
    directory to a readable length alone would let two directories sharing a tail land on the same
    stem, and since superseded entries are pruned by stem glob they would then evict each other on
    every alternating call.
    """
    tail = pred_dir.strip("/").replace("/", "_")[-60:].lstrip("_")
    where = hashlib.sha256(pred_dir.encode()).hexdigest()[:8]
    return CACHE_ROOT / f"{tail}-{where}-{_fingerprint(files)}.parquet"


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


def load_top_beam(pred_dir: str) -> pd.DataFrame:
    """Top-beam prediction per spectrum for one model, cached across processes.

    Parameters
    ----------
    pred_dir : str
        Directory of ``*_predictions.csv``, one per raw file.

    Returns
    -------
    pd.DataFrame
        ``rawbase``, ``scan``, I/L-merged ``pep_pred`` and the model's own confidence ``score`` (scales are
        not comparable across models; calibrate before comparing).
    """
    files = sorted(glob.glob(os.path.join(pred_dir, "*_predictions.csv")))
    if not files:
        raise FileNotFoundError(f"no *_predictions.csv under {pred_dir}")
    cache = _cache_path(pred_dir, files)
    if cache.exists():
        try:
            return pd.read_parquet(cache)
        except (OSError, ValueError) as exc:
            # An entry written by another user before the mode fix is readable only by them, and a
            # truncated one survives from any writer that did not rename into place. Neither is worth
            # failing a figure over when the CSVs are still there.
            logger.warning(f"ignoring unreadable cache {cache.name}: {exc}")
    frame = _normalise_top_beam(_read_prediction_csvs(files))
    _store(cache, frame)
    return frame


def scored_spectra(preds: pd.DataFrame, lab: pd.DataFrame, runs: set[str]) -> pd.DataFrame:
    """Labelled spectra of ``runs`` left-joined to one model's predictions, with an ``exact`` flag.

    ``runs`` is the head-to-head denominator, normally ``deleak.shared_rawbases``: the runs EVERY compared
    model predicted on. It is required rather than defaulted to the model's own runs, because the models
    were not run on the same input set -- AlphaNovo ran on the raw files directly (51 PXD006939-I runs)
    while the external models ran on the labelled-spectrum MGFs (31). Scoring each model over its own runs
    puts a different population under every line of the same panel, which is how the HLA-I length panels
    came to plot AlphaNovo on 840,483 labelled spectra against competitors on 613,310. It is the same
    denominator ``eval_model.evaluate_model`` enforces for the tables these panels sit beside.

    Parameters
    ----------
    preds : pd.DataFrame
        Output of :func:`load_top_beam`.
    lab : pd.DataFrame
        Output of :func:`load_labels`.
    runs : set[str]
        Run names every compared model covers.

    Returns
    -------
    pd.DataFrame
        ``lab`` restricted to ``runs``, plus ``pep_pred`` (empty string where the model skipped the
        spectrum) and boolean ``exact``.

    Raises
    ------
    ValueError
        If the model has no predictions for one of ``runs``; a silently smaller denominator here would be
        indistinguishable from a model that simply missed every spectrum of that run.
    """
    missing = runs - set(preds["rawbase"])
    if missing:
        raise ValueError(f"model lacks predictions for {len(missing)} shared runs, e.g. {sorted(missing)[:3]}")
    scoped = lab[lab["rawbase"].isin(runs)]
    m = scoped.merge(preds[preds["rawbase"].isin(runs)], on=["rawbase", "scan"], how="left")
    m["pep_pred"] = m["pep_pred"].fillna("")
    m["exact"] = m["pep_pred"] == m["pep_gt"]
    return m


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


def per_length(spectra: pd.DataFrame, lengths: list[int]) -> pd.DataFrame:
    """Recall and precision per exact peptide length for one model.

    Recall is ``exact / labelled`` (a skipped spectrum counts as a miss); precision is
    ``exact / predicted``. Both are keyed on the ground-truth length, so the two share a population and
    separate only where a model declines to predict.

    Parameters
    ----------
    spectra : pd.DataFrame
        Output of :func:`scored_spectra`.
    lengths : list[int]
        Exact peptide lengths to report, in plot order.

    Returns
    -------
    pd.DataFrame
        One row per length with ``nAA``, ``n_labeled``, ``n_predicted``, ``recall``, ``precision``.
    """
    rows = []
    for length in lengths:
        d = spectra[spectra["nAA"] == length]
        made = d[d["pep_pred"] != ""]
        rows.append(
            {
                "nAA": length,
                "n_labeled": len(d),
                "n_predicted": len(made),
                "recall": d["exact"].mean() if len(d) else float("nan"),
                "precision": made["exact"].mean() if len(made) else float("nan"),
            }
        )
    return pd.DataFrame(rows)
