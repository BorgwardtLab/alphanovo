"""Reading AlphaNovo prediction CSVs across inference generations.

Every consumer of a ``*_predictions.csv`` -- the FASTA extension that builds search spaces,
the taxonomy pipeline, and the per-fraction composition panels -- needs the same three
decisions: which beam to keep, which rows clear the confidence and length cuts, and how a
sequence is normalized before it is compared to anything. Each had implemented those
separately, and they disagreed on all three.

The disagreement is not academic, because the columns differ by generation. A run predating
beam ranking carries no ``beam_rank`` and no ``sequence_with_bags``: reading it with
``usecols`` naming either one raises, ignoring ``beam_rank`` where it does exist counts every
beam as a separate detection, and ``sequence_with_bags`` is what the anchor-bag rescue is. So
the shape of the file is read first, reported as a :class:`PredictionSchema`, and a caller
that genuinely needs a column it lacks fails by name rather than by ``KeyError`` three frames
down.

Normalization is L->I via :func:`alphanovo.utils.peptides.normalize_peptide_sequence`. The
direction is arbitrary but it must be the same everywhere: a peptide set collapsed I->L and a
reference collapsed L->I intersect in nothing while looking perfectly well-formed.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from loguru import logger

from alphanovo.utils.peptides import normalize_peptide_sequence

PREDICTION_SUFFIX = "_predictions.csv"
PEPTIDE_COLUMN = "peptide_prediction_detokenized_unmodified"
MODIFIED_COLUMN = "peptide_prediction_detokenized"
BAG_COLUMN = "sequence_with_bags"
BEAM_COLUMN = "beam_rank"
TOP_BEAM = 0
# Anything that is not a residue letter after normalization: the detokenizer's unknown-token
# placeholder is the case that occurs, and it is not a sequence.
NON_RESIDUE = r"[^A-Z]"
# A bag token brackets the stretch the spectrum did not resolve; everything outside the
# brackets is a spectrum-resolved residue position. One definition, shared by the loader's
# vectorized cut and by anything that measures the cut (resolved_floor_evidence.py).
BAG_TOKEN = r"\[[^\]]*\]"  # noqa: S105 -- a regex for bag brackets, not a credential
RESOLVED_RESIDUE = r"[A-Z]"


def count_resolved_positions(pattern: str) -> int:
    """Count spectrum-resolved residue positions: pattern letters outside bag brackets.

    Example
    -------
    >>> from alphanovo.utils.predictions import count_resolved_positions
    >>> count_resolved_positions("VHST[AT]TQK")
    7
    >>> count_resolved_positions("ACDEFGHIK")
    9
    """
    return len(re.findall(RESOLVED_RESIDUE, re.sub(BAG_TOKEN, "", pattern)))


@dataclass(frozen=True, slots=True)
class PredictionSchema:
    """Which optional columns one prediction file carries.

    Attributes
    ----------
    columns : frozenset[str]
        Every column name in the file.
    has_beam_rank : bool
        True when the file ranks beams. False means one row per spectrum by construction,
        so there is no top beam to select.
    has_bags : bool
        True when the file carries anchor-bag patterns.
    has_modified : bool
        True when the file carries the modified detokenized sequence.

    Example
    -------
    >>> from pyprojroot import here
    >>> from alphanovo.utils.predictions import PredictionSchema
    >>> beamed = PredictionSchema.read(here() / "tests/test_data/predictions_beamed.csv")
    >>> legacy = PredictionSchema.read(here() / "tests/test_data/predictions_legacy.csv")
    >>> (beamed.has_beam_rank, beamed.has_bags)
    (True, True)
    >>> (legacy.has_beam_rank, legacy.has_bags)
    (False, False)
    """

    columns: frozenset[str]
    has_beam_rank: bool
    has_bags: bool
    has_modified: bool

    @classmethod
    def read(cls, path: str | Path) -> "PredictionSchema":
        """Read only the header of a prediction CSV and classify its generation."""
        columns = frozenset(pd.read_csv(path, nrows=0).columns)
        assert PEPTIDE_COLUMN in columns, f"{path}: not a prediction CSV, no {PEPTIDE_COLUMN!r} column"
        return cls(
            columns=columns,
            has_beam_rank=BEAM_COLUMN in columns,
            has_bags=BAG_COLUMN in columns,
            has_modified=MODIFIED_COLUMN in columns,
        )

    def describe(self) -> str:
        """One-line generation summary for logs."""
        carried = [name for name, present in (("beams", self.has_beam_rank), ("bags", self.has_bags)) if present]
        return f"carries {'+'.join(carried)}" if carried else "carries neither beams nor bags"


@dataclass(frozen=True, slots=True)
class PredictionFilter:
    """The cuts applied when reading predictions.

    Attributes
    ----------
    min_score : float
        Minimum confidence. Rows at or above it are kept.
    min_length : int
        Minimum unmodified peptide length. ``0`` keeps every length.
    min_resolved : int
        Minimum count of spectrum-resolved residue positions: pattern letters outside bag
        brackets. A bag states the spectrum did not resolve that stretch, so this cut is on
        the evidence the spectrum actually provides rather than on the realized guess.
        ``0`` keeps everything; a positive value requires the bag column, because a file
        without patterns cannot say what was resolved.
    require_bags : bool
        Fail when the file carries no anchor-bag column, instead of returning rows the
        caller would then read an absent pattern from.
    require_full_coverage : bool
        Keep only predictions whose sequence resolved completely, i.e. carrying no bag.
        Implies ``require_bags``.
    remove_precursor_penalty : bool
        Add one back to negative scores before the cut, undoing the precursor-mass penalty.
    """

    min_score: float = 0.9
    min_length: int = 0
    min_resolved: int = 0
    require_bags: bool = False
    require_full_coverage: bool = False
    remove_precursor_penalty: bool = False


@dataclass(frozen=True, slots=True)
class PredictionCounts:
    """Row counts at each stage of one file's filtering.

    Attributes
    ----------
    total : int
        Rows in the file.
    top_beam : int
        Rows left after selecting the top beam. Equals ``total`` when the file has no beams.
    passed_score : int
        Rows left after the confidence cut.
    non_residue : int
        Rows dropped because the sequence carried something that is not a residue letter.
    kept : int
        Rows returned, after the coverage, residue and length cuts.
    """

    total: int
    top_beam: int
    passed_score: int
    non_residue: int
    kept: int


def read_predictions(
    path: str | Path,
    filters: PredictionFilter = PredictionFilter(),
    *,
    extra_columns: tuple[str, ...] = (),
) -> tuple[pd.DataFrame, PredictionCounts, PredictionSchema]:
    """Read one prediction CSV, keeping the top beam and applying the cuts.

    Parameters
    ----------
    path : str | pathlib.Path
        A ``*_predictions.csv`` written by ``scripts/inference.py``.
    filters : PredictionFilter, optional
        Cuts to apply. Defaults to score >= 0.9 and no length cut.
    extra_columns : tuple[str, ...], optional
        Further columns to carry through, e.g. ``("spec_idx",)``. Missing names raise.

    Returns
    -------
    tuple[pandas.DataFrame, PredictionCounts, PredictionSchema]
        The kept rows with columns ``score``, ``peptide``, ``peptide_norm``, plus
        ``pattern`` and ``modified`` when the file carries them and any ``extra_columns``;
        the per-stage counts; and the file's schema.

    Raises
    ------
    ValueError
        When a required column is absent from this prediction generation.

    Example
    -------
    >>> from pyprojroot import here
    >>> from alphanovo.utils.predictions import PredictionFilter, read_predictions
    >>> frame, counts, _ = read_predictions(
    ...     here() / "tests/test_data/predictions_beamed.csv",
    ...     PredictionFilter(min_score=0.9, min_length=9),
    ... )
    >>> (counts.total, counts.top_beam, counts.passed_score, counts.kept)
    (6, 4, 3, 2)
    >>> frame["peptide"].tolist()
    ['ACDEFGHIK', 'MNPACDILTTT']
    """
    schema = PredictionSchema.read(path)
    needs_bags = filters.require_bags or filters.require_full_coverage or filters.min_resolved > 0
    if needs_bags and not schema.has_bags:
        raise ValueError(
            f"{path}: this prediction generation carries no {BAG_COLUMN!r} column, so anchor-bag "
            "analysis cannot run on it; rerun inference or drop the bag requirement"
        )
    missing = [name for name in extra_columns if name not in schema.columns]
    if missing:
        raise ValueError(f"{path}: requested columns absent from this prediction generation: {missing}")

    columns = [PEPTIDE_COLUMN, "score", *extra_columns]
    if schema.has_beam_rank:
        columns.append(BEAM_COLUMN)
    if schema.has_bags:
        columns.append(BAG_COLUMN)
    if schema.has_modified:
        columns.append(MODIFIED_COLUMN)

    frame = pd.read_csv(path, usecols=columns).dropna(subset=[PEPTIDE_COLUMN, "score"])
    counts = _apply_filters(frame, filters, schema)
    return counts[0], counts[1], schema


def _apply_filters(
    frame: pd.DataFrame,
    filters: PredictionFilter,
    schema: PredictionSchema,
) -> tuple[pd.DataFrame, PredictionCounts]:
    """Apply beam, score, coverage and length cuts, counting rows at each stage."""
    total = len(frame)
    if schema.has_beam_rank:
        frame = frame[frame[BEAM_COLUMN] == TOP_BEAM]
    top_beam = len(frame)

    if filters.remove_precursor_penalty:
        frame = frame.assign(score=frame["score"].where(frame["score"] >= 0, frame["score"] + 1))
    frame = frame[frame["score"] >= filters.min_score]
    passed_score = len(frame)

    if filters.require_full_coverage:
        frame = frame[~frame[BAG_COLUMN].astype(str).str.contains("[", regex=False, na=False)]

    frame = frame.rename(columns={PEPTIDE_COLUMN: "peptide", BAG_COLUMN: "pattern", MODIFIED_COLUMN: "modified"})
    # An explicit string dtype so the .str accessors below still work on an empty frame,
    # which is what a run whose every prediction failed the score cut produces.
    normalized = [normalize_peptide_sequence(peptide) for peptide in frame["peptide"].astype(str)]
    frame = frame.assign(peptide_norm=pd.Series(normalized, index=frame.index, dtype="string"))

    # The detokenizer writes an unknown-token placeholder into the sequence itself, so a
    # prediction can arrive as "<unk>GHEALPNR". It clears any length cut, matches no
    # proteome, and so lands in the unmatched pool the dark-peptide claims are read from;
    # extend_fasta would append it to a search database as literal residues.
    residues_only = ~frame["peptide_norm"].str.contains(NON_RESIDUE, regex=True, na=True)
    non_residue = int((~residues_only).sum())
    frame = frame[residues_only]

    frame = frame[frame["peptide_norm"].str.len() >= filters.min_length]
    if filters.min_resolved > 0:
        resolved = frame["pattern"].str.replace(BAG_TOKEN, "", regex=True).str.count(RESOLVED_RESIDUE)
        frame = frame[resolved >= filters.min_resolved]
    counts = PredictionCounts(total, top_beam, passed_score, non_residue, len(frame))
    return frame.reset_index(drop=True), counts


def read_prediction_dir(
    directory: str | Path,
    filters: PredictionFilter = PredictionFilter(),
    *,
    pattern: str = f"*{PREDICTION_SUFFIX}",
    extra_columns: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Read every prediction CSV in a directory into one frame tagged by run.

    Parameters
    ----------
    directory : str | pathlib.Path
        Directory of ``*_predictions.csv`` files.
    filters : PredictionFilter, optional
        Cuts to apply to each file.
    pattern : str, optional
        Glob selecting the files, e.g. one centrifugation series.
    extra_columns : tuple[str, ...], optional
        Further columns to carry through.

    Returns
    -------
    pandas.DataFrame
        The kept rows of every file, with a ``sample`` column holding the run stem.

    Raises
    ------
    FileNotFoundError
        When the glob matches nothing.

    Example
    -------
    >>> from pyprojroot import here
    >>> from alphanovo.utils.predictions import PredictionFilter, read_prediction_dir
    >>> frame = read_prediction_dir(
    ...     here() / "tests/test_data",
    ...     PredictionFilter(min_score=0.95),
    ...     pattern="predictions_legacy.csv",
    ... )
    >>> frame[["sample", "peptide", "peptide_norm"]].to_dict("records")
    [{'sample': 'predictions_legacy', 'peptide': 'PEPTIDEK', 'peptide_norm': 'PEPTIDEK'}, \
{'sample': 'predictions_legacy', 'peptide': 'MNPACDILTTT', 'peptide_norm': 'MNPACDIITTT'}]
    """
    paths = sorted(Path(directory).glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no {pattern} under {directory}")

    frames = []
    generations: set[str] = set()
    for path in paths:
        frame, _counts, schema = read_predictions(path, filters, extra_columns=extra_columns)
        generations.add(schema.describe())
        frames.append(frame.assign(sample=path.name.removesuffix(PREDICTION_SUFFIX).removesuffix(".csv")))

    out = pd.concat(frames, ignore_index=True)
    logger.info(
        f"Loaded {len(out):,} predictions from {len(paths)} files in {directory} ({'; '.join(sorted(generations))})"
    )
    return out
