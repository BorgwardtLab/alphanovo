"""Re-estimate the IG (``Extra``) FDR against a composition-preserving repertoire null.

PRISM controls the ``Extra`` stratum with the same reverse decoys it uses for the
genome. Reversing an antibody is a weak null: a repertoire is thousands of variations on
a few dozen V and J frameworks, and reversal destroys that shared framework, so a
reversed antibody is far easier to tell apart from a real hit than a wrong repertoire
match would be. The reverse-decoy Q on the Extra stratum is therefore expected to be
anti-conservative, and this module measures by how much.

Each null replicate permutes the residues of every repertoire sequence, preserving that
sequence's length and amino-acid composition, and asks how many of the same peptides
still match. Framework composition survives the permutation, so a peptide that matches
only because it is built from the residues antibodies are built from is counted as a
null match, which is exactly the failure the reverse decoy cannot see.

Peptides shorter than nine residues are dropped: at length eight the plasma repertoire
null already returns a matching rate around 0.68, so an eight-mer carries no evidence of
antibody origin.
"""

import json
import os
from dataclasses import dataclass
from itertools import pairwise
from multiprocessing import get_context
from pathlib import Path
from typing import cast

import ahocorasick
import numpy as np
import pandas as pd
import typer
from loguru import logger
from scipy.special import gammaincinv


def default_workers() -> int:
    """Return the worker count, preferring the allocation SLURM actually granted."""
    allocated = os.environ.get("SLURM_CPUS_PER_TASK")
    return int(allocated) if allocated else (os.cpu_count() or 1)


app = typer.Typer(add_completion=False)


@app.callback()
def _main() -> None:
    """Composition-preserving repertoire null for the PRISM Extra stratum."""


EXTRA = "Extra"
SEPARATOR_BYTE = b"*"
SEPARATOR = ord(SEPARATOR_BYTE)
# PRISM's protein search folds isoleucine onto leucine (Prism.java searchProtein), so the
# null has to search the same collapsed alphabet or it would call peptides absent that PRISM
# matched. The repo spells that alphabet with isoleucine, which names the same equivalence.
IL_COLLAPSE = bytes.maketrans(b"L", b"I")
MIN_LENGTH = 9
NULL_REPLICATES = 1_000
NULL_SEED = 12_345
# One-sided error rate for the Poisson bound on the null rate. At zero observed matches
# the bound is ln(1/alpha)/replicates, the rule of three -- roughly three times what the
# usual (K+1)/replicates correction would claim, and unlike it an actual bound.
NULL_ALPHA = 0.05
# Caps that turn an unbounded accumulation into a named error. The deepest donor assayed
# here holds 586,838 distinct sequences over 64M residues, and the longest IGH alignment
# is a few hundred residues; these leave an order of magnitude of headroom, so hitting
# one means the input is not a plasma antibody repertoire.
SEQUENCES_MAX = 8_000_000
RESIDUES_MAX = 1_200_000_000
SEQUENCE_LENGTH_MAX = 4_096
REPLICATES_MAX = 100_000


@dataclass(frozen=True)
class Repertoire:
    """Repertoire protein packed once so a replicate costs one pass and no allocation.

    Sequences are stored in descending length order. That is what makes the shuffle
    prefetchable: step ``k`` touches exactly the sequences longer than ``k``, which are
    the first ``active_counts[k]`` of them, so every step walks a contiguous prefix at a
    near-constant stride instead of hopping over the whole buffer.

    Attributes
    ----------
    packed : numpy.ndarray
        ``uint8`` residues with a ``*`` after each sequence. Never mutated; a replicate
        copies it into a scratch buffer and shuffles that.
    slot_starts : numpy.ndarray
        ``int64`` offset of each sequence inside ``packed``, descending by length.
    active_counts : numpy.ndarray
        ``int64``; ``active_counts[k]`` is how many sequences are longer than ``k``.
    """

    packed: np.ndarray
    slot_starts: np.ndarray
    active_counts: np.ndarray

    @property
    def n_sequences(self) -> int:
        """Number of sequences held."""
        return len(self.slot_starts)

    @property
    def n_residues(self) -> int:
        """Number of residues held, excluding separators."""
        return len(self.packed) - len(self.slot_starts)


def read_fasta_sequences(path: Path) -> list[bytes]:
    """Return the I/L-collapsed protein sequences in a FASTA.

    The isobaric pair is folded onto isoleucine because PRISM's own protein search folds it
    too (``Prism.java`` ``searchProtein``: ``seq = seq.replace('I','L')``), and the repo
    spells the collapsed alphabet with isoleucine. The null has to search the alphabet
    PRISM searched, or it would call peptides absent from the repertoire that PRISM
    legitimately matched. The FASTA on disk keeps the real residues; the collapse belongs
    to the search, not to the data.

    Parameters
    ----------
    path : pathlib.Path
        Repertoire FASTA written by ``airr_to_fasta``.

    Returns
    -------
    list[bytes]
        One entry per record, in file order.

    Raises
    ------
    ValueError
        If the file holds no sequence, or breaks a size bound.
    """
    sequences: list[bytes] = []
    current: list[bytes] = []
    residues = 0

    def flush() -> None:
        nonlocal residues
        joined = b"".join(current).translate(IL_COLLAPSE)
        if not joined:
            return
        if len(joined) > SEQUENCE_LENGTH_MAX:
            raise ValueError(f"{path}: sequence {len(sequences)} is {len(joined)} residues, over SEQUENCE_LENGTH_MAX")
        sequences.append(joined)
        residues += len(joined)
        if len(sequences) > SEQUENCES_MAX:
            raise ValueError(f"{path}: over SEQUENCES_MAX ({SEQUENCES_MAX}) sequences")
        if residues > RESIDUES_MAX:
            raise ValueError(f"{path}: over RESIDUES_MAX ({RESIDUES_MAX}) residues")

    with path.open("rb") as handle:
        for raw in handle:
            line = raw.strip()
            if line.startswith(b">"):
                flush()
                current = []
                continue
            if line:
                current.append(line)
    flush()
    if not sequences:
        raise ValueError(f"no sequences in {path}")
    assert residues >= len(sequences), "every retained sequence contributes at least one residue"
    return sequences


def pack_repertoire(sequences: list[bytes]) -> Repertoire:
    """Pack sequences into one searchable buffer, longest first.

    A separator sits after every sequence so a single automaton pass cannot report a
    match spanning two of them; ``*`` is not a residue, so it costs one byte per sequence
    instead of one automaton pass per sequence.

    Parameters
    ----------
    sequences : list[bytes]
        I/L-collapsed protein sequences.

    Returns
    -------
    Repertoire
        Packed buffer, per-sequence offsets, and the per-step active counts.
    """
    assert sequences, "packing needs at least one sequence"
    ordered = sorted(sequences, key=len, reverse=True)
    lengths = np.fromiter((len(sequence) for sequence in ordered), dtype=np.int64, count=len(ordered))
    assert lengths[0] >= lengths[-1], "sequences must be ordered longest first"
    packed = np.frombuffer(SEPARATOR_BYTE.join(ordered) + SEPARATOR_BYTE, dtype=np.uint8).copy()
    slot_starts = np.zeros(len(ordered), dtype=np.int64)
    np.cumsum(lengths[:-1] + 1, out=slot_starts[1:])
    # active_counts[k] = sequences longer than k, i.e. the tail sum of the length
    # histogram from k+1 up. Computed once here so the shuffle never counts again.
    longest = int(lengths[0])
    histogram = np.bincount(lengths, minlength=longest + 2)
    active_counts = histogram[::-1].cumsum()[::-1][1:]
    assert int(active_counts[0]) == len(ordered), "every sequence is longer than zero"
    return Repertoire(packed=packed, slot_starts=slot_starts, active_counts=active_counts)


def read_repertoire_fasta(path: Path) -> Repertoire:
    """Read and pack a repertoire FASTA."""
    return pack_repertoire(read_fasta_sequences(path))


def build_automaton(peptides: list[str]) -> ahocorasick.Automaton:
    """Return an Aho-Corasick automaton over the queried peptides.

    Searching the peptides against the repertoire, rather than the other way round,
    is what makes a thousand null replicates affordable: the automaton is built once and
    each replicate costs one linear scan of the shuffled protein.
    """
    automaton = ahocorasick.Automaton()
    for peptide in peptides:
        automaton.add_word(peptide, peptide)
    automaton.make_automaton()
    return automaton


def shuffle_into(repertoire: Repertoire, work: np.ndarray, rng: np.random.Generator) -> None:
    """Permute every sequence's residues in place inside ``work``.

    Composition and length are preserved per sequence, which is the point: the null asks
    whether a peptide matches only because it is made of the residues this repertoire is
    made of, so anything but a within-sequence permutation answers a different question.

    This is a batched Fisher-Yates. Step ``k`` swaps position ``k`` of every sequence
    longer than ``k`` with a uniform position at or below ``k``, so one vectorized step
    advances every sequence at once and the whole shuffle costs ``max_length`` numpy
    calls rather than one call per sequence. The earlier implementation sorted a global
    permutation by segment label: correct, but it allocated three int64 arrays the size
    of the repertoire per replicate and cost 4.6 s where this costs a fraction of that.

    Parameters
    ----------
    repertoire : Repertoire
        Packed source, longest sequence first.
    work : numpy.ndarray
        Scratch buffer the size of ``repertoire.packed``; overwritten.
    rng : numpy.random.Generator
        Source of the swaps.
    """
    assert work.shape == repertoire.packed.shape, "the scratch buffer must match the packed repertoire"
    assert work.dtype == np.uint8, "residues are bytes"
    work[:] = repertoire.packed
    starts = repertoire.slot_starts
    # Bounded by the longest sequence, which pack_repertoire caps at SEQUENCE_LENGTH_MAX.
    for k in range(len(repertoire.active_counts) - 1, 0, -1):
        count = int(repertoire.active_counts[k])
        if count == 0:
            continue
        base = starts[:count]
        target = base + k
        source = base + rng.integers(0, k + 1, size=count, dtype=np.int64)
        # Distinct sequences occupy disjoint slots and both indices stay inside one
        # sequence, so no two swaps collide and fancy indexing is safe.
        held = work[target]
        work[target] = work[source]
        work[source] = held


def null_replicate_hits(
    repertoire: Repertoire,
    automaton: ahocorasick.Automaton,
    replicate: int,
    seed: int,
    work: np.ndarray | None = None,
) -> set[str]:
    """Return the peptides that match one shuffled repertoire.

    Seeded from ``(seed, replicate)`` alone, so the result does not depend on how the
    replicates were split across workers.
    """
    assert replicate >= 0, "a replicate index counts from zero"
    buffer = np.empty_like(repertoire.packed) if work is None else work
    shuffle_into(repertoire, buffer, np.random.default_rng([seed, replicate]))
    return {peptide for _, peptide in automaton.iter(buffer.tobytes().decode("ascii"))}


def observed_hits(repertoire: Repertoire, automaton: ahocorasick.Automaton) -> set[str]:
    """Return the peptides that match the real repertoire."""
    return {peptide for _, peptide in automaton.iter(repertoire.packed.tobytes().decode("ascii"))}


def poisson_upper_bound(counts: np.ndarray, replicates: int, alpha: float = NULL_ALPHA) -> np.ndarray:
    """Return an upper bound on null matches per replicate.

    Seeing no null match does not make the rate zero. With none in ``replicates`` tries
    the bound is ``ln(1/alpha)/replicates``, set by how hard we looked rather than by how
    many targets happen to be on the list.

    Parameters
    ----------
    counts : numpy.ndarray
        Null matches at or above each score, pooled over replicates.
    replicates : int
        Number of complete null searches.
    alpha : float
        One-sided error rate.

    Returns
    -------
    numpy.ndarray
        Bound per replicate, elementwise and strictly above zero.

    Example
    -------
    >>> import numpy as np
    >>> from ig_permutation_null import poisson_upper_bound
    >>> float(np.round(poisson_upper_bound(np.array([0.0]), 1000)[0] * 1000, 4))
    2.9957
    """
    assert replicates > 0, "a rate bound needs at least one replicate"
    assert 0.0 < alpha < 1.0, "an error rate is a probability"
    pooled = np.rint(np.asarray(counts, dtype=float))
    assert np.all(pooled >= 0), "a null match count is non-negative"
    return gammaincinv(pooled + 1.0, 1.0 - alpha) / replicates


def replicate_q_values(scores: np.ndarray, null_scores: np.ndarray, replicates: int) -> np.ndarray:
    """Return q-values for one peptide-length stratum under the replicate null.

    At threshold ``t`` the accepted set holds ``D(t)`` target peptides and the null
    produced ``K(t)`` matches pooled over replicates, so the false discovery rate is
    bounded by ``V(t)/D(t)`` with ``V`` the per-replicate Poisson bound on ``K``. The
    q-value of a peptide is the smallest such rate over every accepted set containing it.

    Parameters
    ----------
    scores : numpy.ndarray
        Score of each target peptide in the stratum.
    null_scores : numpy.ndarray
        Score of each (replicate, peptide) null match in the stratum.
    replicates : int
        Number of complete null searches.

    Returns
    -------
    numpy.ndarray
        Q-value per target peptide, aligned with ``scores``.

    Example
    -------
    >>> import numpy as np
    >>> from ig_permutation_null import replicate_q_values
    >>> q = replicate_q_values(np.array([90.0, 50.0]), np.full(1000, 50.0), 1000)
    >>> bool(q[0] < 0.01), bool(q[1] > 0.5)
    (True, True)
    """
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    discoveries = np.arange(1, len(ranked) + 1, dtype=float)
    sorted_null = np.sort(null_scores)
    pooled = len(sorted_null) - np.searchsorted(sorted_null, ranked, side="left")
    fdr = np.minimum(1.0, poisson_upper_bound(pooled, replicates) / discoveries)
    monotone = np.minimum.accumulate(fdr[::-1])[::-1]
    out = np.empty_like(monotone)
    out[order] = monotone
    return out


def extra_targets(pep: pd.DataFrame, min_length: int = MIN_LENGTH) -> pd.DataFrame:
    """Return the distinct repertoire strings PRISM matched, with their best score.

    Keyed on ``Sequence``, the string PRISM actually found, not ``Peptide``, the de novo
    call. The two differ: PRISM matches under isobaric equivalence, so the call
    ``NTLYLQMDGLR`` is reported against the repertoire string ``NTLYLQMNGLR`` (D for N),
    and I/L is folded on top. Asking the null about the call would ask whether a string
    that is not in the repertoire could arise by chance, which is the wrong question and
    also fails the presence check. ``Sequence`` carries one ``;``-separated entry per
    matched location, so a peptide matching two different repertoire strings contributes
    both.

    Parameters
    ----------
    pep : pandas.DataFrame
        A PRISM ``*.pep.csv.gz`` table.
    min_length : int
        Shortest sequence the repertoire null can speak to.

    Returns
    -------
    pandas.DataFrame
        Columns ``peptide``, ``length``, ``score``, ``prism_q``, ``denovo_calls``.
    """
    stratum = "Annotation" if "Annotation" in pep.columns else "Category"
    rows = pep.loc[(pep["Decoy"] != "D") & (pep[stratum] == EXTRA)].copy()
    rows["peptide"] = rows["Sequence"].astype(str).str.split(";")
    rows = rows.explode("peptide", ignore_index=True)
    rows["peptide"] = rows["peptide"].str.strip().str.upper().str.replace("L", "I", regex=False)
    rows = rows.loc[rows["peptide"].str.len() >= min_length]
    rows["length"] = rows["peptide"].str.len()
    grouped = rows.groupby("peptide", as_index=False).agg(
        length=("length", "first"),
        score=("ALC (%)", "max"),
        prism_q=("Q", "min"),
        denovo_calls=("Peptide", lambda calls: ";".join(sorted(set(calls)))),
    )
    return grouped.sort_values("peptide", ignore_index=True)


def calibrate(
    targets: pd.DataFrame,
    null_counts: dict[str, int],
    replicates: int,
) -> pd.DataFrame:
    """Attach the permutation q-value to each target peptide, stratified by length.

    Parameters
    ----------
    targets : pandas.DataFrame
        Output of :func:`extra_targets`.
    null_counts : dict[str, int]
        Replicates in which each peptide matched a shuffled repertoire.
    replicates : int
        Number of complete null searches.

    Returns
    -------
    pandas.DataFrame
        ``targets`` plus ``null_replicates_matched`` and ``permutation_q``.
    """
    out = targets.copy()
    out["null_replicates_matched"] = out["peptide"].map(null_counts).fillna(0).astype(int)
    out["permutation_q"] = np.nan
    for length, block in out.groupby("length"):
        scores = block["score"].to_numpy(dtype=float)
        null_scores = np.repeat(scores, block["null_replicates_matched"].to_numpy())
        out.loc[block.index, "permutation_q"] = replicate_q_values(scores, null_scores, replicates)
        logger.info(
            "length {}: {} targets, {} pooled null matches over {} replicates",
            length,
            len(block),
            int(block["null_replicates_matched"].sum()),
            replicates,
        )
    return out


# Read-only state the fork pool inherits by copy-on-write. Set before the pool exists so
# the repertoire and the automaton are shared rather than pickled to every worker.
_NULL_STATE: dict[str, object] = {}


def _replicate_block(bounds: tuple[int, int]) -> dict[str, int]:
    """Search one contiguous range of null replicates, counting matches per peptide.

    The scratch buffer is allocated once per block, not once per replicate: at the
    deepest donor that is a 64 MB allocation the worker would otherwise repeat a
    thousand times.
    """
    repertoire = cast("Repertoire", _NULL_STATE["repertoire"])
    automaton = cast("ahocorasick.Automaton", _NULL_STATE["automaton"])
    seed = cast("int", _NULL_STATE["seed"])
    first, last = bounds
    assert first < last, "a replicate block covers at least one replicate"
    work = np.empty_like(repertoire.packed)
    counts: dict[str, int] = {}
    for replicate in range(first, last):
        for peptide in null_replicate_hits(repertoire, automaton, replicate, seed, work=work):
            counts[peptide] = counts.get(peptide, 0) + 1
    return counts


def search_null(
    repertoire: Repertoire,
    automaton: ahocorasick.Automaton,
    replicates: int,
    seed: int,
    workers: int,
) -> dict[str, int]:
    """Return, per peptide, the number of null repertoires it matched.

    Replicates are independent and each costs one shuffle plus one scan, so they split
    into contiguous blocks. Every replicate is seeded from ``(seed, replicate)``, which
    keeps the result identical however the blocks are cut.
    """
    edges = np.linspace(0, replicates, workers + 1).round().astype(int)
    blocks = [(int(lo), int(hi)) for lo, hi in pairwise(edges) if hi > lo]
    _NULL_STATE.update(repertoire=repertoire, automaton=automaton, seed=seed)
    if len(blocks) == 1:
        return _replicate_block(blocks[0])
    counts: dict[str, int] = {}
    with get_context("fork").Pool(len(blocks)) as pool:
        for partial in pool.imap_unordered(_replicate_block, blocks):
            for peptide, count in partial.items():
                counts[peptide] = counts.get(peptide, 0) + count
    return counts


@app.command("run")
def run_cmd(  # noqa: PLR0913
    pep: Path = typer.Option(..., help="PRISM *.pep.csv.gz from the -extra run."),
    ig_fasta: Path = typer.Option(..., help="The repertoire FASTA that run used."),
    out: Path = typer.Option(..., help="Destination TSV."),
    replicates: int = typer.Option(NULL_REPLICATES, help="Null repertoires to search."),
    seed: int = typer.Option(NULL_SEED, help="Base seed for the permutations."),
    min_length: int = typer.Option(MIN_LENGTH, help="Shortest peptide to calibrate."),
    q_cutoff: float = typer.Option(0.01, help="Cutoff used for the accepted-count summary."),
    workers: int = typer.Option(default_workers(), help="Parallel replicate searches."),
) -> None:
    """Re-estimate the Extra stratum against a composition-preserving repertoire null."""
    if not 1 <= replicates <= REPLICATES_MAX:
        raise ValueError(f"replicates must be between 1 and REPLICATES_MAX ({REPLICATES_MAX}), got {replicates}")
    if workers < 1:
        raise ValueError(f"workers must be at least one, got {workers}")
    targets = extra_targets(pd.read_csv(pep), min_length=min_length)
    if targets.empty:
        raise ValueError(f"{pep} reported no Extra target peptide at length >= {min_length}")
    logger.info("{} distinct IG target peptides at length >= {}", len(targets), min_length)
    repertoire = read_repertoire_fasta(ig_fasta)
    logger.info("repertoire: {} sequences, {} residues", repertoire.n_sequences, repertoire.n_residues)
    automaton = build_automaton(targets["peptide"].tolist())
    present = observed_hits(repertoire, automaton)
    missing = set(targets["peptide"]) - present
    if missing:
        raise ValueError(
            f"{len(missing)} peptides PRISM assigned to Extra are absent from {ig_fasta}; "
            "the FASTA does not match the one the search used"
        )
    logger.info("searching {} null repertoires across {} workers", replicates, workers)
    null_counts = search_null(repertoire, automaton, replicates, seed, workers)
    calibrated = calibrate(targets, null_counts, replicates)
    out.parent.mkdir(parents=True, exist_ok=True)
    calibrated.to_csv(out, sep="\t", index=False)
    summary = {
        "pep": str(pep),
        "ig_fasta": str(ig_fasta),
        "replicates": replicates,
        "seed": seed,
        "min_length": min_length,
        "q_cutoff": q_cutoff,
        "workers": workers,
        "targets": len(calibrated),
        "accepted_prism": int((calibrated["prism_q"] <= q_cutoff).sum()),
        "accepted_permutation": int((calibrated["permutation_q"] <= q_cutoff).sum()),
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info(
        "{}: {} IG peptides, {} accepted by PRISM Q, {} by the permutation null (q <= {})",
        out.name,
        summary["targets"],
        summary["accepted_prism"],
        summary["accepted_permutation"],
        q_cutoff,
    )


if __name__ == "__main__":
    app()
