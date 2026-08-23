"""Seeded near-match search of short peptides against a large protein text.

Exact peptide-to-protein lookup is a solved problem in this repository: build one
Aho-Corasick automaton over the peptides and stream the proteins past it
(:mod:`alphanovo.utils.fasta_mapping`). That answers "is this peptide present"; it cannot
answer "how close is this peptide to being present", which is the question a pool of
unexplained de novo sequences raises. A sequencing error, an unmodelled modification
absorbed as a substitution, and a genuine novel residue are indistinguishable under exact
matching and separate cleanly once the distance to the nearest reference substring is known.

Expanding every peptide into its substitution neighbourhood and reusing the automaton does
not scale: a 14-mer has 266 single substitutions and 32,585 double ones, so a 27,000-peptide
pool becomes 880 million patterns. This module inverts the problem instead. The proteins are
concatenated into one code array and indexed by every position's ``SEED_LENGTH``-mer, sorted
once. A query is then only searched where it already agrees with the text over a full seed,
which by the pigeonhole principle cannot miss a hit: a peptide of length ``n`` with at most
``d`` mismatches contains a mismatch-free window of length ``floor(n / (d + 1))``, and every
window of the query is tried, so seeds are exhaustive whenever that bound reaches
``SEED_LENGTH``.

Residues are I/L-collapsed to ``L`` to match :func:`normalize_peptide_sequence`, and any
character outside the 19 resulting residues -- selenocysteine, ``X``, and the entry separator
-- is given a code no query can carry, so it never seeds and always counts as a mismatch.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from alphanovo.utils.peptides import normalize_peptide_sequence

ALPHABET = "ACDEFGHKLMNPQRSTVWY"
SENTINEL = 31
SEED_LENGTH = 7
SEED_CAP = 4096
CODE_BITS = 5

_CODES = np.full(256, SENTINEL, dtype=np.uint8)
for _index, _residue in enumerate(ALPHABET):
    _CODES[ord(_residue)] = _index
_CODES[ord("I")] = _CODES[ord("L")]
_DECODE = dict(enumerate(ALPHABET))


@dataclass(frozen=True)
class ProteinText:
    """One sentinel-separated protein text with its seed index.

    Attributes
    ----------
    codes : numpy.ndarray
        Residue codes of every entry, separated by :data:`SENTINEL`.
    names : tuple of str
        Entry identifier per protein, in text order.
    starts : numpy.ndarray
        Offset of each entry into ``codes``.
    seeds : numpy.ndarray
        Sorted ``SEED_LENGTH``-mer codes of every text position.
    seed_positions : numpy.ndarray
        Text offset of each entry in ``seeds``.
    """

    codes: np.ndarray
    names: tuple[str, ...]
    starts: np.ndarray
    seeds: np.ndarray
    seed_positions: np.ndarray

    @property
    def residues(self) -> int:
        """Return the number of indexed text positions, separators included."""
        return int(self.codes.size)

    def entry_of(self, offset: int) -> str:
        """Return the identifier of the entry containing ``offset``."""
        assert 0 <= offset < self.codes.size, offset
        return self.names[int(np.searchsorted(self.starts, offset, side="right")) - 1]


@dataclass(frozen=True)
class NearMatch:
    """The closest text window found for one query peptide.

    Attributes
    ----------
    mismatches : int
        Number of differing positions.
    offset : int
        Text offset of the window.
    entry : str
        Identifier of the entry holding the window.
    reference : str
        The text window, decoded; non-standard residues appear as ``X``.
    sites : tuple of int
        Query positions that differ, ascending.
    """

    mismatches: int
    offset: int
    entry: str
    reference: str
    sites: tuple[int, ...]


def encode(sequence: str) -> np.ndarray:
    """Return the residue codes of one sequence.

    Parameters
    ----------
    sequence : str
        Peptide or protein sequence. Case and I/L are normalized first.

    Returns
    -------
    numpy.ndarray
        ``uint8`` codes, :data:`SENTINEL` for anything outside :data:`ALPHABET`.

    Example
    -------
    >>> from alphanovo.utils.near_match import encode
    >>> encode("AIL").tolist()
    [0, 8, 8]
    """
    normalized = normalize_peptide_sequence(sequence)
    return _CODES[np.frombuffer(normalized.encode("latin-1"), dtype=np.uint8)]


def _seed_codes(codes: np.ndarray, seed_length: int) -> np.ndarray:
    """Return the rolling seed code at every start position."""
    span = codes.size - seed_length + 1
    assert span > 0, codes.size
    wide = codes.astype(np.uint64)
    out = np.zeros(span, dtype=np.uint64)
    for offset in range(seed_length):
        out <<= np.uint64(CODE_BITS)
        out |= wide[offset : span + offset]
    return out


def build_protein_text(
    entries: Mapping[str, str] | Iterable[tuple[str, str]], *, seed_length: int = SEED_LENGTH
) -> ProteinText:
    """Concatenate and index protein entries for near-match search.

    Parameters
    ----------
    entries : mapping of str to str, or iterable of (str, str)
        Identifier and sequence of each protein.
    seed_length : int
        Exact-agreement window a query needs to be searched at a position.

    Returns
    -------
    ProteinText
        The concatenated text and its sorted seed index.

    Example
    -------
    >>> from alphanovo.utils.near_match import build_protein_text
    >>> text = build_protein_text({"p1": "MKWVTFLSLLFLFSSAYS", "p2": "AAAAAAAAAAAA"})
    >>> text.residues, text.entry_of(0), text.entry_of(19)
    (32, 'p1', 'p2')
    """
    pairs = list(entries.items() if isinstance(entries, Mapping) else entries)
    names = tuple(name for name, _ in pairs)
    blocks: list[np.ndarray] = []
    starts = np.zeros(len(pairs), dtype=np.int64)
    cursor = 0
    separator = np.array([SENTINEL], dtype=np.uint8)
    for index, (_, sequence) in enumerate(pairs):
        starts[index] = cursor
        block = encode(sequence)
        blocks.append(block)
        blocks.append(separator)
        cursor += block.size + 1
    codes = np.concatenate(blocks)
    seeds = _seed_codes(codes, seed_length)
    order = np.argsort(seeds, kind="stable")
    return ProteinText(codes, names, starts, seeds[order], order.astype(np.int64))


def _candidate_offsets(
    text: ProteinText, query: np.ndarray, *, seed_length: int, seed_cap: int
) -> tuple[set[int], bool]:
    """Return text offsets worth aligning the query against, and whether a seed was capped."""
    offsets: set[int] = set()
    capped = False
    last = text.codes.size - query.size
    for start in range(query.size - seed_length + 1):
        code = _pack(query, start, seed_length)
        low, high = np.searchsorted(text.seeds, [code, code + np.uint64(1)])
        if high - low > seed_cap:
            capped = True
            continue
        for position in text.seed_positions[low:high]:
            offset = int(position) - start
            if 0 <= offset <= last:
                offsets.add(offset)
    return offsets, capped


def nearest(
    text: ProteinText,
    peptide: str,
    *,
    max_mismatch: int,
    seed_length: int = SEED_LENGTH,
    seed_cap: int = SEED_CAP,
) -> NearMatch | None:
    """Return the closest equal-length text window within ``max_mismatch``.

    Parameters
    ----------
    text : ProteinText
        Indexed protein text.
    peptide : str
        Query sequence; must be at least ``seed_length`` long.
    max_mismatch : int
        Largest number of differing positions to report.
    seed_length : int
        Seed window used for candidate generation.
    seed_cap : int
        Seeds occurring more often than this are skipped as uninformative. A capped seed can
        only cost recall, never introduce a false hit.

    Returns
    -------
    NearMatch or None
        The best window, ties broken by lowest offset, or ``None`` if nothing is close
        enough.

    Example
    -------
    >>> from alphanovo.utils.near_match import build_protein_text, nearest
    >>> text = build_protein_text({"alb": "MKWVTFLSLLFLFSSAYSRGVFRR"})
    >>> hit = nearest(text, "TFLSLLFLFSSAYS", max_mismatch=0)
    >>> hit.mismatches, hit.entry
    (0, 'alb')
    >>> hit = nearest(text, "TFLSLLFLFSSAYD", max_mismatch=1)
    >>> hit.mismatches, hit.sites, hit.reference
    (1, (13,), 'TFLSLLFLFSSAYS')
    >>> nearest(text, "TFLSLLFLFSSDDD", max_mismatch=1) is None
    True
    """
    assert max_mismatch >= 0, max_mismatch
    query = encode(peptide)
    if query.size < seed_length:
        return None
    offsets, _ = _candidate_offsets(text, query, seed_length=seed_length, seed_cap=seed_cap)
    best: NearMatch | None = None
    for offset in sorted(offsets):
        window = text.codes[offset : offset + query.size]
        differing = np.flatnonzero(window != query)
        mismatches = int(differing.size)
        if mismatches > max_mismatch or (best is not None and mismatches >= best.mismatches):
            continue
        best = NearMatch(
            mismatches=mismatches,
            offset=offset,
            entry=text.entry_of(offset),
            reference="".join(_DECODE.get(int(code), "X") for code in window),
            sites=tuple(int(site) for site in differing),
        )
        if mismatches == 0:
            break
    return best


@dataclass(frozen=True)
class RunHit:
    """The longest exact stretch one peptide shares with a protein text.

    Attributes
    ----------
    length : int
        Residues in the run.
    entry : str
        Protein carrying it, empty when the run was resolved from a capped seed or from the
        sub-seed fallback, neither of which identifies one position.
    """

    length: int
    entry: str


def longest_run(text: ProteinText, peptide: str, *, seed_length: int = SEED_LENGTH, seed_cap: int = SEED_CAP) -> RunHit:
    """Return the peptide's longest exact substring of the text and the protein carrying it.

    Runs shorter than ``seed_length`` are resolved from the same index: a seed code packs its
    residues most-significant-first, so every seed sharing an ``s``-residue prefix occupies one
    contiguous range of the sorted array. The result is therefore exact over the whole range
    and comparable across peptides.

    Parameters
    ----------
    text : ProteinText
        Indexed protein text.
    peptide : str
        Query sequence.
    seed_length : int
        Seed window used for candidate generation.
    seed_cap : int
        Seeds occurring more often than this contribute ``seed_length`` without extension.

    Returns
    -------
    RunHit
        Longest run of consecutive residues shared with the text, and its protein.

    Example
    -------
    >>> from alphanovo.utils.near_match import build_protein_text, longest_run
    >>> text = build_protein_text({"alb": "MKWVTFLSLLFLFSSAYSRGVFRR"})
    >>> hit = longest_run(text, "DDDDVTFLSLLFLDDDD")
    >>> hit.length, hit.entry
    (9, 'alb')
    >>> longest_run(text, "HHHHHHHHHHHH").length
    0
    """
    query = encode(peptide)
    best = 0
    entry = ""
    for start in range(query.size - seed_length + 1):
        code = _pack(query, start, seed_length)
        low, high = np.searchsorted(text.seeds, [code, code + np.uint64(1)])
        if high - low > seed_cap:
            best = max(best, seed_length)
            continue
        for position in text.seed_positions[low:high]:
            length, offset = _extend(text.codes, query, int(position), start, seed_length)
            if length > best:
                best, entry = length, text.entry_of(offset)
    if best:
        return RunHit(best, entry)
    for span in range(min(query.size, seed_length - 1), 0, -1):
        shift = np.uint64(CODE_BITS * (seed_length - span))
        for start in range(query.size - span + 1):
            low = _pack(query, start, span) << shift
            high = low + (np.uint64(1) << shift)
            if np.searchsorted(text.seeds, high) > np.searchsorted(text.seeds, low):
                return RunHit(span, "")
    return RunHit(0, "")


def longest_shared_run(
    text: ProteinText, peptide: str, *, seed_length: int = SEED_LENGTH, seed_cap: int = SEED_CAP
) -> int:
    """Return the length of the peptide's longest exact substring of the text.

    Thin wrapper over :func:`longest_run` for callers that need only the length.

    Parameters
    ----------
    text : ProteinText
        Indexed protein text.
    peptide : str
        Query sequence.
    seed_length : int
        Seed window used for candidate generation.
    seed_cap : int
        Seeds occurring more often than this contribute ``seed_length`` without extension.

    Returns
    -------
    int
        Longest run of consecutive residues shared with the text.

    Example
    -------
    >>> from alphanovo.utils.near_match import build_protein_text, longest_shared_run
    >>> text = build_protein_text({"alb": "MKWVTFLSLLFLFSSAYSRGVFRR"})
    >>> longest_shared_run(text, "DDDDVTFLSLLFLDDDD")
    9
    >>> longest_shared_run(text, "DDDDDDVTFLDDDDDD")
    4
    >>> longest_shared_run(text, "HHHHHHHHHHHH")
    0
    """
    return longest_run(text, peptide, seed_length=seed_length, seed_cap=seed_cap).length


def _pack(codes: np.ndarray, start: int, span: int) -> np.uint64:
    """Return the residue codes at ``start`` packed most-significant-residue first."""
    code = np.uint64(0)
    for step in range(span):
        code = (code << np.uint64(CODE_BITS)) | np.uint64(codes[start + step])
    return code


def _extend(codes: np.ndarray, query: np.ndarray, position: int, start: int, seed_length: int) -> tuple[int, int]:
    """Return the length of the maximal exact run through one seed hit, and where it starts."""
    left_query, left_text = start, position
    while left_query > 0 and left_text > 0 and codes[left_text - 1] == query[left_query - 1]:
        left_query -= 1
        left_text -= 1
    right_query, right_text = start + seed_length, position + seed_length
    while right_query < query.size and right_text < codes.size and codes[right_text] == query[right_query]:
        right_query += 1
        right_text += 1
    return right_query - left_query, left_text


@dataclass(frozen=True)
class AnchorCoverage:
    """How much of a peptide is spelled exactly by one protein, allowing gaps.

    A de novo sequence can be right at both ends and invented in the middle, because a tandem
    mass spectrum pins residue order only where consecutive backbone fragments are both observed.
    Such a peptide shares two short exact runs with its source and no long one, so the longest
    run misses it while the summed coverage does not.

    Attributes
    ----------
    covered : int
        Query residues inside a selected run.
    entry : str
        Protein that supplies them, empty when nothing reaches ``min_run``.
    runs : tuple of tuple of int
        Selected runs as ``(query_start, length, protein_offset)``, in query order.
    """

    covered: int
    entry: str
    runs: tuple[tuple[int, int, int], ...]


def _maximal_runs(
    text: ProteinText, query: np.ndarray, *, min_run: int, seed_cap: int
) -> dict[str, list[tuple[int, int, int]]]:
    """Return, per entry, the distinct maximal exact runs of at least ``min_run`` residues."""
    found: dict[str, set[tuple[int, int, int]]] = {}
    for start in range(query.size - min_run + 1):
        code = _pack(query, start, min_run)
        shift = np.uint64(CODE_BITS * (SEED_LENGTH - min_run))
        low = np.searchsorted(text.seeds, code << shift)
        high = np.searchsorted(text.seeds, (code + np.uint64(1)) << shift)
        if high - low > seed_cap:
            continue
        for position in text.seed_positions[low:high]:
            offset = int(position)
            left_query, left_text = start, offset
            while left_query > 0 and left_text > 0 and text.codes[left_text - 1] == query[left_query - 1]:
                left_query -= 1
                left_text -= 1
            right_query, right_text = start + min_run, offset + min_run
            while (
                right_query < query.size
                and right_text < text.codes.size
                and text.codes[right_text] == query[right_query]
            ):
                right_query += 1
                right_text += 1
            found.setdefault(text.entry_of(offset), set()).add((left_query, right_query - left_query, left_text))
    return {entry: sorted(runs) for entry, runs in found.items()}


def anchor_coverage(
    text: ProteinText,
    peptide: str,
    *,
    min_run: int = 5,
    max_gap: int = 40,
    seed_cap: int = SEED_CAP,
) -> AnchorCoverage:
    """Return the largest set of exact runs one protein can contribute in order.

    Runs are selected by a longest-increasing-subsequence pass so that the chosen ones do not
    overlap in the query, keep their order in the protein, and sit within ``max_gap`` residues of
    each other -- the constraint that separates two anchors of one peptide from two unrelated
    coincidences elsewhere in the same protein.

    Parameters
    ----------
    text : ProteinText
        Indexed protein text.
    peptide : str
        Query sequence.
    min_run : int
        Shortest run counted as an anchor. Below five, coverage saturates on noise.
    max_gap : int
        Largest allowed change in the query-to-protein offset between consecutive runs.
    seed_cap : int
        Runs seeded by a window occurring more often than this are skipped.

    Returns
    -------
    AnchorCoverage
        Best entry, its selected runs and the residues they cover.

    Example
    -------
    >>> from alphanovo.utils.near_match import anchor_coverage, build_protein_text
    >>> text = build_protein_text({"igkc": "RTVAAPSVFIFPPSDEQLKSGTASVVCLLNNFYPREAKVQWK"})
    >>> hit = anchor_coverage(text, "SGTASVVADKDTFWLNNFYPR")
    >>> hit.entry, hit.covered, hit.runs
    ('igkc', 14, ((0, 7, 19), (14, 7, 28)))
    >>> anchor_coverage(text, "HHHHHHHHHHHH").covered
    0
    """
    assert min_run >= 2, min_run
    assert min_run <= SEED_LENGTH, (min_run, SEED_LENGTH)
    query = encode(peptide)
    if query.size < min_run:
        return AnchorCoverage(0, "", ())
    best = AnchorCoverage(0, "", ())
    for entry, runs in _maximal_runs(text, query, min_run=min_run, seed_cap=seed_cap).items():
        chosen = _best_chain(runs, max_gap=max_gap)
        covered = sum(length for _, length, _ in chosen)
        if covered > best.covered:
            best = AnchorCoverage(covered, entry, chosen)
    return best


def _best_chain(runs: list[tuple[int, int, int]], *, max_gap: int) -> tuple[tuple[int, int, int], ...]:
    """Return the highest-coverage chain of non-overlapping, offset-consistent runs."""
    count = len(runs)
    score = [length for _, length, _ in runs]
    previous = [-1] * count
    for index in range(count):
        q_start, _, t_start = runs[index]
        for earlier in range(index):
            e_q, e_len, e_t = runs[earlier]
            if e_q + e_len > q_start or e_t + e_len > t_start:
                continue
            if abs((t_start - q_start) - (e_t - e_q)) > max_gap:
                continue
            if score[earlier] + runs[index][1] > score[index]:
                score[index] = score[earlier] + runs[index][1]
                previous[index] = earlier
    if not count:
        return ()
    tail = int(np.argmax(score))
    chain: list[tuple[int, int, int]] = []
    while tail >= 0:
        chain.append(runs[tail])
        tail = previous[tail]
    return tuple(reversed(chain))
