"""Rebuild panel (b) of the differential-centrifugation figure from our own data.

Panel (b) places four peptide classes along the centrifugation gradient by their
``log2(class / all)`` enrichment per fraction. We rebuild ALL FOUR classes ourselves
so every number is defensible, because the collaborator's host-secreted-defence source
catalogs are lost (its ``n`` is inconsistent: 823 rebuilt vs 4510 published).

Everything is matched with a single Aho-Corasick automaton built from the I/L-normalized
differential-centrifugation (DC) peptide universe. A DC peptide belongs to a class if it
occurs as a substring of at least one class sequence, matched within a single sequence
(no cross-sequence spans). This mirrors Peter's reference scripts ``dc_gmsc.py`` and
``build_fig5_dc_gradient.py``.

Class definitions
-----------------
Bacterial AMP
    DC peptides that substring-match any AMPSphere (bacterial antimicrobial peptide)
    sequence.
Bacterial smORF
    DC peptides that substring-match any GMSC human-gut smORF sequence, MINUS any that
    also substring-match the human proteome (bacterial-only), per ``dc_gmsc.py``.
Host histone
    DC peptides that substring-match human proteins that are TRUE CORE HISTONES
    (H1/H2A/H2B/H3/H4 families), selected by :func:`is_core_histone`. Non-histone enzymes
    whose names merely contain "histone" (deacetylase, methyltransferase, acetyltransferase,
    chaperone, ...) are explicitly excluded.
Host secreted defence
    DC peptides that substring-match human immunoglobulins, mucins, S100 proteins, or
    defensins, selected by :func:`is_host_defence`.

Enrichment
----------
For fractions ``ORDER = [500g, 2000g, 6000g, 18000g, Super]`` with per-fraction DC peptide
sets ``sets[speed]``::

    bg      = [len(sets[s]) for s in ORDER]
    bgprof  = [b / sum(bg) for b in bg]
    cnt     = [len(P & sets[s]) for s in ORDER]        # per-class peptide set P
    tot     = sum(cnt)
    enrichment[s] = log2((cnt[s] / tot) / bgprof[s])   if cnt[s] > 0 else NaN

Writes ``<output_root>/summary/dc_enrichment.csv`` with columns
``class,500g,2000g,6000g,18000g,Super,n`` where ``n = len(P)``.
"""

import glob
import gzip
import re
from collections import Counter
from collections.abc import Iterator
from math import log2, nan
from pathlib import Path

import ahocorasick
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.peptides import normalize_peptide_sequence
from alphanovo.utils.predictions import PredictionFilter, read_predictions

DEFAULT_OUTPUT_ROOT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations")
DEFAULT_PREDICTIONS_DIR = Path(
    "/fs/pool/pool-mann-projects/Peter/Masters_Thesis_RAW_files/alphanovo_inference_2026_07_03"
)
DEFAULT_AMPSPHERE = Path(
    "/fs/pool/pool-mann-projects/Peter_Microbpred/metalab_magnify_databases/"
    "bioactive_peptide_dbs/ampsphere_v2022-03.faa.gz"
)
DEFAULT_GMSC = Path(
    "/fs/pool/pool-mann-projects/Peter_Microbpred/metalab_magnify_databases/GMSC10.100AA.human_gut.fasta.gz"
)
DEFAULT_HUMAN_FASTA = Path("/fs/pool/pool-mann-projects/Peter/PeTr_TIMS/fasta/human_gut/uniprot.Homo_sapiens.fasta")

FRACTION_ORDER = ["500g", "2000g", "6000g", "18000g", "Super"]
MIN_SCORE = 0.9
MIN_LENGTH = 7
# Normalization is L->I, matching alphanovo.utils.peptides. Every peptide set and every
# scanned database below goes through it: collapsing the two sides in opposite directions
# yields an empty intersection that looks like a real biological result.

_GENE_RE = re.compile(r"GN=(\S+)")

# TRUE core histones. Protein name must begin "Core histone" or "Histone H1/H2A/H2B/H3/H4"
# (a space then "H<family>"), which excludes "Histone deacetylase", "Histone-lysine
# N-methyltransferase", "Histone acetyltransferase", "Histone chaperone" etc. (those read
# "Histone <lowercase>" or "Histone-..."). A "transcription factor" guard in is_core_histone
# additionally drops HINFP ("Histone H4 transcription factor") and Q16247 ("Histone H1
# transcription factor large subunit 2A"), zinc-finger TFs whose names merely start with the
# family prefix. The gene rule is an OR safety net anchored on the histone gene families; the
# H2A anchor excludes the token H2AP ("Huntingtin-interacting protein M", HYPM), the only
# non-histone gene starting with H2A, while retaining every real H2A gene (H2AC/B/J/L/X/Z*,
# H2AFJ/Y2, H2A.X, H2A/k).
_HISTONE_NAME_RE = re.compile(r"^(Core histone|Histone H(?:1|2A|2B|3|4))")
_HISTONE_GENE_RE = re.compile(
    r"^(?:HIST[123]|H1-\d|H2A(?!P(?:$|[^A-Za-z0-9]))|H2B|H3-\d|H3C\d|H3F\d|H3Y\d|H4C\d|H4-\d|MACROH2A)"
)

# Immunoglobulin chains only. A true antibody description starts with "Ig"/"Immunoglobulin"
# and names BOTH a real chain type (heavy/light/kappa/lambda or a heavy isotype) AND an
# antibody structural region (chain/variable/constant/joining/diversity); the JCHAIN component
# "J chain" is admitted directly. Requiring the structural region (not merely an isotype token
# followed by whitespace) is what rejects the non-antibody decoys the naive rule caught: FCAR
# ("Immunoglobulin alpha Fc receptor", a receptor), IGHMBP2 ("Immunoglobulin mu DNA binding
# protein 2", a helicase), IGLL ("Immunoglobulin lambda like polypeptide", surrogate light
# chain) and every "Immunoglobulin superfamily"/"Ig-like domain" entry. It still admits every
# V/D/J/C segment and heavy/light chain, including hyphenated isotypes ("gamma-1 heavy chain").
_IG_PREFIX_RE = re.compile(r"^(?:Ig|Immunoglobulin)\b")
_IG_CHAIN_TYPES = frozenset({"heavy", "light", "kappa", "lambda", "gamma", "alpha", "mu", "delta", "epsilon"})
_IG_REGION_WORDS = frozenset({"chain", "variable", "constant", "joining", "diversity"})
_WORD_RE = re.compile(r"[A-Za-z]+")
# Real mucins are "Mucin-<digit>"; "Mucin-like protein" is excluded by requiring a digit.
_MUCIN_NAME_RE = re.compile(r"^Mucin-\d")
_MUCIN_GENE_RE = re.compile(r"^MUC\d")
# Calcium-binding S100 family only. "Protein S100-A8" / "S100 calcium binding protein A2".
# Excludes "S100P-binding protein" (S100PBP), which the bare GN=S100* anchor would wrongly admit.
_S100_NAME_RE = re.compile(r"^(?:Protein S100|S100 calcium[- ]binding protein)")

app = typer.Typer(add_completion=False, help=__doc__)


def _header_fields(header: str) -> tuple[str, str]:
    """Split a UniProt FASTA header into its protein-name and gene-name fields.

    Parameters
    ----------
    header : str
        Header line with the leading ``>`` already stripped, e.g.
        ``"sp|P0C0S8|H2A1_HUMAN Histone H2A type 1 OS=Homo sapiens OX=9606 GN=H2AC11 PE=1 SV=2"``.

    Returns
    -------
    tuple[str, str]
        ``(description, gene)`` where ``description`` is the protein name between the
        entry id and ``" OS="`` and ``gene`` is the ``GN=`` value (empty when absent).

    Example
    -------
    >>> _header_fields("sp|P0C0S8|H2A1_HUMAN Histone H2A type 1 OS=Homo sapiens OX=9606 GN=H2AC11 PE=1 SV=2")
    ('Histone H2A type 1', 'H2AC11')
    """
    space = header.find(" ")
    remainder = header[space + 1 :] if space != -1 else ""
    os_index = remainder.find(" OS=")
    description = remainder[:os_index] if os_index != -1 else remainder
    gene_match = _GENE_RE.search(header)
    gene = gene_match.group(1) if gene_match else ""
    return description, gene


def is_core_histone(header: str) -> bool:
    """Return whether a human FASTA header describes a TRUE core histone.

    A protein is a core histone when its protein name begins with ``"Core histone"`` or
    ``"Histone H1/H2A/H2B/H3/H4"``, or its gene name belongs to a histone gene family
    (``HIST1/2/3`` clusters, ``H1-*``, ``H2A*``, ``H2B*``, ``H3-*``/``H3C*``/``H3F*``/``H3Y*``,
    ``H4C*``/``H4-*``, ``MACROH2A*``). Non-histone enzymes whose names merely contain
    "histone" are excluded because they read ``"Histone deacetylase"``,
    ``"Histone-lysine N-methyltransferase"``, ``"Histone acetyltransferase"``,
    ``"Histone chaperone ..."`` (i.e. not ``"Histone H<family>"``) and carry non-histone
    gene names (``HDAC*``, ``KMT*``, ``KAT*``, ...). Two further decoys share a core-histone
    name prefix and are removed explicitly: HINFP and Q16247, both zinc-finger transcription
    factors named ``"Histone H4/H1 transcription factor ..."`` (dropped by the
    "transcription factor" guard, which no real core histone name contains), and the gene
    ``H2AP`` ("Huntingtin-interacting protein M", the sole non-histone ``H2A*`` gene, excluded
    by the gene anchor).

    Parameters
    ----------
    header : str
        UniProt FASTA header with the leading ``>`` stripped.

    Returns
    -------
    bool
        ``True`` if the entry is a core histone.

    Example
    -------
    >>> is_core_histone("sp|P62805|H4_HUMAN Histone H4 OS=Homo sapiens OX=9606 GN=H4C1 PE=1 SV=2")
    True
    >>> is_core_histone("sp|Q13547|HDAC1_HUMAN Histone deacetylase 1 OS=Homo sapiens GN=HDAC1")
    False
    >>> is_core_histone("sp|Q9BQA5|HINFP_HUMAN Histone H4 transcription factor GN=HINFP")
    False
    >>> is_core_histone("sp|O75409|HYPM_HUMAN Huntingtin-interacting protein M GN=H2AP")
    False
    """
    description, gene = _header_fields(header)
    if "transcription factor" in description.lower():
        return False
    return bool(_HISTONE_NAME_RE.match(description) or _HISTONE_GENE_RE.match(gene))


def _is_immunoglobulin(description: str) -> bool:
    """Return whether a protein name describes a genuine immunoglobulin chain.

    The name must start with ``"Ig"`` or ``"Immunoglobulin"`` and either contain the
    ``"J chain"`` (JCHAIN) component or name BOTH a real chain type
    (:data:`_IG_CHAIN_TYPES`) and an antibody structural region (:data:`_IG_REGION_WORDS`).
    This keeps every V/D/J/C segment and heavy/light chain (including hyphenated isotypes such
    as ``"gamma-1 heavy chain"``) while rejecting non-antibody decoys that merely start with
    the Ig prefix: ``"Immunoglobulin alpha Fc receptor"`` (FCAR),
    ``"Immunoglobulin mu DNA binding protein 2"`` (IGHMBP2),
    ``"Immunoglobulin lambda like polypeptide"`` (IGLL), and every
    ``"Immunoglobulin superfamily"``/``"Ig-like domain"`` entry.

    Parameters
    ----------
    description : str
        UniProt protein-name field (the text between the entry id and ``" OS="``).

    Returns
    -------
    bool
        ``True`` if the description is an immunoglobulin chain.

    Example
    -------
    >>> _is_immunoglobulin("Immunoglobulin heavy constant gamma 1")
    True
    >>> _is_immunoglobulin("Immunoglobulin J chain")
    True
    >>> _is_immunoglobulin("Immunoglobulin alpha Fc receptor")
    False
    >>> _is_immunoglobulin("Immunoglobulin mu DNA binding protein 2")
    False
    """
    if not _IG_PREFIX_RE.match(description):
        return False
    if "J chain" in description:
        return True
    words = {word.lower() for word in _WORD_RE.findall(description)}
    return bool(words & _IG_CHAIN_TYPES) and bool(words & _IG_REGION_WORDS)


def is_host_defence(header: str) -> bool:
    """Return whether a human FASTA header describes a secreted host-defence protein.

    The secreted-defence set is immunoglobulins, mucins, S100 proteins, and defensins,
    curated to avoid the false positives that bare gene-name anchors would admit:

    - Immunoglobulin: :func:`_is_immunoglobulin` — the name starts with ``"Ig"``/
      ``"Immunoglobulin"`` and names both a real chain type and an antibody structural region
      (or is the ``"J chain"``). Rejects the receptor ``FCAR`` ("Immunoglobulin alpha Fc
      receptor"), the helicase ``IGHMBP2`` ("Immunoglobulin mu DNA binding protein 2"), the
      surrogate light chain ``IGLL`` ("Immunoglobulin lambda like polypeptide"), and every
      ``"Immunoglobulin superfamily"``/``"Ig-like domain"`` entry.
    - Mucin: protein name ``"Mucin-<digit>"`` or gene name ``MUC<digit>``. Rejects
      ``"Mucin-like protein"`` / ``MUCL*``.
    - S100: protein name ``"Protein S100..."`` or ``"S100 calcium(-| )binding protein..."``.
      Rejects ``S100PBP`` ("S100P-binding protein"), which ``GN=S100*`` would wrongly admit.
    - Defensin: protein name contains "defensin" (case-insensitive). Rejects ``DEF6``/``DEF8``
      ("Differentially expressed in FDCP 6/8"), which ``GN=DEF*`` would wrongly admit.

    Parameters
    ----------
    header : str
        UniProt FASTA header with the leading ``>`` stripped.

    Returns
    -------
    bool
        ``True`` if the entry is an immunoglobulin, mucin, S100 protein, or defensin.

    Example
    -------
    >>> is_host_defence("sp|P01591|IGJ_HUMAN Immunoglobulin J chain OS=Homo sapiens OX=9606 GN=JCHAIN PE=1 SV=4")
    True
    >>> is_host_defence("sp|Q96FQ6|S10AG_HUMAN S100P-binding protein OS=Homo sapiens OX=9606 GN=S100PBP PE=1 SV=1")
    False
    """
    description, gene = _header_fields(header)
    if _is_immunoglobulin(description):
        return True
    if _MUCIN_NAME_RE.match(description) or _MUCIN_GENE_RE.match(gene):
        return True
    if _S100_NAME_RE.match(description):
        return True
    return "defensin" in description.lower()


def _confident_peptides(predictions_csv: Path) -> set[str]:
    """Return the confident I/L-collapsed peptides of one prediction run.

    Parameters
    ----------
    predictions_csv : Path
        AlphaNovo ``*_predictions.csv``.

    Returns
    -------
    set[str]
        Distinct top-beam peptides with ``score >= 0.9``, normalized, length ``>= 7``.
    """
    frame, _counts, _schema = read_predictions(
        predictions_csv,
        PredictionFilter(min_score=MIN_SCORE, min_length=MIN_LENGTH),
    )
    return set(frame["peptide_norm"])


def _fraction_of(filename: str) -> str | None:
    """Map a DC run filename to its centrifugation fraction, or ``None`` if unmatched."""
    if "_Super_" in filename:
        return "Super"
    if "_18000g_" in filename:
        return "18000g"
    if "_6000g_" in filename:
        return "6000g"
    if "_2000g_" in filename:
        return "2000g"
    if re.search(r"_DC_[A-H]1", filename):
        return "500g"
    return None


def _fraction_peptide_sets(predictions_dir: Path) -> dict[str, set[str]]:
    """Union the confident peptides of every run into its centrifugation fraction."""
    fractions: dict[str, set[str]] = {}
    for path_str in sorted(glob.glob(str(predictions_dir / "*_JoMu_SA_DC_*_predictions.csv"))):
        path = Path(path_str)
        fraction = _fraction_of(path.name)
        if fraction is None:
            logger.warning(f"Unmatched DC run skipped: {path.name}")
            continue
        fractions.setdefault(fraction, set()).update(_confident_peptides(path))
    return fractions


def _reproducible_peptides(predictions_dir: Path, fraction: str, min_runs: int = 2) -> set[str]:
    """Peptides confidently seen in at least ``min_runs`` runs of one fraction.

    This reproduces the collaborator's reproducibility filter (``dc_build_sets.py``):
    a peptide qualifies for the "strict" analysis only if it recurs across replicate
    runs of the supernatant or the fine (18000g) pellet, not from a single run.

    Parameters
    ----------
    predictions_dir : Path
        Directory of ``*_JoMu_SA_DC_*_predictions.csv`` runs.
    fraction : str
        The centrifugation fraction to count replicate detections in.
    min_runs : int
        Minimum number of runs a peptide must appear in.

    Returns
    -------
    set[str]
        I/L-collapsed peptides detected in at least ``min_runs`` runs of ``fraction``.
    """
    counts: Counter[str] = Counter()
    for path in sorted(Path(predictions_dir).glob("*_JoMu_SA_DC_*_predictions.csv")):
        if _fraction_of(path.name) != fraction:
            continue
        counts.update(_confident_peptides(path))
    return {peptide for peptide, runs in counts.items() if runs >= min_runs}


def _build_automaton(peptides: set[str]) -> ahocorasick.Automaton:
    """Build one Aho-Corasick automaton over the I/L-normalized DC peptide universe."""
    automaton = ahocorasick.Automaton()
    for peptide in peptides:
        automaton.add_word(peptide, peptide)
    automaton.make_automaton()
    return automaton


def _iter_fasta_records(path: Path, *, gzipped: bool) -> Iterator[tuple[str, str]]:
    """Yield ``(header, sequence)`` pairs from a (optionally gzipped) FASTA file.

    ``header`` has the leading ``>`` stripped; ``sequence`` is the concatenated residue
    lines with surrounding whitespace removed.
    """
    opener = gzip.open if gzipped else open
    header: str | None = None
    chunks: list[str] = []
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header = line[1:].strip()
                chunks = []
            else:
                chunks.append(line.strip())
    if header is not None:
        yield header, "".join(chunks)


def _scan_database(automaton: ahocorasick.Automaton, path: Path) -> set[str]:
    """Return DC peptides that substring-match any sequence in a gzipped FASTA database."""
    hits: set[str] = set()
    for _, sequence in _iter_fasta_records(path, gzipped=True):
        collapsed = normalize_peptide_sequence(sequence)
        for _, peptide in automaton.iter(collapsed):
            hits.add(peptide)
    return hits


def _scan_human_proteome(automaton: ahocorasick.Automaton, human_fasta: Path) -> tuple[set[str], set[str], set[str]]:
    """Scan the human proteome once, returning all-protein, histone, and defence hit sets.

    Parameters
    ----------
    automaton : ahocorasick.Automaton
        Automaton over the I/L-normalized DC peptide universe.
    human_fasta : Path
        UniProt human proteome FASTA (plain text, with headers).

    Returns
    -------
    tuple[set[str], set[str], set[str]]
        ``(all_hits, histone_hits, defence_hits)``: DC peptides that substring-match any
        human protein, only core histones (:func:`is_core_histone`), and only secreted
        host-defence proteins (:func:`is_host_defence`), respectively.
    """
    all_hits: set[str] = set()
    histone_hits: set[str] = set()
    defence_hits: set[str] = set()
    for header, sequence in _iter_fasta_records(human_fasta, gzipped=False):
        collapsed = normalize_peptide_sequence(sequence)
        matches = {peptide for _, peptide in automaton.iter(collapsed)}
        if not matches:
            continue
        all_hits |= matches
        if is_core_histone(header):
            histone_hits |= matches
        if is_host_defence(header):
            defence_hits |= matches
    return all_hits, histone_hits, defence_hits


def _class_enrichment(peptides: set[str], fractions: dict[str, set[str]], bgprof: list[float]) -> list[float]:
    """Return the per-fraction ``log2(class / all)`` enrichment for one class.

    Parameters
    ----------
    peptides : set[str]
        The class peptide set ``P``.
    fractions : dict[str, set[str]]
        Per-fraction DC peptide universe, keyed by every speed in ``FRACTION_ORDER``.
    bgprof : list[float]
        Background per-fraction share ``len(sets[s]) / sum(len(sets))`` in ``FRACTION_ORDER``.

    Returns
    -------
    list[float]
        ``log2((cnt[s] / tot) / bgprof[s])`` per fraction, ``NaN`` where ``cnt[s] == 0``.
    """
    cnt = [len(peptides & fractions[speed]) for speed in FRACTION_ORDER]
    tot = sum(cnt)
    return [log2((c / tot) / prof) if c > 0 else nan for c, prof in zip(cnt, bgprof, strict=True)]


def _write_enrichment_table(
    classes: list[tuple[str, set[str]]],
    fractions: dict[str, set[str]],
    bgprof: list[float],
    destination: Path,
    label: str,
) -> None:
    """Compute per-class enrichment and write the panel (b) CSV for one analysis variant."""
    rows: list[dict[str, object]] = []
    for name, peptides in classes:
        enrichment = _class_enrichment(peptides, fractions, bgprof)
        row: dict[str, object] = {"class": name}
        row.update({speed: round(value, 4) for speed, value in zip(FRACTION_ORDER, enrichment, strict=True)})
        row["n"] = len(peptides)
        rows.append(row)
        formatted = " ".join(f"{speed}={value:+.3f}" for speed, value in zip(FRACTION_ORDER, enrichment, strict=True))
        logger.info(f"[{label}] {name}: n={len(peptides)} enrichment[{formatted}]")

    table = pd.DataFrame(rows, columns=["class", *FRACTION_ORDER, "n"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False, na_rep="NaN")
    logger.info(f"Wrote {destination}")


@app.command()
def build(  # noqa: PLR0913
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    predictions_dir: Path = DEFAULT_PREDICTIONS_DIR,
    ampsphere: Path = DEFAULT_AMPSPHERE,
    gmsc: Path = DEFAULT_GMSC,
    human_fasta: Path = DEFAULT_HUMAN_FASTA,
    out: Path | None = typer.Option(
        None,
        help="Destination CSV. Defaults to <output_root>/summary/dc_enrichment.csv.",
    ),
) -> None:
    """Write panel (b) class-enrichment table, rebuilt from our own data."""
    fractions = _fraction_peptide_sets(predictions_dir)
    if not fractions:
        raise RuntimeError(f"no DC prediction runs found under {predictions_dir}")
    missing = [speed for speed in FRACTION_ORDER if speed not in fractions]
    if missing:
        raise RuntimeError(f"missing DC fractions {missing}; found {sorted(fractions)}")

    all_peptides = set().union(*fractions.values())
    logger.info(f"{len(all_peptides):,} distinct DC peptides across {len(fractions)} fractions")
    automaton = _build_automaton(all_peptides)

    amp = _scan_database(automaton, ampsphere)
    logger.info(f"Bacterial AMP: {len(amp):,} DC peptides substring-match AMPSphere")

    gmsc_hits = _scan_database(automaton, gmsc)
    human_all, histone, defence = _scan_human_proteome(automaton, human_fasta)
    smorf = gmsc_hits - human_all
    logger.info(
        f"Bacterial smORF: {len(gmsc_hits):,} GMSC hits - {len(gmsc_hits & human_all):,} human = {len(smorf):,}"
    )
    logger.info(f"Host histone: {len(histone):,} core-histone hits ({len(human_all):,} total human hits)")
    logger.info(f"Host secreted defence: {len(defence):,} Ig/mucin/S100/defensin hits")

    classes = [
        ("Bacterial AMP", amp),
        ("Bacterial smORF", smorf),
        ("Host histone", histone),
        ("Host secreted defence", defence),
    ]

    bg = [len(fractions[speed]) for speed in FRACTION_ORDER]
    total_bg = sum(bg)
    bgprof = [b / total_bg for b in bg]

    destination = out if out is not None else output_root / "summary" / "dc_enrichment.csv"
    _write_enrichment_table(classes, fractions, bgprof, destination, "neutral")

    # Strict variant (the collaborator's recipe): keep only peptides reproducibly detected
    # in the supernatant or the fine pellet before labeling, so each class is small and
    # specific. Sharper curves, but the selection uses the same extreme fractions the
    # enrichment then measures, so read the two side by side rather than either alone.
    reproducible = _reproducible_peptides(predictions_dir, "Super") | _reproducible_peptides(predictions_dir, "18000g")
    logger.info(f"Reproducible subset (>=2 Super or >=2 18000g runs): {len(reproducible):,} peptides")
    strict_classes = [(name, peptides & reproducible) for name, peptides in classes]
    _write_enrichment_table(
        strict_classes, fractions, bgprof, destination.with_name(f"{destination.stem}_strict.csv"), "strict"
    )


if __name__ == "__main__":
    app()
