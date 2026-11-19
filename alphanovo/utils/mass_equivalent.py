"""Mass-equivalent amino acid substitution utilities.

De novo sequencing can confuse mass-equivalent amino acid combinations:
single AA <-> di-AA pairs (e.g. N <-> GG, Q <-> AG) and di-AA <-> di-AA
pairs (e.g. AD <-> EG), plus one-directional deamidation reversions
(predicted D -> reference N, predicted E -> reference Q). Carbamidomethyl on
an amine or a methionine has the composition of a glycine residue, so a
prediction can also carry one glycine that the reference lacks. This module generates the
mass-equivalent variants of a peptide, optionally composing several
substitutions, and can check them against a set of known sequences or a FASTA
proteome.
"""

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from itertools import product

from alphabase.constants.aa import calc_AA_masses
from loguru import logger

from alphanovo.constants import INSTRUMENT_MASS_TOL_DA
from alphanovo.utils.fasta_mapping import matched_peptides, scan_protein_slices
from alphanovo.utils.peptides import normalize_peptide_sequence

STANDARD_AMINO_ACIDS = "GAVLIPFWMSTCYHDENQKR"
AA_MASS: dict[str, float] = {
    aa: float(mass) for aa, mass in zip(STANDARD_AMINO_ACIDS, calc_AA_masses(STANDARD_AMINO_ACIDS), strict=True)
}
CAM_MODIFICATION = "Carbamidomethyl@C"
# Alkylation of cysteines with iodoacetamide or chloroacetamide also adds carbamidomethyl to
# peptide N-termini, to lysine and histidine side chains and to methionine. The group has the
# composition of a glycine residue, so a prediction spells it as a leading G ("^" anchors a
# fragment to the peptide start) or as a G on either side of the modified residue. Each entry
# removes that glycine.
CARBAMIDOMETHYL_REVERSIONS: dict[str, tuple[str, ...]] = {
    "^G": ("",),
    "GK": ("K",),
    "KG": ("K",),
    "GH": ("H",),
    "HG": ("H",),
    "GM": ("M",),
    "MG": ("M",),
}


@dataclass(frozen=True, slots=True)
class MassEquivalentSearchOptions:
    """Options for attributing peptides to a FASTA by mass equivalence.

    Parameters
    ----------
    max_substitutions : int
        Swap-table substitutions composed per variant. Zero generates no
        substitution variants, so only the exact sequence (with ``include_exact``)
        and modification-derived variants are searched.
    include_exact : bool
        Search the normalized original peptide as well as its variants.
    chunk_size : int | None
        Original peptides expanded per search batch. By default, all peptides
        are searched together.
    batch_workers : int | None
        Concurrent candidate batches, each generating variants and searching the
        full reference. One uses reference-slice parallelism. By default,
        chunked searches distribute candidate batches across the requested workers.
    carbamidomethyl_amines : bool
        The sample is alkylated with iodoacetamide or chloroacetamide. Each peptide is also
        searched without one glycine at its start or beside a lysine, histidine or methionine
        (:data:`CARBAMIDOMETHYL_REVERSIONS`); the removal is one of the
        ``max_substitutions`` and composes with swaps in either order. A predicted
        carbamidomethyl cysteine is not expanded into ``CG`` or ``GC``, because that
        spelling needs a free reference cysteine. Turn it off for samples without
        alkylation.
    """

    max_substitutions: int = 1
    include_exact: bool = False
    chunk_size: int | None = None
    batch_workers: int | None = None
    carbamidomethyl_amines: bool = True

    def __post_init__(self) -> None:
        if self.max_substitutions < 0:
            raise ValueError(f"max_substitutions must be non-negative, got {self.max_substitutions}")


def _mass_equivalent_pairs() -> list[tuple[str, str]]:
    """Enumerate ordered fragment pairs of equal mass within ``INSTRUMENT_MASS_TOL_DA``.

    Covers single residue against di-residue (N <-> GG) and di-residue against
    di-residue (AD <-> EG). Pairs that differ only by I/L are skipped, since the
    I/L normalizer already collapses those.
    """
    di_combos: dict[str, float] = {}
    for a1, a2 in product(AA_MASS, repeat=2):
        di_combos[a1 + a2] = AA_MASS[a1] + AA_MASS[a2]

    pairs: list[tuple[str, str]] = []
    for aa, single_mass in AA_MASS.items():
        for combo, combo_mass in di_combos.items():
            if abs(single_mass - combo_mass) < INSTRUMENT_MASS_TOL_DA:
                pairs.append((aa, combo))
                pairs.append((combo, aa))

    combos = list(di_combos)
    for i, first in enumerate(combos):
        for second in combos[i + 1 :]:
            if abs(di_combos[first] - di_combos[second]) < INSTRUMENT_MASS_TOL_DA and normalize_peptide_sequence(
                first
            ) != normalize_peptide_sequence(second):
                pairs.append((first, second))
                pairs.append((second, first))

    return pairs


def build_swap_table() -> dict[str, tuple[str, ...]]:
    """Build the mass-equivalent substitution table.

    Maps each 1- or 2-residue fragment to the fragments of equal mass that may
    replace it. Both sides are I/L-normalized, since I and L are indistinguishable
    by mass, so lookups work directly on normalized peptides.

    Deamidation reversions are included one-directionally: a predicted D or E
    may be a deamidated N or Q (a deamidated residue is mass-identical to its
    acidic counterpart, so the model transcribes it as D/E), hence D -> N and
    E -> Q. The reverse direction is excluded - an unmodified N or Q weighs
    0.984 Da less than D or E, so a predicted N/Q is never a reference D/E.

    Returns
    -------
    dict[str, tuple[str, ...]]
        Fragment to its mass-equivalent replacements.
    """
    table: dict[str, set[str]] = defaultdict(set)
    for original, replacement in _mass_equivalent_pairs():
        fragment = normalize_peptide_sequence(original)
        equivalent = normalize_peptide_sequence(replacement)
        if fragment != equivalent:
            table[fragment].add(equivalent)
    table["D"].add("N")
    table["E"].add("Q")
    return {fragment: tuple(sorted(values)) for fragment, values in table.items()}


def _single_substitution_variants(peptide: str, swap_table: dict[str, tuple[str, ...]]) -> set[str]:
    """Apply every table substitution once, at every position.

    A fragment prefixed with ``^`` is replaced only at the peptide start. Empty
    variants are dropped.
    """
    variants: set[str] = set()
    length = len(peptide)
    for pos in range(length):
        for fragment_len in (1, 2):
            if pos + fragment_len > length:
                break
            fragment = peptide[pos : pos + fragment_len]
            replacements = swap_table.get(fragment, ())
            if pos == 0:
                replacements += swap_table.get("^" + fragment, ())
            prefix = peptide[:pos]
            suffix = peptide[pos + fragment_len :]
            for replacement in replacements:
                variant = prefix + replacement + suffix
                if variant and variant != peptide:
                    variants.add(variant)
    return variants


def _with_reversions(
    swap_table: dict[str, tuple[str, ...]], reversions: dict[str, tuple[str, ...]]
) -> dict[str, tuple[str, ...]]:
    """Add one-directional reversions to a swap table without dropping its own replacements."""
    merged = dict(swap_table)
    for fragment, replacements in reversions.items():
        merged[fragment] = tuple(sorted({*merged.get(fragment, ()), *replacements}))
    return merged


def generate_variants(
    peptide: str,
    swap_table: dict[str, tuple[str, ...]],
    max_substitutions: int = 1,
) -> set[str]:
    """Generate mass-equivalent variants of a peptide.

    Walks the peptide once per substitution round and looks up the 1- and
    2-residue fragment at each position, rather than scanning the whole swap
    table per position. Rounds beyond the first are applied to the variants
    produced by the previous round, so a reference peptide differing by several
    independent confusions is still reached -- a doubly deamidated peptidoform,
    or a sequence carrying both a deamidation and an N/GG confusion. The variant
    count grows steeply with the depth, so callers searching large panels should
    raise it deliberately.

    Parameters
    ----------
    peptide : str
        Peptide sequence (upper-case, I/L-normalized).
    swap_table : dict[str, tuple[str, ...]]
        Swap table from :func:`build_swap_table`.
    max_substitutions : int
        Number of substitutions that may be composed. Must be at least 1.

    Returns
    -------
    set[str]
        Variant sequences, I/L-normalized, excluding the original.

    Example
    -------
    >>> from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants
    >>> table = build_swap_table()
    >>> "VEIIANDQGNR" in generate_variants("VEIIANDQGDR", table)
    True
    >>> "VEIIANNQGNR" in generate_variants("VEIIANDQGDR", table)
    False
    >>> "VEIIANNQGNR" in generate_variants("VEIIANDQGDR", table, max_substitutions=2)
    True
    """
    if max_substitutions < 1:
        raise ValueError(f"max_substitutions must be at least 1, got {max_substitutions}")
    return set().union(*variants_by_depth(peptide, swap_table, max_substitutions))


def variants_by_depth(
    peptide: str,
    swap_table: dict[str, tuple[str, ...]],
    max_substitutions: int,
) -> Iterator[set[str]]:
    """Yield the mass-equivalent variants of a peptide by the fewest substitutions that reach them.

    The first set holds the variants one substitution away, the next those first reached with
    two, and so on up to ``max_substitutions``. Each depth is generated only when the caller asks
    for it, and the iteration stops early when a depth adds nothing new.

    Parameters
    ----------
    peptide : str
        Peptide sequence (upper-case, I/L-normalized).
    swap_table : dict[str, tuple[str, ...]]
        Swap table from :func:`build_swap_table`.
    max_substitutions : int
        Deepest substitution count; zero yields nothing.

    Yields
    ------
    set[str]
        Variants first reached at the next substitution count, excluding the original.

    Example
    -------
    >>> from alphanovo.utils.mass_equivalent import build_swap_table, variants_by_depth
    >>> one, two = variants_by_depth("VEIIANDQGDR", build_swap_table(), 2)
    >>> "VEIIANDQGNR" in one, "VEIIANNQGNR" in one, "VEIIANNQGNR" in two
    (True, False, True)
    """
    assert "L" not in peptide, f"peptide not I/L-normalized: {peptide}"
    seen = {peptide}
    frontier = {peptide}
    for _ in range(max_substitutions):
        frontier = {v for current in frontier for v in _single_substitution_variants(current, swap_table)} - seen
        if not frontier:
            return
        seen |= frontier
        yield frontier


def _modified_token_residue(token: str) -> str:
    """Return the modified residue encoded by an alphabase-style token."""
    if "@" not in token:
        raise ValueError(f"Modified peptide token is missing '@': [{token}]")
    location = token.rsplit("@", maxsplit=1)[1]
    residue = location.split("^", maxsplit=1)[0].strip()
    if residue in AA_MASS:
        return residue
    if residue in {"Any_N-term", "Any_C-term", "Protein_N-term", "Protein_C-term"}:
        return ""
    raise ValueError(f"Modified peptide token does not identify a residue: [{token}]")


def generate_modified_mass_equivalent_variants(modified: str) -> set[str]:
    """Generate mass-equivalent variants from a modified peptide string.

    Carbamidomethylated cysteine is expanded independently into ``CG`` and
    ``GC`` at each modified site, which assumes a free cysteine in the reference
    and so applies to samples without alkylation. Other residue-specific modification tokens are
    restored to their underlying amino acid, so ``[Oxidation@M]`` contributes
    ``M`` instead of being stripped.

    Parameters
    ----------
    modified : str
        Detokenized peptide containing bracketed modification tokens such as
        ``PEP[Carbamidomethyl@C][Oxidation@M]IDE``.

    Returns
    -------
    set[str]
        All generated variants.

    Raises
    ------
    ValueError
        If a bracketed modification token is malformed or does not encode a
        residue/terminal location.
    """
    alternatives: list[tuple[str, ...]] = []
    index = 0
    while index < len(modified):
        char = modified[index]
        if char != "[":
            alternatives.append((char,))
            index += 1
            continue

        depth = 1
        for end in range(index + 1, len(modified)):
            if modified[end] == "[":
                depth += 1
            elif modified[end] == "]":
                depth -= 1
            if depth == 0:
                break
        else:
            raise ValueError(f"Modified peptide token is missing closing bracket: {modified}")
        token = modified[index + 1 : end]
        if token == CAM_MODIFICATION:
            alternatives.append(("CG", "GC"))
        else:
            alternatives.append((_modified_token_residue(token),))
        index = end + 1

    return {"".join(parts) for parts in product(*alternatives)}


def variant_map(
    peptides: list[str],
    table: dict[str, tuple[str, ...]],
    peptide_to_modified: dict[str, set[str]] | None,
    options: MassEquivalentSearchOptions,
) -> dict[str, set[str]]:
    """Map normalized search variants to the original peptides that generated them.

    Includes substitution and modification-derived variants, plus exact sequences
    when requested, so shared variant hits can be attributed to every source peptide.

    Parameters
    ----------
    peptides : list of str
        Peptides to expand.
    table : dict of str to tuple of str
        Swap table from :func:`build_swap_table`.
    peptide_to_modified : dict of str to set of str, or None
        Modified prediction strings giving modification-specific variants.
    options : MassEquivalentSearchOptions
        Substitution depth, whether to include the exact sequence and whether the
        sample is alkylated.

    Returns
    -------
    dict of str to set of str
        Variant mapped to the peptides that generate it.
    """
    if options.carbamidomethyl_amines:
        table = _with_reversions(table, CARBAMIDOMETHYL_REVERSIONS)
    variant_to_peptides: dict[str, set[str]] = {}
    for peptide in peptides:
        normalized = normalize_peptide_sequence(peptide)
        if options.include_exact:
            variant_to_peptides.setdefault(normalized, set()).add(peptide)
        for variant in set().union(*variants_by_depth(normalized, table, options.max_substitutions)):
            variant_to_peptides.setdefault(variant, set()).add(peptide)
        if peptide_to_modified and not options.carbamidomethyl_amines:
            for modified in peptide_to_modified.get(peptide, ()):
                for variant in generate_modified_mass_equivalent_variants(modified):
                    normalized_variant = normalize_peptide_sequence(variant)
                    variant_to_peptides.setdefault(normalized_variant, set()).add(peptide)
    return variant_to_peptides


def build_mass_equivalent_variant_map(
    peptides: Iterable[str],
    peptide_to_modified: Mapping[str, Iterable[str]] | None = None,
    *,
    max_substitutions: int = 2,
    include_exact: bool = False,
) -> dict[str, set[str]]:
    """Map mass-equivalent sequence variants to their source peptides.

    Parameters
    ----------
    peptides : collections.abc.Iterable[str]
        Unmodified peptide sequences.
    peptide_to_modified : collections.abc.Mapping[str, collections.abc.Iterable[str]] | None
        Optional modified predictions used to expand carbamidomethylated cysteine into ``CG`` and
        ``GC``.
    max_substitutions : int, optional
        Mass-equivalent substitutions composed per generated variant.
    include_exact : bool, optional
        Include each normalized original peptide in the returned map.

    Returns
    -------
    dict[str, set[str]]
        I/L-normalized sequence variant mapped to original peptide strings.
    """
    if max_substitutions < 1:
        raise ValueError(f"max_substitutions must be at least 1, got {max_substitutions}")
    peptide_list = list(peptides)
    modified = (
        None
        if peptide_to_modified is None
        else {peptide: set(values) for peptide, values in peptide_to_modified.items()}
    )
    return variant_map(
        peptide_list,
        build_swap_table(),
        modified,
        MassEquivalentSearchOptions(
            max_substitutions=max_substitutions,
            include_exact=include_exact,
        ),
    )


def find_mass_equivalent_matches(
    peptides: set[str],
    fasta: dict[str, str],
    peptide_to_modified: dict[str, set[str]] | None = None,
    options: MassEquivalentSearchOptions | None = None,
    workers: int = 1,
) -> set[str]:
    """Find peptides explained by exact or mass-equivalent FASTA matches.

    Parameters
    ----------
    peptides : set[str]
        Original peptides to attribute to the FASTA.
    fasta : dict[str, str]
        Parsed FASTA mapping.
    peptide_to_modified : dict[str, set[str]] | None, optional
        Modified prediction strings used to generate modification-specific
        mass-equivalent variants.
    options : MassEquivalentSearchOptions | None, optional
        Variant generation and batching settings.
    workers : int, optional
        Processes used for reference or batch parallelism. With explicit
        ``batch_workers``, one batch worker enables parallel reference scans.
        Otherwise chunked searches split batches across these workers.

    Returns
    -------
    set[str]
        Original peptides explained by the FASTA.
    """
    return set(matching_mass_equivalent_variants(peptides, fasta, peptide_to_modified, options, workers))


def matching_mass_equivalent_variants(
    peptides: set[str] | list[str],
    fasta: dict[str, str],
    peptide_to_modified: dict[str, set[str]] | None = None,
    options: MassEquivalentSearchOptions | None = None,
    workers: int = 1,
) -> dict[str, set[str]]:
    """Map original peptides to their mass-equivalent variants found in a FASTA.

    Parameters
    ----------
    peptides : set or list of str
        Original peptides to attribute to the FASTA.
    fasta : dict of str to str
        Reference protein sequences keyed by identifier.
    peptide_to_modified : dict of str to set of str, optional
        Modified prediction strings giving modification-specific variants.
    options : MassEquivalentSearchOptions, optional
        Variant generation and batching settings.
    workers : int, optional
        Processes available for reference scans or batch parallelism.

    Returns
    -------
    dict of str to set of str
        Each explained peptide mapped to its I/L-normalized matching variants.
    """
    if not peptides:
        return {}
    options = options or MassEquivalentSearchOptions()
    if options.chunk_size is not None and options.chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {options.chunk_size}")
    if options.batch_workers is not None and options.batch_workers < 1:
        raise ValueError(f"batch_workers must be positive, got {options.batch_workers}")

    table = build_swap_table()
    ordered = sorted(peptides)
    batch_size = options.chunk_size or len(ordered)
    chunk_count = (len(ordered) + batch_size - 1) // batch_size
    batch_workers = options.batch_workers
    if batch_workers is None:
        batch_workers = workers if options.chunk_size is not None else 1
    reference_workers = 1 if batch_workers > 1 else workers

    def scan_chunk(chunk_index: int, start: int) -> dict[str, set[str]]:
        chunk = ordered[start : start + batch_size]
        logger.info(
            "Mass-equivalence chunk {}/{}: expanding {} original peptides",
            chunk_index,
            chunk_count,
            len(chunk),
        )
        variant_to_peptides = variant_map(
            chunk,
            table,
            peptide_to_modified,
            options,
        )
        explained: dict[str, set[str]] = defaultdict(set)
        logger.info(
            "Mass-equivalence chunk {}/{}: scanning {} variants against {} records with {} reference workers",
            chunk_index,
            chunk_count,
            len(variant_to_peptides),
            len(fasta),
            reference_workers,
        )
        for variant in matched_peptides(variant_to_peptides, fasta, normalize_peptide_sequence, reference_workers):
            for peptide in variant_to_peptides[variant]:
                explained[peptide].add(variant)
        logger.info(
            "Mass-equivalence chunk {}/{} complete: {} originals, {} explained",
            chunk_index,
            chunk_count,
            len(chunk),
            len(explained),
        )
        return explained

    def scan_chunks(chunks: list[tuple[int, int]]) -> tuple[int, dict[str, set[str]]]:
        explained: dict[str, set[str]] = {}
        for chunk_index, start in chunks:
            explained.update(scan_chunk(chunk_index, start))
        return len(chunks), explained

    chunks = list(enumerate(range(0, len(ordered), batch_size), start=1))
    parts = scan_protein_slices(scan_chunks, chunks, min(batch_workers, chunk_count))
    logger.info("Mass-equivalence collected {}/{} completed chunks", sum(count for count, _ in parts), chunk_count)
    return {peptide: variants for _, explained in parts for peptide, variants in explained.items()}
