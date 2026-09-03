"""A standalone parser for handling peptide sequence modifications."""

import logging
import re
from dataclasses import dataclass
from typing import ClassVar

from pyteomics.proforma import GenericModification, ProForma, ProFormaError, TagBase

from alphanovo.constants.constants import MODIFICATIONS

logger = logging.getLogger(__name__)

# ProForma writes every modification as a bracketed tag, numeric (``[+57.021]``)
# or named (``[Oxidation]``); the numeric parser can consume neither, so any
# bracketed sequence belongs to the ProForma parser.
PROFORMA_TAG_PATTERN = re.compile(r"\[[^\[\]]+\]")

# Casanovo writes a mass shift bare (``C+57.021``), AdaNovo parenthesised and
# rounded to two decimals (``C(+57.02)``, ``N(+.98)``). Both spellings are
# resolved against the same modification table, whose mass tolerance covers the
# rounding; an unbalanced parenthesis matches neither and is rejected.
_MASS_SHIFT = r"[-+]?[0-9]*\.?[0-9]+"
NTERM_MASS_PATTERN = re.compile(rf"^(?:\((?P<parenthesised>{_MASS_SHIFT})\)|(?P<bare>{_MASS_SHIFT}))")
RESIDUE_MASS_PATTERN = re.compile(
    rf"(?P<residue>[A-Z])(?:\((?P<parenthesised>{_MASS_SHIFT})\)|(?P<bare>{_MASS_SHIFT}))?"
)


@dataclass
class Modification:
    """
    Class representing a peptide modification with its properties.

    Parameters
    ----------
    residue : str, optional
        The amino acid residue that is modified
    mass_shift : float
        The mass shift caused by the modification
    name : str
        The name of the modification
    position : int, optional
        The position of the modification in the peptide sequence
    """

    residue: str | None
    mass_shift: float
    name: str
    position: int | None = None


class ModificationConfig:
    """
    Configuration class for allowed modifications.

    Attributes
    ----------
    MASS_TOLERANCE : float
        Mass tolerance in Daltons for matching modifications
    ALLOWED_MODIFICATIONS : tuple of Modification
        List of allowed modifications with their properties
    """

    MASS_TOLERANCE = 0.01  # Mass tolerance in Daltons

    ALLOWED_MODIFICATIONS: ClassVar[tuple[Modification, ...]]  # populated below from the alphabet

    # Competitor vocabularies carry three tokens the metaPTCM alphabet does not. They must still
    # PARSE: the allow-list decides whether a notation is recognised, while the alphabet decides
    # whether it can be scored. Rejecting them here would fail the whole prediction instead of
    # scoring one residue wrong -- Casanovo and pi-PrimeNovo emit `+43.006`, ModaNovo `+203.079`.
    COMPETITOR_ONLY_MODIFICATIONS: ClassVar[tuple[Modification, ...]] = (
        Modification(residue="S", mass_shift=203.079, name="HexNAc@S"),
        Modification(residue="T", mass_shift=203.079, name="HexNAc@T"),
        Modification(residue=None, mass_shift=43.006, name="Carbamyl@Any_N-term", position=0),
    )

    # Opt-in only (accept_malformed_pyroglu=True), because whether these should
    # parse or fail depends on how the paired HDF was built. Both write pyro-Glu
    # as a single N-terminal shift of -(residue + neutral loss): -145.085 ==
    # -(Q 128.059 + NH3 17.027) before a Q and -147.053 == -(E 129.043 +
    # H2O 18.011) before an E. Some ground-truth MGFs use this encoding.
    # A cell whose HDF KEEPS these spectra (HDF row count == MGF spectrum count,
    # e.g. the v0.8 zero-overlap validation) needs them parsed so the competitor
    # denominator matches AlphaNovo's. A cell whose HDF DROPPED them (built by
    # mgf_to_speclib with the strict parser, HDF < MGF) needs them to keep
    # failing so competitors drop the same spectra AlphaNovo never scored.
    # Hence the default is strict and the caller opts in per cell.
    MALFORMED_PYROGLU_MODIFICATIONS: ClassVar[tuple[Modification, ...]] = (
        Modification(residue="Q", mass_shift=-145.085, name="Gln->pyro-Glu@Q^Any_N-term"),
        Modification(residue="E", mass_shift=-147.053, name="Glu->pyro-Glu@E^Any_N-term"),
    )

    PROFORMA_NTERM_MAP: ClassVar[dict[str, dict[str, str]]] = {
        "Ammonia-loss": {
            "name": "Gln->pyro-Glu@Q^Any_N-term",
            "residue": "Q",
        }
    }


def _modification_from_token(name: str, delta: float) -> Modification:
    """Turn an alphabet token ``Name@Site`` into a parser candidate.

    The site grammar is small and closed. A plain residue letter pins the residue and leaves the
    position free; ``Any_N-term``/``Protein_N-term`` pin position 0 with no residue;
    ``Any_C-term`` pins the C-terminus; and ``X^Any_N-term`` is a residue-specific terminal
    modification, which the MGF writes at the residue, so it pins the residue and not the position.
    """
    site = name.split("@", 1)[1]
    if "^" in site:
        return Modification(residue=site.split("^", 1)[0], mass_shift=delta, name=name)
    if site.endswith("N-term"):
        return Modification(residue=None, mass_shift=delta, name=name, position=0)
    if site.endswith("C-term"):
        return Modification(residue=None, mass_shift=delta, name=name, position=-1)
    return Modification(residue=site, mass_shift=delta, name=name)


def _alphabet_modifications() -> tuple[Modification, ...]:
    """Build the parser allow-list from the model alphabet, one entry per resolvable mass.

    The allow-list used to be 18 hand-written entries, which silently discarded any ground-truth
    PSM carrying one of the other 91 modifications the corpus actually contains -- the whole row,
    not just the modification. Deriving it from the alphabet means the scorer recognises exactly
    what the model can represent.

    Exactly-isobaric tokens on the same site collapse to one candidate so resolution is
    deterministic; which name survives does not matter downstream because
    ``Alphabet.mass_equivalences`` maps them onto a single token before any comparison.
    """
    seen: dict[tuple[str | None, int | None, int], Modification] = {}
    for token, delta in MODIFICATIONS.items():
        candidate = _modification_from_token(token.strip("[]"), delta)
        key = (candidate.residue, candidate.position, round(candidate.mass_shift * 1e4))
        seen.setdefault(key, candidate)
    return tuple(seen.values())


ModificationConfig.ALLOWED_MODIFICATIONS = _alphabet_modifications() + ModificationConfig.COMPETITOR_ONLY_MODIFICATIONS


class ModificationParser:
    """Class for parsing and validating peptide modifications."""

    @staticmethod
    def _tag_mass_shift(tag: TagBase) -> float | None:
        """
        Extract the mass shift of a ProForma mass tag.

        Parameters
        ----------
        tag : TagBase
            A parsed ProForma tag.

        Returns
        -------
        float or None
            The mass shift for a numeric tag such as ``[57.021]`` or
            ``[+57.021]``, None for a named tag such as ``[Oxidation]``.
        """
        value = getattr(tag, "value", None)
        if isinstance(value, int | float):
            return float(value)
        if isinstance(tag, GenericModification) and isinstance(value, str) and re.fullmatch(_MASS_SHIFT, value):
            return float(value)
        return None

    @staticmethod
    def _tag_name(tag: TagBase) -> str:
        """
        Extract the name of a named ProForma tag.

        Parameters
        ----------
        tag : TagBase
            A parsed ProForma tag.

        Returns
        -------
        str
            The tag name, falling back to its string rendering.
        """
        return getattr(tag, "name", None) or str(tag)

    @staticmethod
    def _residue_tag_mod(tag: TagBase, residue: str, position: int, *, accept_malformed_pyroglu: bool) -> str:
        """
        Resolve a ProForma tag attached to a residue to a modification name.

        Parameters
        ----------
        tag : TagBase
            The tag attached to the residue.
        residue : str
            The modified amino acid.
        position : int
            One-based position of the residue.
        accept_malformed_pyroglu : bool
            Whether the malformed pyro-Glu encodings are admissible.

        Returns
        -------
        str
            The resolved modification name.

        Raises
        ------
        ValueError
            If a numeric tag matches no allowed modification.
        """
        mass_shift = ModificationParser._tag_mass_shift(tag)
        if mass_shift is None:
            return f"{ModificationParser._tag_name(tag)}@{residue}"

        mod_name = ModificationParser.get_modification_name(
            residue, mass_shift, position, accept_malformed_pyroglu=accept_malformed_pyroglu
        )
        if not mod_name:
            raise ValueError(f"Unknown modification at position {position} with mass shift {mass_shift}")
        return mod_name

    @staticmethod
    def _nterm_tag_mod(tag: TagBase, first_residue: str | None, *, accept_malformed_pyroglu: bool) -> str:
        """
        Resolve an N-terminal ProForma tag to a modification name.

        Parameters
        ----------
        tag : TagBase
            The N-terminal tag.
        first_residue : str or None
            The first residue of the peptide, used to disambiguate residue-specific
            N-terminal modifications such as pyro-Glu.
        accept_malformed_pyroglu : bool
            Whether the malformed pyro-Glu encodings are admissible.

        Returns
        -------
        str
            The resolved modification name.

        Raises
        ------
        ValueError
            If a numeric tag matches no allowed modification.
        """
        mass_shift = ModificationParser._tag_mass_shift(tag)
        if mass_shift is None:
            tag_name = ModificationParser._tag_name(tag)
            mapped_mod = ModificationConfig.PROFORMA_NTERM_MAP.get(tag_name)
            if mapped_mod and mapped_mod.get("residue") == first_residue:
                return mapped_mod["name"]
            return f"{tag_name}@Any_N-term"

        mod_name = ModificationParser.get_modification_name(
            first_residue, mass_shift, 0, accept_malformed_pyroglu=accept_malformed_pyroglu
        ) or ModificationParser.get_modification_name(
            None, mass_shift, 0, accept_malformed_pyroglu=accept_malformed_pyroglu
        )
        if not mod_name:
            raise ValueError(f"Unknown N-terminal modification with mass shift {mass_shift}")
        return mod_name

    @staticmethod
    def _cterm_tag_mod(tag: TagBase, *, accept_malformed_pyroglu: bool) -> str:
        """
        Resolve a C-terminal ProForma tag to a modification name.

        Parameters
        ----------
        tag : TagBase
            The C-terminal tag.
        accept_malformed_pyroglu : bool
            Whether the malformed pyro-Glu encodings are admissible.

        Returns
        -------
        str
            The resolved modification name.

        Raises
        ------
        ValueError
            If a numeric tag matches no allowed modification.
        """
        mass_shift = ModificationParser._tag_mass_shift(tag)
        if mass_shift is None:
            return f"{ModificationParser._tag_name(tag)}@Any_C-term"

        mod_name = ModificationParser.get_modification_name(
            None, mass_shift, -1, accept_malformed_pyroglu=accept_malformed_pyroglu
        )
        if not mod_name:
            raise ValueError(f"Unknown C-terminal modification with mass shift {mass_shift}")
        return mod_name

    @staticmethod
    def _parse_proforma(seq: str, *, accept_malformed_pyroglu: bool = False) -> tuple[str, list[str], list[int]] | None:
        """
        Parse a ProForma-style sequence.

        Numeric tags (``C[+57.021]``, ``[+42.011]-PEPTIDE``) are resolved against
        :attr:`ModificationConfig.ALLOWED_MODIFICATIONS` exactly like the numeric
        parser resolves bare mass shifts, so both paths accept the same
        modification vocabulary and reject the same unknown ones.

        Parameters
        ----------
        seq : str
            The ProForma sequence string.
        accept_malformed_pyroglu : bool
            When True, the malformed N-terminal pyro-Glu encodings in
            :attr:`ModificationConfig.MALFORMED_PYROGLU_MODIFICATIONS` are also
            admissible.

        Returns
        -------
        tuple[str, list[str], list[int]] | None
            A tuple of (aa_sequence, mods, mod_sites) when the string is valid
            ProForma, None when it is not and the numeric parser should try.

        Raises
        ------
        ValueError
            If a tag of a valid ProForma sequence is not an allowed modification.
        """
        try:
            pf = ProForma.parse(seq)
        except (ProFormaError, ValueError, AttributeError, TypeError) as proforma_err:
            logger.debug(f"ProForma parsing failed for {seq!r}: {proforma_err}. Falling back to numeric parser.")
            return None

        aa_sequence = "".join(aa for aa, _ in pf.sequence)
        mods: list[str] = []
        mod_sites: list[int] = []

        first_residue = pf.sequence[0][0] if pf.sequence else None
        for tag in pf.n_term or ():
            mods.append(
                ModificationParser._nterm_tag_mod(tag, first_residue, accept_malformed_pyroglu=accept_malformed_pyroglu)
            )
            mod_sites.append(0)

        for position, (residue, tags) in enumerate(pf.sequence, start=1):
            for tag in tags or ():
                mods.append(
                    ModificationParser._residue_tag_mod(
                        tag, residue, position, accept_malformed_pyroglu=accept_malformed_pyroglu
                    )
                )
                mod_sites.append(position)

        for tag in pf.c_term or ():
            mods.append(ModificationParser._cterm_tag_mod(tag, accept_malformed_pyroglu=accept_malformed_pyroglu))
            mod_sites.append(-1)

        allowed_mod_names = {
            mod.name
            for mod in ModificationParser._candidate_modifications(accept_malformed_pyroglu=accept_malformed_pyroglu)
        }
        unknown_mods = sorted(set(mods) - allowed_mod_names)
        if unknown_mods:
            raise ValueError(f"Unknown modifications in {seq!r}: {unknown_mods}")

        return aa_sequence, mods, mod_sites

    @staticmethod
    def _parse_numeric(
        sequence: str, *, accept_malformed_pyroglu: bool = False
    ) -> tuple[str, list[str], list[int], int]:
        """
        Parse a sequence with numeric mass shifts.

        Casanovo writes a mass shift bare (``C+57.021``) and AdaNovo wraps it in
        parentheses, rounded to two decimals (``C(+57.02)``, ``N(+.98)``); both
        spellings resolve through :meth:`get_modification_name`, whose mass
        tolerance absorbs the rounding.

        Parameters
        ----------
        sequence : str
            The peptide sequence with numeric modifications.
        accept_malformed_pyroglu : bool
            When True, also recognise the malformed N-terminal pyro-Glu
            encodings in :attr:`ModificationConfig.MALFORMED_PYROGLU_MODIFICATIONS`.
            See that attribute for why this is opt-in per cell.

        Returns
        -------
        tuple
            Contains:
            - str: Unmodified amino acid sequence
            - list of str: List of modification names
            - list of int: List of modification positions
            - int: Total number of amino acids

        Raises
        ------
        ValueError
            If sequence format is invalid or modification is unknown
        """
        mods = []
        mod_sites = []

        max_expected_nterm_mods = 3
        for _ in range(max_expected_nterm_mods):
            nterm_match = NTERM_MASS_PATTERN.match(sequence)
            if not nterm_match:
                break
            mass_shift = float(nterm_match.group("parenthesised") or nterm_match.group("bare"))
            remaining_sequence = sequence[nterm_match.end() :]
            if re.match(r"^-[A-Z]", remaining_sequence):
                remaining_sequence = remaining_sequence[1:]
            first_residue = remaining_sequence[0] if remaining_sequence else None

            # Try to find a mod name with the first residue, then fall back to no residue
            mod_name = ModificationParser.get_modification_name(
                first_residue, mass_shift, 0, accept_malformed_pyroglu=accept_malformed_pyroglu
            )
            if not mod_name:
                mod_name = ModificationParser.get_modification_name(
                    None, mass_shift, 0, accept_malformed_pyroglu=accept_malformed_pyroglu
                )

            if mod_name:
                mods.append(mod_name)
                mod_sites.append(0)
                sequence = remaining_sequence
            else:
                raise ValueError(f"Unknown N-terminal modification with mass shift {mass_shift}")

        aa_sequence = ""
        position = 1

        idx = 0
        while idx < len(sequence):
            match = RESIDUE_MASS_PATTERN.match(sequence, idx)
            if not match:
                raise ValueError(f"Invalid sequence format at position {position}: {sequence[idx:]}")

            residue = match.group("residue")
            mod_mass_str = match.group("parenthesised") or match.group("bare")
            aa_sequence += residue

            if mod_mass_str:
                mass_shift = float(mod_mass_str)
                mod_name = ModificationParser.get_modification_name(
                    residue, mass_shift, position, accept_malformed_pyroglu=accept_malformed_pyroglu
                )
                if not mod_name:
                    raise ValueError(f"Unknown modification at position {position} with mass shift {mass_shift}")
                mods.append(mod_name)
                mod_sites.append(position)

            position += 1
            idx = match.end()

        return aa_sequence, mods, mod_sites, position - 1

    @staticmethod
    def _candidate_modifications(*, accept_malformed_pyroglu: bool) -> tuple[Modification, ...]:
        """
        Collect the modifications a sequence may legally carry.

        Parameters
        ----------
        accept_malformed_pyroglu : bool
            When True, the malformed N-terminal pyro-Glu encodings are included.

        Returns
        -------
        tuple of Modification
            The admissible modifications.
        """
        if accept_malformed_pyroglu:
            return ModificationConfig.ALLOWED_MODIFICATIONS + ModificationConfig.MALFORMED_PYROGLU_MODIFICATIONS
        return ModificationConfig.ALLOWED_MODIFICATIONS

    @staticmethod
    def get_modification_name(
        residue: str | None, mass_shift: float, position: int, *, accept_malformed_pyroglu: bool = False
    ) -> str | None:
        """
        Get the modification name based on the residue, mass shift, and position.

        A modification pinned to this exact position wins over one that matches
        any position, so a leading ``+42.011`` on a lysine stays the N-terminal
        acetyl rather than the lysine side-chain acetyl.

        Parameters
        ----------
        residue : str or None
            The amino acid residue, None when unknown or not applicable
        mass_shift : float
            The mass shift value
        position : int
            Position in the sequence, 0 for the N-terminus and -1 for the C-terminus
        accept_malformed_pyroglu : bool
            When True, the malformed N-terminal pyro-Glu encodings also match

        Returns
        -------
        str or None
            The modification name if found in ALLOWED_MODIFICATIONS, else None
        """
        matches = [
            mod
            for mod in ModificationParser._candidate_modifications(accept_malformed_pyroglu=accept_malformed_pyroglu)
            if abs(mass_shift - mod.mass_shift) <= ModificationConfig.MASS_TOLERANCE
            and (mod.residue is None or residue == mod.residue)
            and (mod.position is None or position == mod.position)
        ]
        if not matches:
            return None
        pinned = next((mod for mod in matches if mod.position is not None), None)
        return (pinned or matches[0]).name

    @staticmethod
    def parse_modifications(
        sequence: str,
        *,
        accept_malformed_pyroglu: bool = False,
    ) -> tuple[str, list[str], list[int], int]:
        """
        Parse the sequence to extract the unmodified sequence and modifications.

        Sequences carrying a ProForma tag (``C[+57.021]``, ``M[Oxidation]``,
        ``[+42.011]-PEPTIDE``) are parsed by the ProForma parser; sequences with
        bare (``C+57.021``) or parenthesised (``C(+57.02)``) mass shifts by the
        numeric parser. Both accept the same modification vocabulary and both
        raise on a modification outside it, so the notation a model happens to
        emit never changes what is accepted.

        Parameters
        ----------
        sequence : str
            The peptide sequence with modifications
        accept_malformed_pyroglu : bool
            When True, both parsers also recognise the malformed N-terminal
            pyro-Glu encodings in
            :attr:`ModificationConfig.MALFORMED_PYROGLU_MODIFICATIONS`. Default
            False (strict), because whether these should parse depends on how the
            paired HDF was built; see that attribute.

        Returns
        -------
        tuple
            Contains:
            - str: Unmodified amino acid sequence
            - list of str: List of modification names
            - list of int: List of modification positions
            - int: Total number of amino acids

        Raises
        ------
        ValueError
            If sequence format is invalid or modification is unknown
        """
        sequence = sequence.strip()
        if PROFORMA_TAG_PATTERN.search(sequence):
            proforma_result = ModificationParser._parse_proforma(
                sequence, accept_malformed_pyroglu=accept_malformed_pyroglu
            )
            if proforma_result:
                aa_sequence, mods, mod_sites = proforma_result
                return aa_sequence, mods, mod_sites, len(aa_sequence)

        return ModificationParser._parse_numeric(sequence, accept_malformed_pyroglu=accept_malformed_pyroglu)
