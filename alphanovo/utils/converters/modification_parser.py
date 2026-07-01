"""A standalone parser for handling peptide sequence modifications."""

import logging
import re
from dataclasses import dataclass
from typing import ClassVar

from pyteomics.proforma import ProForma, ProFormaError

logger = logging.getLogger(__name__)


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

    ALLOWED_MODIFICATIONS = (
        Modification(residue="M", mass_shift=15.995, name="Oxidation@M"),
        Modification(residue="N", mass_shift=0.984, name="Deamidated@N"),
        Modification(residue="Q", mass_shift=0.984, name="Deamidated@Q"),
        Modification(residue="C", mass_shift=57.021, name="Carbamidomethyl@C"),
        Modification(residue="S", mass_shift=79.966, name="Phospho@S"),
        Modification(residue="T", mass_shift=79.966, name="Phospho@T"),
        Modification(residue="Y", mass_shift=79.966, name="Phospho@Y"),
        Modification(
            residue="Q",
            mass_shift=-17.027,
            name="Gln->pyro-Glu@Q^Any_N-term",
        ),
        Modification(
            residue=None,
            mass_shift=42.011,
            name="Acetyl@Any_N-term",
            position=0,
        ),
        Modification(
            residue=None,
            mass_shift=43.006,
            name="Carbamyl@Any_N-term",
            position=0,
        ),
    )

    PROFORMA_NTERM_MAP: ClassVar[dict[str, dict[str, str]]] = {
        "Ammonia-loss": {
            "name": "Gln->pyro-Glu@Q^Any_N-term",
            "residue": "Q",
        }
    }


class ModificationParser:
    """Class for parsing and validating peptide modifications."""

    # TODO: Split ProForma tag handling into helpers so the C901 suppression can be removed.
    @staticmethod
    def _parse_proforma(seq: str) -> tuple[str, list[str], list[int]] | None:  # noqa: C901
        """
        Parse a ProForma-style sequence.

        Parameters
        ----------
        seq : str
            The ProForma sequence string.

        Returns
        -------
        tuple[str, list[str], list[int]] | None
            A tuple of (aa_sequence, mods, mod_sites) on success, otherwise None.
        """
        try:
            pf = ProForma.parse(seq)

            aa_sequence = "".join(aa for aa, _ in pf.sequence)

            mods: list[str] = []
            mod_sites: list[int] = []

            for idx, (aa, tags) in enumerate(pf.sequence, start=1):
                if not tags:
                    continue
                for tag in tags:
                    tag_name = getattr(tag, "name", str(tag))
                    mods.append(f"{tag_name}@{aa}")
                    mod_sites.append(idx)

            if pf.n_term:
                first_residue = pf.sequence[0][0] if pf.sequence else None
                for tag in pf.n_term:
                    tag_name = getattr(tag, "name", str(tag))

                    mapped_mod = ModificationConfig.PROFORMA_NTERM_MAP.get(tag_name)
                    if mapped_mod and mapped_mod.get("residue") == first_residue:
                        mods.append(mapped_mod["name"])
                    else:
                        mods.append(f"{tag_name}@Any_N-term")
                    mod_sites.append(0)

            if pf.c_term:
                for tag in pf.c_term:
                    tag_name = getattr(tag, "name", str(tag))
                    mods.append(f"{tag_name}@Any_C-term")
                    mod_sites.append(-1)

        except (ProFormaError, ValueError, AttributeError, TypeError) as proforma_err:
            logger.debug(f"ProForma parsing failed for {seq!r}: {proforma_err}. Falling back to numeric parser.")
            return None

        else:
            allowed_mod_names = {mod.name for mod in ModificationConfig.ALLOWED_MODIFICATIONS}
            unknown_mods = set(mods) - allowed_mod_names
            if unknown_mods:
                logger.warning(f"Unknown modifications in {seq!r}: {list(unknown_mods)}")

            return aa_sequence, mods, mod_sites

    @staticmethod
    def _parse_numeric(sequence: str) -> tuple[str, list[str], list[int], int]:
        """
        Parse a sequence with numeric mass shifts.

        Parameters
        ----------
        sequence : str
            The peptide sequence with numeric modifications.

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

        nterm_pattern = re.compile(r"^([+-]?[0-9]*\.?[0-9]+)")

        max_expected_nterm_mods = 3
        for _ in range(max_expected_nterm_mods):
            nterm_match = nterm_pattern.match(sequence)
            if not nterm_match:
                break
            mass_shift = float(nterm_match.group(1))
            remaining_sequence = sequence[nterm_match.end() :]
            first_residue = remaining_sequence[0] if remaining_sequence else None

            # Try to find a mod name with the first residue, then fall back to no residue
            mod_name = ModificationParser.get_modification_name(first_residue, mass_shift, 0)
            if not mod_name:
                mod_name = ModificationParser.get_modification_name(None, mass_shift, 0)

            if mod_name:
                mods.append(mod_name)
                mod_sites.append(0)
                sequence = remaining_sequence
            else:
                raise ValueError(f"Unknown N-terminal modification with mass shift {mass_shift}")

        aa_sequence = ""
        position = 1

        pattern = re.compile(r"([A-Z])(?:([-+]?[0-9]*\.?[0-9]+))?")

        idx = 0
        while idx < len(sequence):
            match = pattern.match(sequence, idx)
            if not match:
                raise ValueError(f"Invalid sequence format at position {position}: {sequence[idx:]}")

            residue = match.group(1)
            mod_mass_str = match.group(2)
            aa_sequence += residue

            if mod_mass_str:
                mass_shift = float(mod_mass_str)
                mod_name = ModificationParser.get_modification_name(residue, mass_shift, position)
                if not mod_name:
                    raise ValueError(f"Unknown modification at position {position} with mass shift {mass_shift}")
                mods.append(mod_name)
                mod_sites.append(position)

            position += 1
            idx = match.end()

        return aa_sequence, mods, mod_sites, position - 1

    @staticmethod
    def get_modification_name(residue: str | None, mass_shift: float, position: int) -> str | None:
        """
        Get the modification name based on the residue, mass shift, and position.

        Parameters
        ----------
        residue : str or None
            The amino acid residue
        mass_shift : float
            The mass shift value
        position : int
            Position in the sequence

        Returns
        -------
        str or None
            The modification name if found in ALLOWED_MODIFICATIONS, else None
        """
        for mod in ModificationConfig.ALLOWED_MODIFICATIONS:
            if (
                abs(mass_shift - mod.mass_shift) <= ModificationConfig.MASS_TOLERANCE
                and (mod.residue is None or residue == mod.residue)
                and (mod.position is None or position == mod.position)
            ):
                return mod.name
        return None

    @staticmethod
    def parse_modifications(
        sequence: str,
    ) -> tuple[str, list[str], list[int], int]:
        """
        Parse the sequence to extract the unmodified sequence and modifications.

        ProForma parsing is attempted only when the sequence contains a
        bracketed alphabetic modification tag (e.g. ``[Phospho]``). In every
        other case, including numeric mass shifts, the numeric mass-shift
        parser is used directly.

        Parameters
        ----------
        sequence : str
            The peptide sequence with modifications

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
        if re.search(r"\[[a-zA-Z\-]+\]", sequence):
            proforma_result = ModificationParser._parse_proforma(sequence)
            if proforma_result:
                aa_sequence, mods, mod_sites = proforma_result
                return aa_sequence, mods, mod_sites, len(aa_sequence)

        return ModificationParser._parse_numeric(sequence)
