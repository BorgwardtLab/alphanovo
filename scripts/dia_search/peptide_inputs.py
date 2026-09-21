"""Prepare native spectral-library inputs without digesting AlphaNovo peptides."""

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
from alphabase.constants._const import CONST_FILE_FOLDER
from alphabase.protein.fasta import SpecLibFasta, load_all_proteins


def alphanovo_peptide_sequences(
    sequence: str, *, min_len: int, max_len: int, an_met_excision: bool = False
) -> Iterator[str]:
    """Yield length-eligible intact AlphaNovo peptides and optional single-M loss.

    Parameters
    ----------
    sequence : str
        The undigested AlphaNovo FASTA sequence.
    min_len, max_len : int
        Inclusive peptide-length bounds, applied independently to each candidate.
    an_met_excision : bool, optional
        Also consider removal of exactly one leading methionine. The intact
        candidate is retained whenever it is eligible.

    Yields
    ------
    str
        Intact sequence first, followed by the eligible single-M-loss sequence.
    """
    if min_len <= len(sequence) <= max_len:
        yield sequence
    if an_met_excision and sequence.startswith("M") and min_len <= len(sequence) - 1 <= max_len:
        yield sequence[1:]


def _merge_duplicate_precursors(precursors: pd.DataFrame) -> None:
    """Union source evidence only after source-specific modification expansion."""
    keys = ["sequence", "mods", "mod_sites", "charge"]
    keys.extend(column for column in ("decoy", "labeling_channel") if column in precursors)
    duplicate_mask = precursors.duplicated(keys, keep=False)
    if not duplicate_mask.any():
        return

    duplicates = precursors.loc[duplicate_mask]
    for _, group in duplicates.groupby(keys, sort=False, dropna=False):
        first = group.index[0]
        sources = {token for value in group["protein_idxes"] for token in value.split(";")}
        precursors.loc[first, "protein_idxes"] = ";".join(sorted(sources, key=int))
        for column in ("is_prot_nterm", "is_prot_cterm"):
            precursors.loc[first, column] = group[column].any()
    precursors.drop(index=duplicates.index[duplicates.duplicated(keys)], inplace=True)
    precursors.reset_index(drop=True, inplace=True)


def prepare_tryptic_library(
    speclib: SpecLibFasta,
    fasta: Path,
    *,
    min_len: int,
    max_len: int,
    an_met_excision: bool = False,
) -> None:
    """Populate a library with native reference digestion and intact AN peptides.

    Parameters
    ----------
    speclib : SpecLibFasta
        Library configured with the reference digestion, modification, charge,
        and precursor-m/z settings. Its protein and precursor tables are replaced.
    fasta : pathlib.Path
        Extended FASTA. Headers containing case-sensitive ``alphanovo`` identify
        AlphaNovo entries; metadata is parsed by AlphaBase.
    min_len, max_len : int
        Inclusive AlphaNovo candidate-length bounds. Reference digestion uses the
        existing library settings without alteration.
    an_met_excision : bool, optional
        Include one-leading-M-loss AlphaNovo alternatives alongside intact peptides.
        Does not affect native reference N-terminal methionine handling.

    Notes
    -----
    AlphaNovo entries retain the protein-terminal modification eligibility of
    their former single-peptide-protein representation. Reference and AlphaNovo
    rows stay separate through native modification expansion, so shared sequence
    alone cannot confer AlphaNovo terminal modifications on reference sources.
    Only coincident processed precursors are merged, with exact source-index union.
    AlphaNovo ``miss_cleavage`` is blank because these entries are not digested.
    """
    fasta_files = [str(fasta)]
    if speclib.include_contaminants:
        fasta_files.append(str(Path(CONST_FILE_FOLDER) / "contaminants.fasta"))
    proteins = load_all_proteins(fasta_files)
    reference = {}
    alphanovo = []
    for name, protein in proteins.items():
        if "alphanovo" in protein["description"]:
            alphanovo.append(protein)
        else:
            reference[name] = protein

    if reference:
        speclib.get_peptides_from_protein_dict(reference)
    else:
        speclib.protein_df = pd.DataFrame(
            columns=["protein_id", "full_name", "gene_name", "gene_org", "description", "sequence"]
        )
        speclib.precursor_df = pd.DataFrame(
            columns=["sequence", "protein_idxes", "is_prot_nterm", "is_prot_cterm", "mods", "mod_sites"]
        )

    if alphanovo:
        offset = len(speclib.protein_df)
        an_proteins = pd.DataFrame.from_records(alphanovo)
        speclib.protein_df = pd.concat([speclib.protein_df, an_proteins], ignore_index=True)
        sources_by_sequence = {}
        for protein_idx, protein in enumerate(alphanovo, start=offset):
            for sequence in alphanovo_peptide_sequences(
                protein["sequence"], min_len=min_len, max_len=max_len, an_met_excision=an_met_excision
            ):
                sources_by_sequence.setdefault(sequence, []).append(str(protein_idx))
        an_peptides = pd.DataFrame(
            {
                "sequence": list(sources_by_sequence),
                "protein_idxes": [";".join(sources) for sources in sources_by_sequence.values()],
                "nAA": pd.Series([len(sequence) for sequence in sources_by_sequence], dtype="int32"),
                "is_prot_nterm": True,
                "is_prot_cterm": True,
                "miss_cleavage": "",
                "mods": "",
                "mod_sites": "",
            }
        )
        speclib.precursor_df = pd.concat([speclib.precursor_df, an_peptides], ignore_index=True)

    speclib.process_from_naked_peptide_seqs()
    if alphanovo:
        _merge_duplicate_precursors(speclib.precursor_df)
