"""Prepare native spectral-library inputs without digesting appended peptides."""

from pathlib import Path

import pandas as pd
from alphabase.constants._const import CONST_FILE_FOLDER
from alphabase.protein.fasta import SpecLibFasta, load_all_proteins

APPENDED_PREFIX = "a|"
FORM_COLUMNS = ["sequence", "mods", "mod_sites"]


def _merge_duplicate_precursors(precursors: pd.DataFrame) -> None:
    """Merge identical peptidoform/charge rows in place, retaining all sources.

    Reference digestion and intact appended inputs can produce the same
    precursor. Combine their semicolon-separated protein indices only when the
    sequence, modifications, sites, charge, decoy status, and labeling channel
    agree. Terminal eligibility is the union of the contributing rows.

    This runs after modification expansion: an appended-only acetylated precursor
    must not acquire a reference source that produced only the unmodified form.
    Distinct sequences, including substring predictions, are never merged.
    """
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


def load_fasta_split(fasta_files: list[str]) -> tuple[dict[str, dict], list[dict]]:
    """Load FASTA files with AlphaBase and separate appended entries from reference proteins.

    Parameters
    ----------
    fasta_files : list[str]
        FASTA paths. Headers starting with ``a|`` identify appended entries (AlphaNovo
        candidates and entrapment sequences written by ``extend_fasta``).

    Returns
    -------
    tuple[dict[str, dict], list[dict]]
        AlphaBase protein dict of the reference proteins, and the appended entries in file order.
    """
    reference = {}
    appended = []
    for name, protein in load_all_proteins(fasta_files).items():
        if protein["description"].startswith(APPENDED_PREFIX):
            appended.append(protein)
        else:
            reference[name] = protein
    return reference, appended


def _predicted_form_precursors(peptides: pd.DataFrame, appended_forms: pd.DataFrame) -> pd.DataFrame:
    """Expand intact appended peptides into their supplied forms."""
    unformed = set(peptides["sequence"]) - set(appended_forms["sequence"])
    if unformed:
        raise ValueError(f"{len(unformed):,} appended sequences have no listed form, e.g. {sorted(unformed)[:5]}")
    forms = appended_forms[FORM_COLUMNS].drop_duplicates()
    return peptides.drop(columns=["mods", "mod_sites"]).merge(forms, on="sequence", how="inner")


def prepare_tryptic_library(
    speclib: SpecLibFasta,
    fasta: Path,
    *,
    min_len: int,
    max_len: int,
    appended_forms: pd.DataFrame | None = None,
) -> None:
    """Populate a library with native reference digestion and intact appended peptides.

    Parameters
    ----------
    speclib : SpecLibFasta
        Library configured with the reference digestion, modification, charge,
        and precursor-m/z settings. Its protein and precursor tables are replaced.
    fasta : pathlib.Path
        Extended FASTA, split by :func:`load_fasta_split`.
    min_len, max_len : int
        Inclusive appended-peptide length bounds. Reference digestion uses the
        existing library settings without alteration.
    appended_forms : pandas.DataFrame, optional
        Columns ``sequence``, ``mods`` and ``mod_sites`` in AlphaBase notation,
        with fixed modifications written explicitly. When given, every appended
        sequence within the length bounds enters the library only in its listed
        forms, and the library's fixed and variable modification rules apply to
        reference peptides alone.

    Raises
    ------
    ValueError
        If an appended sequence within the length bounds has no listed form.

    Notes
    -----
    Without ``appended_forms``, appended entries retain the protein-terminal
    modification eligibility of their former single-peptide-protein
    representation. Reference and appended rows stay separate through
    modification expansion, so shared sequence alone cannot confer appended
    modifications on reference sources. Only coincident processed precursors are
    merged, with exact source-index union. Appended ``miss_cleavage`` is blank
    because these entries are not digested.

    Reference and contaminant proteins must be present in the extended FASTA.
    ``include_contaminants`` adds AlphaBase's bundled database only; it does not
    load the curated contaminant FASTAs used by the Entrapment screening workflow.
    """
    fasta_files = [str(fasta)]
    if speclib.include_contaminants:
        fasta_files.append(str(Path(CONST_FILE_FOLDER) / "contaminants.fasta"))
    reference, appended = load_fasta_split(fasta_files)

    if reference:
        speclib.get_peptides_from_protein_dict(reference)
    else:
        speclib.protein_df = pd.DataFrame(
            columns=["protein_id", "full_name", "gene_name", "gene_org", "description", "sequence"]
        )
        speclib.precursor_df = pd.DataFrame(
            columns=["sequence", "protein_idxes", "is_prot_nterm", "is_prot_cterm", "mods", "mod_sites"]
        )

    if not appended:
        speclib.process_from_naked_peptide_seqs()
        return

    offset = len(speclib.protein_df)
    speclib.protein_df = pd.concat([speclib.protein_df, pd.DataFrame.from_records(appended)], ignore_index=True)
    sources_by_sequence = {}
    for protein_idx, protein in enumerate(appended, start=offset):
        sequence = protein["sequence"]
        if min_len <= len(sequence) <= max_len:
            sources_by_sequence.setdefault(sequence, []).append(str(protein_idx))
    peptides = pd.DataFrame(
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

    if appended_forms is None:
        speclib.precursor_df = pd.concat([speclib.precursor_df, peptides], ignore_index=True)
        speclib.process_from_naked_peptide_seqs()
    else:
        if speclib.decoy is not None:
            raise ValueError("appended_forms requires a library without AlphaBase decoys")
        speclib.add_modifications()
        speclib.add_special_modifications()
        speclib.add_peptide_labeling()
        speclib.precursor_df = pd.concat(
            [speclib.precursor_df, _predicted_form_precursors(peptides, appended_forms)], ignore_index=True
        )
        speclib.add_charge()
        speclib.calc_and_clip_precursor_mz()
    _merge_duplicate_precursors(speclib.precursor_df)
