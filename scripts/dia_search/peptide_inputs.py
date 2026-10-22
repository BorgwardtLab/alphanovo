"""Prepare native spectral-library inputs without digesting appended peptides."""

from pathlib import Path

import numpy as np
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


def _predicted_form_precursors(
    speclib: SpecLibFasta, peptides: pd.DataFrame, appended_forms: pd.DataFrame
) -> pd.DataFrame:
    """Expand intact appended peptides into their supplied forms and charges."""
    forms = appended_forms[FORM_COLUMNS].fillna("").astype(str).drop_duplicates()
    precursors = peptides.drop(columns=["mods", "mod_sites"]).merge(forms, on="sequence", how="inner")
    precursors["charge"] = [np.arange(speclib.min_precursor_charge, speclib.max_precursor_charge + 1)] * len(precursors)
    precursors = precursors.explode("charge")
    precursors["charge"] = precursors["charge"].astype(np.int8)
    return precursors.reset_index(drop=True)


def prepare_tryptic_library(
    speclib: SpecLibFasta,
    fasta: Path,
    *,
    min_len: int,
    max_len: int,
    appended_forms: pd.DataFrame | None = None,
) -> set[str]:
    """Populate a library with native reference digestion and intact appended peptides.

    Parameters
    ----------
    speclib : SpecLibFasta
        Library configured with the reference digestion, modification, charge,
        and precursor-m/z settings. Its protein and precursor tables are replaced.
    fasta : pathlib.Path
        Extended FASTA. Headers starting with ``a|`` identify appended entries
        (AlphaNovo candidates and entrapment sequences written by
        ``extend_fasta``); metadata is parsed by AlphaBase.
    min_len, max_len : int
        Inclusive appended-peptide length bounds. Reference digestion uses the
        existing library settings without alteration.
    appended_forms : pandas.DataFrame, optional
        Columns ``sequence``, ``mods`` and ``mod_sites`` in AlphaBase notation,
        with fixed modifications written explicitly. When given, every appended
        sequence within the length bounds enters the library only in its listed
        forms, and the library's fixed and variable modification rules apply to
        reference peptides alone. Appended sequences without a listed form are left
        out of the library.

    Returns
    -------
    set[str]
        Appended sequences within the length bounds left out for lack of a form;
        empty without ``appended_forms``.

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
    proteins = load_all_proteins(fasta_files)
    reference = {}
    appended = []
    for name, protein in proteins.items():
        if protein["description"].startswith(APPENDED_PREFIX):
            appended.append(protein)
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

    if not appended:
        speclib.process_from_naked_peptide_seqs()
        return set()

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

    unformed = set()
    if appended_forms is None:
        speclib.precursor_df = pd.concat([speclib.precursor_df, peptides], ignore_index=True)
        speclib.process_from_naked_peptide_seqs()
    else:
        unformed = set(peptides["sequence"]) - set(appended_forms["sequence"])
        if speclib.decoy is not None:
            raise ValueError("appended_forms requires a library without AlphaBase decoys")
        speclib.process_from_naked_peptide_seqs()
        speclib.precursor_df = pd.concat(
            [speclib.precursor_df, _predicted_form_precursors(speclib, peptides, appended_forms)], ignore_index=True
        )
        speclib.calc_and_clip_precursor_mz()
    _merge_duplicate_precursors(speclib.precursor_df)
    return unformed
