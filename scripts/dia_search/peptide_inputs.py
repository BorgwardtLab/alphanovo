"""Prepare native spectral-library inputs without digesting appended peptides."""

import re
from pathlib import Path

import pandas as pd
from alphabase.constants._const import CONST_FILE_FOLDER
from alphabase.protein.fasta import SpecLibFasta, annotate_precursor_df, load_all_proteins
from alphabase.spectral_library.translate import mod_to_unimod_dict

APPENDED_PREFIX = "a|"
FORM_COLUMNS = ["sequence", "mods", "mod_sites"]
LIBRARY_KEY = "library_key"
REPORT_TOKEN = re.compile(r"\(UniMod:(\d+)\)|([A-Z])")


def library_keys(precursors: pd.DataFrame) -> pd.Series:
    """Name each peptidoform as DIA-NN reads it: the sequence and its UniMod accessions by site.

    AlphaBase names that share an accession, such as ``Acetyl@Any_N-term`` and
    ``Acetyl@Protein_N-term``, give one key, whatever order the names are listed in.

    Examples
    --------
    >>> import pandas as pd
    >>> from scripts.dia_search.peptide_inputs import library_keys
    >>> forms = pd.DataFrame(
    ...     {
    ...         "sequence": ["QAMSK", "LHCK"],
    ...         "mods": ["Oxidation@M;Gln->pyro-Glu@Q^Any_N-term", ""],
    ...         "mod_sites": ["3;1", ""],
    ...     }
    ... )
    >>> library_keys(forms).tolist()
    ['QAMSK|1:UniMod:28;3:UniMod:35', 'LHCK|']
    """
    patterns = {}
    for mods, sites in set(zip(precursors["mods"], precursors["mod_sites"], strict=True)):
        accessions = [mod_to_unimod_dict[name] for name in mods.split(";") if name]
        placed = sorted(zip((int(site) for site in sites.split(";") if site), accessions, strict=True))
        patterns[mods, sites] = ";".join(f"{site}:{accession}" for site, accession in placed)
    placed = pd.Series(
        [patterns[pair] for pair in zip(precursors["mods"], precursors["mod_sites"], strict=True)],
        index=precursors.index,
        dtype=str,
    )
    return precursors["sequence"].astype(str) + "|" + placed


def report_library_keys(modified_sequences: pd.Series) -> pd.Series:
    """Name DIA-NN report precursors as :func:`library_keys` names library peptidoforms.

    The report writes each accession after the residue it modifies and an N-terminal one before
    the first residue, so the site is the number of residues before the accession, as in AlphaBase.

    Examples
    --------
    >>> import pandas as pd
    >>> from scripts.dia_search.peptide_inputs import report_library_keys
    >>> report_library_keys(pd.Series(["Q(UniMod:28)AM(UniMod:35)SK", "(UniMod:4)LHVDPENFR"])).tolist()
    ['QAMSK|1:UniMod:28;3:UniMod:35', 'LHVDPENFR|0:UniMod:4']
    """
    keys = {}
    for modified in modified_sequences.unique():
        if REPORT_TOKEN.sub("", modified):
            raise ValueError(f"{modified!r} holds text other than residues and UniMod accessions")
        residues, placed = [], []
        for accession, residue in REPORT_TOKEN.findall(modified):
            if residue:
                residues.append(residue)
            else:
                placed.append((len(residues), f"UniMod:{accession}"))
        keys[modified] = "".join(residues) + "|" + ";".join(f"{site}:{accession}" for site, accession in sorted(placed))
    return modified_sequences.map(keys)


def _joined_sources(protein_idxes: pd.Series) -> str:
    """Join the distinct protein indices of several rows in numeric order."""
    sources = {token for value in protein_idxes for token in value.split(";")}
    return ";".join(sorted(sources, key=int))


def _merge_duplicate_precursors(precursors: pd.DataFrame) -> None:
    """Merge rows of one library precursor in place, retaining all sources.

    Reference digestion, intact appended inputs and reference forms can produce the same
    precursor. Combine their semicolon-separated protein indices only when the peptidoform as
    DIA-NN reads it (:func:`library_keys`), charge, decoy status, and labeling channel agree.
    Terminal eligibility is the union of the contributing rows.

    This runs after modification expansion: an appended-only acetylated precursor
    must not acquire a reference source that produced only the unmodified form.
    Distinct sequences, including substring predictions, are never merged.
    """
    precursors[LIBRARY_KEY] = library_keys(precursors)
    keys = [LIBRARY_KEY, "charge"]
    keys.extend(column for column in ("decoy", "labeling_channel") if column in precursors)
    duplicates = precursors.loc[precursors.duplicated(keys, keep=False)]
    merged = duplicates.groupby(keys, sort=False, dropna=False).agg(
        protein_idxes=("protein_idxes", _joined_sources),
        is_prot_nterm=("is_prot_nterm", "any"),
        is_prot_cterm=("is_prot_cterm", "any"),
    )
    repeated = duplicates.duplicated(keys)
    for column in merged:
        precursors.loc[duplicates.index[~repeated], column] = merged[column].to_numpy()
    precursors.drop(index=duplicates.index[repeated], inplace=True)
    precursors.drop(columns=LIBRARY_KEY, inplace=True)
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


def _in_range_forms(reference_forms: pd.DataFrame, min_len: int, max_len: int) -> pd.DataFrame:
    forms = reference_forms[FORM_COLUMNS].drop_duplicates()
    return forms.loc[forms["sequence"].str.len().between(min_len, max_len)].reset_index(drop=True)


def _reference_form_precursors(forms: pd.DataFrame, proteins: pd.DataFrame, offset: int) -> pd.DataFrame:
    """Attach reference forms to every reference protein that contains their spelling.

    ``offset`` is the position of the first reference protein in the library's protein table.
    Forms carry their modifications explicitly, so protein-terminal eligibility, which only
    drives modification expansion, is left false.
    """
    located = annotate_precursor_df(forms, proteins)
    unplaced = located["proteins"].isna() | located["proteins"].eq("")
    if unplaced.any():
        examples = sorted(located.loc[unplaced, "sequence"].unique())[:5]
        raise ValueError(f"{unplaced.sum():,} reference forms are in no reference protein, e.g. {examples}")
    index = {protein_id: str(position) for position, protein_id in enumerate(proteins["protein_id"], offset)}
    return pd.DataFrame(
        {
            "sequence": located["sequence"],
            "protein_idxes": located["proteins"].map(lambda names: ";".join(index[name] for name in names.split(";"))),
            "nAA": located["sequence"].str.len().astype("int32"),
            "is_prot_nterm": False,
            "is_prot_cterm": False,
            "miss_cleavage": "",
            "mods": located["mods"],
            "mod_sites": located["mod_sites"],
        }
    )


def prepare_tryptic_library(  # noqa: PLR0913
    speclib: SpecLibFasta,
    fasta: Path,
    *,
    min_len: int,
    max_len: int,
    appended_forms: pd.DataFrame | None = None,
    reference_forms: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Populate a library with native reference digestion, reference forms and intact appended peptides.

    Parameters
    ----------
    speclib : SpecLibFasta
        Library configured with the reference digestion, modification, charge,
        and precursor-m/z settings. Its protein and precursor tables are replaced.
    fasta : pathlib.Path
        Extended FASTA, split by :func:`load_fasta_split`.
    min_len, max_len : int
        Inclusive length bounds of appended peptides and reference forms. Reference
        digestion uses the existing library settings without alteration.
    appended_forms : pandas.DataFrame, optional
        Columns ``sequence``, ``mods`` and ``mod_sites`` in AlphaBase notation,
        with fixed modifications written explicitly. When given, every appended
        sequence within the length bounds enters the library only in its listed
        forms, and the library's fixed and variable modification rules apply to
        reference peptides alone.
    reference_forms : pandas.DataFrame, optional
        Reference spellings with the forms ``extend_fasta`` explains predictions by, in the
        same columns. Each enters the library as written, on every reference protein that
        contains its spelling.

    Returns
    -------
    pandas.DataFrame
        The reference forms in the library, in the same columns, and ``in_digest``, whether
        reference digestion with the library modification rules writes the same precursor.

    Raises
    ------
    ValueError
        If an appended sequence within the length bounds has no listed form, if a
        reference form is in no reference protein, or if forms are given to a library
        that generates AlphaBase decoys.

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
    reference_proteins = speclib.protein_df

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

    if appended_forms is None and reference_forms is None:
        speclib.process_from_naked_peptide_seqs()
        _merge_duplicate_precursors(speclib.precursor_df)
        return pd.DataFrame(columns=[*FORM_COLUMNS, "in_digest"])

    if speclib.decoy is not None:
        raise ValueError("Listed forms require a library without AlphaBase decoys")
    speclib.add_modifications()
    speclib.add_special_modifications()
    speclib.add_peptide_labeling()
    digested = set(library_keys(speclib.precursor_df))
    listed = [speclib.precursor_df]
    if appended_forms is not None:
        listed.append(_predicted_form_precursors(peptides, appended_forms))
    forms = pd.DataFrame(columns=FORM_COLUMNS)
    if reference_forms is not None:
        forms = _in_range_forms(reference_forms, min_len, max_len)
        listed.append(_reference_form_precursors(forms, reference_proteins, 0))
    speclib.precursor_df = pd.concat(listed, ignore_index=True)
    speclib.add_charge()
    speclib.calc_and_clip_precursor_mz()
    _merge_duplicate_precursors(speclib.precursor_df)
    return _library_forms(forms, speclib.precursor_df, digested)


def _library_forms(forms: pd.DataFrame, precursors: pd.DataFrame, digested: set[str]) -> pd.DataFrame:
    keys = library_keys(forms)
    in_library = keys.isin(set(library_keys(precursors)))
    return forms.loc[in_library].assign(in_digest=keys.loc[in_library].isin(digested)).reset_index(drop=True)


def _candidate_precursors(peptides: pd.DataFrame, protein_idxes: dict[str, str]) -> pd.DataFrame:
    unique = peptides[["sequence", "nAA"]].drop_duplicates("sequence").reset_index(drop=True)
    return unique.assign(
        protein_idxes=unique["sequence"].map(protein_idxes),
        is_prot_nterm=False,
        is_prot_cterm=False,
        mods="",
        mod_sites="",
    )


def prepare_hla_library(  # noqa: PLR0913
    speclib: SpecLibFasta,
    binders: pd.DataFrame,
    appended: pd.DataFrame,
    reference_proteins: pd.DataFrame,
    *,
    min_len: int,
    max_len: int,
    appended_forms: pd.DataFrame | None = None,
    reference_forms: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Populate an HLA library with binders, intact appended peptides and the reference forms.

    Each distinct binder or appended sequence is its own library protein. The search reannotates
    library peptides with the FASTA proteins that contain them.

    Parameters
    ----------
    speclib : SpecLibFasta
        Library configured with the modification and charge settings. Its protein and
        precursor tables are replaced.
    binders : pandas.DataFrame
        Reference peptides the binding filter keeps, with ``sequence`` and ``nAA``.
    appended : pandas.DataFrame
        Appended peptides within the length bounds, with ``sequence`` and ``nAA``.
    reference_proteins : pandas.DataFrame
        AlphaBase protein table of the reference proteins.
    min_len, max_len : int
        Inclusive length bounds of the reference forms.
    appended_forms : pandas.DataFrame, optional
        Columns ``sequence``, ``mods`` and ``mod_sites`` in AlphaBase notation. When given,
        every appended sequence enters the library only in its listed forms, and the library's
        modification rules apply to binders alone.
    reference_forms : pandas.DataFrame, optional
        Reference spellings with the forms ``extend_fasta`` explains predictions by, in the same
        columns. Each enters the library as written, without the binding filter, on every
        reference protein that contains its spelling.

    Returns
    -------
    pandas.DataFrame
        The reference forms in the library, in the same columns, and ``in_digest``, whether the
        peptides the modification rules apply to hold the same precursor.

    Raises
    ------
    ValueError
        If an appended sequence has no listed form or a reference form is in no reference protein.
    """
    candidates = pd.concat([binders, appended], ignore_index=True)[["sequence", "nAA"]].drop_duplicates("sequence")
    protein_ids = [str(position) for position in range(len(candidates))]
    speclib.protein_df = pd.DataFrame(
        {
            "sequence": candidates["sequence"].to_numpy(),
            "protein_id": protein_ids,
            "nAA": candidates["nAA"].to_numpy(),
            "full_name": protein_ids,
            "gene_org": protein_ids,
            "gene_name": protein_ids,
        }
    )
    index = dict(zip(candidates["sequence"], protein_ids, strict=True))
    speclib.precursor_df = _candidate_precursors(candidates if appended_forms is None else binders, index)
    speclib.add_modifications()
    digested = set(library_keys(speclib.precursor_df))
    listed = [speclib.precursor_df]
    if appended_forms is not None:
        listed.append(_predicted_form_precursors(_candidate_precursors(appended, index), appended_forms))
    forms = pd.DataFrame(columns=FORM_COLUMNS)
    if reference_forms is not None:
        forms = _in_range_forms(reference_forms, min_len, max_len)
        offset = len(speclib.protein_df)
        speclib.protein_df = pd.concat([speclib.protein_df, reference_proteins], ignore_index=True)
        listed.append(_reference_form_precursors(forms, reference_proteins, offset))
    speclib.precursor_df = pd.concat(listed, ignore_index=True)
    speclib.add_charge()
    _merge_duplicate_precursors(speclib.precursor_df)
    return _library_forms(forms, speclib.precursor_df, digested)
