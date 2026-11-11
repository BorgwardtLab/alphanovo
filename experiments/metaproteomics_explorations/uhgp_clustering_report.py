"""Aggregate UHGP locus evidence by peptide and annotate the measured spectrum of one named example.

Counts are distinct I/L-normalized peptides, not the loci that carry them. The example's spectrum is
annotated with AlphaBase b and y fragments at the fragment tolerance and charges of the expanded search.
"""

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from alphabase.peptide.fragment import FRAGMENT_TYPES, create_fragment_mz_dataframe, flatten_fragments
from alphabase.spectral_library.annotate import annotate_spectrum

from alphanovo.utils.converters.mzml_to_speclib import MzMLParser
from experiments.metaproteomics_explorations import mapping_evidence as evidence
from experiments.metaproteomics_explorations.metaproteome_inputs import write_json

MECHANISMS = ("local_substitution", "local_indel", "terminal_missing")
SERIES = {FRAGMENT_TYPES[name].series_id: name for name in ("b", "y")}


def _plain(value: object) -> object:
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if value is pd.NA or (isinstance(value, float) and not np.isfinite(value)):
        return None
    return value


def annotate_fragments(peptidoform: dict, peak_mz: np.ndarray, fragment_types: list[str], ppm: float) -> pd.DataFrame:
    """Assign measured peaks to a peptidoform's theoretical fragments with AlphaBase.

    Parameters
    ----------
    peptidoform : dict
        ``sequence``, ``mods`` and ``mod_sites`` in AlphaBase notation and the precursor ``charge``.
    peak_mz : numpy.ndarray
        Measured peak m/z values.
    fragment_types : list of str
        Charged fragment types such as ``b_z1``.
    ppm : float
        Fragment mass tolerance.

    Returns
    -------
    pandas.DataFrame
        ``series``, ``number``, ``charge``, theoretical ``mz`` and the assigned ``observed_mz``, one row per
        annotated peak.

    Example
    -------
    >>> import numpy as np
    >>> from experiments.metaproteomics_explorations.uhgp_clustering_report import annotate_fragments
    >>> peptidoform = {"sequence": "PEPTIDEK", "mods": "", "mod_sites": "", "charge": 2}
    >>> table = annotate_fragments(peptidoform, np.array([98.0600, 147.1128, 500.0]), ["b_z1", "y_z1"], 20.0)
    >>> table[["series", "number", "charge"]].values.tolist()
    [['b', 1, 1], ['y', 1, 1]]
    """
    frame = pd.DataFrame([{**peptidoform, "nAA": len(peptidoform["sequence"])}])
    fragments = create_fragment_mz_dataframe(frame, fragment_types)
    _, flat = flatten_fragments(frame, fragments, pd.DataFrame(), keep_top_k_fragments=fragments.size)
    kinds, _, charges, numbers, _, errors = annotate_spectrum(
        np.asarray(peak_mz, dtype=np.float64),
        flat["mz"].to_numpy(),
        flat["type"].to_numpy(),
        flat["loss_type"].to_numpy(),
        flat["charge"].to_numpy(),
        flat["number"].to_numpy(),
        flat["position"].to_numpy(),
        mass_error_ppm=ppm,
    )
    matched = np.isfinite(errors)
    table = pd.DataFrame(
        {
            "series": [SERIES[kind] for kind in kinds[matched]],
            "number": numbers[matched].astype(int),
            "charge": charges[matched].astype(int),
            "observed_mz": np.asarray(peak_mz, dtype=np.float64)[matched],
        }
    )
    theoretical = flat.assign(series=flat["type"].map(SERIES))[["series", "number", "charge", "mz"]]
    return table.merge(theoretical, on=["series", "number", "charge"], how="left", validate="many_to_one")


def _spectrum(mzml: Path, scan: int) -> dict:
    with evidence.PreIndexedMzML(str(mzml), use_index=True, read_schema=False) as reader:
        spectrum = reader.get_by_id(evidence.native_index(reader)[scan])
    return {
        "precursor_mz": MzMLParser.extract_precursor_info(spectrum, 0)["precursor_mz"],
        "peak_mz": spectrum["m/z array"],
        "peak_intensity": spectrum["intensity array"],
    }


def example_data(root: Path, example: dict, loci: pd.DataFrame, *, mzml: dict[str, Path], fragger_params: Path) -> dict:
    """Read the named example's spectrum and alignment and annotate its fragments.

    Parameters
    ----------
    root : Path
        Clustering directory with population and alignment results.
    example : dict
        ``observation_id``, ``locus_id`` and the ``window_fragment`` (``series``, ``number``, ``charge``)
        compared between the identified peptide and the UHGP-90 representative.
    loci : pandas.DataFrame
        Assessed loci with their alignment coordinates.
    mzml : dict of str to Path
        mzML file of each acquisition.
    fragger_params : Path
        MSFragger parameters of the expanded search, supplying fragment types and tolerance.

    Returns
    -------
    dict
        ``example`` with peaks, annotated fragments and the window fragment's observed and representative
        m/z; ``pairs`` and ``loci`` rows of the selected locus.
    """
    settings = evidence.read_settings(fragger_params)
    if settings["fragment_mass_units"] != "1":
        raise ValueError("Fragment tolerance must be in ppm")
    ppm = float(settings["fragment_mass_tolerance"])
    fragment_types = [
        f"{series}_z{charge}"
        for series in settings["fragment_ion_series"].split(",")
        for charge in range(1, int(settings["max_fragment_charge"]) + 1)
    ]
    observation = pd.read_parquet(
        root / "population/observations.parquet", filters=[("observation_id", "==", example["observation_id"])]
    ).iloc[0]
    translator = evidence.MSFraggerModificationTranslator(list(evidence.MODIFICATIONS), 0.0001, {})
    source = next(
        evidence.translate_batch(
            [
                {
                    "sequence": observation.sequence,
                    "_tmp_mods": observation.assigned_modifications,
                    "spectrum": observation.spectrum,
                    "observed_neutral_mass": observation.observed_mass,
                    "calculated_neutral_mass": observation.calculated_mass,
                    "precursor_mz": observation.precursor_mz,
                    "rt": observation.retention / 60,
                }
            ],
            translator,
        )
    )
    spectrum = _spectrum(mzml[observation.run], int(observation.scan))
    locus = loci.loc[loci.locus_id.eq(example["locus_id"])].iloc[0]
    pair = pd.read_parquet(root / "alignments/pairs.parquet", filters=[("pair_id", "==", locus.pair_id)]).iloc[0]
    start, end = int(locus.alignment_start0), int(locus.alignment_end0)
    representative = pair.representative_alignment[start:end].replace("-", "")
    peptidoform = {
        "sequence": observation.sequence,
        "mods": source["mods"],
        "mod_sites": source["mod_sites"],
        "charge": int(observation.charge),
    }
    fragments = annotate_fragments(peptidoform, spectrum["peak_mz"], fragment_types, ppm)
    window = example["window_fragment"]
    observed = fragments.loc[
        fragments.series.eq(window["series"])
        & fragments.number.eq(window["number"])
        & fragments.charge.eq(window["charge"])
    ]
    intensity = dict(zip(spectrum["peak_mz"], spectrum["peak_intensity"], strict=True))
    observed_mz = max(observed.observed_mz, key=intensity.__getitem__)
    frame = pd.DataFrame([{**peptidoform, "sequence": representative, "nAA": len(representative)}])
    expected = create_fragment_mz_dataframe(frame, [f"{window['series']}_z{window['charge']}"])
    number = int(window["number"])
    row = number - 1 if window["series"] == "b" else len(representative) - number - 1
    values = {
        "example": {
            "observation_id": example["observation_id"],
            "locus_id": example["locus_id"],
            "pair_id": locus.pair_id,
            "norm": observation.norm,
            "source_sequence": observation.sequence,
            "source_mods": source["mods"],
            "source_mod_sites": source["mod_sites"],
            "run": observation.run,
            "scan": int(observation.scan),
            "charge": int(observation.charge),
            "precursor_mz": spectrum["precursor_mz"],
            "fragment_ppm": ppm,
            "peak_mz": spectrum["peak_mz"],
            "peak_intensity": spectrum["peak_intensity"],
            "fragments": fragments.to_dict("records"),
            "window": {
                **window,
                "observed_mz": float(observed_mz),
                "representative_sequence": representative,
                "representative_mz": float(expected.iloc[row, 0]),
            },
        },
        "pairs": pair.to_dict(),
        "loci": locus.to_dict(),
    }
    return cast("dict", _plain(values))


def _any_by_norm(table: pd.DataFrame, flag: str, index: pd.Index) -> pd.Series:
    return cast("pd.Series", table.groupby("norm")[flag].any().reindex(index, fill_value=False).astype(bool))


def summarize_peptides(peptides: pd.DataFrame, loci: pd.DataFrame) -> pd.DataFrame:
    """Flag each eligible peptide by the loci assessed for it.

    Parameters
    ----------
    peptides : pandas.DataFrame
        Eligible peptides indexed by ``norm``.
    loci : pandas.DataFrame
        Assessed loci with link, interpretation, omission and mechanism flags.

    Returns
    -------
    pandas.DataFrame
        The peptides with locus counts and ``any_``/``all_`` flags; mechanisms count only verified omissions.
    """
    peptides = peptides.copy()
    peptides["locus_count"] = loci.groupby("norm").size().reindex(peptides.index, fill_value=0)
    peptides["valid_cluster_link"] = _any_by_norm(loci, "valid_link", peptides.index)
    peptides["direct_member_assignment"] = _any_by_norm(loci, "direct_member_assignment", peptides.index)
    loci = loci.copy()
    for flag in MECHANISMS:
        loci[flag] &= loci.verified_omission
    for flag in ("interpretable", "verified_omission", *MECHANISMS):
        peptides[f"any_{flag}"] = _any_by_norm(loci, flag, peptides.index)
        peptides[f"all_{flag}"] = (
            loci.groupby("norm")[flag].all().reindex(peptides.index, fill_value=False).astype(bool)
        )
    return peptides


def _write_summary_tables(
    *, exact: pd.DataFrame, output: Path, peptides: pd.DataFrame, population: pd.DataFrame
) -> None:
    an_plus = int(population.accepted_an_plus.sum())
    appended = len(exact)
    support = int(exact.exact_uhgp100_supported.sum())
    denominator = len(peptides)
    flow = []

    def add(label: str, count: int, total: int, domain: str) -> None:
        flow.append(
            {
                "stage": label,
                "peptides": int(count),
                "denominator": int(total),
                "denominator_population": domain,
                "fraction": float(count / total) if total else None,
            }
        )

    add("Accepted AN+ (PSM-derived)", an_plus, an_plus, "accepted AN+ distinct normalized peptides")
    add("Appended-assigned AN+", appended, an_plus, "accepted AN+ distinct normalized peptides")
    add("Exact UHGP-100 support", support, appended, "accepted appended-assigned AN+ peptides")
    add(
        "Exact full-baseline absence (eligible)",
        denominator,
        support,
        "exact UHGP100-supported appended-assigned AN+ peptides",
    )
    for label, flag in [
        ("Valid cluster link", "valid_cluster_link"),
        ("Interpretable locus (at least one)", "any_interpretable"),
        ("Verified omission (at least one)", "any_verified_omission"),
        ("AN+-exclusive (separate annotation)", "an_plus_exclusive"),
    ]:
        add(label, peptides[flag].sum(), denominator, "all eligible mechanism-analysis peptides, including unresolved")
    pd.DataFrame(flow).to_csv(output / "population_flow.csv", index=False)
    mechanism_rows = [
        {
            "mechanism": flag,
            "at_least_one_locus": int(peptides[f"any_{flag}"].sum()),
            "all_assessed_loci": int(peptides[f"all_{flag}"].sum()),
            "denominator": denominator,
            "denominator_population": "all eligible peptides; classes overlap",
        }
        for flag in MECHANISMS
    ]
    pd.DataFrame(mechanism_rows).to_csv(output / "mechanisms.csv", index=False)
    flags = [f"any_{flag}" for flag in MECHANISMS]
    overlaps = peptides.groupby(flags, dropna=False).size().rename("peptides").reset_index()
    overlaps["denominator"] = denominator
    overlaps.to_csv(output / "overlapping_memberships.csv", index=False)


def run(root: Path, example: dict, *, mzml: dict[str, Path], fragger_params: Path) -> None:
    """Write peptide tables from the assessed loci and the named example's annotated spectrum.

    Parameters
    ----------
    root : Path
        Clustering directory with population, mapping and alignment results.
    example : dict
        ``observation_id``, ``locus_id`` and ``window_fragment`` of the displayed example.
    mzml : dict of str to Path
        mzML file of each acquisition.
    fragger_params : Path
        MSFragger parameters of the expanded search.
    """
    output = root / "summary"
    output.mkdir()
    population = pd.read_parquet(root / "population/peptides.parquet", columns=["accepted_an_plus"])
    exact = pd.read_parquet(root / "mapping/peptides.parquet", columns=["exact_uhgp100_supported"])
    eligible = pd.read_parquet(root / "mapping/eligible.parquet").set_index("norm")
    loci = pd.read_parquet(
        root / "alignments/loci.parquet",
        columns=[
            "norm",
            "locus_id",
            "protein_id",
            "representative_id",
            "pair_id",
            "start0",
            "end0",
            "alignment_start0",
            "alignment_end0",
            "representative_start0",
            "representative_end0",
            "valid_link",
            "direct_member_assignment",
            "interpretable",
            "verified_omission",
            *MECHANISMS,
        ],
    )
    peptides = summarize_peptides(eligible, loci)
    peptides.reset_index().to_parquet(output / "peptides.parquet", index=False)
    _write_summary_tables(exact=exact, output=output, peptides=peptides, population=population)
    write_json(
        output / "example_data.json",
        example_data(root, example, loci, mzml=mzml, fragger_params=fragger_params),
    )
