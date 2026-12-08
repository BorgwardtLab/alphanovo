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

from alphanovo.cli import dda_search
from alphanovo.entrapment.accepted_psms import translate_modifications
from alphanovo.utils.converters.mzml_to_speclib import MzMLParser
from experiments.metaproteomics_explorations import mapping_evidence as evidence
from experiments.metaproteomics_explorations.metaproteome_inputs import write_json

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
        ``series``, ``number``, ``charge`` and the assigned ``observed_mz``, one row per annotated peak.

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
    return pd.DataFrame(
        {
            "series": [SERIES[kind] for kind in kinds[matched]],
            "number": numbers[matched].astype(int),
            "charge": charges[matched].astype(int),
            "observed_mz": np.asarray(peak_mz, dtype=np.float64)[matched],
        }
    )


def _spectrum(mzml: Path, scan: int) -> dict:
    with evidence.PreIndexedMzML(str(mzml), use_index=True, read_schema=False) as reader:
        spectrum = reader.get_by_id(evidence.native_index(reader)[scan])
    return {
        "precursor_mz": MzMLParser.extract_precursor_info(spectrum, 0)["precursor_mz_observed"],
        "peak_mz": spectrum["m/z array"],
        "peak_intensity": spectrum["intensity array"],
    }


def example_data(  # noqa: PLR0913 -- observations, spectra, search parameters and alignments are separate files
    root: Path, example: dict, loci: pd.DataFrame, *, observations: Path, mzml: dict[str, Path], workflow: Path
) -> dict:
    """Read the named example's spectrum and alignment and annotate its fragments.

    Parameters
    ----------
    root : Path
        Clustering directory with alignment results.
    example : dict
        ``observation_id``, ``locus_id`` and the ``window_fragment`` (``series``, ``number``, ``charge``)
        compared between the identified peptide and the UHGP-90 representative.
    loci : pandas.DataFrame
        Assessed loci with their alignment coordinates.
    observations : Path
        Accepted pooled observations with their ``observation_id``.
    mzml : dict of str to Path
        mzML file of each acquisition.
    workflow : Path
        FragPipe workflow of the expanded search, supplying fragment types and tolerance.

    Returns
    -------
    dict
        ``example`` with the spectrum's run, scan, charge and precursor m/z, the identified peptidoform, its
        peaks, annotated fragments and the window fragment's observed and representative m/z, and
        ``alignment`` with the member and representative proteins and their aligned stretch at the locus.
    """
    settings = dda_search.workflow_fields(workflow.read_text())
    if settings["msfragger.fragment_mass_units"] != "1":
        raise ValueError("Fragment tolerance must be in ppm")
    ppm = float(settings["msfragger.fragment_mass_tolerance"])
    fragment_types = [
        f"{series}_z{charge}"
        for series in settings["msfragger.fragment_ion_series"].split(",")
        for charge in range(1, int(settings["msfragger.max_fragment_charge"]) + 1)
    ]
    observation = pd.read_parquet(observations, filters=[("observation_id", "==", example["observation_id"])]).iloc[0]
    source = translate_modifications(pd.Series([observation.assigned_modifications])).iloc[0]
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
            "run": observation.run,
            "scan": int(observation.scan),
            "charge": int(observation.charge),
            "precursor_mz": spectrum["precursor_mz"],
            "source_sequence": observation.sequence,
            "source_mods": source["mods"],
            "source_mod_sites": source["mod_sites"],
            "peak_mz": spectrum["peak_mz"],
            "peak_intensity": spectrum["peak_intensity"],
            "fragments": fragments.to_dict("records"),
            "window": {
                **window,
                "observed_mz": float(observed_mz),
                "representative_mz": float(expected.iloc[row, 0]),
            },
        },
        "alignment": {
            "protein_id": locus.protein_id,
            "representative_id": locus.representative_id,
            "member_sequence": pair.member_alignment[start:end],
            "representative_sequence": pair.representative_alignment[start:end],
        },
    }
    return cast("dict", _plain(values))


def population_flow(eligible: pd.Index, loci: pd.DataFrame) -> pd.DataFrame:
    """Count the eligible peptides and those with at least one verified omission.

    Parameters
    ----------
    eligible : pandas.Index
        Normalized sequences of the eligible peptides.
    loci : pandas.DataFrame
        Assessed loci with ``norm`` and ``verified_omission``.

    Returns
    -------
    pandas.DataFrame
        ``stage`` and distinct ``peptides`` of both populations.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.metaproteomics_explorations.uhgp_clustering_report import population_flow
    >>> loci = pd.DataFrame({"norm": ["ACDK", "ACDK", "VCDK"], "verified_omission": [True, False, False]})
    >>> population_flow(pd.Index(["ACDK", "VCDK", "WCDK"]), loci)["peptides"].tolist()
    [3, 1]
    """
    verified = eligible.isin(loci.loc[loci["verified_omission"], "norm"])
    return pd.DataFrame(
        {
            "stage": ["Exact full-baseline absence (eligible)", "Verified omission (at least one)"],
            "peptides": [len(eligible), int(verified.sum())],
        }
    )


def run(root: Path, example: dict, *, observations: Path, mzml: dict[str, Path], workflow: Path) -> None:
    """Write the eligible and verified-omission counts and the named example's annotated spectrum.

    Parameters
    ----------
    root : Path
        Clustering directory with population, mapping and alignment results.
    example : dict
        ``observation_id``, ``locus_id`` and ``window_fragment`` of the displayed example.
    observations : Path
        Accepted pooled observations with their ``observation_id``.
    mzml : dict of str to Path
        mzML file of each acquisition.
    workflow : Path
        FragPipe workflow of the expanded search.
    """
    output = root / "summary"
    output.mkdir()
    eligible = pd.Index(pd.read_parquet(root / "mapping/eligible.parquet", columns=["norm"])["norm"])
    loci = pd.read_parquet(
        root / "alignments/loci.parquet",
        columns=[
            "norm",
            "locus_id",
            "protein_id",
            "representative_id",
            "pair_id",
            "alignment_start0",
            "alignment_end0",
            "verified_omission",
        ],
    )
    population_flow(eligible, loci).to_csv(output / "population_flow.csv", index=False)
    write_json(
        output / "example_data.json",
        example_data(root, example, loci, observations=observations, mzml=mzml, workflow=workflow),
    )
