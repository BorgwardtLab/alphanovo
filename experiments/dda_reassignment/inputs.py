"""Read native MS2 counts and accepted scan assignments for the three DDA applications."""

import base64
import re
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from lxml import etree
from pyprojroot import here

from alphanovo.entrapment.accepted_psms import appended_only, passes_percolator_probability, read_target_rows
from alphanovo.utils.peptides import normalize_peptide_sequence

PSM_COLUMNS = {
    "Spectrum": "spectrum",
    "Peptide": "sequence",
    "Assigned Modifications": "assigned_modifications",
    "Probability": "probability",
}


@dataclass(frozen=True)
class RunInputs:
    """Accepted assignments of both searches and the native MS2 count for one acquisition."""

    run: str
    native_ms2: int
    reference: pd.DataFrame
    extended: pd.DataFrame


def raw_psms(path: Path, *, probability_cutoff: bool) -> pd.DataFrame:
    """Read Philosopher target PSMs and keep the highest reported probability per run and scan.

    Parameters
    ----------
    path : pathlib.Path
        Philosopher-filtered ``psm.tsv``.
    probability_cutoff : bool
        Also require the inclusive Percolator probability threshold of 0.99.

    Returns
    -------
    pandas.DataFrame
        One row per accepted scan with the literal and I/L-normalized peptide and AlphaNovo-only credit.
    """
    psms = read_target_rows(path, list(PSM_COLUMNS))
    if probability_cutoff:
        psms = psms.loc[psms["Probability"].map(passes_percolator_probability)]
    psms = psms.rename(columns=PSM_COLUMNS)
    psms["an_only"] = psms["targets"].map(appended_only)
    # Preserve dots in a run name and drop the redundant scan and charge suffixes.
    spectrum = psms["spectrum"].str.rsplit(".", n=3)
    psms["run"] = spectrum.str[0]
    psms["scan"] = spectrum.str[1].astype("int64")
    psms["normalized_sequence"] = psms["sequence"].map(normalize_peptide_sequence)
    return psms.sort_values("probability", ascending=False, kind="stable").drop_duplicates(["run", "scan"])


def indexed_tic_ms2(path: Path) -> int:
    """Count native MS2 spectra from the acquisition-wide MS-level array of a Figure 5 mzML.

    Parameters
    ----------
    path : pathlib.Path
        Indexed ProteoWizard mzML with a total ion current chromatogram and a compressed integer MS-level array.

    Returns
    -------
    int
        Count of entries with MS level two. The array length must match the declared spectrum count.
    """
    with path.open("rb") as handle:
        header = handle.read(32_768)
        handle.seek(max(0, path.stat().st_size - 4096))
        trailer = handle.read()
        count = re.search(rb'<spectrumList\s+count="(\d+)"', header)
        start = re.search(rb'<offset idRef="TIC">(\d+)</offset>', trailer)
        end = re.search(rb"<indexListOffset>(\d+)</indexListOffset>", trailer)
        if not (count and start and end):
            raise ValueError(f"Missing spectrum count or indexed TIC offsets in {path}")
        handle.seek(int(start[1]))
        xml = handle.read(int(end[1]) - int(start[1]))
    tag = b"</chromatogram>"
    chromatogram = etree.fromstring(xml[: xml.index(tag) + len(tag)], parser=etree.XMLParser(resolve_entities=False))
    for array in chromatogram.findall(".//binaryDataArray"):
        params = {p.attrib["accession"]: p.attrib.get("value") for p in array.findall("cvParam")}
        if params.get("MS:1000786") == "ms level":
            if not {"MS:1000522", "MS:1000574"}.issubset(params):
                raise ValueError(f"Expected a zlib-compressed 64-bit integer MS-level array in {path}")
            levels = np.frombuffer(zlib.decompress(base64.b64decode(array.findtext("binary") or "")), dtype="<i8")
            if levels.size != int(chromatogram.attrib["defaultArrayLength"]) or levels.size != int(count[1]):
                raise ValueError(f"TIC length differs from the acquisition spectrum count in {path}")
            return int(np.count_nonzero(levels == 2))
    raise ValueError(f"Missing TIC MS-level array in {path}")


# Both MPNST acceptance rules count the same acquisitions, so each mzML is streamed once.
@cache
def streamed_ms2(path: Path) -> int:
    """Count native MS2 spectra in an mzML without a TIC MS-level array, without decoding binary arrays."""
    count = 0
    for _, spectrum in etree.iterparse(path, events=("end",), tag="{*}spectrum", resolve_entities=False):
        level = spectrum.find("{*}cvParam[@accession='MS:1000511']")
        if level is None:
            raise ValueError(f"Missing MS level in {path}: {spectrum.get('id')}")
        if level.get("value") == "2":
            count += 1
        spectrum.getparent().remove(spectrum)
    return count


def _plasma_runs(paths: dict[str, Path], *, probability_cutoff: bool) -> Iterator[RunInputs]:
    # The scan ladder lists every native MS2 scan of the 18 acquisitions, including empty spectra.
    native = pd.read_parquet(paths["scan_ladders"], columns=["run"]).groupby("run").size()
    report = "search/LabCohort_Neat/psm.tsv"
    for run, native_ms2 in native.items():
        reference_path = paths["search_root"] / "reference" / str(run) / report
        extended_path = paths["search_root"] / "extended" / str(run) / report
        reference = raw_psms(reference_path, probability_cutoff=probability_cutoff)
        extended = raw_psms(extended_path, probability_cutoff=probability_cutoff)
        yield RunInputs(str(run), int(native_ms2), reference, extended)


def _gut_runs(paths: dict[str, Path]) -> Iterator[RunInputs]:
    cohort = pd.read_csv(paths["cohort"]).set_index("sample", verify_integrity=True)["mzml"]
    columns = ["run", "scan", "sequence", "assigned_modifications", "search_name", "appended_assignment"]
    observations = pd.read_parquet(paths["observations"], columns=columns, use_threads=False)
    observations = observations.rename(columns={"appended_assignment": "an_only"})
    observations["normalized_sequence"] = observations["sequence"].map(normalize_peptide_sequence)
    searches = observations.groupby(["run", "search_name"])
    for run, mzml in cohort.items():
        yield RunInputs(
            str(run),
            indexed_tic_ms2(Path(mzml)),
            searches.get_group((run, "pooled_standard")),
            searches.get_group((run, "pooled_augmented")),
        )


def _mpnst_runs(paths: dict[str, Path], *, probability_cutoff: bool) -> Iterator[RunInputs]:
    reference = raw_psms(paths["reference"], probability_cutoff=probability_cutoff)
    extended = raw_psms(paths["extended"], probability_cutoff=probability_cutoff)
    mzmls = {path.stem: path for path in sorted(paths["mzml_dir"].glob("*.mzML"))}
    unexpected = set(reference["run"]).union(extended["run"]) - mzmls.keys()
    if unexpected:
        raise ValueError(f"MPNST searches contain acquisitions without an mzML: {sorted(unexpected)}")
    for run, mzml in mzmls.items():
        run_reference = reference.loc[reference["run"].eq(run)]
        run_extended = extended.loc[extended["run"].eq(run)]
        yield RunInputs(run, streamed_ms2(mzml), run_reference, run_extended)


def iter_runs(application: str, config: Path, *, probability_cutoff: bool) -> Iterator[RunInputs]:
    """Load paired search assignments for each acquisition in one application.

    Parameters
    ----------
    application : str
        Application key in the input configuration (plasma, gut or mpnst).
    config : pathlib.Path
        YAML with input paths relative to the repository root or absolute.
    probability_cutoff : bool
        Require Probability >= 0.99. The Figure 5 observations contain only this accepted set.

    Yields
    ------
    RunInputs
        Native MS2 count and paired accepted assignments of one acquisition.
    """
    paths = {key: here() / path for key, path in yaml.safe_load(config.read_text())[application].items()}
    if application == "plasma":
        yield from _plasma_runs(paths, probability_cutoff=probability_cutoff)
    elif application == "gut":
        if not probability_cutoff:
            raise ValueError("The Figure 5 observations contain only PSMs with Probability >= 0.99")
        yield from _gut_runs(paths)
    elif application == "mpnst":
        yield from _mpnst_runs(paths, probability_cutoff=probability_cutoff)
    else:
        raise ValueError(f"Unknown application {application!r}")
