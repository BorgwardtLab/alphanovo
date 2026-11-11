"""Translate accepted FragPipe PSM modifications and annotate their measured spectra.

Accepted PSMs carry FragPipe's assigned modifications, fixed carbamidomethylation
included; AlphaBase translates them into modification names and sites. Each
PSM's spectrum is read from its mzML file by native scan number through the
file's embedded index. AlphaBase annotates the observed
fragment ions, and the fragments that are observed mark which residue order of
the peptide is resolved; unresolved stretches become residue groups (anchor
bags) in the ``pattern`` column.
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from alphabase.psm_reader.msfragger_reader import MSFraggerModificationTranslator
from alphabase.spectral_library.annotate import add_dense_lib
from alphabase.spectral_library.flat import SpecLibFlat
from pyteomics.mzml import PreIndexedMzML

from alphanovo.utils.anchor_bag import compute_anchor_bag
from alphanovo.utils.converters.mzml_to_speclib import MzMLParser

MODIFICATIONS = ("Carbamidomethyl@C", "Oxidation@M", "Acetyl@Any_N-term")
EVIDENCE_COLUMNS = (
    "sample",
    "source",
    "spectrum",
    "native_scan",
    "charge",
    "norm",
    "sequence",
    "mods",
    "mod_sites",
    "observed_neutral_mass",
    "calculated_neutral_mass",
)


def read_settings(path: Path | str) -> dict[str, str]:
    """Read a ``fragger.params`` file.

    Parameters
    ----------
    path : Path or str
        MSFragger parameter file.

    Returns
    -------
    dict of str to str
        Setting names and whitespace-normalized values, without comments.
    """
    settings = {}
    for raw_line in Path(path).read_text().splitlines():
        line = raw_line.partition("#")[0].strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() in settings:
            raise ValueError(f"Duplicate setting in {path}: {key}")
        settings[key.strip()] = " ".join(value.split())
    return settings


def translate_batch(rows: list[dict], translator: MSFraggerModificationTranslator) -> Iterator[dict]:
    """Translate FragPipe modifications into AlphaBase names and sites.

    Parameters
    ----------
    rows : list of dict
        PSMs with ``sequence``, ``spectrum`` and FragPipe ``_tmp_mods``.
    translator : MSFraggerModificationTranslator
        AlphaBase translator for the searched modifications.

    Yields
    ------
    dict
        Each row with ``mods`` and ``mod_sites`` ordered by site.
    """
    frame = translator.translate(pd.DataFrame(rows))
    for row in frame.to_dict("records"):
        mods = row["mods"].split(";") if row["mods"] else []
        sites = [int(site) for site in row["mod_sites"].split(";")] if row["mod_sites"] else []
        ordered = sorted(zip(sites, mods, strict=True))
        row["mods"] = ";".join(mod for _, mod in ordered)
        row["mod_sites"] = ";".join(str(site) for site, _ in ordered)
        yield row


def native_index(reader: PreIndexedMzML) -> dict[int, str]:
    """Map native scan numbers to mzML spectrum IDs.

    Parameters
    ----------
    reader : PreIndexedMzML
        mzML reader with an embedded spectrum index.

    Returns
    -------
    dict of int to str
        Native scan number for each spectrum ID.
    """
    scans = {}
    for native_id in reader.default_index:
        scan = MzMLParser.parse_scan_number(native_id, -1)
        if scan in scans:
            raise ValueError(f"Ambiguous native scan {scan} in mzML index")
        scans[scan] = native_id
    return scans


def _native_spectrum(
    reader: PreIndexedMzML, scans: dict[int, str], row: dict
) -> tuple[np.ndarray, np.ndarray, set[int]]:
    spectrum = reader.get_by_id(scans[row["native_scan"]])
    precursors = spectrum.get("precursorList", {}).get("precursor", [])
    ions = [ion for precursor in precursors for ion in precursor.get("selectedIonList", {}).get("selectedIon", [])]
    charges = {int(ion["charge state"]) for ion in ions if "charge state" in ion}
    return np.asarray(spectrum["m/z array"]), np.asarray(spectrum["intensity array"]), charges


def annotate_batch(
    rows: list[dict], reader: PreIndexedMzML, scans: dict[int, str], charged_types: list[str] | tuple[str, ...]
) -> tuple[list[dict], int, int]:
    """Annotate PSM spectra and record the residue order their fragments resolve.

    Parameters
    ----------
    rows : list of dict
        Translated PSMs with ``native_scan``, ``charge``, ``sequence``, ``norm``,
        ``mods``, ``mod_sites``, ``precursor_mz`` and ``rt``.
    reader : PreIndexedMzML
        Indexed mzML reader of the PSMs' acquisition.
    scans : dict of int to str
        Native scan numbers mapped to spectrum IDs, from :func:`native_index`.
    charged_types : list or tuple of str
        AlphaBase fragment types annotated.

    Returns
    -------
    tuple[list[dict], int, int]
        Evidence records with an anchor-bag ``pattern``, the number of
        spectra read and the number of peaks read.
    """
    ranges, spectra, blocks = {}, {}, []
    cursor = 0
    for row in rows:
        scan = row["native_scan"]
        if scan in ranges:
            continue
        mzs, intensities, charges = _native_spectrum(reader, scans, row)
        spectra[scan] = charges
        ranges[scan] = (cursor, cursor + len(mzs))
        cursor += len(mzs)
        blocks.append(pd.DataFrame({"mz": mzs, "intensity": intensities}))
    precursors = []
    for row_id, row in enumerate(rows):
        if row["charge"] not in spectra[row["native_scan"]]:
            raise ValueError(f"PSM/native precursor charge mismatch: {row['spectrum']}")
        start, stop = ranges[row["native_scan"]]
        precursors.append(
            {
                "sequence": row["sequence"],
                "mods": row["mods"],
                "mod_sites": row["mod_sites"],
                "charge": row["charge"],
                "spec_idx": row_id,
                "precursor_mz": row["precursor_mz"],
                "nAA": len(row["sequence"]),
                "rt": row["rt"],
                "flat_frag_start_idx": start,
                "flat_frag_stop_idx": stop,
            }
        )
    flat = SpecLibFlat()
    flat._precursor_df = pd.DataFrame(precursors)
    flat._fragment_df = pd.concat(blocks, ignore_index=True)
    enriched = add_dense_lib(flat, charged_types)
    annotated = enriched.precursor_df
    # spec_idx is a unique batch row ID, not native scan or sorted row position.
    # add_dense_lib restores it through its own sort/merge, even for identical
    # peptidoforms or two search hypotheses on the same native spectrum.
    ids = annotated["spec_idx"].to_numpy(dtype=int)
    if len(ids) != len(rows) or set(ids) != set(range(len(rows))):
        raise ValueError("AlphaBase changed/lost accepted PSM row identities")
    coverage = (enriched._fragment_intensity_df.to_numpy() > 0).any(axis=1)
    output = []
    for item in annotated.itertuples(index=False):
        row = rows[int(item.spec_idx)]
        if (item.sequence, item.mods, item.mod_sites, int(item.charge)) != (
            row["sequence"],
            row["mods"],
            row["mod_sites"],
            row["charge"],
        ):
            raise ValueError("AlphaBase peptidoform/row identity mismatch")
        bag = compute_anchor_bag(row["norm"], coverage[int(item.frag_start_idx) : int(item.frag_stop_idx)])
        record = {name: row[name] for name in EVIDENCE_COLUMNS if name in row}
        record["pattern"] = bag.to_string()
        output.append(record)
    return output, len(ranges), cursor
