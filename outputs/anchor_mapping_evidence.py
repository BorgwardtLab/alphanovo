"""Extract accepted-PSM spectrum evidence without changing published mappings.

Run with the project Python environment. ``--max-psms`` limits emitted rows per
run (balanced, evenly spaced within each assignment class), but reads the complete
accepted AN+ TSV once. A positive limit always labels the result sampled. Peak arrays live
only for one bounded batch; each worker owns one indexed mzML parser at a time.
"""

import csv
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import os
import re
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from multiprocessing.sharedctypes import Synchronized
from pathlib import Path
from tempfile import TemporaryDirectory

import numba
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from alphabase.constants.atom import MASS_H2O
from alphabase.psm_reader.msfragger_reader import MSFraggerModificationTranslator
from alphabase.spectral_library.annotate import add_dense_lib
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger
from pyteomics.auxiliary import HierarchicalOffsetIndex
from pyteomics.mzml import PreIndexedMzML

from alphanovo.utils import entrapment
from alphanovo.utils.anchor_bag import compute_anchor_bag
from alphanovo.utils.entrapment import passes_percolator_probability
from alphanovo.utils.mass_equivalent import AA_MASS
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import file_relations as relations
from experiments.metaproteomics_explorations.artifact_paths import OUTPUT_ROOT
from outputs.anchor_mapping_inputs import SEARCH_ARM, SOURCES, load_manifest

app = typer.Typer(add_completion=False, help=__doc__)
DEFAULT_MANIFEST = OUTPUT_ROOT / "anchor_mapping_anplus/INPUTS.json"
FRAGMENT_CONFIGURATION = OUTPUT_ROOT / "anchor_mapping_pilot/annotation_config.json"
SCALE = 1_000_000_000
CAM = "Carbamidomethyl@C"
OXIDATION = "Oxidation@M"
ACETYLATION = "Acetyl@Any_N-term"
MOD_UNITS = {CAM: 57_021_460_000, OXIDATION: 15_994_900_000, ACETYLATION: 42_010_600_000}
AA_UNITS = {aa: round(mass * SCALE) for aa, mass in AA_MASS.items()}
WATER_UNITS = round(MASS_H2O * SCALE)
# Fragger's rounded residue constants and printed PSM masses differ slightly
# from AlphaBase's elemental masses. 1 mDa covers their cumulative numerical
# precision over the frozen maximum 50 residues; it is NOT a search tolerance.
CALCULATED_MASS_TOLERANCE_DA = 0.001
PSM_COLUMNS = {
    "Probability",
    "Spectrum",
    "Spectrum File",
    "Peptide",
    "Peptide Length",
    "Charge",
    "Protein",
    "Assigned Modifications",
    "Calibrated Observed Mass",
    "Calculated Peptide Mass",
    "Observed M/Z",
    "Retention",
    "Protein Start",
}
NATIVE_SCAN = re.compile(r"(?:^|\s)scan=(\d+)(?:\s|$)")
POSITIONAL_MOD = re.compile(r"(\d+)([A-Z])\(([+-]?\d+(?:\.\d+)?)\)")
TERMINAL_MOD = re.compile(r"N-term\(([+-]?\d+(?:\.\d+)?)\)")
SCHEMA = pa.schema(
    [
        ("sample", pa.string()),
        ("source", pa.string()),
        ("spectrum", pa.string()),
        ("search_arm", pa.string()),
        ("native_scan", pa.int64()),
        ("charge", pa.int64()),
        ("norm", pa.string()),
        ("sequence", pa.string()),
        ("mods", pa.string()),
        ("mod_sites", pa.string()),
        ("pattern", pa.string()),
        ("bond_mask", pa.list_(pa.bool_())),
        ("interval_sequences", pa.list_(pa.string())),
        ("interval_mass_units", pa.list_(pa.int64())),
        ("observed_neutral_mass", pa.float64()),
        ("calculated_neutral_mass", pa.float64()),
    ]
)
EXPECTED_PARAMS = {
    "precursor_mass_lower": "-20",
    "precursor_mass_upper": "20",
    "precursor_mass_units": "1",
    "precursor_true_tolerance": "20",
    "precursor_true_units": "1",
    "fragment_mass_tolerance": "20",
    "fragment_mass_units": "1",
    "isotope_error": "0/1/2/3",
    "calibrate_mass": "0",
    "max_variable_mods_per_peptide": "3",
    "allow_multiple_variable_mods_on_residue": "0",
    "variable_mod_01": "15.9949 M 3",
    "variable_mod_02": "42.0106 [^ 1",
    "add_C_cysteine": "57.02146",
    "clip_nTerm_M": "1",
    "override_charge": "0",
    "fragment_ion_series": "b,y",
    "max_fragment_charge": "2",
    "digest_min_length": "7",
    "digest_max_length": "50",
    "data_type": "0",
    "mass_offsets": "0.0",
    "use_detailed_offsets": "0",
    "localize_delta_mass": "0",
    "mass_diff_to_variable_mod": "0",
    "decoy_prefix": "rev_",
}


class StrictIndexedMzML(PreIndexedMzML):
    """Refuse pyteomics' otherwise silent whole-file index construction."""

    def build_byte_index(self) -> HierarchicalOffsetIndex:
        index = self._find_index_list()
        if not index or "spectrum" not in index or not index["spectrum"]:
            raise ValueError("Missing/invalid embedded mzML spectrum index; sequential fallback forbidden")
        return index


def configure_logging(path: Path) -> None:
    logger.remove()
    logger.add(sys.stdout, level="INFO", enqueue=False)
    logger.add(path, level="INFO", enqueue=False)


def sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path: Path | str, *, with_hash: bool = True) -> dict:
    path = Path(path).resolve()
    stat = path.stat()
    result = {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if with_hash:
        result["sha256"] = sha256(path)
    return result


def check_identity(identity: dict, *, with_hash: bool = False) -> None:
    current = file_identity(identity["path"], with_hash=with_hash)
    for key in ("size", "mtime_ns", "sha256") if with_hash else ("size", "mtime_ns"):
        if current[key] != identity[key]:
            raise ValueError(f"Source identity changed: {identity['path']} ({key})")


def write_json(path: Path, payload: dict) -> None:
    relations.atomic_complete(path, payload)


def read_settings(path: Path | str) -> dict[str, str]:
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


def _validate_effective_settings(params: dict[str, str], params_path: Path) -> None:
    for key, expected in EXPECTED_PARAMS.items():
        if params.get(key) != expected:
            raise ValueError(f"Unsupported frozen search profile: {params_path}: {key}={params.get(key)!r}")
    for key, value in params.items():
        if key.startswith("add_") and key != "add_C_cysteine" and float(value) != 0:
            raise ValueError(f"Unexpected fixed modification: {key}={value}")
        if key.startswith("variable_mod_") and key not in ("variable_mod_01", "variable_mod_02"):
            raise ValueError(f"Unexpected variable modification: {key}={value}")


def _validate_workflow_settings(params: dict[str, str], workflow: dict[str, str]) -> None:
    for key in EXPECTED_PARAMS:
        wk = "msfragger." + key
        if wk in workflow:
            expected = params[key]
            actual = workflow[wk]
            if actual in ("true", "false"):
                actual = str(int(actual == "true"))
            try:
                equal = float(actual) == float(expected)
            except ValueError:
                equal = actual == expected
            if not equal:
                raise ValueError(f"Workflow/effective parameter mismatch: {wk}")


def _validate_workflow_modifications(workflow: dict[str, str]) -> None:
    fixed = []
    for entry in workflow["msfragger.table.fix-mods"].split(";"):
        mass, site, enabled, _ = [part.strip() for part in entry.split(",")]
        if enabled == "true" and float(mass) != 0:
            fixed.append((float(mass), site))
    variable = []
    for entry in workflow["msfragger.table.var-mods"].split(";"):
        mass, site, enabled, maximum = [part.strip() for part in entry.split(",")]
        if enabled == "true":
            variable.append((float(mass), site, int(maximum)))
    if fixed != [(57.02146, "C (cysteine)")] or variable != [(15.9949, "M", 3), (42.0106, "[^", 1)]:
        raise ValueError("Frozen workflow chemistry differs from interval-mapping model")


def validate_profile(completion: dict) -> tuple[dict, dict]:
    workflow_identity = completion["input_identity"]["generated"]["workflow"]
    check_identity(workflow_identity, with_hash=True)
    workflow = read_settings(workflow_identity["path"])
    params_path = Path(workflow_identity["path"]).parent / "fragger.params"
    params = read_settings(params_path)
    _validate_effective_settings(params, params_path)
    # Cross-check effective settings against the provenance-hashed workflow.
    _validate_workflow_settings(params, workflow)
    _validate_workflow_modifications(workflow)
    # All effective scientific parameters must agree across populations/runs. Only
    # database location and CPU allocation are deliberately excluded.
    settings = {k: v for k, v in params.items() if k not in ("database_name", "num_threads")}
    return settings, {"workflow": workflow_identity, "fragger_params": file_identity(params_path)}


@lru_cache(maxsize=1)
def fragment_types() -> tuple[str, ...]:
    configuration = json.loads(FRAGMENT_CONFIGURATION.read_text())
    if configuration["schema"] != "anchor_annotation_configuration/v1":
        raise ValueError("Unsupported frozen fragment configuration")
    check_identity(configuration["source"], with_hash=True)
    return tuple(configuration["fragment_types"])


def make_profile(settings: dict) -> dict:
    return {
        "mass_scale": SCALE,
        "aa_mass_units": AA_UNITS,
        "water_mass_units": WATER_UNITS,
        "cam_mass_units": MOD_UNITS[CAM],
        "oxidation_mass_units": MOD_UNITS[OXIDATION],
        "acetylation_mass_units": MOD_UNITS[ACETYLATION],
        "max_variable_mods": 3,
        "interval_tolerance_da": 0.02,
        "precursor_ppm": 20.0,
        "isotope_errors": [0, 1, 2, 3],
        "fragment_types": list(fragment_types()),
        "fragment_ppm": 20.0,
        "fragment_intensity_threshold": 0.0,
        "search_settings": settings,
        "calculated_mass_tolerance_da": CALCULATED_MASS_TOLERANCE_DA,
        "calculated_mass_tolerance_reason": "1 mDa numerical allowance for rounded Fragger residue constants and printed PSM masses over 7-50 residues; not a matching tolerance",
        "annotation_mass_convention": "AlphaBase standard modification elemental masses; interval sums use exact frozen Fragger modification masses",
        "annotation_preprocessing": "original mzML observed peaks; not a replay of Fragger deisotoping/neutral-loss/top-N preprocessing",
    }


def _accepted_spectrum(row: dict, path: Path | str, line: int, run: str, seen: set[str]) -> tuple[str, int, int]:
    spectrum = row["Spectrum"]
    parts = spectrum.rsplit(".", 3)
    if len(parts) != 4 or parts[0] != run:
        raise ValueError(f"{path}:{line}: Spectrum does not identify run {run}: {spectrum}")
    scan, scan_again, charge = map(int, parts[1:])
    if scan <= 0 or scan != scan_again or charge != int(row["Charge"]) or charge <= 0:
        raise ValueError(f"{path}:{line}: scan/charge identity mismatch: {spectrum}")
    if Path(row["Spectrum File"]).name != f"interact-{run}.pep.xml":
        raise ValueError(f"{path}:{line}: Spectrum File/run mismatch")
    if spectrum in seen:
        raise ValueError(f"{path}:{line}: duplicate accepted Spectrum: {spectrum}")
    seen.add(spectrum)
    return spectrum, scan, charge


def _accepted_peptide(row: dict, path: Path | str, line: int) -> str:
    sequence = row["Peptide"]
    if not 7 <= len(sequence) <= 50 or len(sequence) != int(row["Peptide Length"]):
        raise ValueError(f"{path}:{line}: invalid peptide length")
    if set(sequence) - AA_UNITS.keys():
        raise ValueError(f"{path}:{line}: unsupported residue: {sequence}")
    return sequence


def accepted_rows(  # noqa: PLR0913 -- explicit frozen search scope
    path: Path | str,
    run: str,
    counts: dict,
    members: dict[str, set[str]],
    expected_sha256: str,
    *,
    search_arm: str = SEARCH_ARM,
) -> Iterator[dict]:
    csv.field_size_limit(sys.maxsize)
    seen = set()
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:

        def lines() -> Iterator[str]:
            for line in handle:
                digest.update(line)
                yield line.decode("utf-8")

        reader = csv.DictReader(lines(), delimiter="\t")
        missing = PSM_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for line, row in enumerate(reader, 2):
            protein = row["Protein"]
            if not protein:
                raise ValueError(f"{path}:{line}: assignment without protein")
            if protein.startswith("rev_"):
                continue
            if not passes_percolator_probability(row["Probability"]):
                continue
            if not row["Peptide"]:
                raise ValueError(f"{path}:{line}: assignment without peptide")
            source = "appended" if protein.startswith("a|alphanovo") else "catalogue"
            spectrum, scan, charge = _accepted_spectrum(row, path, line, run, seen)
            sequence = _accepted_peptide(row, path, line)
            norm = normalize_peptide_sequence(sequence)
            counts[source]["accepted"] += 1
            members[source].add(norm)
            yield {
                "sample": run,
                "source": source,
                "search_arm": search_arm,
                "spectrum": spectrum,
                "native_scan": scan,
                "charge": charge,
                "sequence": sequence,
                "norm": norm,
                "_tmp_mods": row["Assigned Modifications"],
                "observed_neutral_mass": float(row["Calibrated Observed Mass"]),
                "calculated_neutral_mass": float(row["Calculated Peptide Mass"]),
                "precursor_mz": float(row["Observed M/Z"]),
                "rt": float(row["Retention"]) / 60,
                "protein_start": row["Protein Start"],
            }
    if digest.hexdigest() != expected_sha256:
        raise ValueError(f"Accepted TSV digest differs from its frozen completion: {path}")


def _validate_raw_modifications(row: dict, sequence: str) -> None:
    # The library translator resolves the chemistry; independently validate
    # raw localization letters, since the translator does not inspect sequence.
    for raw_modification in row["_tmp_mods"].split(","):
        raw = raw_modification.strip()
        if not raw:
            continue
        match = POSITIONAL_MOD.fullmatch(raw)
        if match:
            site, aa, mass = int(match[1]), match[2], float(match[3])
            if not 1 <= site <= len(sequence) or sequence[site - 1] != aa:
                raise ValueError(f"Modification localization mismatch: {row['spectrum']}: {raw}")
            expected = {"C": 57.02146, "M": 15.9949}.get(aa)
            if expected is None or abs(mass - expected) > 0.0001:
                raise ValueError(f"Unsupported assigned chemistry: {row['spectrum']}: {raw}")
        else:
            terminal = TERMINAL_MOD.fullmatch(raw)
            if not terminal or abs(float(terminal[1]) - 42.0106) > 0.0001:
                raise ValueError(f"Unsupported terminal chemistry: {row['spectrum']}: {raw}")


def _add_fixed_cam(sequence: str, assigned: dict[int, str]) -> None:
    for site, aa in enumerate(sequence, 1):
        if aa == "C":
            if site in assigned and assigned[site] != CAM:
                raise ValueError(f"Conflicting fixed CAM at {site}")
            assigned[site] = CAM


def _assigned_modifications(row: dict, sequence: str) -> dict[int, str]:
    mods = row["mods"].split(";") if row["mods"] else []
    sites = [int(site) for site in row["mod_sites"].split(";")] if row["mod_sites"] else []
    if len(mods) != len(sites):
        raise ValueError("Modification/site count mismatch")
    assigned = {}
    variable_count = 0
    for mod, site in zip(mods, sites, strict=True):
        if site in assigned:
            raise ValueError(f"Duplicate modification at site {site}: {row['spectrum']}")
        if mod == CAM:
            valid = 1 <= site <= len(sequence) and sequence[site - 1] == "C"
        elif mod == OXIDATION:
            valid = 1 <= site <= len(sequence) and sequence[site - 1] == "M"
            variable_count += 1
        elif mod == ACETYLATION:
            # Query chemistry comes from the accepted peptidoform. Protein-terminal
            # eligibility is checked at each reference hit, not its exported primary assignment.
            valid = site == 0
            variable_count += 1
        else:
            valid = False
        if not valid:
            raise ValueError(f"Unsupported modification/localization {mod}@{site}: {row['spectrum']}")
        assigned[site] = mod
    if variable_count > 3:
        raise ValueError(f"Too many variable modifications: {row['spectrum']}")
    _add_fixed_cam(sequence, assigned)
    return assigned


def _validate_mass_measurements(row: dict, residue_masses: list[int]) -> float:
    reconstructed = (sum(residue_masses) + WATER_UNITS) / SCALE
    for name in ("observed_neutral_mass", "calculated_neutral_mass", "precursor_mz"):
        if not math.isfinite(row[name]) or row[name] <= 0:
            raise ValueError(f"Invalid {name}: {row['spectrum']}")
    if not math.isfinite(row["rt"]) or row["rt"] < 0:
        raise ValueError(f"Invalid retention time: {row['spectrum']}")
    delta = abs(reconstructed - row["calculated_neutral_mass"])
    if delta > CALCULATED_MASS_TOLERANCE_DA:
        raise ValueError(f"Calculated mass reconstruction mismatch {delta:.9f} Da: {row['spectrum']}")
    return delta


def translate_batch(rows: list[dict], translator: MSFraggerModificationTranslator) -> Iterator[dict]:
    frame = translator.translate(pd.DataFrame(rows))
    for row in frame.to_dict("records"):
        sequence = row["sequence"]
        _validate_raw_modifications(row, sequence)
        assigned = _assigned_modifications(row, sequence)
        ordered = sorted(assigned.items())
        row["mods"] = ";".join(mod for _, mod in ordered)
        row["mod_sites"] = ";".join(str(site) for site, _ in ordered)
        residue_masses = [AA_UNITS[aa] for aa in sequence]
        for site, mod in ordered:
            residue_masses[max(0, site - 1)] += MOD_UNITS[mod]
        delta = _validate_mass_measurements(row, residue_masses)
        row["residue_mass_units"] = residue_masses
        row["mass_reconstruction_error_da"] = delta
        yield row


def native_index(reader: PreIndexedMzML) -> dict[int, str]:
    scans = {}
    for native_id in reader.default_index:
        match = NATIVE_SCAN.search(native_id)
        if not match:
            raise ValueError(f"Unparseable native mzML spectrum ID: {native_id}")
        scan = int(match[1])
        if scan in scans:
            raise ValueError(f"Ambiguous native scan {scan} in mzML index")
        scans[scan] = native_id
    return scans


def _native_spectrum(
    reader: PreIndexedMzML, scans: dict[int, str], row: dict
) -> tuple[np.ndarray, np.ndarray, set[int]]:
    scan = row["native_scan"]
    native_id = scans.get(scan)
    if native_id is None or native_id not in reader.default_index:
        raise ValueError(f"Missing native scan {scan}: {row['sample']} (no sequential fallback)")
    spectrum = reader.get_by_id(native_id)
    if spectrum.get("id") != native_id or spectrum.get("ms level") != 2:
        raise ValueError(f"Indexed spectrum identity/MS level mismatch: {native_id}")
    mzs = np.asarray(spectrum["m/z array"])
    intensities = np.asarray(spectrum["intensity array"])
    if mzs.ndim != 1 or mzs.shape != intensities.shape or not len(mzs):
        raise ValueError(f"Missing or malformed peak arrays: {native_id}")
    if not np.isfinite(mzs).all() or not np.isfinite(intensities).all() or (mzs <= 0).any() or (intensities < 0).any():
        raise ValueError(f"Nonphysical peak values: {native_id}")
    precursors = spectrum.get("precursorList", {}).get("precursor", [])
    ions = [ion for precursor in precursors for ion in precursor.get("selectedIonList", {}).get("selectedIon", [])]
    charges = {int(ion["charge state"]) for ion in ions if "charge state" in ion}
    if not charges:
        raise ValueError(f"Missing native precursor charge: {native_id}")
    return mzs, intensities, charges


def annotate_batch(
    rows: list[dict], reader: PreIndexedMzML, scans: dict[int, str], charged_types: list[str] | tuple[str, ...]
) -> tuple[list[dict], int, int]:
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
    matrix = enriched._fragment_intensity_df.to_numpy()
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
        bag = compute_anchor_bag(row["norm"], matrix, int(item.frag_start_idx), int(item.frag_stop_idx))
        bonds = bag.bond_coverage.tolist()
        if len(bonds) != len(row["sequence"]) - 1:
            raise ValueError("Cleavage mask length mismatch")
        boundaries = [0] + [i + 1 for i, covered in enumerate(bonds) if covered] + [len(row["sequence"])]
        intervals = [row["norm"][a:b] for a, b in pairwise(boundaries)]
        masses = [sum(row["residue_mass_units"][a:b]) for a, b in pairwise(boundaries)]
        record = {name: row[name] for name in SCHEMA.names if name in row}
        record.update(
            pattern=bag.to_string(), bond_mask=bonds, interval_sequences=intervals, interval_mass_units=masses
        )
        output.append(record)
    return output, len(ranges), cursor


def membership_hash(members: set[str]) -> str:
    digest = hashlib.sha256()
    for norm in sorted(members):
        digest.update((norm + "\n").encode())
    return digest.hexdigest()


def worker_init(counter: Synchronized, cpus: list[int]) -> None:
    with counter.get_lock():
        index = counter.value
        counter.value += 1
    os.sched_setaffinity(0, {cpus[index]})
    csv.field_size_limit(sys.maxsize)
    numba.set_num_threads(1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def sampled_ordinals(expected: dict[str, int], maximum: int) -> dict[str, set[int]] | None:
    """Evenly spaced accepted-row ordinals, balanced between populations."""
    if not maximum:
        return None
    available_sources = [source for source in SOURCES if expected[source] > 0]
    if maximum < len(available_sources):
        raise ValueError("--max-psms must allow at least one PSM from each nonempty population")
    quotas = {source: min(expected[source], maximum // len(SOURCES)) for source in SOURCES}
    remaining = min(maximum, sum(expected.values())) - sum(quotas.values())
    for source in SOURCES:
        additional = min(remaining, expected[source] - quotas[source])
        quotas[source] += additional
        remaining -= additional
    return {
        source: {(2 * i + 1) * expected[source] // (2 * count) for i in range(count)}
        for source, count in quotas.items()
    }


@dataclass(frozen=True)
class _BatchAnnotation:
    """Open annotation resources for one bounded evidence batch."""

    translator: MSFraggerModificationTranslator
    reader: PreIndexedMzML
    scans: dict[int, str]
    charged_types: list[str] | tuple[str, ...]
    writer: pq.ParquetWriter


@dataclass(frozen=True)
class _BatchProgress:
    """Counters retained across every accepted batch in one run."""

    counts: dict
    emitted_members: dict[str, set[str]]
    timings: dict[str, float]
    coverage: dict[str, int | float]


def _flush_evidence_batch(batch: list[dict], context: _BatchAnnotation, progress: _BatchProgress) -> int:
    translator, reader, scans = context.translator, context.reader, context.scans
    writer = context.writer
    counts, emitted_members = progress.counts, progress.emitted_members
    timings, coverage = progress.timings, progress.coverage
    tick = time.perf_counter()
    translated = list(translate_batch(batch, translator))
    coverage["acetylated_psms_with_nonterminal_primary_assignment"] += sum(
        row["mods"].startswith(ACETYLATION) and int(row["protein_start"]) not in (1, 2) for row in translated
    )
    records, reads, peaks = annotate_batch(translated, reader, scans, context.charged_types)
    writer.write_table(pa.Table.from_pylist(records, schema=SCHEMA))
    timings["annotation_seconds"] += time.perf_counter() - tick
    coverage["spectrum_reads"] += reads
    coverage["peak_reads"] += peaks
    coverage["max_calculated_mass_error_da"] = max(
        coverage["max_calculated_mass_error_da"],
        *(row["mass_reconstruction_error_da"] for row in translated),
    )
    for row in records:
        source = row["source"]
        counts[source]["emitted"] += 1
        emitted_members[source].add(row["norm"])
        observed = sum(row["bond_mask"])
        coverage["observed_cleavages"] += observed
        coverage["possible_cleavages"] += len(row["bond_mask"])
        coverage["psms_without_observed_cleavages"] += int(observed == 0)
    emitted = len(records)
    batch.clear()
    return emitted


def _validate_run_memberships(
    job: dict, counts: dict, members: dict[str, set[str]], emitted_members: dict[str, set[str]]
) -> None:
    run = job["sample"]
    for source in SOURCES:
        expected = job["expected_counts"][source]
        if counts[source]["accepted"] != expected:
            raise ValueError(f"Frozen accepted count mismatch: {source}: {counts[source]['accepted']} != {expected}")
        frozen_membership = job["run_memberships"][source]
        if (
            len(members[source]) != frozen_membership["unique_normalized_peptides"]
            or membership_hash(members[source]) != frozen_membership["normalized_membership_sha256"]
        ):
            raise ValueError(f"Accepted membership differs from the AN+ census: {run}/{source}")
        counts[source].update(
            sampled=counts[source]["accepted"] - counts[source]["emitted"],
            unique_normalized_peptides=len(members[source]),
            emitted_unique_normalized_peptides=len(emitted_members[source]),
            normalized_membership_sha256=membership_hash(members[source]),
            emitted_normalized_membership_sha256=membership_hash(emitted_members[source]),
        )
        if not job["max_psms"] and members[source] != emitted_members[source]:
            raise ValueError(f"Lost accepted normalized peptide membership: {source}")


def validate_annotation_sources(job: dict) -> None:
    """Refuse publication when the bound annotation implementation has changed."""
    check_identity(job["producer"], with_hash=True)
    dependencies = job["dependencies"]
    for identity in dependencies["scientific_source_identities"].values():
        check_identity(identity, with_hash=True)
    for name in ("fragment_configuration", "psm_probability_filter"):
        check_identity(dependencies[name], with_hash=True)


def _publish_run_evidence(job: dict, partial: Path, progress: _BatchProgress, emitted: int) -> dict:
    run = job["sample"]
    directory = Path(job["output"]) / "evidence"
    output_path, sidecar = directory / f"{run}.parquet", directory / f"{run}.json"
    validate_annotation_sources(job)
    counts, coverage, timings = progress.counts, progress.coverage, progress.timings
    identities = job["source_identities"]
    digest = sha256(partial)
    relations._publish(partial, output_path, exclusive=True)
    payload = {
        "schema": "anchor_mapping_evidence/v2",
        "scientific_model": "spectrum_constrained_mass_intervals/v1",
        "population": job["population"],
        "acceptance": job["acceptance"],
        "sample": run,
        "complete": job["max_psms"] == 0,
        "sampled": job["max_psms"] > 0,
        "sampling": {
            "max_psms_per_run": job["max_psms"],
            "strategy": "balanced populations; evenly spaced midpoint accepted-row ordinals per source",
            "batch_size": job["batch_size"],
        },
        "profile": job["profile"],
        "counts": counts,
        "coverage": coverage,
        "timing": timings,
        "source_identities": identities,
        "manifest": job["manifest"],
        "selected_runs": job["selected_runs"],
        "cohort_runs": job["cohort_runs"],
        "producer": job["producer"],
        "dependencies": job["dependencies"],
        "worker_cpus": sorted(os.sched_getaffinity(0)),
        "output": {"path": str(output_path.resolve()), "size": output_path.stat().st_size, "sha256": digest},
    }
    try:
        validate_annotation_sources(job)
        write_json(sidecar, payload)
    except BaseException:
        output_path.unlink(missing_ok=True)
        raise
    logger.info(
        "Completed {}: {} PSMs; complete={}; {:.2f}s", run, emitted, payload["complete"], timings["elapsed_seconds"]
    )
    return {"sample": run, "sidecar": str(sidecar), "counts": counts, "timing": timings}


def _validate_initial_sources(identities: dict) -> None:
    for identity in (identities["catalogue"],):
        check_identity(identity["psm"])
        check_identity(identity["mzml"])
        check_identity(identity["workflow"], with_hash=True)
        check_identity(identity["fragger_params"], with_hash=True)


def process_run(job: dict) -> dict:  # noqa: PLR0915 -- annotation and source guards share a private lifetime
    run = job["sample"]
    directory = Path(job["output"]) / "evidence"
    configure_logging(directory / f"{run}.log")
    started, cpu_started = time.perf_counter(), time.process_time()
    logger.info(
        "Extracting {} with max_psms={} batch_size={} CPU={}",
        run,
        job["max_psms"],
        job["batch_size"],
        sorted(os.sched_getaffinity(0)),
    )
    output_path = directory / f"{run}.parquet"
    sidecar = directory / f"{run}.json"
    if output_path.exists() or sidecar.exists():
        raise FileExistsError(f"Refusing to overwrite existing evidence: {run}")
    with TemporaryDirectory(prefix="native-evidence-stage-") as temporary:
        partial = Path(temporary) / f"{run}.parquet"
        identities = job["source_identities"]
        validate_annotation_sources(job)
        _validate_initial_sources(identities)
        counts = {source: {"accepted": 0, "emitted": 0, "missing": 0, "sampled": 0} for source in SOURCES}
        members = {source: set() for source in SOURCES}
        emitted_members = {source: set() for source in SOURCES}
        psm = identities["catalogue"]["psm"]
        stream = accepted_rows(
            psm["path"], run, counts, members, psm["sha256"], search_arm=job["population"]["search_arm"]
        )
        translator = MSFraggerModificationTranslator(list(MOD_UNITS), 0.0001, {})
        timings = {"annotation_seconds": 0.0, "index_seconds": 0.0}
        coverage = {
            "observed_cleavages": 0,
            "possible_cleavages": 0,
            "psms_without_observed_cleavages": 0,
            "spectrum_reads": 0,
            "peak_reads": 0,
            "max_calculated_mass_error_da": 0.0,
            "acetylated_psms_with_nonterminal_primary_assignment": 0,
        }
        progress = _BatchProgress(counts, emitted_members, timings, coverage)
        emitted = 0
        batch = []
        selected_ordinals = sampled_ordinals(job["expected_counts"], job["max_psms"])
        try:
            index_start = time.perf_counter()
            with StrictIndexedMzML(
                identities["catalogue"]["mzml"]["path"], use_index=True, read_schema=False, iterative=True
            ) as reader:
                scans = native_index(reader)
                timings["index_seconds"] = time.perf_counter() - index_start
                with pq.ParquetWriter(partial, SCHEMA, compression="zstd") as writer:
                    annotation = _BatchAnnotation(translator, reader, scans, job["profile"]["fragment_types"], writer)

                    def flush() -> None:
                        nonlocal emitted
                        if not batch:
                            return
                        emitted += _flush_evidence_batch(batch, annotation, progress)
                        logger.info("{}: emitted {} accepted PSMs", run, emitted)

                    for row in stream:
                        source = row["source"]
                        ordinal = counts[source]["accepted"] - 1
                        if selected_ordinals is not None and ordinal not in selected_ordinals[source]:
                            continue
                        batch.append(row)
                        if len(batch) >= job["batch_size"]:
                            flush()
                    flush()
            _validate_run_memberships(job, counts, members, emitted_members)
            for identity in identities.values():
                for key in ("psm", "mzml", "workflow", "fragger_params"):
                    check_identity(identity[key])
            timings.update(elapsed_seconds=time.perf_counter() - started, cpu_seconds=time.process_time() - cpu_started)
            return _publish_run_evidence(job, partial, progress, emitted)
        except BaseException:
            logger.exception("Evidence extraction failed for {}; no completion sidecar produced", run)
            raise


@dataclass(frozen=True)
class _ExtractionContext:
    """Frozen output, provenance and batch controls shared by run jobs."""

    output: Path
    manifest_identity: dict
    producer: dict
    dependencies: dict
    batch_size: int
    max_psms: int


def _prepare_extraction_jobs(frozen: dict, selected: list[str], context: _ExtractionContext) -> list[dict]:
    output, batch_size, max_psms = context.output, context.batch_size, context.max_psms
    manifest_identity, producer, dependencies = context.manifest_identity, context.producer, context.dependencies
    cohort = frozen["analysis_identity"]["cohort"]["samples"]
    jobs, common_settings = [], None
    for sample in selected:
        identities, expected = {}, {}
        for source in SOURCES:
            arm = frozen["population"]["search_arm"]
            completion = frozen["searches"][arm][sample]
            origin = completion["source_identity"]
            if (
                completion["run"] != sample
                or completion["arm"] != arm
                or origin["run"] != sample
                or origin["arm"] != arm
            ):
                raise ValueError(f"Completion source run/arm mismatch: {sample}/{arm}")
            settings, profile_identities = validate_profile(completion)
            if common_settings is None:
                common_settings = settings
            elif settings != common_settings:
                differences = sorted(
                    key
                    for key in settings.keys() | common_settings.keys()
                    if settings.get(key) != common_settings.get(key)
                )
                raise ValueError(f"Search profile differs across chosen runs/arms: {sample}/{arm}: {differences}")
            raw = origin["files"]["mzml"]
            if Path(raw["path"]).stem != sample:
                raise ValueError(f"mzML filename/run mismatch: {sample}")
            identities[source] = {
                "arm": arm,
                "psm": completion["outputs"]["psm"],
                "mzml": raw,
                "completion_input_digest": completion["input_digest"],
                "completion_producer_digest": completion["producer_digest"],
                **profile_identities,
            }
            expected[source] = frozen["accepted_counts"][frozen["population"]["search_arm"]][sample][source]
        if identities["catalogue"] != identities["appended"]:
            raise ValueError(f"AN+ assignment classes must bind the same search: {sample}")
        jobs.append(
            {
                "sample": sample,
                "output": str(output.resolve()),
                "source_identities": identities,
                "expected_counts": expected,
                "population": frozen["population"],
                "acceptance": frozen["acceptance"],
                "profile": make_profile(common_settings),
                "manifest": manifest_identity,
                "selected_runs": selected,
                "cohort_runs": cohort,
                "producer": producer,
                "dependencies": dependencies,
                "batch_size": batch_size,
                "max_psms": max_psms,
                "run_memberships": frozen["run_memberships"][sample],
            }
        )
    return jobs


@app.command()
def main(  # noqa: PLR0913 -- explicit Typer options preserve the public CLI
    output: Path = typer.Option(OUTPUT_ROOT / "anchor_mapping_anplus", "--output", help="Parent of evidence/"),
    manifest: Path = typer.Option(DEFAULT_MANIFEST, "--manifest", exists=True, dir_okay=False),
    run: list[str] = typer.Option(None, "--run", help="Repeat to select runs; omitted means all frozen runs"),
    batch_size: int = typer.Option(128, "--batch-size", min=1, max=4096),
    max_psms: int = typer.Option(0, "--max-psms", min=0, help="Per-run total cap; 0 full. Positive always sampled."),
    workers: int = typer.Option(
        1, "--workers", min=1, help="Independent single-CPU run processes, bounded by affinity and run count"
    ),
) -> None:
    """Annotate every accepted AN+ observation using its original indexed spectrum."""
    started = time.perf_counter()
    directory = output.resolve() / "evidence"
    directory.mkdir(parents=True, exist_ok=True)
    configure_logging(directory / "extraction.log")
    frozen = load_manifest(manifest)
    cohort = frozen["analysis_identity"]["cohort"]["samples"]
    selected = run or cohort
    if len(set(selected)) != len(selected) or set(selected) - set(cohort):
        raise typer.BadParameter("--run must name distinct frozen cohort runs")
    cpu_capacity = len(os.sched_getaffinity(0))
    allocation = int(os.environ.get("SLURM_CPUS_PER_TASK", cpu_capacity))
    effective_workers = min(workers, len(selected), cpu_capacity, allocation)
    logger.info("Preparing {} runs; requested workers={}, effective={}", len(selected), workers, effective_workers)
    manifest_identity = file_identity(manifest)
    producer = file_identity(Path(__file__))
    dependencies = {
        name: importlib.metadata.version(name)
        for name in ("alphabase", "pyteomics", "numpy", "pandas", "pyarrow", "numba")
    }
    direct_url = importlib.metadata.distribution("alphabase").read_text("direct_url.json")
    dependencies["alphabase_direct_url"] = json.loads(direct_url) if direct_url else None
    dependencies["scientific_source_identities"] = {
        name: file_identity(sys.modules[name].__file__)
        for name in (
            "alphanovo.utils.anchor_bag",
            "alphanovo.utils.mass_equivalent",
            "alphanovo.utils.peptides",
            "alphabase.spectral_library.annotate",
            "alphabase.peptide.fragment",
            "alphabase.psm_reader.msfragger_reader",
            "alphabase.constants.atom",
            "alphabase.constants.aa",
            "alphabase.constants.modification",
            "pyteomics.mzml",
        )
    }
    dependencies["fragment_configuration"] = file_identity(FRAGMENT_CONFIGURATION)
    dependencies["psm_probability_filter"] = file_identity(entrapment.__file__)
    jobs = _prepare_extraction_jobs(
        frozen, selected, _ExtractionContext(output, manifest_identity, producer, dependencies, batch_size, max_psms)
    )
    # Spawn avoids inheriting live scientific runtimes and mutable seek state.
    # Each process imports once and constructs only its own current run's index.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    results = []
    context = multiprocessing.get_context("spawn")
    counter = context.Value("i", 0)
    cpus = sorted(os.sched_getaffinity(0))
    with ProcessPoolExecutor(
        max_workers=effective_workers, mp_context=context, initializer=worker_init, initargs=(counter, cpus)
    ) as pool:
        futures = {pool.submit(process_run, job): job["sample"] for job in jobs}
        try:
            results.extend(future.result() for future in as_completed(futures))
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    write_json(
        directory / "extraction.json",
        {
            "schema": "anchor_mapping_evidence_batch/v2",
            "manifest": manifest_identity,
            "population": frozen["population"],
            "acceptance": frozen["acceptance"],
            "selected_runs": selected,
            "cohort_runs": cohort,
            "sampled": max_psms > 0,
            "complete": max_psms == 0 and set(selected) == set(cohort),
            "workers": effective_workers,
            "elapsed_seconds": time.perf_counter() - started,
            "runs": sorted(results, key=lambda item: item["sample"]),
        },
    )


if __name__ == "__main__":
    app()
