"""Project complete Nine Species labels onto immutable acquisition-only HDFs."""

import csv
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np
import typer
from loguru import logger

from alphanovo.utils.converters.modification_parser import ModificationParser
from alphanovo.utils.converters.speclib_to_mgf import format_sequence_with_mods
from experiments.benchmark.precursor_inputs import validate_reference_hdf
from experiments.benchmark.scoring_validation import annotation_masses
from external_model_evals.peptide import parse_prediction

_LABELS = {"library/precursor_df/" + name for name in ("sequence", "mods", "mod_sites", "nAA")}
_BRACKETED = r"\[(?:[^\[\]]|\[[^\[\]]*\])*\]"
_MODIFICATION = re.compile(rf"{_BRACKETED}|\([^)]*\)|[+-]?(?:\d+(?:\.\d*)?|\.\d+)")
_RESIDUES = re.compile(r"[ACDEFGHIKLMNPQRSTVWY]+")
_CHUNK = 65_536


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _blocks(path: Path) -> Iterator[list[str]]:  # noqa: C901 - preserve source delimiters and whitespace while rejecting incomplete spectra
    block = None
    complete = False
    leading = []
    with path.open(newline="") as handle:
        for line in handle:
            if line.strip() == "BEGIN IONS":
                if block is not None and not complete:
                    raise ValueError("nested source MGF spectrum")
                if block is not None:
                    yield block
                block = [*leading, line]
                leading = []
                complete = False
            elif block is not None:
                if complete and line.strip():
                    raise ValueError("unexpected text outside source MGF spectra")
                block.append(line)
                if line.strip() == "END IONS":
                    complete = True
            elif line.strip():
                raise ValueError("unexpected text outside source MGF spectra")
            else:
                leading.append(line)
    if block is not None:
        if not complete:
            raise ValueError("unterminated source MGF spectrum")
        yield block


def _backbone(raw: str) -> str:
    text = re.sub(rf"^((?:{_BRACKETED})+)-", r"\1", raw)
    text = re.sub(rf"-((?:{_BRACKETED})+)$", r"\1", text)
    sequence = _MODIFICATION.sub("", text)
    if _RESIDUES.fullmatch(sequence) is None:
        raise ValueError(f"unsupported original reference syntax: {raw!r}")
    return sequence


def project_label(raw: str) -> tuple[str, str, str, str, int, str]:
    """Retain strict labels, or explicitly serialize a finite literal delta.

    Parameters
    ----------
    raw : str
        Original source MGF peptide annotation.

    Returns
    -------
    tuple[str, str, str, str, int, str]
        Scoring MGF annotation, backbone, serialized modifications and sites,
        residue count, and projection policy.
    """
    expected_backbone = _backbone(raw)
    try:
        sequence, mods, sites, n_aa = ModificationParser.parse_modifications(raw)
    except ValueError:
        sequence, mods, sites = parse_prediction(raw)
        if not any(name.startswith("MassShift:") for name in mods):
            raise ValueError("strict-rejected reference has no explicit literal delta; review its chemistry") from None
        scoring = format_sequence_with_mods(sequence, ";".join(mods), ";".join(map(str, sites)))
        reparsed = ModificationParser.parse_modifications(scoring)
        if reparsed != (sequence, mods, sites, len(sequence)):
            raise ValueError("literal reference projection changes modification identity or position") from None
        expected_masses = annotation_masses(sequence, ";".join(mods), ";".join(map(str, sites)))
        observed_masses = annotation_masses(reparsed[0], ";".join(reparsed[1]), ";".join(map(str, reparsed[2])))
        if not np.array_equal(expected_masses, observed_masses):
            raise ValueError("literal reference projection changes annotated residue masses") from None
        n_aa = len(sequence)
        policy = "explicit_literal_delta"
    else:
        scoring = raw
        policy = "strict_original"
    if sequence != expected_backbone or n_aa != len(expected_backbone):
        raise ValueError("reference projection changes the original amino-acid backbone")
    annotation_masses(sequence, ";".join(mods), ";".join(map(str, sites)))
    return scoring, sequence, ";".join(mods), ";".join(map(str, sites)), n_aa, policy


def _equal(left: np.ndarray, right: np.ndarray) -> bool:
    return np.array_equal(left, right, equal_nan=True) if left.dtype.kind in "fc" else np.array_equal(left, right)


def _verify_copy(source: h5py.File, target: h5py.File) -> None:
    source_names, target_names = [], []
    source.visit(source_names.append)
    target.visit(target_names.append)
    if source_names != target_names:
        raise ValueError("reference projection changes the native HDF object schema")
    for name in ["", *source_names]:
        original, copied = (source, target) if name == "" else (source[name], target[name])
        if original.attrs.keys() != copied.attrs.keys() or any(
            not _equal(np.asarray(original.attrs[attribute]), np.asarray(copied.attrs[attribute]))
            for attribute in original.attrs
        ):
            raise ValueError(f"reference projection changes attributes: {name}")
        if isinstance(original, h5py.Dataset):
            if not isinstance(copied, h5py.Dataset) or original.shape != copied.shape or original.dtype != copied.dtype:
                raise ValueError(f"reference projection changes dataset shape or dtype: {name}")
            if name in _LABELS:
                continue
            if original.shape == ():
                equal = _equal(np.asarray(original[()]), np.asarray(copied[()]))
            else:
                equal = all(
                    _equal(original[start : start + _CHUNK], copied[start : start + _CHUNK])
                    for start in range(0, len(original), _CHUNK)
                )
            if not equal:
                raise ValueError(f"reference projection changes an acquisition, peak or metadata value: {name}")


def _project_mgf(source_mgf: Path, mgf: Path, audit: Path, count: int) -> tuple[dict, int, int]:
    labels = {name: [] for name in ("sequence", "mods", "mod_sites", "nAA")}
    strict, literal, written = 0, 0, 0
    with mgf.open("w", newline="") as output, audit.open("w", newline="") as audit_handle:
        writer = csv.DictWriter(
            audit_handle,
            fieldnames=[
                "spec_idx",
                "original_sequence",
                "scoring_sequence",
                "sequence",
                "mods",
                "mod_sites",
                "nAA",
                "policy",
            ],
        )
        writer.writeheader()
        for index, block in enumerate(_blocks(source_mgf)):
            positions = [offset for offset, line in enumerate(block) if line.upper().startswith("SEQ=")]
            if len(positions) != 1 or index >= count:
                raise ValueError("source MGF must supply exactly one label for every native spectrum")
            position = positions[0]
            original_label = block[position].partition("=")[2].rstrip("\r\n")
            scoring, sequence, mods, sites, n_aa, policy = project_label(original_label)
            if policy == "explicit_literal_delta":
                newline = block[position][len(block[position].rstrip("\r\n")) :]
                block[position] = "SEQ=" + scoring + newline
                literal += 1
            else:
                strict += 1
            output.writelines(block)
            for name, value in (("sequence", sequence), ("mods", mods), ("mod_sites", sites), ("nAA", n_aa)):
                labels[name].append(value)
            writer.writerow(
                {
                    "spec_idx": index,
                    "original_sequence": original_label,
                    "scoring_sequence": scoring,
                    "sequence": sequence,
                    "mods": mods,
                    "mod_sites": sites,
                    "nAA": n_aa,
                    "policy": policy,
                }
            )
            written += 1
    if written != count:
        raise ValueError("reference projection omits native source spectra")
    return labels, strict, literal


def project_species(species: str, native_hdf: Path, source_mgf: Path, output_dir: Path) -> dict:  # noqa: C901 - retain ordered input, copy, validation and installation guards in one transaction
    """Write fresh aligned scoring references without changing native measurements.

    Parameters
    ----------
    species : str
        Species identifier used by the complete native input receipt.
    native_hdf : pathlib.Path
        Complete label-free HDF with its adjacent native construction receipt.
    source_mgf : pathlib.Path
        Exact labelled MGF used to construct that HDF.
    output_dir : pathlib.Path
        Projection root containing flat ``mgf``, ``hdf``, ``audit`` and
        ``receipts`` directories. Existing species outputs are rejected.

    Returns
    -------
    dict
        Complete source hashes, spectrum counts and label-projection counts.
    """
    native_hdf = native_hdf.resolve(strict=True)
    source_mgf = source_mgf.resolve(strict=True)
    receipt_path = native_hdf.with_suffix(native_hdf.suffix + ".receipt.json")
    native = json.loads(receipt_path.read_text())
    receipt_hash = _digest(receipt_path)
    native_hash, source_hash = _digest(native_hdf), _digest(source_mgf)
    if native["state"] != "complete_acquisition_only_native_input" or native["species"] != species:
        raise ValueError("source native HDF lacks the required complete acquisition receipt")
    if native_hash != native["native_hdf_sha256"] or source_hash != native["source_reference_mgf_sha256"]:
        raise ValueError("native HDF or original MGF differs from its immutable construction receipt")
    count = native["source_spectra"]
    if count != native["hdf_spectra"] or count <= 0:
        raise ValueError("native source spectrum population is incomplete")
    validate_reference_hdf(native_hdf, precursor_match_mode="window")
    paths = {
        "mgf": output_dir / "mgf" / (species + ".mgf"),
        "hdf": output_dir / "hdf" / (species + ".hdf"),
        "audit": output_dir / "audit" / (species + ".csv"),
        "receipt": output_dir / "receipts" / (species + ".json"),
    }
    if any(path.exists() or path.is_symlink() for path in paths.values()):
        raise FileExistsError("reference projection requires fresh species output paths")
    if any(path.resolve() in {native_hdf, source_mgf, receipt_path} for path in paths.values()):
        raise ValueError("reference projection must not replace a source artifact")
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="." + species + ".", dir=output_dir) as directory:
        staging = Path(directory)
        hdf, mgf, audit = staging / "reference.hdf", staging / "reference.mgf", staging / "audit.csv"
        shutil.copyfile(native_hdf, hdf)
        with h5py.File(native_hdf, "r") as original:
            precursors = original["library/precursor_df"]
            if not np.array_equal(precursors["spec_idx"][:], np.arange(count)):
                raise ValueError("complete native spectrum IDs are not dense in original reference order")
            if any(np.any(precursors[name].asstr()[:] != "") for name in ("sequence", "mods", "mod_sites")) or np.any(
                precursors["nAA"][:] != 0
            ):
                raise ValueError("reference projection requires a label-free native source")
        labels, strict, literal = _project_mgf(source_mgf, mgf, audit, count)
        with h5py.File(hdf, "r+") as target:
            for name, values in labels.items():
                target["library/precursor_df/" + name][:] = values
        with h5py.File(native_hdf, "r") as original, h5py.File(hdf, "r") as target:
            _verify_copy(original, target)
            for name, values in labels.items():
                dataset = target["library/precursor_df/" + name]
                observed = dataset[:] if name == "nAA" else dataset.asstr()[:]
                if not np.array_equal(observed, np.asarray(values)):
                    raise ValueError(f"projected reference label did not survive HDF serialization: {name}")
        if (
            _digest(native_hdf) != native_hash
            or _digest(source_mgf) != source_hash
            or _digest(receipt_path) != receipt_hash
        ):
            raise ValueError("immutable reference inputs changed during projection")
        assert strict + literal == count
        report = {
            "state": "complete",
            "at_utc": datetime.now(UTC).isoformat(),
            "species": species,
            "source_spectra": count,
            "reference_spectra": count,
            "strict_original_spectra": strict,
            "explicit_literal_delta_spectra": literal,
            "native_hdf": str(native_hdf),
            "native_hdf_sha256": native_hash,
            "source_mgf": str(source_mgf),
            "source_mgf_sha256": source_hash,
            "native_receipt_sha256": receipt_hash,
            "modified_hdf_columns": sorted(_LABELS),
            "all_other_hdf_values_and_attributes_verified_exact": True,
            "original_labels": str(paths["audit"]),
            "outputs": {
                name: {"path": str(paths[name]), "sha256": _digest(path)}
                for name, path in (("hdf", hdf), ("mgf", mgf), ("audit", audit))
            },
        }
        (staging / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")
        for name, path in (("hdf", hdf), ("mgf", mgf), ("audit", audit), ("receipt", staging / "receipt.json")):
            paths[name].parent.mkdir(parents=True, exist_ok=True)
            os.link(path, paths[name])
    logger.info(
        "{}: projected {} reference spectra; {} strict labels retained, {} explicit literal deltas",
        species,
        count,
        strict,
        literal,
    )
    return report


def main(species: str, native_hdf: Path, source_mgf: Path, output_dir: Path) -> None:
    """Prepare one complete species for full-population scoring and strict sequence isolation."""
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output_dir / (species + ".log"))
    project_species(species, native_hdf, source_mgf, output_dir)


if __name__ == "__main__":
    typer.run(main)
