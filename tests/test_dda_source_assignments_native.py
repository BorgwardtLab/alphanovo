"""Protect native target/decoy labels from unsupported AlphaNovo assignments."""

import csv
import json
import subprocess
import sys
from pathlib import Path
from xml.etree.ElementTree import Element

import pytest
from defusedxml import ElementTree
from pyteomics import mass

from scripts.dda_search import fragpipe, peptide_inputs, protein_assignments
from tests import test_dda_search_splitter as splitter_tests
from tests import test_metaproteomics_intact_msfragger as native_tests

native_runtime = native_tests.native_runtime
native_splitter = splitter_tests.native_splitter

AN_TARGET = native_tests.AN_ID
AN_DECOY = f"rev_{AN_TARGET}"
DECOY_PEPTIDE = "FEEEHLR"
AN_PARENT = "DQGRFEEEHIR"
AN_DECOY_PARENT = "DIHEEEFRGQR"


def _pin(path: Path) -> dict[int, dict]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    for row in rows:
        columns = [row["Proteins"], *row.pop(None, [])]
        row["owners"] = {owner for column in columns for owner in column.split(";") if owner}
    assert len({row["ScanNr"] for row in rows}) == len(rows)
    return {int(row["ScanNr"]): row for row in rows}


def _hits(path: Path) -> dict[int, Element]:
    root = ElementTree.parse(path).getroot()
    return {
        int(query.attrib["start_scan"]): query.find(".//{*}search_hit")
        for query in root.findall(".//{*}spectrum_query")
        if query.find(".//{*}search_hit") is not None
    }


def _owners(hit: Element) -> set[str]:
    return {hit.attrib["protein"], *(owner.attrib["protein"] for owner in hit.findall("{*}alternative_protein"))}


def _scoring_snapshot(spectra: Path) -> tuple[dict, dict]:
    xml = {}
    queries = {
        int(query.attrib["start_scan"]): dict(query.attrib)
        for query in ElementTree.parse(spectra.with_suffix(".pepXML")).findall(".//{*}spectrum_query")
    }
    for scan, hit in _hits(spectra.with_suffix(".pepXML")).items():
        attributes = {
            name: value
            for name, value in hit.attrib.items()
            if name
            not in {
                "protein",
                "protein_descr",
                "peptide_prev_aa",
                "peptide_next_aa",
                "num_tot_proteins",
                "num_tol_term",
                "num_missed_cleavages",
            }
        }
        scores = tuple(tuple(sorted(score.attrib.items())) for score in hit.findall("{*}search_score"))
        modifications = tuple(
            (element.tag.rsplit("}", 1)[-1], tuple(sorted(element.attrib.items())))
            for parent in hit.findall("{*}modification_info")
            for element in parent.iter()
        )
        xml[scan] = queries[scan], attributes, scores, modifications
    pin = {
        scan: {
            "peptide_form": row["Peptide"].split(".", 1)[1].rsplit(".", 1)[0],
            **{
                name: value
                for name, value in row.items()
                if name not in {"Label", "Proteins", "Peptide", "owners", "ntt", "nmc"}
            },
        }
        for scan, row in _pin(spectra.with_suffix(".pin")).items()
    }
    return xml, pin


def _search(parameters: Path, spectra: Path, runtime, request, parts: int) -> None:
    java, _, adapter = runtime
    environment = fragpipe.fragpipe_environment(java.parent.parent, parameters.parent)
    if parts == 1:
        command = [str(java), "-Xmx4G", "-jar", str(adapter), str(parameters), str(spectra)]
    else:
        installed = request.getfixturevalue("native_splitter")
        installed_identity = peptide_inputs.file_identity(installed)
        tools = fragpipe.prepare_fragpipe_tools(installed.parent, adapter, parameters.parent)
        splitter = tools / installed.name
        assert not splitter.is_symlink(), "Merged outputs must pass through the private guard trampoline"
        command = [
            sys.executable,
            str(splitter),
            str(parts),
            f"{java} -Xmx4G -jar",
            str(tools / "MSFragger-4.1.jar"),
            str(parameters),
            str(spectra),
        ]
    result = subprocess.run(  # noqa: S603
        command,
        cwd=parameters.parent,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (parameters.parent / "NATIVE_ASSIGNMENTS.json").is_file()
    if parts == 2:
        assert not (parameters.parent / "split_peptide_index_tempdir").exists()
        assert peptide_inputs.file_identity(installed) == installed_identity


def _normalize(parameters: Path, spectra: Path, runtime) -> dict:
    java, _, adapter = runtime
    certificate = parameters.parent / "NATIVE_ASSIGNMENTS.json"
    recorded = json.loads(certificate.read_text())
    assert recorded["schema"] == "dda_native_assignments/v1"
    assert recorded["status"] == "complete"
    before = _scoring_snapshot(spectra)
    original = {
        path: peptide_inputs.file_identity(path)
        for path in [
            parameters,
            parameters.parent / "database.fasta",
            spectra,
            spectra.with_suffix(".pin"),
            spectra.with_suffix(".pepXML"),
            certificate,
            *parameters.parent.rglob("*.pepindex"),
        ]
    }
    audit = protein_assignments.normalize_native_outputs(
        parameters,
        adapter,
        java.parent.parent,
        parameters.parent,
        raw_files=[spectra],
    )
    assert audit == recorded
    assert audit["status"] == "complete"
    assert audit["rows_dropped"] == 0
    assert len(audit["files"]) == 1
    assert audit["files"][0]["run"] == spectra.stem
    assert audit["files"][0]["pin"]["score_fingerprint"]
    assert audit["files"][0]["pepxml"]["score_fingerprint"]
    assert _scoring_snapshot(spectra) == before
    assert all(peptide_inputs.file_identity(path) == identity for path, identity in original.items())
    return audit


def _append_first_residue_modification(spectra: Path, sequence: str, scan: int, delta: float) -> None:
    peaks = sorted(
        (
            mass.fast_mass(sequence=fragment, ion_type=kind, charge=1) + (delta if kind == "b" else 0.0),
            10000.0,
        )
        for cut in range(1, len(sequence))
        for fragment, kind in ((sequence[:cut], "b"), (sequence[cut:], "y"))
    )
    precursor = mass.fast_mass(sequence=sequence, charge=2) + delta / 2
    with spectra.open("a") as handle:
        handle.write(
            f"BEGIN IONS\nTITLE=toy.{scan:05}.{scan:05}.2\nSCANS={scan}\n"
            f"PEPMASS={precursor:.8f}\nCHARGE=2+\nRTINSECONDS={scan}\n"
        )
        handle.writelines(f"{mz:.8f} {intensity:.1f}\n" for mz, intensity in peaks)
        handle.write("END IONS\n")


@pytest.fixture
def substring_inputs(tmp_path) -> tuple[Path, Path]:
    parameters = native_tests._inputs(
        tmp_path,
        [
            # Both entries must share a shard for native annotation to flip this decoy's label.
            ("rev_reference", "KFEEEHLRYK"),
            (AN_TARGET, AN_PARENT),
            ("reference", "KYRLHEEEFK"),
            (AN_DECOY, AN_DECOY_PARENT),
            ("reference_decoy_substring", "KDLHEEEFRYK"),
            ("rev_reference_decoy_substring", "KYRFEEEHLDK"),
        ],
        use_all_mods_in_first_search="0",
    )
    spectra = tmp_path / "toy.mgf"
    sequences = [DECOY_PEPTIDE, AN_PARENT, AN_DECOY_PARENT, "LHEEEFK", "DLHEEEFR"]
    native_tests._mgf(spectra, sequences)
    return parameters, spectra


@pytest.mark.parametrize("parts", [1, 2])
def test_native_reference_decoy_substring_keeps_decoy_label(substring_inputs, native_runtime, request, parts):
    parameters, spectra = substring_inputs
    _search(parameters, spectra, native_runtime, request, parts)
    hits, pin = _hits(spectra.with_suffix(".pepXML")), _pin(spectra.with_suffix(".pin"))
    assert set(hits) == set(pin) == {1, 2, 3, 4, 5}
    hit = hits[1]
    assert hit.attrib["peptide"].replace("I", "L") == DECOY_PEPTIDE
    assert hit.attrib["protein"] == "rev_reference"
    assert _owners(hit) == pin[1]["owners"] == {"rev_reference"}
    assert pin[1]["Label"] == "-1"
    for scan, sequence, owner, label in [
        (2, AN_PARENT, AN_TARGET, "1"),
        (3, AN_DECOY_PARENT, AN_DECOY, "-1"),
        (4, "LHEEEFK", "reference", "1"),
        (5, "DLHEEEFR", "reference_decoy_substring", "1"),
    ]:
        assert hits[scan].attrib["peptide"].replace("I", "L") == sequence.replace("I", "L")
        assert _owners(hits[scan]) == pin[scan]["owners"] == {owner}
        assert pin[scan]["Label"] == label
    _normalize(parameters, spectra, native_runtime)


def test_deferred_shard_guard_preserves_raw_native_rows_and_scores(substring_inputs, native_runtime):
    parameters, spectra = substring_inputs
    java, _, adapter = native_runtime
    environment = fragpipe.fragpipe_environment(java.parent.parent, parameters.parent)
    environment["ALPHANOVO_INTACT_MERGE_PENDING"] = "1"
    result = subprocess.run(  # noqa: S603
        [str(java), "-Xmx4G", "-jar", str(adapter), str(parameters), str(spectra), "--partial", "0"],
        cwd=parameters.parent,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (parameters.parent / "NATIVE_ASSIGNMENTS.json").exists()
    assert _pin(spectra.with_suffix(".pin"))[1]["Label"] == "1"
    before = _scoring_snapshot(spectra)
    inputs = {
        path: peptide_inputs.file_identity(path)
        for path in [parameters, parameters.parent / "database.fasta", spectra, *parameters.parent.rglob("*.pepindex")]
    }
    audit = protein_assignments.normalize_native_outputs(
        parameters, adapter, java.parent.parent, parameters.parent, raw_files=[spectra]
    )
    assert audit["status"] == "complete"
    assert audit["rows_dropped"] == 0
    assert _scoring_snapshot(spectra) == before
    assert _owners(_hits(spectra.with_suffix(".pepXML"))[1]) == {"rev_reference"}
    assert _pin(spectra.with_suffix(".pin"))[1]["Label"] == "-1"
    assert all(peptide_inputs.file_identity(path) == identity for path, identity in inputs.items())


@pytest.mark.parametrize("parts", [1, 2])
def test_full_il_shared_an_target_retains_target_label(tmp_path, native_runtime, request, parts):
    parameters = native_tests._inputs(
        tmp_path,
        [
            ("reference", "KYRLHEEEFK"),
            ("rev_reference", "KFEEEHLRYK"),
            (AN_TARGET, "FEEEHIR"),
            (AN_DECOY, "FIHEEER"),
        ],
        use_all_mods_in_first_search="0",
    )
    spectra = tmp_path / "toy.mgf"
    native_tests._mgf(spectra, [DECOY_PEPTIDE, "FIHEEER"])
    _search(parameters, spectra, native_runtime, request, parts)
    hits, pin = _hits(spectra.with_suffix(".pepXML")), _pin(spectra.with_suffix(".pin"))
    assert set(hits) == set(pin) == {1, 2}
    assert hits[1].attrib["peptide"].replace("I", "L") == DECOY_PEPTIDE
    assert _owners(hits[1]) == pin[1]["owners"] == {"rev_reference", AN_TARGET}
    assert pin[1]["Label"] == "1"
    assert _owners(hits[2]) == pin[2]["owners"] == {AN_DECOY}
    assert pin[2]["Label"] == "-1"
    _normalize(parameters, spectra, native_runtime)


@pytest.mark.parametrize("parts", [1, 2])
def test_reference_acetylation_cannot_support_whole_internal_an(tmp_path, native_runtime, request, parts):
    sequence = "MPEPTIDER"
    parameters = native_tests._inputs(
        tmp_path,
        [
            ("reference_nterm", sequence),
            ("rev_reference_nterm", "MEDITPEPR"),
            (AN_TARGET, sequence),
            (AN_DECOY, "MEDITPEPR"),
        ],
        use_all_mods_in_first_search="0",
    )
    spectra = tmp_path / "toy.mgf"
    native_tests._mgf(spectra, [sequence])
    _append_first_residue_modification(spectra, sequence, 2, 42.0106)
    _append_first_residue_modification(spectra, sequence, 3, 15.9949)
    _search(parameters, spectra, native_runtime, request, parts)
    hits, pin = _hits(spectra.with_suffix(".pepXML")), _pin(spectra.with_suffix(".pin"))
    assert set(hits) == set(pin) == {1, 2, 3}
    assert {hit.attrib["peptide"].replace("I", "L") for hit in hits.values()} == {sequence.replace("I", "L")}
    for scan in [1, 3]:
        assert _owners(hits[scan]) == pin[scan]["owners"] == {"reference_nterm", AN_TARGET}
    assert _owners(hits[2]) == pin[2]["owners"] == {"reference_nterm"}
    assert {row["Label"] for row in pin.values()} == {"1"}
    unmodified = float(hits[1].attrib["calc_neutral_pep_mass"])
    assert float(hits[2].attrib["calc_neutral_pep_mass"]) - unmodified == pytest.approx(42.0106, abs=0.002)
    assert float(hits[3].attrib["calc_neutral_pep_mass"]) - unmodified == pytest.approx(15.9949, abs=0.002)
    _normalize(parameters, spectra, native_runtime)
