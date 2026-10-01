"""Exercise intact additions through the pinned engine's index and real search."""

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from defusedxml import ElementTree
from pyteomics import mass

from experiments.metaproteomics_explorations.reinjection_results import accepted_observations
from experiments.metaproteomics_explorations.reinjection_screen import ScreenSettings
from experiments.metaproteomics_explorations.reinjection_search_space import BOUNDARY
from scripts.dda_search import peptide_inputs

FIXTURES = Path(__file__).with_name("test_data")
AN_ID = "a|alphanovo_1|alphanovo_1"


@pytest.fixture(scope="module")
def native_runtime(tmp_path_factory):
    """Use an explicitly supplied engine and JDK; ordinary CI skips this lane."""
    engine_env = os.environ.get("MSFRAGGER_JAR")
    java_home_env = os.environ.get("MSFRAGGER_JAVA_HOME")
    if engine_env is None or java_home_env is None:
        pytest.skip("Set MSFRAGGER_JAR and MSFRAGGER_JAVA_HOME for actual-engine integration tests")
    engine = Path(engine_env).resolve()
    java_home = Path(java_home_env).resolve()
    assert engine.is_file(), f"Missing explicitly configured MSFragger JAR: {engine}"
    assert (java_home / "bin/java").is_file(), f"Missing explicitly configured Java executable: {java_home}"
    origin = json.loads((FIXTURES / "msfragger_native_digest.json").read_text())["origin"]
    with engine.open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == origin["engine_sha256"]
    adapter = peptide_inputs.build_adapter(java_home, engine, tmp_path_factory.mktemp("intact-adapter") / "build")
    return java_home / "bin/java", engine, adapter


def _inputs(directory: Path, entries: list[tuple[str, str]], **overrides: str) -> Path:
    assert entries
    assert len({header.split()[0] for header, _ in entries}) == len(entries)
    directory.mkdir(parents=True, exist_ok=True)
    fasta = directory / "database.fasta"
    with fasta.open("w") as handle:
        for header, sequence in entries:
            encoded = BOUNDARY + sequence if header.startswith(("a|alphanovo", "rev_a|alphanovo")) else sequence
            handle.write(f">{header}\n{encoded}\n")
    settings = {
        key.strip(): value.strip()
        for line in (FIXTURES / "msfragger_intact.params").read_text().splitlines()
        for key, value in [line.split("=", 1)]
    }
    settings.update(database_name=str(fasta.resolve()), **overrides)
    parameters = directory / "fragger.params"
    parameters.write_text("".join(f"{key} = {value}\n" for key, value in settings.items()))
    return parameters


def _forms(directory: Path, runtime, entries, *, native: bool = False, **overrides) -> list[dict]:
    parameters = _inputs(directory, entries, **overrides)
    output = directory / "forms.jsonl"
    java, _, adapter = runtime
    peptide_inputs.native_forms(
        java,
        adapter,
        parameters,
        output,
        source_specific=not native,
    )
    return [json.loads(line) for line in output.read_text().splitlines()]


def _projection(forms: list[dict], proteins: set[str]) -> set[tuple]:
    return {
        (
            form["sequence"],
            tuple(form["oxidation_sites"]),
            form["acetyl"],
            form["neutral_mass"],
            owner["protein_id"],
            owner["start0"],
            owner["end0"],
            owner["protein_nterm"],
        )
        for form in forms
        for owner in form["occurrences"]
        if owner["protein_id"] in proteins
    }


def test_reference_forms_and_terminal_ownership_equal_unmodified_engine(tmp_path, native_runtime):
    references = [
        ("reference_1", "MPEPTICKACDMPEPTIDERQLIKPEPTIDEK"),
        ("reference_2", "MAMPEPTIDERACDEFGHIK"),
        ("rev_reference_1", "MPEPDIKCDAMEPTIDERAAQLK"),
    ]
    baseline = _forms(tmp_path / "native", native_runtime, references, native=True)
    reference_only = _forms(tmp_path / "reference", native_runtime, references)
    mixed = _forms(
        tmp_path / "mixed",
        native_runtime,
        [*references, (AN_ID, "MMACDKPEPTIRKAAAAK")],
    )
    sources = {header for header, _ in references}
    expected = _projection(baseline, sources)
    assert expected
    assert any(form["acetyl"] for form in baseline)
    assert "PEPTICK" in {form["sequence"] for form in baseline}
    assert _projection(reference_only, sources) == expected
    assert _projection(mixed, sources) == expected


def test_an_and_decoys_bypass_cleavage_and_keep_leading_methionines(tmp_path, native_runtime):
    sequence = "MMACDKPEPTIRKAAAAK"
    decoy = sequence[0] + sequence[1:-1][::-1] + sequence[-1]
    entries = [("reference", "MPEPTIDER"), (AN_ID, sequence), (f"rev_{AN_ID}", decoy)]
    forms = _forms(tmp_path, native_runtime, entries, allowed_missed_cleavage_1="0")
    for protein, original in entries[1:]:
        offered = _projection(forms, {protein})
        assert offered
        assert {row[0] for row in offered} == {original}
        assert {row[5:8] for row in offered} == {(len(BOUNDARY), len(original) + len(BOUNDARY), False)}
        assert not any(row[2] for row in offered)
        assert any(row[1] for row in offered)


def test_shared_forms_keep_exact_sources_without_an_substring_or_terminal_chemistry(tmp_path, native_runtime):
    sequence = "MPEPTIDER"
    substring_owner = "a|alphanovo_2|alphanovo_2"
    entries = [
        ("reference_nterm", sequence),
        ("reference_internal", f"AAAAAAK{sequence}GGGGGGR"),
        (AN_ID, sequence),
        (substring_owner, f"{sequence}KAAAAAAK"),
    ]
    forms = _forms(tmp_path, native_runtime, entries)
    shared = [form for form in forms if form["sequence"] == sequence]
    assert shared
    sources_by_form = {}
    for form in shared:
        key = tuple(form["oxidation_sites"]), form["acetyl"], form["neutral_mass"]
        sources_by_form.setdefault(key, set()).update(owner["protein_id"] for owner in form["occurrences"])
    for (_, acetyl, _), owners in sources_by_form.items():
        assert substring_owner not in owners
        if acetyl:
            assert owners == {"reference_nterm"}
        else:
            assert owners == {"reference_nterm", "reference_internal", AN_ID}
    assert any(form["acetyl"] for form in shared)
    assert any(form["oxidation_sites"] for form in shared)
    assert _projection(forms, {substring_owner})


def test_intact_length_and_bare_residue_mass_exclusions(tmp_path, native_runtime):
    excluded = [("short", "PEPK"), ("long", "A" * 51), ("light", "G" * 7), ("heavy", "W" * 40)]
    entries = [("reference_control", "PEPTIDEK")]
    for name, sequence in excluded:
        entries.extend([(f"reference_{name}", sequence), (f"a|alphanovo_{name}|alphanovo_{name}", sequence)])
    forms = _forms(tmp_path, native_runtime, entries)
    assert _projection(forms, {"reference_control"})
    excluded_ids = {header for header, _ in entries[1:]}
    assert not _projection(forms, excluded_ids)


@pytest.mark.parametrize(("lower_delta", "upper_delta", "searchable"), [(0.0, 150.0, False), (-1.0, 0.0, True)])
def test_mass_boundary_predicate_matches_native_reference(
    tmp_path, native_runtime, lower_delta, upper_delta, searchable
):
    sequence = "AAAAAAAA"
    native = json.loads((FIXTURES / "msfragger_native_digest.json").read_text())
    bare_mass = sum(native["residue_masses"][residue] for residue in sequence)
    lower, upper = bare_mass + lower_delta, bare_mass + upper_delta
    entries = [("reference", sequence), (AN_ID, sequence), ("reference_control", "AAAAAAAAK")]
    forms = _forms(tmp_path, native_runtime, entries, digest_mass_range=f"{lower} {upper}")
    for protein in ("reference", AN_ID):
        offered = _projection(forms, {protein})
        assert bool(offered) is searchable
        assert not offered or {row[0] for row in offered} == {sequence}


def test_digest_mass_gate_precedes_fixed_and_variable_modifications(tmp_path, native_runtime):
    sequence = "CCCCCCCC"
    native = json.loads((FIXTURES / "msfragger_native_digest.json").read_text())
    upper = sum(native["residue_masses"][residue] for residue in sequence)
    forms = _forms(
        tmp_path, native_runtime, [("reference", sequence), (AN_ID, sequence)], digest_mass_range=f"500 {upper}"
    )
    offered = _projection(forms, {AN_ID})
    assert offered
    assert all(row[3] > upper for row in offered)
    assert not any(row[2] for row in offered)
    assert _projection(forms, {"reference"})


def _mgf(path: Path, sequences: list[str]) -> None:
    assert sequences
    assert all("C" not in sequence for sequence in sequences)
    with path.open("w") as handle:
        for scan, sequence in enumerate(sequences, start=1):
            peaks = sorted(
                (mass.fast_mass(sequence=fragment, ion_type=kind, charge=1), 10000.0)
                for cut in range(1, len(sequence))
                for fragment, kind in ((sequence[:cut], "b"), (sequence[cut:], "y"))
            )
            handle.write(
                f"BEGIN IONS\nTITLE=toy.{scan:05}.{scan:05}.2\nSCANS={scan}\n"
                f"PEPMASS={mass.fast_mass(sequence=sequence, charge=2):.8f}\nCHARGE=2+\nRTINSECONDS={scan}\n"
            )
            handle.writelines(f"{mz:.8f} {intensity:.1f}\n" for mz, intensity in peaks)
            handle.write("END IONS\n")


def _search(runtime, parameters: Path, spectra: Path, *, partial: int) -> subprocess.CompletedProcess:
    java, _, adapter = runtime
    command = [str(java), "-Xmx4G", "-jar", str(adapter), str(parameters), str(spectra)]
    if partial:
        command.extend(("--partial", str(partial)))
    environment = os.environ | {
        "ALPHANOVO_DDA_PYTHON": sys.executable,
        "PYTHONPATH": str(Path(peptide_inputs.__file__).resolve().parents[2]),
    }
    result = subprocess.run(  # noqa: S603
        command, cwd=parameters.parent, env=environment, check=False, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result


@pytest.mark.parametrize("partial", [0, 1])
def test_actual_search_reads_and_reuses_source_specific_index(tmp_path, native_runtime, partial):
    sequence = "MMPEPTIDERKAAAARAAAAK"
    parameters = _inputs(tmp_path, [("reference", "QLNLELGVPK"), (AN_ID, sequence)])
    spectra = tmp_path / "toy.mgf"
    _mgf(spectra, [sequence])
    _search(native_runtime, parameters, spectra, partial=partial)
    proofs = [
        json.loads(Path(item["path"]).read_text())
        for item in peptide_inputs.collect_index_proofs(
            tmp_path,
            adapter=peptide_inputs.file_identity(native_runtime[2]),
            parameters=parameters,
            database=peptide_inputs.file_identity(tmp_path / "database.fasta"),
            parts=1,
        )
    ]
    assert proofs
    assert all(proof["status"] == "complete" and proof["engine_index_reused"] for proof in proofs)
    caches = {
        str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in tmp_path.rglob("*.pepindex")
    }
    assert caches == {proof["cache"]["path"]: proof["cache"]["sha256"] for proof in proofs}
    assert all(proof["cache_after_search"]["sha256"] == proof["cache"]["sha256"] for proof in proofs)
    hits = [hit for path in tmp_path.rglob("*.pepXML") for hit in ElementTree.parse(path).findall(".//{*}search_hit")]
    assert any(hit.attrib["peptide"] == sequence and hit.attrib["protein"] == AN_ID for hit in hits)


def _accepted_reports(directory: Path, hit, sequence: str) -> tuple[Path, Path, Path]:
    alternatives = [owner.attrib["protein"] for owner in hit.findall("{*}alternative_protein")]
    psm = {
        "Spectrum": "toy.00001.00001.2",
        "Peptide": sequence,
        "Modified Peptide": "",
        "Assigned Modifications": "",
        "Charge": "2",
        "Protein": hit.attrib["protein"],
        "Mapped Proteins": ", ".join(alternatives),
        "Probability": "0.99",
    }
    ion = {
        "Peptide Sequence": sequence,
        "Modified Sequence": "",
        "Charge": "2",
        "Protein": "reference",
        "Probability": "0.99",
    }
    peptide = {"Peptide": sequence, "Protein": "reference", "Probability": "0.99"}
    paths = []
    for name, row in (("psm", psm), ("ion", ion), ("peptide", peptide)):
        path = directory / f"{name}.tsv"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row), delimiter="\t")
            writer.writeheader()
            writer.writerow(row)
        paths.append(path)
    return tuple(paths)


def test_actual_reference_hit_cannot_support_an_parent_substring(tmp_path, native_runtime):
    sequence = "PEPTIDER"
    parent = f"{sequence}KAAAAAAK"
    entries = [("reference", sequence), (AN_ID, parent)]
    forms = _forms(tmp_path, native_runtime, entries)
    an_forms = [form for form in forms if any(owner["protein_id"] == AN_ID for owner in form["occurrences"])]
    assert an_forms
    assert {form["sequence"] for form in an_forms} == {parent}
    products = pd.DataFrame(
        [
            {
                "candidate_id": "candidate",
                "protein_id": AN_ID,
                "parent_sequence": parent,
                "sequence": parent,
                "parent_start0": 0,
                "parent_end0": len(parent),
                "search_start0": len(BOUNDARY),
                "search_end0": len(parent) + len(BOUNDARY),
                "protein_nterm": False,
                "full_length": True,
                "searchable": True,
                "native_oxidation_sites": json.dumps([form["oxidation_sites"] for form in an_forms]),
                "native_form_masses": json.dumps([form["neutral_mass"] for form in an_forms]),
            }
        ]
    )
    spectra = tmp_path / "toy.mgf"
    _mgf(spectra, [sequence])
    _search(native_runtime, tmp_path / "fragger.params", spectra, partial=0)
    hits = [hit for path in tmp_path.rglob("*.pepXML") for hit in ElementTree.parse(path).findall(".//{*}search_hit")]
    reference_hit = next(hit for hit in hits if hit.attrib["peptide"] == sequence)
    observations = accepted_observations(
        *_accepted_reports(tmp_path, reference_hit, sequence),
        {"toy"},
        "A",
        "augmented",
        reference_accessions={"reference"},
        appended_accessions={AN_ID},
        searchable_products=products,
        settings=ScreenSettings(),
    )
    assert observations.accepted.tolist() == [True]
    assert observations.reference_assignment.tolist() == [True]
    assert observations.appended_assignment.tolist() == [False]
    assert observations.appended_protein_ids.tolist() == ["[]"]
