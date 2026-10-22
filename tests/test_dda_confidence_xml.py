"""Keep normalized pepXML recognizable to the pinned confidence toolchain."""

import csv
import json
import os
import re
import subprocess
from collections import Counter
from contextlib import closing
from pathlib import Path

import pytest
from lxml import etree

from scripts.dda_search import protein_assignments

FIXTURES = Path(__file__).with_name("test_data")
NAMESPACE = "http://regis-web.systemsbiology.net/pepXML"
XSI = "http://www.w3.org/2001/XMLSchema-instance"
PERCOLATOR_FIELDS = ("PSMId", "score", "q-value", "posterior_error_prob", "peptide", "proteinIds")


@pytest.fixture
def confidence_input(tmp_path):
    cases = json.loads((FIXTURES / "dda_pin_xml_join_fixture.json").read_text())["cases"]
    run = cases[0]["pin"]["SpecId"].rsplit(".", 3)[0]
    pin = tmp_path / f"{run}.pin"
    with pin.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cases[0]["pin"]), delimiter="\t")
        writer.writeheader()
        writer.writerows(case["pin"] for case in cases)

    xml = tmp_path / f"{run}.pepXML"
    root = etree.Element(
        f"{{{NAMESPACE}}}msms_pipeline_analysis",
        nsmap={None: NAMESPACE, "xsi": XSI},
        date="2026-10-01T00:00:00",
        summary_xml=str(xml),
    )
    root.attrib[f"{{{XSI}}}schemaLocation"] = (
        f"{NAMESPACE} http://sashimi.sourceforge.net/schema_revision/pepXML/pepXML_v122.xsd"
    )
    summary = etree.SubElement(
        root,
        f"{{{NAMESPACE}}}msms_run_summary",
        base_name=str(tmp_path / run),
        raw_data_type="mzML",
        raw_data="mzML",
    )
    enzyme = etree.SubElement(summary, f"{{{NAMESPACE}}}sample_enzyme", name="stricttrypsin")
    specificity = etree.SubElement(enzyme, f"{{{NAMESPACE}}}specificity", cut="KR", no_cut="", sense="C")
    enzyme.text = specificity.tail = enzyme.tail = "\n"
    search = etree.SubElement(
        summary,
        f"{{{NAMESPACE}}}search_summary",
        base_name=str(tmp_path / run),
        precursor_mass_type="monoisotopic",
        search_engine="X! Tandem",
        search_engine_version="MSFragger-4.1",
        fragment_mass_type="monoisotopic",
        search_id="1",
    )
    database = tmp_path / "database.fasta"
    etree.SubElement(search, f"{{{NAMESPACE}}}search_database", local_path=str(database), type="AA")
    etree.SubElement(
        search,
        f"{{{NAMESPACE}}}enzymatic_search_constraint",
        enzyme="stricttrypsin",
        min_number_termini="2",
        max_num_internal_cleavages="2",
    )
    etree.SubElement(search, f"{{{NAMESPACE}}}parameter", name="output_report_topN", value="1")
    search.text = search.tail = "\n"
    for child in search:
        child.tail = "\n"
    offered, proteins = {}, {}
    for case in cases:
        query = etree.fromstring(case["pepxml_query"].encode())
        query.tail = "\n"
        summary.append(query)
        for hit in query.findall("{*}search_result/{*}search_hit"):
            owners = offered.setdefault(protein_assignments._xml_form(hit), {})
            for owner in [hit, *hit.findall("{*}alternative_protein")]:
                protein = owner.attrib["protein"]
                owners[protein] = {
                    "previous": owner.attrib["peptide_prev_aa"],
                    "following": owner.attrib["peptide_next_aa"],
                    "ntt": int(owner.attrib["num_tol_term"]),
                    "nmc": int(hit.attrib["num_missed_cleavages"]),
                }
                proteins[protein] = hit.attrib["peptide"]
    database.write_text("".join(f">{protein}\n{sequence}\n" for protein, sequence in proteins.items()))
    xml.write_bytes(etree.tostring(root, xml_declaration=True, encoding="UTF-8"))
    original_scores = [protein_assignments._xml_score(hit) for hit in root.findall(".//{*}search_hit")]
    record = {"run": run, "pin": pin, "pepxml": xml}
    with closing(protein_assignments._owner_files(tmp_path / "ownership")) as population:
        requests = protein_assignments._requests(population, [record])
        population.prepare_row_owners()
        proof, partial = protein_assignments._normalize_xml(xml, run, population, offered.__getitem__, Counter())
    partial.replace(xml)

    confidence = []
    target = tmp_path / "target.tsv"
    decoy = tmp_path / "decoy.tsv"
    for path, label in ((target, "1"), (decoy, "-1")):
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=PERCOLATOR_FIELDS, delimiter="\t")
            writer.writeheader()
            for index, case in enumerate(cases):
                if case["pin"]["Label"] != label:
                    continue
                # Synthetic probabilities test transport and recognition, not confidence estimation.
                pep = (index + 1) / 1000 if label == "1" else 0.9
                row = {
                    "PSMId": case["pin"]["SpecId"],
                    "score": 10 - index,
                    "q-value": 0.001 if label == "1" else 0.9,
                    "posterior_error_prob": pep,
                    "peptide": case["pin"]["Peptide"],
                    "proteinIds": case["pin"]["Proteins"],
                }
                writer.writerow(row)
                confidence.append((case["scan"], 1 - pep))
    return {
        **record,
        "target": target,
        "decoy": decoy,
        "database": database,
        "confidence": dict(confidence),
        "scores": original_scores,
        "requests": requests,
        "proof": proof,
    }


@pytest.fixture
def confidence_runtime():
    fragpipe_env = os.environ.get("FRAGPIPE_CONFIDENCE_HOME")
    java_env = os.environ.get("FRAGPIPE_CONFIDENCE_JAVA_HOME")
    if not fragpipe_env or not java_env:
        pytest.skip("Set FRAGPIPE_CONFIDENCE_HOME and FRAGPIPE_CONFIDENCE_JAVA_HOME for installed-tool regression")
    fragpipe = Path(fragpipe_env).resolve()
    java = Path(java_env).resolve() / "bin/java"
    philosopher = fragpipe / "tools/Philosopher/philosopher-v5.1.1"
    assert java.is_file(), f"Missing explicitly configured Java executable: {java}"
    assert (fragpipe / "lib/fragpipe-22.0.jar").is_file(), f"Require FragPipe 22.0: {fragpipe}"
    assert philosopher.is_file(), f"Require Philosopher 5.1.1: {philosopher}"
    return java, fragpipe, philosopher


def _run(command, directory):
    result = subprocess.run(command, cwd=directory, capture_output=True, text=True, check=False, timeout=60)  # noqa: S603
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout + result.stderr


def test_normalized_xml_keeps_physical_container_boundaries(confidence_input):
    xml = confidence_input["pepxml"]
    lines = [line.strip() for line in xml.read_text().splitlines()]
    for name in ("msms_pipeline_analysis", "msms_run_summary", "sample_enzyme", "search_summary", "spectrum_query"):
        assert any(re.fullmatch(rf"<{name}\b[^>]*>", line) for line in lines), name
        assert f"</{name}>" in lines
    root = etree.parse(xml)
    assert root.find("{*}msms_run_summary/{*}sample_enzyme/{*}specificity") is not None
    assert confidence_input["requests"]["pepxml_hits"] == confidence_input["proof"]["counts"]["hits"] == 5
    assert [protein_assignments._xml_score(hit) for hit in root.findall(".//{*}search_hit")] == confidence_input[
        "scores"
    ]


def test_installed_confidence_tools_read_normalized_xml(confidence_input, confidence_runtime, tmp_path):
    """Test recognition with synthetic posteriors, not confidence estimation."""
    java, fragpipe, philosopher = confidence_runtime
    output = tmp_path / "interact-confidence"
    _run(
        [
            str(java),
            "-cp",
            str(fragpipe / "lib/*"),
            "com.dmtavt.fragpipe.tools.percolator.PercolatorOutputToPepXML",
            str(confidence_input["pin"]),
            str(confidence_input["pepxml"].with_suffix("")),
            str(confidence_input["target"]),
            str(confidence_input["decoy"]),
            str(output),
            "DDA",
            "0.5",
            str((FIXTURES / "conversion/small.mzML").resolve()),
        ],
        tmp_path,
    )
    converted = output.with_suffix(".pep.xml")
    root = etree.parse(converted)
    analysis = root.findall("{*}analysis_summary")
    assert [element.attrib["analysis"] for element in analysis] == ["Percolator", "database_refresh", "interact"]
    assert root.find("{*}dataset_derivation") is not None
    assert root.find("{*}msms_run_summary/{*}sample_enzyme/{*}analysis_summary") is None
    queries = root.findall("{*}msms_run_summary/{*}spectrum_query")
    expected_scans = {scan for scan, probability in confidence_input["confidence"].items() if probability >= 0.5}
    assert {int(query.attrib["start_scan"]) for query in queries} == expected_scans
    for query in queries:
        probability = query.find("{*}search_result/{*}search_hit/{*}analysis_result/{*}peptideprophet_result")
        assert probability is not None
        assert float(probability.attrib["probability"]) == pytest.approx(
            confidence_input["confidence"][int(query.attrib["start_scan"])]
        )

    temporary = tmp_path / "temp"
    temporary.mkdir()
    _run([str(philosopher), "workspace", "--init", "--nocheck", "--temp", str(temporary)], tmp_path)
    _run(
        [str(philosopher), "database", "--annotate", str(confidence_input["database"]), "--prefix", "rev_"],
        tmp_path,
    )
    filtering = _run(
        [
            str(philosopher),
            "filter",
            "--psm",
            "0.01",
            "--pep",
            "0.01",
            "--ion",
            "0.01",
            "--tag",
            "rev_",
            "--pepxml",
            str(converted),
        ],
        tmp_path,
    )
    assert f"psms={len(expected_scans)}" in filtering
    _run([str(philosopher), "report", "--decoys"], tmp_path)
    with (tmp_path / "psm.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(rows) == len(expected_scans)
    assert {row["Peptide"] for row in rows} == {"GHDPEER", "TDHSETVK", "SEEHLSSK", "GGANEGK"}
