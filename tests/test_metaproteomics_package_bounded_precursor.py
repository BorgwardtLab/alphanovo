"""Behavioral coverage for exact owner-window and protein-terminal routing."""

from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alphanovo.utils.mass_equivalent import AA_MASS
from experiments.metaproteomics_explorations import package_mapping_bounded_precursor as precursor
from experiments.metaproteomics_explorations import package_mapping_queries as queries
from experiments.metaproteomics_explorations import package_mapping_scan as scan_io
from outputs import anchor_mapping_runner as runner


def _observed(mass: int) -> float:
    return float(Decimal(mass) / runner.SCALE)


def test_composition_mass_includes_fixed_cam_once_and_retains_growth():
    profile = runner.mass_profile()
    sequence = precursor.query_mass_options("sequence", "ACMM", profile)
    bag = precursor.query_mass_options("bag", "A[CM]M", profile)
    expected = (
        profile["WATER"]
        + profile["AA_A"]
        + round(AA_MASS["C"] * runner.SCALE)
        + round(57.02146 * runner.SCALE)
        + 2 * profile["AA_M"]
    )
    assert sequence == bag
    assert sequence[0][0] == expected
    assert sequence[1][-1] == expected + profile["ACETYLATION"] + 2 * profile["OXIDATION"]
    grown = precursor.query_mass_options("bag", "A[CGM]M", profile)
    assert grown[0][0] - sequence[0][0] == profile["AA_G"]
    assert precursor.owner_route(sequence, runner.precursor_windows(_observed(expected))) == 1
    unmodified_c = expected - round(57.02146 * runner.SCALE)
    assert precursor.owner_route(sequence, runner.precursor_windows(_observed(unmodified_c))) == 0


def test_total_modification_budget_counts_acetyl_and_each_m_site():
    profile = runner.mass_profile()
    options = precursor.query_mass_options("sequence", "MMMM", profile)
    base = options[0][0]
    oxidation, acetyl = profile["OXIDATION"], profile["ACETYLATION"]
    assert precursor.owner_route(options, [(base + 3 * oxidation, base + 3 * oxidation)]) == 1
    assert precursor.owner_route(options, [(base + acetyl + 2 * oxidation, base + acetyl + 2 * oxidation)]) == 2
    assert precursor.owner_route(options, [(base + 4 * oxidation, base + 4 * oxidation)]) == 0
    assert precursor.owner_route(options, [(base + acetyl + 3 * oxidation, base + acetyl + 3 * oxidation)]) == 0
    one_m = precursor.query_mass_options("sequence", "AM", profile)
    assert precursor.owner_route(one_m, [(one_m[0][0] + 2 * oxidation, one_m[0][0] + 2 * oxidation)]) == 0
    # Fixed C chemistry does not consume any of the three variable slots.
    fixed_cam = precursor.query_mass_options("sequence", "CMMM", profile)
    mass = fixed_cam[0][0] + 3 * oxidation
    assert precursor.owner_route(fixed_cam, [(mass, mass)]) == 1
    terminal_m = precursor.query_mass_options("sequence", "MGA", profile)
    mass = terminal_m[0][0] + oxidation + acetyl
    assert precursor.owner_route(terminal_m, [(mass, mass)]) == 2
    assert precursor.terminal_match("sequence", "MGA", "MGA")
    # An excised initiator M lies outside GA and supplies no oxidation site.
    clipped = precursor.query_mass_options("sequence", "GA", profile)
    mass = clipped[0][0] + oxidation + acetyl
    assert precursor.owner_route(clipped, [(mass, mass)]) == 0


def test_native_isotope_windows_are_separate_and_closed_at_integer_bounds():
    observed = Decimal(1000)
    windows = runner.precursor_windows(observed)
    for lower, upper in windows:
        assert precursor.owner_route(((lower,), ()), windows) == 1
        assert precursor.owner_route(((upper,), ()), windows) == 1
        assert precursor.owner_route(((lower - 1,), ()), windows) == 0
        assert precursor.owner_route(((upper + 1,), ()), windows) == 0
    for isotope in range(4):
        center = observed - isotope * Decimal("1.00335483507")
        mass = int(center * runner.SCALE)
        assert precursor.owner_route(((mass,), ()), windows) == 1
    forbidden_center = int((observed - 4 * Decimal("1.00335483507")) * runner.SCALE)
    assert precursor.owner_route(((forbidden_center,), ()), windows) == 0
    between_isotopes = (windows[0][1] + windows[1][0]) // 2
    assert precursor.owner_route(((between_isotopes,), ()), windows) == 0


def test_owner_routes_do_not_share_windows_even_with_the_same_query():
    profile = runner.mass_profile()
    options = precursor.query_mass_options("sequence", "GA", profile)
    unrestricted = runner.precursor_windows(_observed(options[0][0]))
    acetyl_required = runner.precursor_windows(_observed(options[1][0]))
    impossible = runner.precursor_windows(_observed(options[0][0] + 20 * runner.SCALE))
    assert [precursor.owner_route(options, windows) for windows in (unrestricted, acetyl_required, impossible)] == [
        1,
        2,
        0,
    ]
    # Presence/taxonomy can use all structural hits when an unrestricted option
    # is possible; an acetyl option must not narrow that same owner's evidence.
    assert precursor.owner_route(options, [*unrestricted, *acetyl_required]) == 1


@pytest.mark.parametrize(
    ("protein", "expected"),
    [
        ("GA", True),
        ("GAK", True),
        ("MGA", True),
        ("MGAK", True),
        ("AGA", False),
        ("XGA", False),
        ("MMGA", False),
        ("", False),
        ("G", False),
    ],
)
def test_sequence_terminal_and_single_initiator_m_excision(protein, expected):
    assert precursor.terminal_match("sequence", "GA", protein) is expected


def test_terminal_bags_preserve_boundaries_and_verify_the_skipped_seed():
    pattern = "[AG]PEPT[DM]"
    assert precursor.terminal_match("bag", pattern, "GAPEPTMDK")
    assert precursor.terminal_match("bag", pattern, "MAGPEPTDM")
    assert not precursor.terminal_match("bag", pattern, "AGPAPTDM")  # Only the omitted seed differs.
    assert not precursor.terminal_match("bag", pattern, "DAPEPTGM")  # Same total composition, different bags.
    assert not precursor.terminal_match("bag", pattern, "KAGPEPTDM")
    assert not precursor.terminal_match("bag", pattern, "MAGPEPTD")
    assert not precursor.terminal_match("bag", "[AG]", "GA")  # No new searchability rule.


def _owner_fixture(root: Path) -> dict:
    profile = runner.mass_profile()
    options = precursor.query_mass_options("sequence", "GA", profile)
    # Absolute evidence row order intentionally differs from owner insertion order.
    rows = [
        {
            "sample": "sample",
            "source": "catalogue",
            "spectrum": "scan1",
            "norm": "GA",
            "sequence": "GA",
            "mods": "",
            "mod_sites": "",
            "pattern": "GA",
            "observed_neutral_mass": _observed(options[0][0]),
        },
        {
            "sample": "sample",
            "source": "appended",
            "spectrum": "scan2",
            "norm": "GA",
            "sequence": "GA",
            "mods": "",
            "mod_sites": "",
            "pattern": "GA",
            "observed_neutral_mass": _observed(options[1][0]),
        },
        {
            "sample": "sample",
            "source": "catalogue",
            "spectrum": "scan3",
            "norm": "GA",
            "sequence": "GA",
            "mods": "",
            "mod_sites": "",
            "pattern": "GA",
            "observed_neutral_mass": _observed(options[0][0] + 20 * runner.SCALE),
        },
    ]
    evidence = root / "evidence.parquet"
    pq.write_table(pa.Table.from_pylist(rows), evidence)
    identity = runner.identity(evidence)
    graph = {
        "evidence_files": [{"file_id": 1, **identity}],
        "forms": [{"form_id": 1, "norm": "GA", "sequence": "GA", "mods": "", "mod_sites": "", "modified": "GA"}],
        "owners": [
            {
                "owner_id": owner_id,
                "sample": rows[index]["sample"],
                "source": rows[index]["source"],
                "spectrum": rows[index]["spectrum"],
                "norm": "GA",
                "form_id": 1,
                "bag_query_id": None,
                "bag_status": "not_applicable",
                "evidence_file_id": 1,
                "evidence_row": index,
            }
            for owner_id, index in enumerate((2, 0, 1), 1)
        ],
    }
    files = {}
    for name, data in graph.items():
        path = root / f"{name}.parquet"
        pq.write_table(pa.Table.from_pylist(data, schema=queries.GRAPH_SCHEMAS[name]), path)
        files[f"{name}.parquet"] = runner.identity(path)
    return {"complete": True, "files": files, "population": {"owners": 3}}


def test_owner_window_export_resolves_absolute_rows_without_norm_union(tmp_path):
    preparation = _owner_fixture(tmp_path)
    destination = precursor.load_owner_windows(preparation, tmp_path / "windows")
    exported = pq.read_table(destination).to_pylist()
    options = precursor.query_mass_options("sequence", "GA", runner.mass_profile())
    by_owner = {
        row["owner_id"]: precursor.owner_route(options, [(row[f"lower{i}"], row[f"upper{i}"]) for i in range(4)])
        for row in exported
    }
    by_spectrum = {
        row["spectrum"]: by_owner[row["owner_id"]]
        for row in pq.read_table(preparation["files"]["owners.parquet"]["path"]).to_pylist()
    }
    assert by_spectrum == {"scan1": 1, "scan2": 2, "scan3": 0}


def test_owner_window_export_rejects_changed_evidence_address(tmp_path):
    preparation = _owner_fixture(tmp_path)
    path = Path(preparation["files"]["owners.parquet"]["path"])
    rows = pq.read_table(path).to_pylist()
    for row in rows:
        if row["spectrum"] == "scan1":
            row["spectrum"] = "wrong-spectrum"
    pq.write_table(pa.Table.from_pylist(rows, schema=queries.OWNER_SCHEMA), path)
    preparation["files"]["owners.parquet"] = runner.identity(path)
    with pytest.raises(ValueError, match="Owner/evidence identity mismatch"):
        precursor.load_owner_windows(preparation, tmp_path / "windows")


def _terminal_fixture(root: Path) -> tuple[dict, Path, list[dict]]:
    fasta = root / "uniref.fasta"
    fasta.write_text(
        ">duplicate TaxID=11 internal\nKAGPEPTDM\n"
        ">duplicate TaxID=22 true-terminal\nMAGPEPTDM\n"
        ">seed-mismatch TaxID=33\nAGPAPTDM\n"
        ">single-m TaxID=44\nMGA\n"
        ">double-m TaxID=55\nMMGA\n"
    )
    human = root / "human.fasta"
    human.write_text(">human-protein\nGA\n")
    rows = []
    # The same reference is addressed under two real geometries: ordinals are
    # local to each byte partition, not interchangeable across scan grids.
    for partitions in (1, 3):
        for partition in range(partitions):
            for ordinal, (header, sequence) in enumerate(scan_io._read_fasta_partition(fasta, partition, partitions)):
                kind, value, query = ("sequence", "GA", 20) if sequence.endswith("GA") else ("bag", "[AG]PEPT[DM]", 10)
                rows.append(
                    {
                        "reference": "uniref100",
                        "partition": partition,
                        "partitions": partitions,
                        "query_id": query,
                        "record_id": f"uniref100/{partition}/{ordinal}",
                        "kind": kind,
                        "value": value,
                        "taxid": scan_io._uniref_taxid(header),
                        "protein_id": header.split()[0],
                        "header": header,
                    }
                )
    rows.append(
        {
            "reference": "human",
            "partition": 0,
            "partitions": 1,
            "query_id": 20,
            "record_id": "human/0/0",
            "kind": "sequence",
            "value": "GA",
            "taxid": None,
            "protein_id": "human-protein",
            "header": "human-protein",
        }
    )
    path = root / "candidates.parquet"
    pq.write_table(pa.Table.from_pylist(list(reversed(rows)), schema=precursor.TERMINAL_CANDIDATE_SCHEMA), path)
    return {"references": {"uniref100": runner.identity(fasta), "human": runner.identity(human)}}, path, rows


def test_terminal_evidence_preserves_record_identity_and_partition_geometry(tmp_path):
    preparation, candidates, _ = _terminal_fixture(tmp_path)
    path = precursor.terminal_evidence(candidates, preparation, tmp_path / "terminal", workers=1, memory_gb=1)
    evidence = {(row["query_id"], row["reference"], row["taxid"]) for row in pq.read_table(path).to_pylist()}
    assert evidence == {(10, "uniref100", 22), (20, "uniref100", 44), (20, "human", None)}
    assert pq.ParquetFile(path).metadata.num_rows == 3


@pytest.mark.parametrize("field", ["header", "protein_id", "taxid"])
def test_terminal_evidence_rejects_wrong_full_record_even_for_internal_candidate(tmp_path, field):
    preparation, candidates, rows = _terminal_fixture(tmp_path)
    internal = next(row for row in rows if row["partitions"] == 1 and row["record_id"] == "uniref100/0/0")
    internal[field] = 999 if field == "taxid" else "forged"
    pq.write_table(pa.Table.from_pylist([internal], schema=precursor.TERMINAL_CANDIDATE_SCHEMA), candidates)
    with pytest.raises(ValueError, match="bound full FASTA record"):
        precursor.terminal_evidence(candidates, preparation, tmp_path / "terminal", workers=1, memory_gb=1)


def test_terminal_evidence_rejects_missing_record_instead_of_silent_no_hit(tmp_path):
    preparation, candidates, rows = _terminal_fixture(tmp_path)
    candidate = rows[0]
    candidate["record_id"] = f"{candidate['reference']}/{candidate['partition']}/99999"
    pq.write_table(pa.Table.from_pylist([candidate], schema=precursor.TERMINAL_CANDIDATE_SCHEMA), candidates)
    with pytest.raises(ValueError, match="ordinal outside bound FASTA"):
        precursor.terminal_evidence(candidates, preparation, tmp_path / "terminal", workers=1, memory_gb=1)


@pytest.mark.parametrize("ordinal", ["00", "+1", "1e3", "\u0661", "9223372036854775808"])
def test_terminal_evidence_rejects_noncanonical_record_addresses(tmp_path, ordinal):
    preparation, candidates, rows = _terminal_fixture(tmp_path)
    candidate = next(row for row in rows if row["partitions"] == 1 and row["reference"] == "uniref100")
    candidate["record_id"] = f"uniref100/0/{ordinal}"
    pq.write_table(pa.Table.from_pylist([candidate], schema=precursor.TERMINAL_CANDIDATE_SCHEMA), candidates)
    with pytest.raises(ValueError, match="record identity or geometry"):
        precursor.terminal_evidence(candidates, preparation, tmp_path / "terminal", workers=1, memory_gb=1)


def test_terminal_evidence_deduplicates_records_across_small_batches(tmp_path, monkeypatch):
    preparation, candidates, rows = _terminal_fixture(tmp_path)
    monkeypatch.setattr(precursor, "_BATCH_SIZE", 2)
    pq.write_table(pa.Table.from_pylist([*rows, *rows], schema=precursor.TERMINAL_CANDIDATE_SCHEMA), candidates)
    path = precursor.terminal_evidence(candidates, preparation, tmp_path / "terminal", workers=1, memory_gb=1)
    assert pq.read_table(path).to_pylist() == [
        {"query_id": 10, "reference": "uniref100", "taxid": 22},
        {"query_id": 20, "reference": "human", "taxid": None},
        {"query_id": 20, "reference": "uniref100", "taxid": 44},
    ]


def test_terminal_evidence_rejects_conflicting_query_values(tmp_path):
    preparation, candidates, rows = _terminal_fixture(tmp_path)
    originals = [row for row in rows if row["query_id"] == 20 and row["partitions"] == 1]
    originals[0]["value"] = "MG"
    pq.write_table(pa.Table.from_pylist(originals, schema=precursor.TERMINAL_CANDIDATE_SCHEMA), candidates)
    with pytest.raises(ValueError, match="Conflicting terminal query identities"):
        precursor.terminal_evidence(candidates, preparation, tmp_path / "terminal", workers=1, memory_gb=1)
