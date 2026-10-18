import csv
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Features
from pyarrow import ipc
from typer.testing import CliRunner

from experiments.benchmark.acquisition_backfill import SourceMzKind, _source_mz_values, app, backfill_tree


@pytest.fixture
def reference_pair(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    table = pa.table(
        {
            "metadata_project_name": ["project", "project"],
            "metadata_partition_name": ["partition", "partition"],
            "metadata_raw_name": ["Run+Literal", "Run+Literal"],
            "spec_idx": [900, 800],
            "source_spec_idx": [21, 11],
            "rt": [20.0, 10.0],
            "precursor_mz_observed": [600.25, 500.125],
            "precursor_mz": [999.0, 888.0],
            "charge": [2, 2],
            "sequence": ["PEPTIDE", "QPEPTIDE"],
            "mods": ["", "Gln->pyro-Glu@Q^Any_N-term"],
            "mod_sites": ["", "1"],
            "mzs": [[200.0, 300.0], [150.0]],
            "intensities": [[10.0, 20.0], [30.0]],
        }
    )
    shard = source / "data-00000.arrow"
    features = Features.from_arrow_schema(table.schema).to_dict()
    table = table.replace_schema_metadata({b"huggingface": json.dumps({"info": {"features": features}}).encode()})
    _write_arrow(shard, table)
    (source / "dataset_info.json").write_text(
        json.dumps({"features": features, "splits": {"test": {"num_examples": 2}}})
    )
    (source / "dataset_dict.json").write_text('{"splits": ["test"]}')
    metadata = tmp_path / "acquisition.parquet"
    pq.write_table(
        pa.table(
            {
                "spec_idx": [10, 20],
                "rt": [10.0, 20.0],
                "precursor_mz_observed": [500.125, 600.25],
                "charge_observed": [3, 4],
                "isolation_center": [501.0, 601.0],
            }
        ),
        metadata,
    )
    manifest = tmp_path / "acquisitions.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "metadata_project_name",
                "metadata_partition_name",
                "metadata_raw_name",
                "acquisition_metadata",
                "source_mz_kind",
            ]
        )
        writer.writerow(["project", "partition", "Run+Literal", metadata.name, SourceMzKind.MONOISOTOPIC])
    return source, shard, table, manifest, metadata


@pytest.fixture
def converter_acquisition():
    return pa.table(
        {
            "precursor_mz_observed": [499.75],
            "isolation_center": [500.0],
            "isolation_window_lower_offset": [0.6],
            "isolation_window_upper_offset": [0.6],
        }
    )


def _write_arrow(path, table):
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def _read_arrow(path):
    with path.open("rb") as handle:
        return ipc.open_stream(handle).read_all()


def test_backfill_uses_raw_charge_preserving_reference_rows_and_original_bytes(reference_pair, tmp_path):
    source, shard, table, manifest, metadata = reference_pair
    source_bytes = shard.read_bytes()
    metadata_bytes = metadata.read_bytes()
    output = tmp_path / "observed"

    backfill_tree(
        source,
        manifest,
        output,
        scan_column="source_spec_idx",
        scan_offset=-1,
    )

    restored = _read_arrow(output / shard.name)
    assert restored.column("charge_observed").to_pylist() == [4, 3]
    assert restored.column("acquisition_spec_idx").to_pylist() == [20, 10]
    assert restored.column("charge").to_pylist() == [2, 2]
    for name in table.column_names:
        assert restored.column(name).equals(table.column(name)), name
    assert restored.column("spec_idx").to_pylist() == [900, 800]
    assert shard.read_bytes() == source_bytes
    assert metadata.read_bytes() == metadata_bytes
    source_info = json.loads((source / "dataset_info.json").read_text())
    output_info = json.loads((output / "dataset_info.json").read_text())
    assert output_info["splits"] == source_info["splits"]
    assert output_info["features"]["charge_observed"] == {"dtype": "int64", "_type": "Value"}
    embedded = json.loads(restored.schema.metadata[b"huggingface"])
    assert embedded["info"]["features"] == output_info["features"]
    assert Features.from_arrow_schema(restored.schema)["charge_observed"].dtype == "int64"
    assert (output / "dataset_dict.json").read_bytes() == (source / "dataset_dict.json").read_bytes()


def test_reference_relabelling_and_theoretical_mass_cannot_affect_acquisition_result(reference_pair, tmp_path):
    source, shard, table, manifest, _metadata = reference_pair
    first = tmp_path / "first"
    backfill_tree(source, manifest, first, scan_column="source_spec_idx", scan_offset=-1)
    replacement = table.set_column(table.column_names.index("sequence"), "sequence", pa.array(["UNKNOWN", "A" * 200]))
    replacement = replacement.set_column(
        replacement.column_names.index("precursor_mz"), "precursor_mz", pa.array([1.0, 2.0])
    )
    replacement = replacement.set_column(replacement.column_names.index("charge"), "charge", pa.array([9, 8]))
    _write_arrow(shard, replacement)
    second = tmp_path / "second"
    backfill_tree(
        source,
        manifest,
        second,
        scan_column="source_spec_idx",
        scan_offset=-1,
    )

    original_result = _read_arrow(first / shard.name)
    relabelled_result = _read_arrow(second / shard.name)
    for name in ("precursor_mz_observed", "charge_observed"):
        assert original_result.column(name).equals(relabelled_result.column(name))
    assert relabelled_result.column("sequence").to_pylist() == ["UNKNOWN", "A" * 200]
    assert relabelled_result.column("charge").to_pylist() == [9, 8]


def test_declared_isolation_center_validates_old_convention_but_outputs_raw_monoisotopic_mz(reference_pair, tmp_path):
    source, shard, table, manifest, _metadata = reference_pair
    table = table.set_column(
        table.column_names.index("precursor_mz_observed"), "precursor_mz_observed", pa.array([601.0, 501.0])
    )
    _write_arrow(shard, table)
    with pytest.raises(ValueError, match="differs from the acquisition"):
        backfill_tree(
            source,
            manifest,
            tmp_path / "wrong-convention",
            scan_column="source_spec_idx",
            scan_offset=-1,
        )
    manifest.write_text(manifest.read_text().replace("monoisotopic", "isolation-center"))
    output = tmp_path / "explicit-convention"
    backfill_tree(
        source,
        manifest,
        output,
        scan_column="source_spec_idx",
        scan_offset=-1,
    )
    result = _read_arrow(output / shard.name)
    assert result.column("precursor_mz_observed").to_pylist() == [600.25, 500.125]
    assert result.column("charge_observed").to_pylist() == [4, 3]


def test_mixed_source_mz_conventions_are_required_per_acquisition(reference_pair, tmp_path):
    source, shard, table, manifest, metadata = reference_pair
    table = table.set_column(
        table.column_names.index("metadata_raw_name"), "metadata_raw_name", pa.array(["RunCenter", "Run+Literal"])
    )
    table = table.set_column(
        table.column_names.index("precursor_mz_observed"), "precursor_mz_observed", pa.array([601.0, 500.125])
    )
    _write_arrow(shard, table)
    center_metadata = tmp_path / "center.parquet"
    pq.write_table(pq.read_table(metadata).slice(1), center_metadata)
    with manifest.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        mono = next(reader)
    center = {
        **mono,
        "metadata_raw_name": "RunCenter",
        "acquisition_metadata": center_metadata.name,
        "source_mz_kind": "isolation-center",
    }
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([mono, center])
    output = tmp_path / "mixed"

    backfill_tree(source, manifest, output, scan_column="source_spec_idx", scan_offset=-1)

    result = _read_arrow(output / shard.name)
    assert result.column("precursor_mz_observed").to_pylist() == [600.25, 500.125]
    assert result.column("charge_observed").to_pylist() == [4, 3]
    for name in table.column_names:
        if name != "precursor_mz_observed":
            assert result.column(name).equals(table.column(name)), name
    manifest.write_text(manifest.read_text().replace("isolation-center", "monoisotopic"))
    refused = tmp_path / "wrong-mixed"
    with pytest.raises(ValueError, match="differs from the acquisition"):
        backfill_tree(source, manifest, refused, scan_column="source_spec_idx", scan_offset=-1)
    assert not refused.exists()


def test_converter_convention_validates_mixed_old_values_without_changing_acquired_inputs(reference_pair, tmp_path):
    source, shard, table, manifest, metadata = reference_pair
    table = table.set_column(
        table.column_names.index("precursor_mz_observed"), "precursor_mz_observed", pa.array([600.25, 501.0])
    )
    _write_arrow(shard, table)
    raw = pq.read_table(metadata)
    raw = raw.set_column(
        raw.column_names.index("precursor_mz_observed"), "precursor_mz_observed", pa.array([501.00005, 600.25])
    )
    for name in ("isolation_window_lower_offset", "isolation_window_upper_offset"):
        raw = raw.append_column(name, pa.array([0.6, 0.6]))
    pq.write_table(raw, metadata)
    manifest.write_text(manifest.read_text().replace("monoisotopic", "thermorawfileparser-2.0"))
    output = tmp_path / "converter"

    backfill_tree(source, manifest, output, scan_column="source_spec_idx", scan_offset=-1)

    result = _read_arrow(output / shard.name)
    assert result.column("precursor_mz_observed").to_pylist() == [600.25, 501.00005]
    assert result.column("charge_observed").to_pylist() == [4, 3]
    assert result.column("charge").equals(table.column("charge"))
    assert result.column("sequence").equals(table.column("sequence"))
    wrong = table.set_column(
        table.column_names.index("precursor_mz_observed"), "precursor_mz_observed", pa.array([601.0, 501.0])
    )
    _write_arrow(shard, wrong)
    refused = tmp_path / "wrong-converter"
    with pytest.raises(ValueError, match="observed precursor m/z differs"):
        backfill_tree(source, manifest, refused, scan_column="source_spec_idx", scan_offset=-1)
    assert not refused.exists()


@pytest.mark.parametrize(
    ("mono", "half_width", "expected"),
    [
        (500.00005, 0.6, 500.0),
        (499.75, 0.6, 499.75),
        (497.0, 0.6, 497.0),
        (496.9999, 0.6, 500.0),
        (502.5, 0.6, 502.5),
        (502.5001, 0.6, 500.0),
        (497.0, 2.0, 497.0),
        (497.0, 2.001, 500.0),
        (497.0, 3.0, 497.0),
        (496.9999, 3.0, 500.0),
        (503.0, 3.0, 503.0),
        (503.0001, 3.0, 500.0),
        (0.0, 0.6, 500.0),
    ],
)
def test_converter_selected_ion_rule_preserves_upstream_boundary_semantics(mono, half_width, expected):
    raw = pa.table(
        {
            "precursor_mz_observed": [mono],
            "isolation_center": [500.0],
            "isolation_window_lower_offset": [half_width],
            "isolation_window_upper_offset": [half_width],
        }
    )
    result = _source_mz_values(raw, SourceMzKind.THERMO_RAW_FILE_PARSER_2, identity=("fixture",))
    assert result.to_pylist() == [expected]


@pytest.mark.parametrize(
    ("kind", "missing"),
    [
        (SourceMzKind.MONOISOTOPIC, "precursor_mz_observed"),
        (SourceMzKind.ISOLATION_CENTER, "isolation_center"),
        (SourceMzKind.THERMO_RAW_FILE_PARSER_2, "isolation_window_upper_offset"),
    ],
)
def test_declared_source_mz_requires_its_acquisition_fields(converter_acquisition, kind, missing):
    with pytest.raises(ValueError, match=f"lacks declared {kind} source m/z"):
        _source_mz_values(converter_acquisition.drop([missing]), kind, identity=("fixture",))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("precursor_mz_observed", float("nan")),
        ("isolation_center", float("inf")),
        ("isolation_window_lower_offset", float("nan")),
        ("isolation_window_upper_offset", -2.0),
    ],
)
def test_converter_selected_ion_rule_rejects_invalid_acquisition_values(converter_acquisition, field, value):
    raw = converter_acquisition.set_column(converter_acquisition.column_names.index(field), field, pa.array([value]))
    with pytest.raises(ValueError, match="invalid acquisition metadata for declared thermorawfileparser-2.0"):
        _source_mz_values(raw, SourceMzKind.THERMO_RAW_FILE_PARSER_2, identity=("fixture",))


@pytest.mark.parametrize("declaration", [None, "", "monoisotope", "MONOISOTOPIC"])
def test_missing_or_invalid_manifest_mz_convention_refuses_publication(reference_pair, tmp_path, declaration):
    source, _shard, _table, manifest, _metadata = reference_pair
    with manifest.open(newline="") as handle:
        reader = csv.DictReader(handle)
        row = next(reader)
    if declaration is None:
        del row["source_mz_kind"]
    else:
        row["source_mz_kind"] = declaration
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    output = tmp_path / "undeclared"
    with pytest.raises(ValueError):
        backfill_tree(source, manifest, output, scan_column="source_spec_idx", scan_offset=-1)
    assert not output.exists()
    assert not (tmp_path / ".undeclared.staging").exists()


def test_existing_mz_parity_accepts_only_float32_roundoff(reference_pair, tmp_path):
    source, shard, table, manifest, metadata = reference_pair
    raw = pq.read_table(metadata)
    raw = raw.set_column(
        raw.column_names.index("precursor_mz_observed"),
        "precursor_mz_observed",
        pa.array([500.125000001, 600.250000001]),
    )
    pq.write_table(raw, metadata)
    observed = table.column("precursor_mz_observed").cast(pa.float32())
    table = table.set_column(table.column_names.index("precursor_mz_observed"), "precursor_mz_observed", observed)
    _write_arrow(shard, table)
    output = tmp_path / "roundoff"
    backfill_tree(
        source,
        manifest,
        output,
        scan_column="source_spec_idx",
        scan_offset=-1,
    )
    result = _read_arrow(output / shard.name)
    assert result.column("precursor_mz_observed").type == pa.float64()
    assert result.column("precursor_mz_observed").to_pylist() == [600.250000001, 500.125000001]


@pytest.mark.parametrize(("scan_column", "scan_offset"), [("spec_idx", -1), ("source_spec_idx", 0)])
def test_wrong_scan_convention_refuses_partial_coverage(reference_pair, tmp_path, scan_column, scan_offset):
    source, _shard, _table, manifest, _metadata = reference_pair
    output = tmp_path / "wrong"
    with pytest.raises(ValueError, match="does not cover every source spectrum"):
        backfill_tree(
            source,
            manifest,
            output,
            scan_column=scan_column,
            scan_offset=scan_offset,
        )
    assert not output.exists()
    assert not (tmp_path / ".wrong.staging").exists()


@pytest.mark.parametrize("field", ["rt", "precursor_mz_observed"])
def test_scan_match_requires_existing_rt_and_mz_parity(reference_pair, tmp_path, field):
    source, _shard, _table, manifest, metadata = reference_pair
    raw = pq.read_table(metadata)
    raw = raw.set_column(raw.column_names.index(field), field, pa.array([123.0, 456.0]))
    pq.write_table(raw, metadata)
    output = tmp_path / "wrong"
    with pytest.raises(ValueError, match="differs from the acquisition"):
        backfill_tree(
            source,
            manifest,
            output,
            scan_column="source_spec_idx",
            scan_offset=-1,
        )
    assert not output.exists()


def test_wrong_offset_that_hits_real_scans_still_fails_retention_time_identity(reference_pair, tmp_path):
    source, _shard, _table, manifest, metadata = reference_pair
    raw = pq.read_table(metadata)
    wrong_scans = pa.table(
        {
            "spec_idx": [11, 21],
            "rt": [11.0, 21.0],
            "precursor_mz_observed": [500.125, 600.25],
            "charge_observed": [3, 4],
            "isolation_center": [501.0, 601.0],
        }
    )
    pq.write_table(pa.concat_tables([raw, wrong_scans]), metadata)
    output = tmp_path / "wrong-offset"
    with pytest.raises(ValueError, match="rt differs from the acquisition"):
        backfill_tree(
            source,
            manifest,
            output,
            scan_column="source_spec_idx",
            scan_offset=0,
        )
    assert not output.exists()


def test_unsorted_acquisition_metadata_keeps_source_spectrum_order(reference_pair, tmp_path):
    source, shard, table, manifest, metadata = reference_pair
    raw = pq.read_table(metadata).take(pa.array([1, 0]))
    raw = raw.append_column("sequence", pa.array(["UNRELATED", "LABELS"]))
    pq.write_table(raw, metadata)
    output = tmp_path / "unsorted"

    backfill_tree(source, manifest, output, scan_column="source_spec_idx", scan_offset=-1)

    result = _read_arrow(output / shard.name)
    assert result.column("precursor_mz_observed").to_pylist() == [600.25, 500.125]
    assert result.column("charge_observed").to_pylist() == [4, 3]
    assert result.column("sequence").equals(table.column("sequence"))
    assert result.column("source_spec_idx").equals(table.column("source_spec_idx"))


@pytest.mark.parametrize("indices", [pa.array([10, None], type=pa.int64()), pa.array([10.0, 20.0])])
def test_acquisition_indices_must_be_non_null_integers(reference_pair, tmp_path, indices):
    source, _shard, _table, manifest, metadata = reference_pair
    raw = pq.read_table(metadata)
    pq.write_table(raw.set_column(raw.column_names.index("spec_idx"), "spec_idx", indices), metadata)
    output = tmp_path / "invalid-indices"

    with pytest.raises(ValueError, match="acquisition spectrum indices must be non-null integers"):
        backfill_tree(source, manifest, output, scan_column="source_spec_idx", scan_offset=-1)

    assert not output.exists()


@pytest.mark.parametrize("missing", ["spec_idx", "rt", "precursor_mz_observed", "charge_observed"])
def test_missing_acquisition_fields_report_schema_error_before_join(reference_pair, tmp_path, missing):
    source, _shard, _table, manifest, metadata = reference_pair
    pq.write_table(pq.read_table(metadata).drop([missing]), metadata)
    output = tmp_path / "missing-field"

    with pytest.raises(ValueError, match=f"missing acquisition metadata columns.*{missing}"):
        backfill_tree(source, manifest, output, scan_column="source_spec_idx", scan_offset=-1)

    assert not output.exists()


@pytest.mark.parametrize("raw_indices", [[10], [10, 10]])
def test_missing_or_duplicate_acquisition_indices_refuse_output(reference_pair, tmp_path, raw_indices):
    source, _shard, _table, manifest, metadata = reference_pair
    raw = pq.read_table(metadata).take(pa.array([0] * len(raw_indices)))
    pq.write_table(raw, metadata)
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="does not cover|duplicate acquisition"):
        backfill_tree(
            source,
            manifest,
            output,
            scan_column="source_spec_idx",
            scan_offset=-1,
        )
    assert not output.exists()
    assert not (tmp_path / ".invalid.staging").exists()


@pytest.mark.parametrize("unknown_charge", [0, None])
def test_unknown_raw_charge_is_preserved_without_search_substitution(reference_pair, tmp_path, unknown_charge):
    source, shard, _table, manifest, metadata = reference_pair
    raw = pq.read_table(metadata)
    raw = raw.set_column(
        raw.column_names.index("charge_observed"), "charge_observed", pa.array([unknown_charge, 4], type=pa.int64())
    )
    pq.write_table(raw, metadata)
    output = tmp_path / "unknown"
    backfill_tree(
        source,
        manifest,
        output,
        scan_column="source_spec_idx",
        scan_offset=-1,
    )
    result = _read_arrow(output / shard.name)
    assert result.column("charge_observed").to_pylist() == [4, unknown_charge]
    assert result.column("charge").to_pylist() == [2, 2]


def test_manifest_identity_must_match_literal_source_key(reference_pair, tmp_path):
    source, _shard, _table, manifest, _metadata = reference_pair
    manifest.write_text(manifest.read_text().replace("Run+Literal", "runliteral"))
    with pytest.raises(ValueError, match="literal identity"):
        backfill_tree(
            source,
            manifest,
            tmp_path / "wrong",
            scan_column="source_spec_idx",
            scan_offset=-1,
        )


def test_existing_staging_tree_is_never_removed(reference_pair, tmp_path):
    source, _shard, _table, manifest, _metadata = reference_pair
    output = tmp_path / "publication"
    staging = tmp_path / ".publication.staging"
    staging.mkdir()
    sentinel = staging / "previous-worker"
    sentinel.write_text("owned elsewhere")
    with pytest.raises(FileExistsError, match="already exists"):
        backfill_tree(
            source,
            manifest,
            output,
            scan_column="source_spec_idx",
            scan_offset=-1,
        )
    assert sentinel.read_text() == "owned elsewhere"
    assert not output.exists()


def test_existing_destination_and_source_subdirectories_are_rejected(reference_pair, tmp_path):
    source, _shard, _table, manifest, _metadata = reference_pair
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("existing publication")
    with pytest.raises(FileExistsError, match="already exists"):
        backfill_tree(
            source,
            manifest,
            output,
            scan_column="source_spec_idx",
            scan_offset=-1,
        )
    assert sentinel.read_text() == "existing publication"
    with pytest.raises(ValueError, match="outside the source tree"):
        backfill_tree(
            source,
            manifest,
            source / "output",
            scan_column="source_spec_idx",
            scan_offset=-1,
        )


def test_backfill_cli_requires_explicit_scan_convention_and_manifest_mz_kinds(reference_pair, tmp_path):
    source, _shard, _table, manifest, _metadata = reference_pair
    argv = [str(source), str(manifest), str(tmp_path / "cli")]
    runner = CliRunner()
    assert runner.invoke(app, argv).exit_code != 0
    scan_argv = [*argv, "--scan-column", "source_spec_idx", "--scan-offset", "-1"]
    assert runner.invoke(app, [*scan_argv, "--source-mz-kind", "monoisotopic"]).exit_code != 0
    result = runner.invoke(app, scan_argv)
    assert result.exit_code == 0, result.output
