from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pytest
import typer

from experiments.benchmark import instanovo_chunk


def _write_mgf(path: Path, spectra: int) -> None:
    blocks = [
        "\n".join(
            [
                "BEGIN IONS",
                f"TITLE=spectrum-{index}",
                "PEPMASS=500.2",
                "CHARGE=2+",
                "100.0 10.0",
                "END IONS",
                "",
            ]
        )
        for index in range(spectra)
    ]
    path.write_text("".join(blocks))


def _source_manifest(path: Path, mgf: Path, output: Path, model: str = "InstaNovo") -> None:
    path.write_text(f"{model}\tcell\t{mgf.stem}\t{mgf}\t{output}\ttest\t{mgf.stat().st_size}\n")


@pytest.fixture
def fake_runtime(monkeypatch):
    identities = {
        "InstaNovo": {"key": "instanovo-runtime", "value": {}},
        "InstaNovo+": {"key": "instanovoplus-runtime", "value": {}},
    }
    monkeypatch.setattr(instanovo_chunk, "_runtime_identities", lambda _path: identities)


def test_build_manifest_rejects_non_batch_aligned_chunks(tmp_path: Path):
    with pytest.raises(typer.BadParameter, match="must be divisible"):
        instanovo_chunk.build_manifest(
            tmp_path / "source.tsv",
            tmp_path / "chunks.tsv",
            tmp_path / "chunks",
            tmp_path / "knapsack",
            chunk_size=3,
            instanovo_batch_size=2,
            instanovoplus_batch_size=2,
        )


def test_build_manifest_indexes_and_extracts_exact_chunks(tmp_path: Path, fake_runtime):
    mgf = tmp_path / "species.mgf"
    _write_mgf(mgf, spectra=5)
    final_output = tmp_path / "predictions" / "species.csv"
    source_manifest = tmp_path / "source.tsv"
    chunk_manifest = tmp_path / "chunks.tsv"
    _source_manifest(source_manifest, mgf, final_output)

    instanovo_chunk.build_manifest(
        source_manifest,
        chunk_manifest,
        tmp_path / "chunk-output",
        tmp_path / "knapsack",
        chunk_size=4,
        instanovo_batch_size=2,
        instanovoplus_batch_size=2,
    )

    with chunk_manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [int(row["chunk_spectra"]) for row in rows] == [4, 1]
    assert {row["source_sha256"] for row in rows} == {rows[0]["source_sha256"]}
    assert [row["accelerator_profile"] for row in rows] == ["h100"] * 2
    assert [int(row["seed"]) for row in rows] == [101, 102]

    extracted = tmp_path / "extracted.mgf"
    instanovo_chunk.extract(chunk_manifest, 2, extracted)
    assert extracted.read_text().count("BEGIN IONS") == 1
    assert "TITLE=spectrum-4" in extracted.read_text()


def test_extract_counts_marker_split_across_copy_blocks(tmp_path: Path, fake_runtime):
    marker_offset = (1 << 20) - 5
    prefix = b"BEGIN IONS\n"
    suffix = b"END IONS\n"
    padding = b"X" * (marker_offset - len(prefix) - len(suffix) - 1)
    mgf = tmp_path / "species.mgf"
    mgf.write_bytes(prefix + padding + b"\n" + suffix + b"BEGIN IONS\nEND IONS\n")
    source_manifest = tmp_path / "source.tsv"
    chunk_manifest = tmp_path / "chunks.tsv"
    _source_manifest(source_manifest, mgf, tmp_path / "final.csv")
    instanovo_chunk.build_manifest(
        source_manifest,
        chunk_manifest,
        tmp_path / "chunk-output",
        tmp_path / "knapsack",
        chunk_size=2,
        instanovo_batch_size=1,
        instanovoplus_batch_size=1,
    )

    extracted = tmp_path / "extracted.mgf"
    instanovo_chunk.extract(chunk_manifest, 1, extracted)

    assert extracted.read_bytes().count(b"BEGIN IONS") == 2


def test_filter_manifest_selects_model_without_rescanning(tmp_path: Path, fake_runtime, monkeypatch):
    mgf = tmp_path / "species.mgf"
    _write_mgf(mgf, spectra=5)
    source_manifest = tmp_path / "source.tsv"
    source_manifest.write_text(
        f"InstaNovo\tcell\tspecies\t{mgf}\t{tmp_path / 'regular.csv'}\ttest\t1\n"
        f"InstaNovo+\tcell\tspecies\t{mgf}\t{tmp_path / 'plus.csv'}\ttest\t1\n"
    )
    combined_manifest = tmp_path / "combined.tsv"
    instanovo_chunk.build_manifest(
        source_manifest,
        combined_manifest,
        tmp_path / "chunks",
        tmp_path / "knapsack",
        chunk_size=4,
        instanovo_batch_size=2,
        instanovoplus_batch_size=2,
    )
    monkeypatch.setattr(instanovo_chunk, "_index_mgf", lambda *_args: pytest.fail("rescanned source MGF"))

    filtered_manifest = tmp_path / "plus.tsv"
    instanovo_chunk.filter_manifest(combined_manifest, "InstaNovo+", filtered_manifest)

    with filtered_manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(rows) == 2
    assert {row["model"] for row in rows} == {"InstaNovo+"}
    assert filtered_manifest.with_suffix(".tsv.metadata.json").is_file()


def test_instanovoplus_final_chunk_is_padded_and_trimmed(tmp_path: Path, fake_runtime):
    mgf = tmp_path / "species.mgf"
    _write_mgf(mgf, spectra=5)
    source_manifest = tmp_path / "source.tsv"
    chunk_manifest = tmp_path / "chunks.tsv"
    _source_manifest(source_manifest, mgf, tmp_path / "final.csv", model="InstaNovo+")
    instanovo_chunk.build_manifest(
        source_manifest,
        chunk_manifest,
        tmp_path / "chunk-output",
        tmp_path / "knapsack",
        chunk_size=4,
        instanovo_batch_size=2,
        instanovoplus_batch_size=2,
    )

    with chunk_manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [int(row["padding_spectra"]) for row in rows] == [0, 1]
    assert [row["accelerator_profile"] for row in rows] == ["h100"] * 2
    assert [int(row["seed"]) for row in rows] == [101, 102]

    extracted = tmp_path / "padded.mgf"
    instanovo_chunk.extract(chunk_manifest, 2, extracted)
    assert extracted.read_text().count("BEGIN IONS") == 2
    assert extracted.read_text().count("TITLE=spectrum-4") == 2

    local_output = tmp_path / "padded.csv"
    pd.DataFrame({"predictions": ["AA", "duplicate"]}).to_csv(local_output, index=False)
    instanovo_chunk.publish_output(chunk_manifest, 2, local_output)
    published = pd.read_csv(rows[1]["chunk_output"])
    assert published["predictions"].tolist() == ["AA"]
    instanovo_chunk.validate_output(chunk_manifest, 2)


def test_publish_and_finalize_restore_whole_file_identifiers(tmp_path: Path, fake_runtime):
    mgf = tmp_path / "species.mgf"
    _write_mgf(mgf, spectra=4)
    final_output = tmp_path / "predictions" / "species.csv"
    source_manifest = tmp_path / "source.tsv"
    chunk_manifest = tmp_path / "chunks.tsv"
    _source_manifest(source_manifest, mgf, final_output)
    instanovo_chunk.build_manifest(
        source_manifest,
        chunk_manifest,
        tmp_path / "chunk-output",
        tmp_path / "knapsack",
        chunk_size=2,
        instanovo_batch_size=2,
        instanovoplus_batch_size=2,
    )

    columns = ["experiment_name", "prediction_id", "spectrum_id", "scan_number", "group", "predictions", "log_probs"]
    for task_id, predictions in enumerate((("AA", "BB"), ("CC", "DD")), start=1):
        local_output = tmp_path / f"local-{task_id}.csv"
        pd.DataFrame(
            [
                [
                    f"species.chunk_{task_id}",
                    index,
                    f"species.chunk_{task_id}:{index}",
                    index,
                    "no_group",
                    peptide,
                    -index,
                ]
                for index, peptide in enumerate(predictions)
            ],
            columns=columns,
        ).to_csv(local_output, index=False)
        instanovo_chunk.publish_output(chunk_manifest, task_id, local_output)
        instanovo_chunk.validate_output(chunk_manifest, task_id)

    instanovo_chunk.finalize(chunk_manifest)
    result = pd.read_csv(final_output)
    assert result["experiment_name"].tolist() == ["species"] * 4
    assert result["prediction_id"].tolist() == [0, 1, 2, 3]
    assert result["spectrum_id"].tolist() == [f"species:{index}" for index in range(4)]
    assert result["scan_number"].tolist() == [0, 1, 2, 3]
    assert result["predictions"].tolist() == ["AA", "BB", "CC", "DD"]
    assert final_output.with_suffix(".csv.manifest.json").is_file()

    before = final_output.read_bytes()
    instanovo_chunk.finalize(chunk_manifest)
    assert final_output.read_bytes() == before
