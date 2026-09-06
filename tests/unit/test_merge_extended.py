import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from alphanovo.cli.extend_fasta import read_fasta_records
from alphanovo.cli.merge_extended import MERGED_FASTA_NAME, MERGED_MANIFEST_NAME, app, merge_extended, parse_track

CANONICAL_ID = "sp|P1|CANON_HUMAN"
NUORF_ID = "ENST0001.1|nuORF"
SHARED = "WHYRTIDVSAK"
MASS_N = "STKDEFGHNVR"
MASS_GG = "STKDEFGHGGVR"
ONLY_B10W = "FGHRTWMDYSPK"
NUORF_PREDICTED = "NQWDIFHYTKV"
NUORF_REFERENCE = "NQWDLFHYTKV"
NUORF_BAG = "NQWD[IF]HYTKV"


def write_fasta(path: Path, records: list[tuple[str, str]]) -> None:
    path.write_text("".join(f">{header}\n{sequence}\n" for header, sequence in records), encoding="utf-8")


def entry(
    sequence: str,
    score: float,
    n_spectra: int,
    samples: list[str],
    *,
    predicted: str | None = None,
    beam_rank: int = 0,
    layer: str | None = None,
    proteins: list[str] | None = None,
    matched: str | None = None,
    bag: str | None = None,
) -> dict:
    return {
        "class": "novel" if layer is None else "noncanonical",
        "sequence": sequence,
        "predicted_sequence": predicted or sequence,
        "matched_protein": matched,
        "best_score": score,
        "best_beam_rank": beam_rank,
        "n_spectra": n_spectra,
        "samples": samples,
        "noncanonical_layer": layer,
        "noncanonical_proteins": proteins or [],
        "bag_pattern": bag,
        "n_bagged_spectra": int(bag is not None),
    }


@pytest.fixture
def reference_fasta(tmp_path: Path) -> Path:
    path = tmp_path / "reference.fasta"
    write_fasta(
        path,
        [
            (f"{CANONICAL_ID} Canonical protein", "MSTEDGKAWVREFSKPEPTIDEKAAQRGNVTFSTKDHGFENVRDS"),
            (f"{NUORF_ID} Nuorf translation", f"GRR{NUORF_REFERENCE}MPSESAQE"),
        ],
    )
    return path


@pytest.fixture
def contaminant_fasta(tmp_path: Path) -> Path:
    path = tmp_path / "contaminants.fasta"
    write_fasta(
        path,
        [
            ("sp|cRAP001|P00330|ADH1_YEAST Alcohol dehydrogenase 1", "MSIPETQKGVIFYESHGKLEYKDIPVPKPK"),
            (f"{CANONICAL_ID} Duplicate of a reference record", "MSTEDGKAWVREFSK"),
        ],
    )
    return path


@pytest.fixture
def track_manifests(tmp_path: Path) -> dict[str, Path]:
    manifests = {
        "old": {
            "alphanovo_1": entry(SHARED, 0.95, 3, ["C7", "C8"]),
            "alphanovo_2": entry(MASS_N, 0.93, 1, ["C9"]),
            "alphanovo_3": entry(MASS_GG, 0.91, 2, ["C9"]),
            "alphanovo_4": entry(NUORF_PREDICTED, 0.92, 1, ["C10"]),
        },
        "jgw": {
            "alphanovo_1": entry(SHARED, 0.97, 2, ["C7", "D1"]),
            "alphanovo_nc_1": entry(
                NUORF_REFERENCE,
                0.94,
                1,
                ["C8"],
                predicted=NUORF_PREDICTED,
                layer="exact",
                proteins=[NUORF_ID],
                matched=NUORF_ID,
                bag=NUORF_BAG,
            ),
        },
        "b10w": {
            "alphanovo_1": entry(MASS_N, 0.96, 1, ["D2"], beam_rank=2),
            "alphanovo_2": entry(ONLY_B10W, 0.90, 1, ["D2"]),
        },
    }
    paths = {}
    for label, manifest in manifests.items():
        track_dir = tmp_path / "tracks" / label
        track_dir.mkdir(parents=True)
        paths[label] = track_dir / "extended.extend_manifest.json"
        paths[label].write_text(json.dumps(manifest), encoding="utf-8")
    return paths


@pytest.fixture
def run_merge(tmp_path: Path, reference_fasta: Path, contaminant_fasta: Path, track_manifests: dict[str, Path]):
    def _run(name: str = "merged", labels: tuple[str, ...] = ("old", "jgw", "b10w")):
        output_dir = tmp_path / name
        classes = merge_extended(
            {label: track_manifests[label] for label in labels},
            reference_fasta,
            output_dir,
            contaminant_paths=[contaminant_fasta],
        )
        records = read_fasta_records(output_dir / MERGED_FASTA_NAME)
        manifest = json.loads((output_dir / MERGED_MANIFEST_NAME).read_text(encoding="utf-8"))
        return classes, records, manifest

    return _run


def appended(records: list[tuple[str, str]]) -> list[tuple[str, str]]:
    return [(header, sequence) for header, sequence in records if header.startswith("a|alphanovo_")]


def test_identical_sequences_across_tracks_merge_with_models(run_merge):
    _, records, manifest = run_merge()

    shared = manifest["groups"]["alphanovo_novel_g3"]
    assert shared["sequence"] == SHARED
    assert shared["models"] == ["jgw", "old"]
    assert shared["per_track"]["old"]["score"] == 0.95
    assert shared["per_track"]["jgw"]["score"] == 0.97
    assert ("a|alphanovo_novel_g3|alphanovo_novel_g3 models=jgw,old samples=C7,C8,D1", SHARED) in appended(records)


def test_mass_equivalent_spellings_merge_and_aggregate_per_track(run_merge):
    _, _, manifest = run_merge()

    merged = manifest["groups"]["alphanovo_novel_g2"]
    assert merged["sequence"] == MASS_N
    assert merged["models"] == ["b10w", "old"]
    assert merged["per_track"]["old"] == {
        "score": 0.93,
        "best_beam_rank": 0,
        "n_spectra": 3,
        "samples": ["C9"],
        "members": [
            {
                "accession": "alphanovo_3",
                "sequence": MASS_GG,
                "predicted_sequence": MASS_GG,
                "bag_pattern": None,
                "n_spectra": 2,
                "n_bagged_spectra": 0,
            },
            {
                "accession": "alphanovo_2",
                "sequence": MASS_N,
                "predicted_sequence": MASS_N,
                "bag_pattern": None,
                "n_spectra": 1,
                "n_bagged_spectra": 0,
            },
        ],
    }
    assert merged["per_track"]["b10w"]["best_beam_rank"] == 2
    assert merged["per_track"]["b10w"]["n_spectra"] == 1


def test_noncanonical_member_makes_class_noncanonical_with_reference_spelling(run_merge):
    classes, records, manifest = run_merge()

    noncanonical = manifest["groups"]["alphanovo_nc_g1"]
    assert noncanonical["class"] == "noncanonical"
    assert noncanonical["sequence"] == NUORF_REFERENCE
    assert noncanonical["models"] == ["jgw", "old"]
    assert noncanonical["matched_protein"] == NUORF_ID
    assert noncanonical["noncanonical_layer"] == "exact"
    assert noncanonical["noncanonical_proteins"] == [NUORF_ID]
    assert noncanonical["per_track"]["old"]["members"][0]["sequence"] == NUORF_PREDICTED
    jgw_member = noncanonical["per_track"]["jgw"]["members"][0]
    assert (jgw_member["bag_pattern"], jgw_member["n_spectra"], jgw_member["n_bagged_spectra"]) == (NUORF_BAG, 1, 1)
    assert appended(records)[-1] == (
        f"a|alphanovo_nc_g1|alphanovo_nc_g1 models=jgw,old samples=C8,C10 noncanonical=exact:{NUORF_ID}",
        NUORF_REFERENCE,
    )
    assert [merged.entry.entry_class for merged in classes] == ["novel", "novel", "novel", "noncanonical"]


def test_contaminants_are_deduplicated_against_the_reference(run_merge):
    _, records, _ = run_merge()

    assert [header.split()[0] for header, _ in records[:3]] == [CANONICAL_ID, NUORF_ID, "sp|cRAP001|P00330|ADH1_YEAST"]
    assert len(records) == 3 + 4


def test_accession_numbering_is_deterministic(run_merge, tmp_path: Path):
    _, records_a, manifest_a = run_merge("first")
    _, records_b, manifest_b = run_merge("second")

    assert records_a == records_b
    assert manifest_a == manifest_b
    assert (tmp_path / "first" / MERGED_FASTA_NAME).read_bytes() == (
        tmp_path / "second" / MERGED_FASTA_NAME
    ).read_bytes()
    assert [(header.split()[0], sequence) for header, sequence in appended(records_a)] == [
        ("a|alphanovo_novel_g1|alphanovo_novel_g1", ONLY_B10W),
        ("a|alphanovo_novel_g2|alphanovo_novel_g2", MASS_N),
        ("a|alphanovo_novel_g3|alphanovo_novel_g3", SHARED),
        ("a|alphanovo_nc_g1|alphanovo_nc_g1", NUORF_REFERENCE),
    ]


def test_manifest_lists_tracks_in_command_order(run_merge):
    _, _, manifest = run_merge(labels=("b10w", "old"))

    assert manifest["tracks"] == ["b10w", "old"]
    assert [(accession, merged["sequence"]) for accession, merged in manifest["groups"].items()] == [
        ("alphanovo_novel_g1", ONLY_B10W),
        ("alphanovo_novel_g2", NUORF_PREDICTED),
        ("alphanovo_novel_g3", MASS_N),
        ("alphanovo_novel_g4", SHARED),
    ]
    assert manifest["groups"]["alphanovo_novel_g3"]["models"] == ["b10w", "old"]


def test_merge_requires_two_tracks(reference_fasta: Path, track_manifests: dict[str, Path], tmp_path: Path):
    with pytest.raises(ValueError, match="two tracks"):
        merge_extended({"old": track_manifests["old"]}, reference_fasta, tmp_path / "single")


def test_parse_track_rejects_missing_label():
    with pytest.raises(ValueError, match="LABEL=PATH"):
        parse_track("/runs/old/extended.extend_manifest.json")


def test_cli_writes_merged_fasta_and_manifest(
    tmp_path: Path, reference_fasta: Path, contaminant_fasta: Path, track_manifests: dict[str, Path]
):
    output_dir = tmp_path / "cli"

    result = CliRunner().invoke(
        app,
        [
            *("--track", f"old={track_manifests['old']}"),
            *("--track", f"jgw={track_manifests['jgw']}"),
            *("--reference", str(reference_fasta)),
            *("--contaminants", str(contaminant_fasta)),
            *("--output-dir", str(output_dir)),
            *("--prefix", "novel"),
        ],
    )

    assert result.exit_code == 0, result.output
    manifest = json.loads((output_dir / MERGED_MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["tracks"] == ["old", "jgw"]
    assert manifest["groups"].keys() == {"novel_novel_g1", "novel_novel_g2", "novel_nc_g1"}
    assert "Groups: total=3 | novel=2 | noncanonical=1" in result.output
    assert "Groups shared by 1 track(s): 1" in result.output
    assert "Groups shared by 2 track(s): 2" in result.output


def test_cli_rejects_duplicate_labels(tmp_path: Path, reference_fasta: Path, track_manifests: dict[str, Path]):
    result = CliRunner().invoke(
        app,
        [
            *("--track", f"old={track_manifests['old']}"),
            *("--track", f"old={track_manifests['jgw']}"),
            *("--reference", str(reference_fasta)),
            *("--output-dir", str(tmp_path / "dup")),
        ],
    )

    assert result.exit_code == 1
    assert "repeated: old" in result.output
