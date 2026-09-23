"""Tests for fail-closed metaproteomics merge, fold, and summary provenance."""

import gzip
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import pytest

from experiments.metaproteomics_explorations import anchor_bag_map, cli


def _match_table() -> pd.DataFrame:
    """Two peptides: one already exact-matched microbially, one matched by nothing."""
    return pd.DataFrame(
        {
            "sample": ["run_a", "run_a"],
            "peptide": ["PEPTIDEK", "ALALALALK"],
            "pattern": ["PEPTIDEK", "A[LA]ALALALK"],
            "norm": ["PEPTIDEK", "AIAIAIAIK"],
            "searchable": [True, True],
            "exact_microbial": [True, False],
            "exact_human": [False, False],
            "exact_contaminant": [False, False],
            "microbial": [True, False],
            "human": [False, False],
            "contaminant": [False, False],
            "rescue_microbial": [False, False],
            "rescue_human": [False, False],
            "rescue_contaminant": [False, False],
            "exact_any": [True, False],
            "rescue_any": [False, False],
            "matched_any": [True, False],
            "decoy_hit": [False, False],
            "matched_by": ["exact", "none"],
        }
    )


def test_iter_fasta_handles_gzip_multiline_records_and_header_descriptions(tmp_path: Path) -> None:
    fasta = tmp_path / "records.faa.gz"
    with gzip.open(fasta, "wt", encoding="utf-8") as handle:
        handle.write(">P1 description\nACD\nEFG\n\n>P2\nHIK\n")

    assert list(cli._iter_fasta(fasta)) == [("P1", "ACDEFG"), ("P2", "HIK")]


def _write_shard_sources(root: Path) -> None:
    reference = root / "reference"
    reference.mkdir(parents=True)
    for source in cli.TARGET_SOURCES:
        records = "".join(f">{source}_{index}\nACDEFGHIK\n" for index in range(4))
        (reference / f"{source}.faa").write_text(records)


def _run_shard_command(command_name: str, root: Path, n_shards: int) -> None:
    command = getattr(cli, command_name)
    command(output_root=root, n_shards=n_shards)


def test_artifact_default_is_the_ignored_local_output_tree() -> None:
    assert Path("outputs/metaproteomics_explorations") == cli.DEFAULT_OUTPUT_ROOT
    assert not cli.DEFAULT_OUTPUT_ROOT.is_absolute()


def test_slurm_entry_points_require_an_explicit_output_root() -> None:
    slurm_dir = Path(cli.__file__).parent / "slurm"
    entry_points = sorted([*slurm_dir.glob("*.sh"), *slurm_dir.glob("*.sbatch")])

    assert entry_points
    for entry_point in entry_points:
        source = entry_point.read_text()
        assert 'OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT to a stable experiment root}"' in source
        assert 'OUTPUT_ROOT="${OUTPUT_ROOT:-' not in source


def test_dda_worker_requires_a_submission_time_array() -> None:
    worker = Path(cli.__file__).parent / "slurm" / "23_dda_verify_perrun.sbatch"
    source = worker.read_text()

    assert "#SBATCH --array=" not in source
    assert "SLURM_ARRAY_TASK_ID:?submit with --array derived from analysis_runs.csv" in source


@pytest.mark.parametrize(
    ("command_name", "manifest_name", "label"),
    [
        ("prepare_shards", "shards.json", "microbial"),
        ("make_decoy", "decoy_shards.json", "microbial_decoy"),
    ],
)
def test_shard_write_failure_invalidates_manifest_without_replacing_live_shards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command_name: str,
    manifest_name: str,
    label: str,
) -> None:
    _write_shard_sources(tmp_path)
    shards = tmp_path / "reference" / "shards"
    live = shards / label
    live.mkdir(parents=True)
    old_shard = live / f"{label}_0000.faa"
    old_shard.write_text(">old\nOLD\n")
    manifest_path = shards / manifest_name
    manifest_path.write_text('{"old": true}\n')
    write_shards = cli._write_shards
    write_count = 0

    def fail_during_write(
        records: Iterable[tuple[str, str]],
        out_dir: Path,
        n_shards: int,
        prefix: str,
    ) -> list[Path]:
        nonlocal write_count
        write_count += 1
        if write_count == 1:
            return write_shards(records, out_dir, n_shards, prefix)
        out_dir.mkdir(parents=True)
        (out_dir / f"{prefix}_0000.faa").write_text(">partial\nPARTIAL\n")
        raise OSError("injected shard write failure")

    monkeypatch.setattr(cli, "_write_shards", fail_during_write)

    with pytest.raises(OSError, match="injected shard write failure"):
        _run_shard_command(command_name, tmp_path, n_shards=2)

    assert not manifest_path.exists()
    assert old_shard.read_text() == ">old\nOLD\n"
    assert sorted(path.name for path in live.iterdir()) == [old_shard.name]


def test_prepare_shards_rejects_an_incomplete_staged_file_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_shard_sources(tmp_path)
    shards = tmp_path / "reference" / "shards"
    live = shards / "microbial"
    live.mkdir(parents=True)
    old_shard = live / "microbial_0000.faa"
    old_shard.write_text(">old\nOLD\n")
    manifest_path = shards / "shards.json"
    manifest_path.write_text('{"old": true}\n')

    def omit_surplus_shards(
        _records: Iterable[tuple[str, str]],
        out_dir: Path,
        _n_shards: int,
        prefix: str,
    ) -> list[Path]:
        out_dir.mkdir(parents=True)
        only_path = out_dir / f"{prefix}_0000.faa"
        only_path.write_text(">incomplete\nINCOMPLETE\n")
        return [only_path]

    monkeypatch.setattr(cli, "_write_shards", omit_surplus_shards)

    with pytest.raises(RuntimeError, match="unexpected file set"):
        cli.prepare_shards(output_root=tmp_path, n_shards=2)

    assert not manifest_path.exists()
    assert old_shard.read_text() == ">old\nOLD\n"


@pytest.mark.parametrize(
    ("command_name", "manifest_name", "label"),
    [
        ("prepare_shards", "shards.json", "microbial"),
        ("make_decoy", "decoy_shards.json", "microbial_decoy"),
    ],
)
def test_shard_rerun_replaces_larger_set_without_stale_surplus(
    tmp_path: Path,
    command_name: str,
    manifest_name: str,
    label: str,
) -> None:
    _write_shard_sources(tmp_path)
    _run_shard_command(command_name, tmp_path, n_shards=3)
    _run_shard_command(command_name, tmp_path, n_shards=1)

    shards = tmp_path / "reference" / "shards"
    live_paths = sorted((shards / label).glob("*.faa"))
    assert [path.name for path in live_paths] == [f"{label}_0000.faa"]
    manifest = json.loads((shards / manifest_name).read_text())
    assert manifest[label] == [{"shard_index": 0, "path": str(live_paths[0])}]


@pytest.mark.parametrize(
    ("command_name", "manifest_name", "label"),
    [
        ("prepare_shards", "shards.json", "microbial"),
        ("make_decoy", "decoy_shards.json", "microbial_decoy"),
    ],
)
def test_shard_manifest_is_published_after_complete_output_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command_name: str,
    manifest_name: str,
    label: str,
) -> None:
    _write_shard_sources(tmp_path)
    shards = tmp_path / "reference" / "shards"
    shards.mkdir()
    manifest_path = shards / manifest_name
    manifest_path.write_text('{"old": true}\n')
    publications: list[Path] = []
    write_json_atomic = cli._write_json_atomic

    def observe_publication(path: Path, value: object) -> None:
        if path == manifest_path:
            assert not path.exists()
            assert isinstance(value, dict)
            manifest = value
            declared = [Path(entry["path"]) for entry in manifest[label]]
            assert len(declared) == 2
            assert all(shard.is_file() for shard in declared)
            assert {shard.parent for shard in declared} == {shards / label}
            publications.append(path)
        write_json_atomic(path, value)

    monkeypatch.setattr(cli, "_write_json_atomic", observe_publication)

    _run_shard_command(command_name, tmp_path, n_shards=2)

    assert publications == [manifest_path]


@pytest.mark.parametrize(
    ("command_name", "manifest_name", "label"),
    [
        ("prepare_shards", "shards.json", "microbial"),
        ("make_decoy", "decoy_shards.json", "microbial_decoy"),
    ],
)
def test_shard_manifest_failure_rolls_back_directory_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command_name: str,
    manifest_name: str,
    label: str,
) -> None:
    _write_shard_sources(tmp_path)
    shards = tmp_path / "reference" / "shards"
    live = shards / label
    live.mkdir(parents=True)
    old_shard = live / f"{label}_0000.faa"
    old_shard.write_text(">old\nOLD\n")
    manifest_path = shards / manifest_name
    manifest_path.write_text('{"old": true}\n')

    def fail_publication(path: Path, _value: object) -> None:
        assert path == manifest_path
        assert not path.exists()
        raise OSError("injected manifest publication failure")

    monkeypatch.setattr(cli, "_write_json_atomic", fail_publication)

    with pytest.raises(OSError, match="injected manifest publication failure"):
        _run_shard_command(command_name, tmp_path, n_shards=2)

    assert not manifest_path.exists()
    assert old_shard.read_text() == ">old\nOLD\n"
    assert sorted(path.name for path in live.iterdir()) == [old_shard.name]


def test_source_attribution_partitions_multi_source_rows_as_shared() -> None:
    frame = pd.DataFrame(
        {
            "microbial": [True, False, False, True, False, False],
            "human": [False, True, False, True, False, False],
            "contaminant": [False, False, True, False, False, False],
            "searchable": [True, True, True, True, True, False],
        }
    )

    assert cli.source_attribution(frame).tolist() == [
        "microbial",
        "human",
        "contaminant",
        "shared",
        "unmatched",
        "unsearchable",
    ]


def test_load_predictions_filters_saved_rows_and_projects_contract(tmp_path: Path) -> None:
    predictions_dir = tmp_path / "predictions"
    predictions_dir.mkdir()
    pd.DataFrame(
        {
            "spec_idx": [1, 1, 2, 3, 4, 5],
            "beam_rank": [0, 1, 0, 0, 0, 0],
            "score": [0.99, 0.99, 0.95, 0.99, 0.50, 0.99],
            "peptide_prediction_detokenized_unmodified": [
                "PEPTLDEK",
                "LOWBEAMK",
                "ACDEFGHIK",
                "VHSTATTQK",
                "SCOREFAILK",
                "SHORT",
            ],
            "peptide_prediction_detokenized": [
                "PEPTLDEK",
                "LOWBEAMK",
                "ACDEFGHIK",
                "VHSTATTQK",
                "SCOREFAILK",
                "SHORT",
            ],
            "sequence_with_bags": [
                "PEPTLDEK",
                "LOWBEAMK",
                "ACDEFGHIK",
                "VHST[AT]TQK",
                "SCOREFAILK",
                "SHORT",
            ],
        }
    ).to_csv(predictions_dir / "run_a_predictions.csv", index=False)

    frame = cli.load_predictions(predictions_dir, min_score=0.9, min_length=8, min_resolved=8)

    assert frame.columns.tolist() == ["sample", "peptide", "pattern", "norm", "modified"]
    assert frame["peptide"].tolist() == ["PEPTIDEK", "IOWBEAMK", "ACDEFGHIK"]
    assert frame["norm"].tolist() == ["PEPTIDEK", "IOWBEAMK", "ACDEFGHIK"]


def test_load_predictions_requires_modified_spelling_column(tmp_path: Path) -> None:
    predictions_dir = tmp_path / "predictions"
    predictions_dir.mkdir()
    pd.DataFrame(
        {
            "spec_idx": [1],
            "beam_rank": [0],
            "score": [0.99],
            "peptide_prediction_detokenized_unmodified": ["PEPTIDEK"],
            "sequence_with_bags": ["PEPTIDEK"],
        }
    ).to_csv(predictions_dir / "run_a_predictions.csv", index=False)

    with pytest.raises(ValueError, match="peptide_prediction_detokenized"):
        cli.load_predictions(predictions_dir, min_score=0.9, min_length=8, min_resolved=8)


def test_load_predictions_preserves_row_with_missing_modified_spelling(tmp_path: Path) -> None:
    predictions_dir = tmp_path / "predictions"
    predictions_dir.mkdir()
    pd.DataFrame(
        {
            "spec_idx": [1],
            "beam_rank": [0],
            "score": [0.99],
            "peptide_prediction_detokenized_unmodified": ["PEPTIDEK"],
            "peptide_prediction_detokenized": [None],
            "sequence_with_bags": ["PEPTIDEK"],
        }
    ).to_csv(predictions_dir / "run_a_predictions.csv", index=False)

    frame = cli.load_predictions(predictions_dir, min_score=0.9, min_length=8, min_resolved=8)

    assert frame["peptide"].tolist() == ["PEPTIDEK"]
    assert frame["modified"].isna().all()


def test_exact_match_and_merge_publish_bound_current_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    predictions_dir = tmp_path / "predictions"
    predictions_dir.mkdir()
    predictions = predictions_dir / "run_a_predictions.csv"
    pd.DataFrame(
        {
            "spec_idx": [1],
            "beam_rank": [0],
            "score": [0.99],
            "peptide_prediction_detokenized_unmodified": ["PEPTLDEKQ"],
            "peptide_prediction_detokenized": ["PEPTLDEKQ"],
            "sequence_with_bags": ["PEPTLDEKQ"],
        }
    ).to_csv(predictions, index=False)

    reference = tmp_path / "reference"
    reference.mkdir()
    for source in cli.TARGET_SOURCES:
        (reference / f"{source}.faa").write_text(f">{source}\nPEPTIDEKQ\n")
    (reference / "MANIFEST.json").write_text('{"reference": "test"}\n')
    extractor = tmp_path / "fasta_extractor"
    extractor.write_text("test executable identity\n")

    def run(command: list[str], *, check: bool) -> None:
        assert check
        source = command[command.index("-s") + 1]
        hits = Path(command[command.index("--output-hits") + 1])
        proteins = Path(command[command.index("--output") + 1])
        hits.parent.mkdir(parents=True, exist_ok=True)
        peptide_rows = "\nPEPTIDEKQ" if source == "microbial" else ""
        hits.write_text(f"peptide{peptide_rows}\n")
        proteins.write_text(f">{source}\nPEPTIDEKQ\n")

    monkeypatch.setattr(cli.subprocess, "run", run)
    cli.match_rust(
        output_root=tmp_path,
        predictions_dir=predictions_dir,
        threads=1,
        entrapment_n=1,
        fasta_extractor=extractor,
    )
    cli.merge(output_root=tmp_path, predictions_dir=predictions_dir)

    matches = pd.read_parquet(tmp_path / "matches" / "peptide_matches.parquet")
    assert matches["norm"].tolist() == ["PEPTIDEKQ"]
    assert matches["exact_microbial"].tolist() == [True]
    assert matches["exact_any"].tolist() == [True]
    assert matches["matched_by"].tolist() == ["exact"]

    predictions.write_text(predictions.read_text() + "\n")
    with pytest.raises(ValueError, match="stale or mixed exact-search prediction_csvs"):
        cli.merge(output_root=tmp_path, predictions_dir=predictions_dir)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_merge_fixture(root: Path, frame: pd.DataFrame | None = None) -> dict[str, Path]:
    """Bind a synthetic exact table to the same identities production validates."""
    matches = root / "matches"
    matches.mkdir(parents=True, exist_ok=True)
    match_path = matches / "peptide_matches.parquet"
    if frame is not None:
        frame.to_parquet(match_path)
    exact_snapshot = matches / "peptide_matches_exact.parquet"
    exact_snapshot.write_bytes(match_path.read_bytes())
    predictions = root / "inputs" / "run_a_predictions.csv"
    predictions.parent.mkdir(parents=True, exist_ok=True)
    predictions.write_text("beam_rank,score,peptide\n0,0.99,PEPTIDEK\n")
    reference_manifest = root / "reference" / "MANIFEST.json"
    reference_manifest.parent.mkdir(parents=True, exist_ok=True)
    reference_manifest.write_text("{}")
    rust = matches / "rust"
    rust.mkdir(exist_ok=True)
    exact_search = rust / "MANIFEST.json"
    exact_search.write_text("{}")
    exact_tables = {}
    paths = {
        "prediction": predictions,
        "reference_manifest": reference_manifest,
        "exact_search_manifest": exact_search,
    }
    for source in cli.TARGET_SOURCES:
        hit_path = rust / f"{source}_hits.tsv"
        hit_path.write_text("peptide\n")
        identity = cli._file_identity(hit_path)
        identity["row_count"] = 0
        exact_tables[source] = identity
        paths[f"{source}_hits"] = hit_path
    manifest = {
        "schema": "metaproteomics_exact_merge/v1",
        "prediction_csvs": [cli._file_identity(predictions)],
        "filters": {"min_score": 0.9, "min_length": 9, "min_resolved": 9},
        "reference_manifest": cli._file_identity(reference_manifest),
        "exact_search_manifest": cli._file_identity(exact_search),
        "exact_hit_tables": exact_tables,
        "row_counts": {
            "filtered_predictions": len(pd.read_parquet(match_path)),
            "output": len(pd.read_parquet(match_path)),
        },
        "output": cli._file_identity(match_path),
        "exact_snapshot": cli._file_identity(exact_snapshot),
        "producer_digest": _digest(Path(cli.__file__)),
    }
    cli._write_json_atomic(matches / "MERGE_MANIFEST.json", manifest)
    return paths


def _write_mass_sweep(root: Path, source: str, arm: str, peptides: list[str]) -> Path:
    """Write one manifest-complete synthetic mass arm."""
    if not (root / "matches" / "MERGE_MANIFEST.json").exists():
        _write_merge_fixture(root, _match_table())
    if arm == "target":
        fasta_paths = [root / "reference" / f"{source}.faa"]
    else:
        fasta_paths = [root / "reference" / "shards" / f"{source}_decoy" / f"{source}_decoy_0000.faa"]
    for path in fasta_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(f">{source}_{arm}_001\nPEPTIDEK\n")
    out_dir = cli._mass_sweep_dir(root, source, arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / "rescued_sample_0000.tsv"
    pd.DataFrame({"query_sequence": peptides}).to_csv(output, sep="\t", index=False)
    merge_manifest = json.loads((root / "matches" / "MERGE_MANIFEST.json").read_text())
    completion = {
        "schema": "metaproteomics_mass_sweep_completion/v1",
        "source": source,
        "arm": arm,
        "prediction_csvs": merge_manifest["prediction_csvs"],
        "filters": merge_manifest["filters"],
        "reference_manifest": merge_manifest["reference_manifest"],
        "source_fastas": [cli._file_identity(path) for path in fasta_paths],
        "producer_digest": _digest(Path(cli.__file__)),
        "output": cli._file_identity(output),
        "output_digest": _digest(output),
        "row_count": len(peptides),
    }
    completion_path = cli._mass_completion_path(root, source, arm)
    cli._write_json_atomic(completion_path, completion)
    return completion_path


def _write_all_mass_arms(root: Path, targets: dict[str, list[str]], decoys: dict[str, list[str]] | None = None) -> None:
    decoys = decoys or {}
    for source in cli.TARGET_SOURCES:
        _write_mass_sweep(root, source, "target", targets.get(source, []))
        _write_mass_sweep(root, source, "decoy", decoys.get(source, []))


def test_mass_sweep_uses_upstream_depth_one_and_cam_matching(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fasta_path = tmp_path / "microbial.faa"
    fasta_path.write_text(
        ">P1\nXXPEGGTIDEXX\n>P2\nXXPEPCGIDEXX\n"
        ">deamidated_n\nWWNWWWWK\n>deamidated_q\nWWWQWWWK\n"
        ">not_reverse_n\nPDPPPPPK\n>not_reverse_q\nHEHHHHHK\n>depth_two\nAANAANK\n"
    )
    predictions = pd.DataFrame(
        {
            "peptide": [
                "PENTIDE",
                "PEPCIDE",
                "UNMATCHEDK",
                "WWDWWWWK",
                "WWWEWWWK",
                "PNPPPPPK",
                "HQHHHHHK",
                "AAGGAAGGK",
            ],
            "modified": [pd.NA, "PEP[Carbamidomethyl@C]IDE", pd.NA, pd.NA, pd.NA, pd.NA, pd.NA, pd.NA],
        }
    )

    monkeypatch.setattr(cli, "load_predictions", lambda *_args, **_kwargs: predictions)
    monkeypatch.setattr(cli, "_mass_source_fastas", lambda *_args: [fasta_path])
    monkeypatch.setattr(cli, "_mass_input_provenance", lambda *_args: {"inputs": "stable"})

    cli.mass_sweep(
        output_root=tmp_path,
        predictions_dir=tmp_path / "predictions",
        source="microbial",
        arm="target",
        chunk_peptides=1,
    )

    output = cli._mass_sweep_dir(tmp_path, "microbial", "target") / "rescued_sample_0000.tsv"
    assert pd.read_csv(output, sep="\t")["query_sequence"].tolist() == ["PENTIDE", "PEPCIDE", "WWDWWWWK", "WWWEWWWK"]


@pytest.mark.parametrize("missing_arm", ["target", "decoy"])
def test_fold_mass_raises_when_an_arm_never_ran(tmp_path: Path, missing_arm: str) -> None:
    _write_merge_fixture(tmp_path, _match_table())
    for source in cli.TARGET_SOURCES:
        for arm in ("target", "decoy"):
            if source != "microbial" or arm != missing_arm:
                _write_mass_sweep(tmp_path, source, arm, [])

    with pytest.raises(FileNotFoundError, match="An absent sweep is not an empty one"):
        cli.fold_mass(output_root=tmp_path)


def test_fold_mass_uses_all_sources_without_relabeling_exact_rows(tmp_path: Path) -> None:
    table = pd.concat(
        [
            _match_table(),
            pd.DataFrame(
                {
                    "sample": ["run_a", "run_a"],
                    "peptide": ["HUMANPEPK", "CRAPPEPTK"],
                    "pattern": ["HUMANPEPK", "CRAPPEPTK"],
                    "norm": ["HUMANPEPK", "CRAPPEPTK"],
                    "searchable": [True, True],
                    "exact_microbial": [False, False],
                    "exact_human": [False, False],
                    "exact_contaminant": [False, False],
                    "microbial": [False, False],
                    "human": [False, False],
                    "contaminant": [False, False],
                    "rescue_microbial": [False, False],
                    "rescue_human": [False, False],
                    "rescue_contaminant": [False, False],
                    "exact_any": [False, False],
                    "rescue_any": [False, False],
                    "matched_any": [False, False],
                    "decoy_hit": [False, False],
                    "matched_by": ["none", "none"],
                }
            ),
        ],
        ignore_index=True,
    )
    _write_merge_fixture(tmp_path, table)
    _write_all_mass_arms(
        tmp_path,
        {
            "microbial": ["AIAIAIAIK", "PEPTIDEK"],
            "human": ["HUMANPEPK"],
            "contaminant": ["CRAPPEPTK"],
        },
    )

    cli.fold_mass(output_root=tmp_path)

    folded = pd.read_parquet(tmp_path / "matches" / "peptide_matches.parquet").set_index("norm")
    assert folded.loc["PEPTIDEK", "matched_by"] == "exact"
    assert not folded.loc["PEPTIDEK", "rescue_microbial"]
    assert folded.loc["AIAIAIAIK", "rescue_microbial"]
    assert folded.loc["HUMANPEPK", "rescue_human"]
    assert folded.loc["CRAPPEPTK", "rescue_contaminant"]
    assert set(folded.loc[folded["matched_by"] == "mass"].index) == {"AIAIAIAIK", "HUMANPEPK", "CRAPPEPTK"}
    assert bool(folded.loc[["PEPTIDEK", "AIAIAIAIK", "HUMANPEPK", "CRAPPEPTK"], "matched_any"].all())

    report = json.loads((tmp_path / "matches" / "mass" / "rescue_fdr.json").read_text())
    assert report["processing_order"] == ["exact", "bag", "mass"]
    assert {source: report["per_source"][source]["rescued_rows"] for source in cli.TARGET_SOURCES} == {
        "microbial": 1,
        "human": 1,
        "contaminant": 1,
    }


def test_fold_mass_maps_only_rows_left_after_bag_processing(tmp_path: Path) -> None:
    table = pd.concat(
        [
            _match_table(),
            _match_table()
            .iloc[[1]]
            .assign(
                peptide="MASSABLEK",
                pattern="MASSABLEK",
                norm="MASSABIEK",
            ),
        ],
        ignore_index=True,
    )
    _write_merge_fixture(tmp_path, table)
    _write_bag_shard(tmp_path, "bag", [("A[LA]ALALALK", "MGYG001")])
    _write_bag_shard(tmp_path, "bag_decoy", [])
    cli.fold_bags(output_root=tmp_path, min_anchor=0)
    _write_all_mass_arms(tmp_path, {"microbial": ["AIAIAIAIK", "MASSABIEK"]})

    cli.fold_mass(output_root=tmp_path)

    folded = pd.read_parquet(tmp_path / "matches" / "peptide_matches.parquet").set_index("norm")
    assert folded.loc["PEPTIDEK", "matched_by"] == "exact"
    assert folded.loc["AIAIAIAIK", "matched_by"] == "bag"
    assert folded.loc["MASSABIEK", "matched_by"] == "mass"


def test_fold_mass_is_idempotent(tmp_path: Path) -> None:
    _write_merge_fixture(tmp_path, _match_table())
    _write_all_mass_arms(tmp_path, {"microbial": ["AIAIAIAIK"]})
    cli.fold_mass(output_root=tmp_path)
    once = pd.read_parquet(tmp_path / "matches" / "peptide_matches.parquet")

    cli.fold_mass(output_root=tmp_path)

    twice = pd.read_parquet(tmp_path / "matches" / "peptide_matches.parquet")
    pd.testing.assert_frame_equal(once, twice)


def test_summarize_publishes_mass_fold_provenance(tmp_path: Path) -> None:
    _write_merge_fixture(tmp_path, _match_table())
    _write_all_mass_arms(tmp_path, {"microbial": ["AIAIAIAIK"]})
    cli.fold_mass(output_root=tmp_path)

    cli.summarize(output_root=tmp_path)

    provenance = cli.validate_root_provenance(tmp_path)
    assert provenance["mass_fold_manifest"]["selected_operating_point"]["layer"] == "mass"
    assert provenance["bag_fold_manifest"] is None


def test_fold_mass_rejects_a_completion_manifest_mismatch(tmp_path: Path) -> None:
    _write_merge_fixture(tmp_path, _match_table())
    _write_all_mass_arms(tmp_path, {"microbial": ["AIAIAIAIK"]})
    completion_path = cli._mass_completion_path(tmp_path, "microbial", "target")
    completion = json.loads(completion_path.read_text())
    completion["row_count"] += 1
    cli._write_json_atomic(completion_path, completion)

    with pytest.raises(ValueError, match="row count changed"):
        cli.fold_mass(output_root=tmp_path)


def _write_bag_shard(root: Path, tag: str, rows: list[tuple[str, str]]) -> None:
    """Write one valid atomic shard result and its manifest-backed completion proof."""
    if not (root / "matches" / "MERGE_MANIFEST.json").exists():
        _write_merge_fixture(root)
    prediction = root / "inputs" / "run_a_predictions.csv"
    rust = root / "matches" / "rust"
    bag_dir = root / "matches" / "anchor_bag"
    hits = bag_dir / "hits"
    hits.mkdir(parents=True, exist_ok=True)
    existing_patterns = set()
    patterns_path = bag_dir / "patterns.txt"
    if patterns_path.exists():
        existing_patterns.update(patterns_path.read_text().splitlines())
    patterns = sorted(existing_patterns | {pattern for pattern, _genome in rows})
    patterns_path.write_text("".join(f"{pattern}\n" for pattern in patterns))
    table_path = bag_dir / "pattern_manifest.csv"
    pd.DataFrame({"pattern": patterns}).to_csv(table_path, index=False)
    (bag_dir / "pattern_manifest.json").write_text(
        json.dumps(
            {
                "schema": "anchor_bag_pattern_manifest/v1",
                "producer_digest": _digest(Path(anchor_bag_map.__file__)),
                "patterns_path": str(patterns_path),
                "pattern_count": len(patterns),
                "pattern_digest": _digest(patterns_path),
                "table_path": str(table_path),
                "table_digest": _digest(table_path),
                "prediction_csvs": [cli._file_identity(prediction)],
                "exact_source_tables": {
                    source: cli._file_identity(rust / f"{source}_hits.tsv") for source in cli.TARGET_SOURCES
                },
            }
        )
    )

    shards = root / "reference" / "shards"
    target_shard = shards / "microbial" / "microbial_0000.faa"
    decoy_shard = shards / "microbial_decoy" / "microbial_decoy_0000.faa"
    target_shard.parent.mkdir(parents=True, exist_ok=True)
    decoy_shard.parent.mkdir(parents=True, exist_ok=True)
    if not target_shard.exists():
        target_shard.write_text(">MGYG001_001\nACDEFGHIK\n")
    if not decoy_shard.exists():
        decoy_shard.write_text(">decoy_MGYG001_001\nKIHGFEDCA\n")
    (shards / "shards.json").write_text(json.dumps({"microbial": [{"shard_index": 0, "path": str(target_shard)}]}))
    (shards / "decoy_shards.json").write_text(
        json.dumps({"microbial_decoy": [{"shard_index": 0, "path": str(decoy_shard)}]})
    )

    frame = pd.DataFrame(rows, columns=["pattern", "genome"])
    frame.insert(1, "count", 1)
    frame.insert(2, "protein_id", frame["genome"] + "_001")
    output = hits / f"{tag}_shard_0000.tsv"
    frame.to_csv(output, sep="\t", index=False)
    source = "microbial_decoy" if tag.endswith("decoy") else "microbial"
    shard = decoy_shard if tag.endswith("decoy") else target_shard
    completion = {
        "schema": "anchor_bag_shard_completion/v1",
        "input_pattern_digest": _digest(patterns_path),
        "fasta_shard": anchor_bag_map._file_identity(shard),
        "source_label": source,
        "tag": tag,
        "arm": "decoy" if tag.endswith("decoy") else "target",
        "producer_digest": _digest(Path(anchor_bag_map.__file__)),
        "row_count": len(frame),
        "output_digest": _digest(output),
    }
    output.with_suffix(output.suffix + ".complete.json").write_text(json.dumps(completion))


def test_fold_bags_refuses_a_partial_shard_set(tmp_path: Path) -> None:
    """A sweep arm with fewer hit tables than catalogue shards is a silent undercount."""
    (tmp_path / "matches").mkdir()
    _match_table().to_parquet(tmp_path / "matches" / "peptide_matches.parquet")
    _write_bag_shard(tmp_path, "bag", [("A[LA]ALALALK", "MGYG01")])
    _write_bag_shard(tmp_path, "bag_decoy", [])
    shards = tmp_path / "reference" / "shards"
    manifest = {"microbial": [{"shard_index": i, "path": f"microbial_{i:04d}.faa"} for i in range(2)]}
    (shards / "shards.json").write_text(json.dumps(manifest))

    with pytest.raises(FileNotFoundError, match="incomplete anchor-bag arm"):
        cli.fold_bags(output_root=tmp_path, min_anchor=0)


def test_fold_bags_raises_when_an_arm_never_ran(tmp_path: Path) -> None:
    """Without the decoy arm there is no descriptive control, so the fold must not proceed."""
    (tmp_path / "matches").mkdir()
    _match_table().to_parquet(tmp_path / "matches" / "peptide_matches.parquet")
    _write_bag_shard(tmp_path, "bag", [("A[LA]ALALALK", "MGYG001")])

    with pytest.raises(FileNotFoundError, match="incomplete anchor-bag arm"):
        cli.fold_bags(output_root=tmp_path, min_anchor=0)


def test_fold_bags_labels_its_own_layer_and_emits_every_rescued_genome(tmp_path: Path) -> None:
    """A bag rescue is microbial, is distinct from the exact layer, and carries its genomes."""
    (tmp_path / "matches").mkdir()
    _match_table().to_parquet(tmp_path / "matches" / "peptide_matches.parquet")
    _write_bag_shard(
        tmp_path,
        "bag",
        [("A[LA]ALALALK", "MGYG001"), ("A[LA]ALALALK", "MGYG002")],
    )
    _write_bag_shard(tmp_path, "bag_decoy", [])

    cli.fold_bags(output_root=tmp_path, min_anchor=0)

    folded = pd.read_parquet(tmp_path / "matches" / "peptide_matches.parquet").set_index("norm")
    assert folded.loc["AIAIAIAIK", "matched_by"] == "bag"
    assert folded.loc["AIAIAIAIK", "microbial"]
    assert folded.loc["AIAIAIAIK", "matched_any"]
    assert not folded.loc["PEPTIDEK", "rescue_microbial"], "an exact hit must not also count as rescued"
    assert folded.loc["PEPTIDEK", "matched_by"] == "exact"

    pairs = pd.read_csv(tmp_path / "matches" / "anchor_bag" / "microbial_bag_genome_hits.tsv", sep="\t")
    assert sorted(pairs.loc[pairs["peptide"] == "ALALALALK", "genome"]) == ["MGYG001", "MGYG002"]
    assert "PEPTIDEK" not in set(pairs["peptide"]), "an exact hit contributes no rescue genomes"


def test_fold_bags_reports_the_decoy_arm_as_a_descriptive_ratio(tmp_path: Path) -> None:
    """A shuffled-catalogue match contributes to the descriptive control ratio."""
    (tmp_path / "matches").mkdir()
    _match_table().to_parquet(tmp_path / "matches" / "peptide_matches.parquet")
    _write_bag_shard(tmp_path, "bag", [("A[LA]ALALALK", "MGYG001")])
    _write_bag_shard(tmp_path, "bag_decoy", [("A[LA]ALALALK", "decoy_MGYG009")])

    cli.fold_bags(output_root=tmp_path, min_anchor=0)

    folded = pd.read_parquet(tmp_path / "matches" / "peptide_matches.parquet").set_index("norm")
    assert folded.loc["AIAIAIAIK", "decoy_hit"]
    assert not folded.loc["PEPTIDEK", "decoy_hit"], "an exact hit is never a decoy rescue"

    report = json.loads((tmp_path / "matches" / "anchor_bag" / "rescue_fdr.json").read_text())
    assert report["rescued_rows"] == 1
    assert report["decoy_rescued_rows"] == 1
    assert report["descriptive_decoy_to_target_ratio"] == pytest.approx(1.0)


def test_fold_bags_reports_anchor_operating_points_without_selection_claims(tmp_path: Path) -> None:
    """The output keeps every reported operating point from the descriptive sweep."""
    (tmp_path / "matches").mkdir()
    pd.DataFrame(
        {
            "sample": ["run_a", "run_a"],
            "peptide": ["ALALALALK", "PEPTIDESEQAK"],
            # Longest contiguous anchor: 7 residues, then 10.
            "pattern": ["A[LA]ALALALK", "PEPTIDESEQ[LA]K"],
            "norm": ["AIAIAIAIK", "PEPTIDESEQAK"],
            "searchable": [True, True],
            "exact_microbial": [False, False],
            "exact_human": [False, False],
            "exact_contaminant": [False, False],
            "microbial": [False, False],
            "human": [False, False],
            "contaminant": [False, False],
            "rescue_microbial": [False, False],
            "rescue_human": [False, False],
            "rescue_contaminant": [False, False],
            "exact_any": [False, False],
            "rescue_any": [False, False],
            "matched_any": [False, False],
            "decoy_hit": [False, False],
            "matched_by": ["none", "none"],
        }
    ).to_parquet(tmp_path / "matches" / "peptide_matches.parquet")
    _write_bag_shard(tmp_path, "bag", [("A[LA]ALALALK", "MGYG001"), ("PEPTIDESEQ[LA]K", "MGYG002")])
    _write_bag_shard(tmp_path, "bag_decoy", [("A[LA]ALALALK", "decoy_MGYG009")])

    cli.fold_bags(output_root=tmp_path, min_anchor=8)

    folded = pd.read_parquet(tmp_path / "matches" / "peptide_matches.parquet").set_index("norm")
    assert folded.loc["PEPTIDESEQAK", "matched_by"] == "bag"
    assert folded.loc["AIAIAIAIK", "matched_by"] == "none", "a 7-residue anchor is below the cut"
    assert not folded.loc["AIAIAIAIK", "decoy_hit"], "a pattern below the cut is not a decoy rescue either"

    pairs = pd.read_csv(tmp_path / "matches" / "anchor_bag" / "microbial_bag_genome_hits.tsv", sep="\t")
    assert set(pairs["peptide"]) == {"PEPTIDESEQAK"}

    report = json.loads((tmp_path / "matches" / "anchor_bag" / "rescue_fdr.json").read_text())
    assert report["min_anchor"] == 8
    assert report["rescued_rows"] == 1
    assert report["decoy_rescued_rows"] == 0
    curve = {rung["min_anchor"]: rung for rung in report["descriptive_by_min_anchor"]}
    assert curve[0]["rescued_rows"] == 2, "the discarded pattern's yield stays visible"
    assert curve[0]["descriptive_decoy_to_target_ratio"] == pytest.approx(0.5)
    assert curve[8]["rescued_rows"] == 1
    assert curve[8]["decoy_rows"] == 0


def test_fold_bags_rejects_a_missing_completion_sidecar(tmp_path: Path) -> None:
    (tmp_path / "matches").mkdir()
    _match_table().to_parquet(tmp_path / "matches" / "peptide_matches.parquet")
    _write_bag_shard(tmp_path, "bag", [("A[LA]ALALALK", "MGYG001")])
    _write_bag_shard(tmp_path, "bag_decoy", [])
    sidecar = tmp_path / "matches" / "anchor_bag" / "hits" / "bag_shard_0000.tsv.complete.json"
    sidecar.unlink()

    with pytest.raises(FileNotFoundError, match="partial anchor-bag sidecars"):
        cli.fold_bags(output_root=tmp_path, min_anchor=0)


def test_fold_bags_rejects_a_mismatched_pattern_digest(tmp_path: Path) -> None:
    (tmp_path / "matches").mkdir()
    _match_table().to_parquet(tmp_path / "matches" / "peptide_matches.parquet")
    _write_bag_shard(tmp_path, "bag", [("A[LA]ALALALK", "MGYG001")])
    _write_bag_shard(tmp_path, "bag_decoy", [])
    sidecar = tmp_path / "matches" / "anchor_bag" / "hits" / "bag_decoy_shard_0000.tsv.complete.json"
    completion = json.loads(sidecar.read_text())
    completion["input_pattern_digest"] = "0" * 64
    sidecar.write_text(json.dumps(completion))

    with pytest.raises(ValueError, match="mismatched input_pattern_digest"):
        cli.fold_bags(output_root=tmp_path, min_anchor=0)


@pytest.mark.parametrize("changed_input", ["prediction", "reference_manifest", "microbial_hits"])
def test_summarize_rejects_stale_exact_inputs(tmp_path: Path, changed_input: str) -> None:
    paths = _write_merge_fixture(tmp_path, _match_table())
    paths[changed_input].write_text(paths[changed_input].read_text() + "\n")

    with pytest.raises(ValueError, match=r"stale|changed"):
        cli.summarize(output_root=tmp_path)


def test_summarize_rejects_a_stale_bag_manifest(tmp_path: Path) -> None:
    _write_merge_fixture(tmp_path, _match_table())
    _write_bag_shard(tmp_path, "bag", [("A[LA]ALALALK", "MGYG001")])
    _write_bag_shard(tmp_path, "bag_decoy", [])
    cli.fold_bags(output_root=tmp_path, min_anchor=0)
    pattern_manifest = tmp_path / "matches" / "anchor_bag" / "pattern_manifest.json"
    pattern_manifest.write_text(pattern_manifest.read_text() + "\n")

    with pytest.raises(ValueError, match="stale bag pattern"):
        cli.summarize(output_root=tmp_path)


def test_summarize_publishes_the_complete_filtered_cohort(tmp_path: Path) -> None:
    _write_merge_fixture(tmp_path, _match_table())

    cli.summarize(output_root=tmp_path)

    runs = pd.read_csv(tmp_path / "summary" / "analysis_runs.csv")
    assert runs.to_dict("records") == [{"sample": "run_a", "total": 2}]
    provenance = cli.validate_root_provenance(tmp_path)
    assert provenance["cohort"]["filtered_prediction_rows"] == 2
    assert provenance["summary_outputs"]["analysis_runs"]["sha256"] == _digest(
        tmp_path / "summary" / "analysis_runs.csv"
    )


def test_frozen_root_provenance_validates_artifacts_without_current_producer_source(tmp_path: Path) -> None:
    summary = tmp_path / "summary"
    summary.mkdir()
    output = summary / "analysis_runs.csv"
    output.write_text("sample,total\nrun_a,1\n")
    operating_point = {"layer": "exact", "min_anchor": None}
    current_identity = cli._file_identity(output)
    historical_identity = {**current_identity, "sha256": "1" * 64}
    provenance = {
        "schema": "metaproteomics_root_provenance/v1",
        "producer_digest": "0" * 64,
        "selected_operating_point": operating_point,
        "current_operating_point": operating_point,
        "summary_outputs": {"analysis_runs": current_identity},
        "validated_merge_manifest": {"output": current_identity},
        "historical_layer": {"output": historical_identity},
    }
    (tmp_path / "PROVENANCE.json").write_text(json.dumps(provenance))

    assert cli.validate_frozen_root_provenance(tmp_path) == provenance
    with pytest.raises(ValueError, match="producer code changed"):
        cli.validate_root_provenance(tmp_path)

    output.write_text("sample,total\nrun_a,2\n")
    with pytest.raises(ValueError, match="identity changed"):
        cli.validate_frozen_root_provenance(tmp_path)
