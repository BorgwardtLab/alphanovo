import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.benchmark import rnova_packed
from experiments.benchmark.rnova_cache import _output_value, _pin_value, _write_json_atomic
from experiments.benchmark.rnova_packed import run_packed

_FAKE_PIXI = r"""#!PYTHON
import csv
import fcntl
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.environ["PACKED_REPOSITORY"])

from experiments.benchmark.rnova_cache import _output_value, _pin_value, _write_json_atomic


def update_state(delta, completed=None):
    state_path = Path(os.environ["PACKED_STATE"])
    with state_path.open("r+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        state = json.loads(handle.read())
        state["active"] += delta
        state["max_active"] = max(state["max_active"], state["active"])
        if delta > 0:
            state["calls"].append(chunk.name)
        if completed is not None:
            state["completed"].append(completed)
        handle.seek(0)
        json.dump(state, handle)
        handle.truncate()
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle, fcntl.LOCK_UN)


def active_workers():
    state_path = Path(os.environ["PACKED_STATE"])
    with state_path.open() as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        active = json.load(handle)["active"]
        fcntl.flock(handle, fcntl.LOCK_UN)
    return active


def mutate_pin():
    source = Path(os.environ["PACKED_SOURCE"])
    staged = candidate.parent / "staged.mgf"
    target = {"source": source, "staged": staged, "candidate": candidate}[os.environ["PACKED_MUTATE_PIN"]]
    target.write_text(target.read_text() + "mutated\n")
    if os.environ.get("PACKED_REBUILD_PIN"):
        runtime = Path(os.environ["PACKED_RUNTIME"])
        _write_json_atomic(
            candidate.parent / "manifest.json",
            _pin_value(source, staged, candidate, runtime, runner),
        )


args = sys.argv[1:]
if len(args) != 13 or args[:4] != ["run", "--frozen", "--no-install", "--manifest-path"]:
    raise SystemExit(91)
if args[5:8] != ["-e", "rnova", "bash"] or args[9] != "seqfill":
    raise SystemExit(92)
pixi_manifest = Path(args[4])
runner = Path(args[8])
chunk = Path(args[10])
output = Path(args[11])
candidate = Path(args[12])
if not pixi_manifest.is_file() or not runner.is_file() or not candidate.is_file():
    raise SystemExit(93)

scans = [line.removeprefix("SCANS=").strip() for line in chunk.read_text().splitlines() if line.startswith("SCANS=")]
update_state(1)
try:
    if scans[0] == "10" and os.environ.get("PACKED_MUTATE_PIN"):
        mutate_pin()
    if os.environ.get("PACKED_REQUIRE_TWO"):
        deadline = time.monotonic() + 5
        while active_workers() < 2:
            if time.monotonic() >= deadline:
                raise SystemExit(94)
            time.sleep(0.01)
    delay = 0.15 if scans[0] == "10" else 0.02
    if scans[0] != "10" and os.environ.get("PACKED_SLOW_NONFAIL"):
        delay = 0.5
    time.sleep(delay)
    if os.environ.get("PACKED_FAIL_SCAN") in scans:
        raise SystemExit(9)
    mode = os.environ.get("PACKED_MODE", "normal")
    titles = list(scans)
    if mode == "missing":
        titles = titles[:-1]
    elif mode == "duplicate":
        titles = [titles[0]] * len(titles)
    elif mode == "shuffled":
        titles.reverse()
    elif mode == "wrong":
        titles[0] = "wrong"

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["title", "sequence", "score"])
        for title in titles:
            sequence, score = {
                "10": ("A;M|UniMod:35", "-0.0"),
                "11": ("", "0"),
                "12": ('PEP,"Q"', "1;2"),
                "13": ("TIDE", "-3.5"),
            }.get(title, ("WRONG", "9"))
            row = [title, sequence, score]
            if mode == "extra_fields":
                row.append("extra")
            writer.writerow(row)
    if mode == "malformed_quote":
        output.write_text('title,sequence,score\n10,"PEP"junk,1\n11,,0\n')

    runtime = Path(os.environ["PACKED_RUNTIME"])
    pin_manifest = candidate.parent / "manifest.json"
    manifest = _output_value(chunk, output, runtime, runner, candidate, pin_manifest)
    if mode == "stale_manifest":
        manifest["identity"]["source_sha256"] = "stale"
    _write_json_atomic(Path(f"{output}.manifest.json"), manifest)
    print(f"completed {chunk.name}")
finally:
    update_state(-1, chunk.name)
"""


def _mgf(scans: tuple[str, ...], *, include_scans: bool) -> str:
    return "".join(
        "BEGIN IONS\n"
        f"TITLE=original-title-{scan}\n" + (f"SCANS={scan}\n" if include_scans else "") + f"PEPMASS=500.{index}\n"
        "100.0 20.0\n"
        "END IONS\n"
        for index, scan in enumerate(scans)
    )


def _fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scans: tuple[str, ...] = ("10", "11"),
) -> SimpleNamespace:
    source = tmp_path / "original.mgf"
    source.write_text(_mgf(scans, include_scans=False))
    pin_dir = tmp_path / "pin"
    pin_dir.mkdir()
    staged = pin_dir / "staged.mgf"
    staged.write_text(_mgf(scans, include_scans=True))
    candidate = pin_dir / "candidate.txt"
    candidate.write_text("A;M|UniMod:35\n")
    (pin_dir / "filled_peptides.csv").write_text("filled_sequence\nAM|UniMod:35\n")
    (pin_dir / "candidate_evidence.json").write_text('{"added_candidates":["M|UniMod:35"]}\n')
    runtime = tmp_path / "runtime.json"
    runtime.write_text('{"runtime":"exact"}\n')
    native_runner = tmp_path / "run_isolated_pinned.sh"
    native_runner.write_text("#!/bin/bash\nexit 99\n")
    native_runner.chmod(0o755)
    pin_manifest = pin_dir / "manifest.json"
    _write_json_atomic(pin_manifest, _pin_value(source, staged, candidate, runtime, native_runner))
    pixi_manifest = tmp_path / "pixi.toml"
    pixi_manifest.write_text('[workspace]\nname = "test"\n')
    pixi = tmp_path / "pixi"
    pixi.write_text(_FAKE_PIXI.replace("#!PYTHON", f"#!{sys.executable}"))
    pixi.chmod(0o755)
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"active": 0, "max_active": 0, "calls": [], "completed": []}))
    monkeypatch.setenv("PACKED_STATE", str(state))
    monkeypatch.setenv("PACKED_SOURCE", str(source))
    monkeypatch.setenv("PACKED_RUNTIME", str(runtime))
    monkeypatch.setenv("PACKED_REPOSITORY", str(Path(__file__).parents[2]))
    return SimpleNamespace(
        source=source,
        pin_dir=pin_dir,
        staged=staged,
        candidate=candidate,
        pin_manifest=pin_manifest,
        runtime=runtime,
        native_runner=native_runner,
        pixi=pixi,
        pixi_manifest=pixi_manifest,
        output_dir=tmp_path / "packed",
        state=state,
    )


def _run(paths: SimpleNamespace, *, workers: int = 2, chunk_size: int = 1) -> Path:
    return run_packed(
        source=paths.source,
        pin_dir=paths.pin_dir,
        runtime_manifest=paths.runtime,
        native_runner=paths.native_runner,
        pixi=paths.pixi,
        pixi_manifest=paths.pixi_manifest,
        output_dir=paths.output_dir,
        workers=workers,
        chunk_size=chunk_size,
    )


def _read_csv(path: Path) -> list[list[str]]:
    with path.open(newline="") as handle:
        return list(csv.reader(handle))


def test_two_chunks_publish_in_mgf_order_with_raw_text_and_strict_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _fixture(tmp_path, monkeypatch)
    monkeypatch.setenv("PACKED_REQUIRE_TWO", "1")

    output = _run(paths)

    assert _read_csv(output) == [
        ["title", "sequence", "score"],
        ["10", "A;M|UniMod:35", "-0.0"],
        ["11", "", "0"],
    ]
    chunks = sorted((paths.output_dir / "chunks").glob("*.mgf"))
    assert [path.name for path in chunks] == ["staged.chunk_000.mgf", "staged.chunk_001.mgf"]
    state = json.loads(paths.state.read_text())
    assert state["active"] == 0
    assert state["max_active"] == 2
    assert sorted(state["calls"]) == ["staged.chunk_000.mgf", "staged.chunk_001.mgf"]
    assert state["completed"] == ["staged.chunk_001.mgf", "staged.chunk_000.mgf"]
    for chunk in chunks:
        child = chunk.with_suffix(".csv")
        child_manifest = Path(f"{child}.manifest.json")
        assert child.is_file()
        assert child_manifest.is_file()
        assert chunk.with_suffix(".log").is_file()
        assert json.loads(child_manifest.read_text()) == _output_value(
            chunk,
            child,
            paths.runtime,
            paths.native_runner,
            paths.candidate,
            paths.pin_manifest,
        )
    final_manifest = Path(f"{output}.manifest.json")
    assert json.loads(final_manifest.read_text()) == _output_value(
        paths.staged,
        output,
        paths.runtime,
        Path(rnova_packed.__file__),
        paths.candidate,
        paths.pin_manifest,
    )


def test_quoted_native_fields_round_trip_as_exact_strings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _fixture(tmp_path, monkeypatch, ("12",))

    output = _run(paths)

    assert _read_csv(output) == [["title", "sequence", "score"], ["12", 'PEP,"Q"', "1;2"]]


@pytest.mark.parametrize(
    "mode",
    ["missing", "duplicate", "shuffled", "wrong", "extra_fields", "malformed_quote", "stale_manifest"],
)
def test_malformed_native_chunk_never_publishes_final_csv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    paths = _fixture(tmp_path, monkeypatch)
    monkeypatch.setenv("PACKED_MODE", mode)

    error_type, message = {
        "missing": (RuntimeError, "stage five failed"),
        "duplicate": (ValueError, "SCANS"),
        "shuffled": (ValueError, "SCANS"),
        "wrong": (ValueError, "SCANS"),
        "extra_fields": (ValueError, "exactly three"),
        "malformed_quote": (ValueError, "malformed native CSV"),
        "stale_manifest": (ValueError, "manifest"),
    }[mode]
    with pytest.raises(error_type, match=message):
        _run(paths, chunk_size=2)

    assert not (paths.output_dir / "predictions.csv").exists()
    assert not list(paths.output_dir.glob(".predictions.csv.*"))


def test_repeated_staged_scans_are_validated_positionally(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _fixture(tmp_path, monkeypatch, ("10", "10"))

    output = _run(paths)

    assert [row[0] for row in _read_csv(output)[1:]] == ["10", "10"]


def test_missing_staged_scans_rejects_before_child_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _fixture(tmp_path, monkeypatch)
    paths.staged.write_text(paths.staged.read_text().replace("SCANS=11\n", ""))
    _write_json_atomic(
        paths.pin_manifest,
        _pin_value(paths.source, paths.staged, paths.candidate, paths.runtime, paths.native_runner),
    )

    with pytest.raises(ValueError, match="missing SCANS"):
        _run(paths)

    assert json.loads(paths.state.read_text())["calls"] == []
    assert not (paths.output_dir / "predictions.csv").exists()


@pytest.mark.parametrize(("field", "value"), [("workers", 0), ("chunk_size", 0), ("workers", -1), ("chunk_size", -1)])
def test_non_positive_execution_limits_are_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: int,
) -> None:
    paths = _fixture(tmp_path, monkeypatch)
    arguments = {"workers": 1, "chunk_size": 1, field: value}

    with pytest.raises(ValueError, match=f"{field} must be positive"):
        _run(paths, **arguments)

    assert not paths.output_dir.exists()


@pytest.mark.parametrize("artifact", ["source", "staged", "candidate", "runtime", "native_runner", "pin_manifest"])
def test_stale_pin_inputs_are_rejected_without_child_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    artifact: str,
) -> None:
    paths = _fixture(tmp_path, monkeypatch)
    path = getattr(paths, artifact)
    path.write_text(path.read_text() + "stale\n")

    with pytest.raises(ValueError, match="pin"):
        _run(paths)

    assert json.loads(paths.state.read_text())["calls"] == []
    assert not (paths.output_dir / "predictions.csv").exists()


@pytest.mark.parametrize(
    ("artifact", "rebuild_manifest"),
    [("source", None), ("staged", None), ("candidate", None), ("staged", "1")],
)
def test_mid_run_pin_mutation_rejects_final_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    artifact: str,
    rebuild_manifest: str | None,
) -> None:
    paths = _fixture(tmp_path, monkeypatch)
    monkeypatch.setenv("PACKED_MUTATE_PIN", artifact)
    if rebuild_manifest:
        monkeypatch.setenv("PACKED_REBUILD_PIN", rebuild_manifest)

    with pytest.raises(ValueError, match="pin changed during packed execution"):
        _run(paths, workers=1)

    assert not (paths.output_dir / "predictions.csv").exists()


def test_child_failure_propagates_without_final_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _fixture(tmp_path, monkeypatch)
    monkeypatch.setenv("PACKED_FAIL_SCAN", "10")

    with pytest.raises(RuntimeError, match="stage five failed"):
        _run(paths)

    assert not (paths.output_dir / "predictions.csv").exists()
    assert (paths.output_dir / "chunks" / "staged.chunk_000.log").is_file()


def test_child_failure_cancels_work_that_has_not_started(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _fixture(tmp_path, monkeypatch, ("10", "11", "12", "13"))
    monkeypatch.setenv("PACKED_FAIL_SCAN", "10")
    monkeypatch.setenv("PACKED_SLOW_NONFAIL", "1")

    with pytest.raises(RuntimeError, match="stage five failed"):
        _run(paths, workers=1)

    state = json.loads(paths.state.read_text())
    assert state["active"] == 0
    assert state["calls"][0] == "staged.chunk_000.mgf"
    assert "staged.chunk_002.mgf" not in state["calls"]
    assert "staged.chunk_003.mgf" not in state["calls"]


def test_valid_cached_chunks_are_reassembled_without_decoding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _fixture(tmp_path, monkeypatch)
    output = _run(paths)
    calls = list(json.loads(paths.state.read_text())["calls"])
    output.unlink()
    Path(f"{output}.manifest.json").unlink()

    rebuilt = _run(paths)

    assert _read_csv(rebuilt)[1:] == [["10", "A;M|UniMod:35", "-0.0"], ["11", "", "0"]]
    assert json.loads(paths.state.read_text())["calls"] == calls


def test_stale_child_manifest_is_regenerated_not_reused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _fixture(tmp_path, monkeypatch)
    output = _run(paths)
    output.unlink()
    Path(f"{output}.manifest.json").unlink()
    child_manifest = paths.output_dir / "chunks" / "staged.chunk_000.csv.manifest.json"
    stale = json.loads(child_manifest.read_text())
    stale["cache_key"] = "stale"
    child_manifest.write_text(json.dumps(stale))
    before = len(json.loads(paths.state.read_text())["calls"])

    _run(paths)

    assert len(json.loads(paths.state.read_text())["calls"]) == before + 1


@pytest.mark.parametrize("artifact", ["output", "manifest"])
def test_invalid_existing_final_artifact_is_never_replaced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    artifact: str,
) -> None:
    paths = _fixture(tmp_path, monkeypatch)
    output = _run(paths)
    manifest = Path(f"{output}.manifest.json")
    target = output if artifact == "output" else manifest
    target.write_text(target.read_text() + "stale\n")
    before = target.read_bytes()
    calls = list(json.loads(paths.state.read_text())["calls"])

    with pytest.raises(ValueError, match="existing final"):
        _run(paths)

    assert target.read_bytes() == before
    assert json.loads(paths.state.read_text())["calls"] == calls


@pytest.mark.parametrize("artifact", ["pixi", "pixi_manifest"])
def test_missing_explicit_execution_path_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    artifact: str,
) -> None:
    paths = _fixture(tmp_path, monkeypatch)
    getattr(paths, artifact).unlink()

    with pytest.raises(FileNotFoundError, match=artifact.replace("_", " ")):
        _run(paths)

    assert not paths.output_dir.exists()
