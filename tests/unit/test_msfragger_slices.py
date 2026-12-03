"""MSFragger database slices searched as job array tasks inside FragPipe's slice script."""

import json
import os
import runpy
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphanovo.utils import msfragger_slices
from alphanovo.utils.fragpipe import slice_array_tools

# Stands in for MSFragger: records how it was called, then acts as behaviour.json says for its slice.
FAKE_MSFRAGGER = """
import json, os, sys, time
from pathlib import Path

behaviour, heap, parameters, *rest = sys.argv[1:]
index = rest[rest.index("--partial") + 1]
root = Path(behaviour).parent
record = {"heap": heap, "parameters": Path(parameters).read_text(), "infiles": rest[:-2], "cwd": os.getcwd()}
(root / f"started_{index}").write_text(json.dumps(record))
action = json.loads(Path(behaviour).read_text()).get(index, "search")
if action == "fail":
    print(f"slice {index} failed")
    sys.exit(2)
if action.startswith("wait_for_"):
    other = root / f"started_{action.removeprefix('wait_for_')}"
    deadline = time.time() + 30
    while not other.exists():
        if time.time() > deadline:
            sys.exit(3)
        time.sleep(0.05)
print(f"slice {index} searched")
"""

# Stands in for FragPipe's msfragger_pep_split.py: the module attributes the launcher relies on.
FAKE_SLICE_SCRIPT = """
import sys
from pathlib import Path

root = Path(sys.argv[1])
msfragger_cmd = [sys.executable, str(root / "msfragger.py"), str(root / "behaviour.json"), "-Xmx400G"]
tempdir_parts = [root / "parts" / str(index) for index in range(2)]
param_part_paths = [part / "fragger.params" for part in tempdir_parts]


def run_msfragger(infiles):
    raise AssertionError("FragPipe's sequential slice loop ran")


def main():
    for parameters in param_part_paths:
        parameters.parent.mkdir(parents=True)
        parameters.write_text("num_threads = 128\\n")
    run_msfragger([root / "run.mzML"])
    (root / "merged").write_text("merged")
"""


def _slices(root: Path, behaviour: dict[str, str], count: int) -> SimpleNamespace:
    (root / "msfragger.py").write_text(FAKE_MSFRAGGER)
    (root / "behaviour.json").write_text(json.dumps(behaviour))
    parts = [root / "parts" / str(index) for index in range(count)]
    for part in parts:
        part.mkdir(parents=True)
        (part / "fragger.params").write_text("database_name = slice.faa\nnum_threads = 128\n")
    command = [sys.executable, str(root / "msfragger.py"), str(root / "behaviour.json"), "-Xmx400G"]
    return SimpleNamespace(msfragger_cmd=command, param_part_paths=[part / "fragger.params" for part in parts])


def _settings(root: Path) -> dict:
    return {"heap_gb": 100, "executor": {"folder": str(root / "logs"), "cluster": "local"}, "resources": {}}


def _started(root: Path, index: int) -> dict:
    return json.loads((root / f"started_{index}").read_text())


@pytest.fixture(autouse=True)
def fast_polling(monkeypatch):
    monkeypatch.setattr(msfragger_slices, "POLL_SECONDS", 0.1)


def test_slices_run_as_concurrent_tasks_with_their_own_heap_and_threads(tmp_path, capsys):
    # Slice 0 only finishes once slice 1 has started, which a sequential loop never allows.
    module = _slices(tmp_path, {"0": "wait_for_1"}, count=2)

    msfragger_slices.search_slice_array(module, [tmp_path / "run.mzML"], _settings(tmp_path))

    for index in range(2):
        record = _started(tmp_path, index)
        assert record["heap"] == "-Xmx100G"
        assert record["parameters"] == f"database_name = slice.faa\nnum_threads = {len(os.sched_getaffinity(0))}\n"
        assert record["infiles"] == [str(tmp_path / "run.mzML")]
        assert record["cwd"] == str(tmp_path / "parts" / str(index))
    output = capsys.readouterr().out
    assert output.index("slice 0 searched") < output.index("slice 1 searched")


def test_failed_slice_raises_without_waiting_for_the_others(tmp_path, capsys):
    # Slice 0 waits for a slice that never starts, so returning early means the failure stopped the wait.
    module = _slices(tmp_path, {"0": "wait_for_9", "1": "fail"}, count=2)

    begin = time.monotonic()
    with pytest.raises(RuntimeError, match="DB split 2 failed"):
        msfragger_slices.search_slice_array(module, [tmp_path / "run.mzML"], _settings(tmp_path))

    assert time.monotonic() - begin < 20
    assert "slice 1 failed" in capsys.readouterr().out


def test_tools_folder_runs_fragpipe_script_through_the_slice_array(tmp_path, monkeypatch):
    tools = tmp_path / "tools"
    (tools / "Philosopher").mkdir(parents=True)
    (tools / "MSFragger-4.1.jar").write_text("jar")
    (tools / msfragger_slices.SLICE_SCRIPT_NAME).write_text(FAKE_SLICE_SCRIPT)
    work = tmp_path / "work"
    work.mkdir()
    _slices(work, {"0": "wait_for_1"}, count=0)
    settings = _settings(tmp_path)

    folder = slice_array_tools(tools, tmp_path / "fragpipe_tools", settings["heap_gb"], settings["executor"], {})
    # FragPipe runs the folder's slice script with its own arguments, as it runs the installed script.
    monkeypatch.setattr(sys, "argv", [str(folder / msfragger_slices.SLICE_SCRIPT_NAME), str(work)])
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    monkeypatch.delitem(sys.modules, "msfragger_pep_split", raising=False)
    runpy.run_path(str(folder / msfragger_slices.SLICE_SCRIPT_NAME), run_name="__main__")

    assert sorted(path.name for path in folder.iterdir() if path.is_symlink()) == ["MSFragger-4.1.jar", "Philosopher"]
    assert (folder / "Philosopher").resolve() == (tools / "Philosopher").resolve()
    assert _started(work, 0)["heap"] == _started(work, 1)["heap"] == "-Xmx100G"
    assert (work / "merged").read_text() == "merged"
