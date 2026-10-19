"""Repository signal-handler preservation and checkpoint discovery contracts."""

import importlib
import signal

import pytest

from alphanovo.runtime.controller import find_latest_checkpoint
from alphanovo.utils import callbacks


def test_signal_handlers_not_modified_by_callbacks():
    handlers = {name: signal.getsignal(name) for name in (signal.SIGUSR1, signal.SIGTERM)}

    importlib.reload(callbacks)

    assert {name: signal.getsignal(name) for name in handlers} == handlers


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (["hpc_ckpt_1_0.ckpt"], "hpc_ckpt_1_0.ckpt"),
        (["hpc_ckpt_1_0.ckpt", "last.ckpt"], "last.ckpt"),
        (["model-epoch01-step1000.ckpt"], "model-epoch01-step1000.ckpt"),
        ([], None),
    ],
)
def test_checkpoint_discovery(tmp_path, names, expected):
    for name in names:
        (tmp_path / name).touch()

    result = find_latest_checkpoint(tmp_path)

    assert result == (str(tmp_path / expected) if expected else None)


def test_checkpoint_discovery_handles_nonexistent_directory(tmp_path):
    assert find_latest_checkpoint(tmp_path / "missing") is None
