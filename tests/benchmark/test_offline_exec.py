import ctypes
import os
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.benchmark import offline_exec
from experiments.benchmark.offline_exec import (
    landlock_reexec_argv,
    restricted_environment,
)

BLOCKED_X86_64_SYSCALLS = {
    41,
    42,
    43,
    44,
    45,
    46,
    47,
    48,
    49,
    50,
    51,
    52,
    54,
    55,
    288,
    299,
    307,
    321,
    425,
}

LANDLOCK_MUTATION_ACCESS = {
    "write-file",
    "remove-dir",
    "remove-file",
    "make-char",
    "make-dir",
    "make-reg",
    "make-sock",
    "make-fifo",
    "make-block",
    "make-sym",
    "refer",
    "truncate",
}


def _landlock_abi_version() -> int:
    if not hasattr(os, "uname") or os.uname().machine != "x86_64":
        return 0
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    result = libc.syscall(444, 0, 0, 1)
    return max(0, result)


LANDLOCK_ABI_VERSION = _landlock_abi_version()
SETPRIV_LANDLOCK_AVAILABLE = offline_exec._setpriv_supports_landlock()
LANDLOCK_AVAILABLE = LANDLOCK_ABI_VERSION >= offline_exec._LANDLOCK_REQUIRED_ABI and SETPRIV_LANDLOCK_AVAILABLE
BUBBLEWRAP_AVAILABLE = offline_exec._bubblewrap_available()


def test_seccomp_denies_socket_creation():
    code = (
        "import socket; "
        "from experiments.benchmark.offline_exec import install_network_filter; "
        "install_network_filter(); socket.socket()"
    )

    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )

    assert result.returncode != 0
    assert "Operation not permitted" in result.stderr


def test_seccomp_returns_eperm_for_every_blocked_syscall():
    code = f"""
import ctypes
import errno
from experiments.benchmark.offline_exec import install_network_filter

libc = ctypes.CDLL(None, use_errno=True)
install_network_filter()
for syscall_number in {sorted(BLOCKED_X86_64_SYSCALLS)!r}:
    ctypes.set_errno(0)
    result = libc.syscall(syscall_number, -1, 0, 0, 0, 0, 0)
    if result != -1 or ctypes.get_errno() != errno.EPERM:
        raise AssertionError((syscall_number, result, ctypes.get_errno()))
"""

    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(not LANDLOCK_AVAILABLE, reason="Landlock kernel or setpriv support is unavailable")
def test_landlock_command_allows_only_declared_write_tree(tmp_path: Path):
    allowed = tmp_path / "allowed"
    denied = tmp_path / "denied"
    allowed.mkdir()
    denied.mkdir()
    code = (
        "from pathlib import Path; "
        f"Path({str(allowed / 'ok')!r}).write_text('ok'); "
        f"Path({str(denied / 'blocked')!r}).write_text('blocked')"
    )
    result = subprocess.run(  # noqa: S603
        landlock_reexec_argv([sys.executable, "-c", code], [allowed], [denied]),
        capture_output=True,
        text=True,
        check=False,
    )

    assert (allowed / "ok").read_text() == "ok"
    assert not (denied / "blocked").exists()
    assert result.returncode != 0


@pytest.mark.skipif(not SETPRIV_LANDLOCK_AVAILABLE, reason="setpriv does not support Landlock")
@pytest.mark.skipif(LANDLOCK_ABI_VERSION > 0, reason="running kernel provides Landlock")
def test_landlock_command_fails_closed_when_kernel_lacks_landlock(tmp_path: Path):
    attempted_write = tmp_path / "must-not-exist"
    code = f"from pathlib import Path; Path({str(attempted_write)!r}).write_text('bad')"
    result = subprocess.run(  # noqa: S603
        landlock_reexec_argv([sys.executable, "-c", code], [tmp_path], []),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 127
    assert not attempted_write.exists()
    assert "landlock_create_ruleset failed" in result.stderr


def test_landlock_command_restricts_every_available_mutation(tmp_path: Path):
    writable = tmp_path / "writable"
    readonly = tmp_path / "readonly"
    writable.mkdir()
    readonly.mkdir()
    command = [sys.executable, "-c", "pass"]

    argv = landlock_reexec_argv(command, [writable], [readonly])

    assert argv[:2] == ["/usr/bin/setpriv", "--no-new-privs"]
    access = argv[argv.index("--landlock-access") + 1]
    access_kind, access_names = access.split(":", maxsplit=1)
    assert access_kind == "fs"
    assert set(access_names.split(",")) == LANDLOCK_MUTATION_ACCESS

    rule = argv[argv.index("--landlock-rule") + 1]
    rule_kind, rule_names, rule_path = rule.split(":", maxsplit=2)
    assert rule_kind == "path-beneath"
    assert set(rule_names.split(",")) == LANDLOCK_MUTATION_ACCESS
    assert rule_path == str(writable.resolve())
    assert argv[-(len(command) + 1) :] == ["--", *command]


def test_setpriv_landlock_probe_requires_every_requested_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setpriv = tmp_path / "setpriv"
    setpriv.write_text("")
    setpriv.chmod(0o700)
    monkeypatch.setattr(offline_exec, "_SETPRIV", setpriv)
    full_help = " ".join(("--landlock-access", "--landlock-rule", *offline_exec._LANDLOCK_MUTATION_ACCESS))
    help_outputs = iter((full_help, full_help.replace(" truncate", "")))

    def fake_run(command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        assert command == [str(setpriv), "--help"]
        assert kwargs == {
            "stdin": subprocess.DEVNULL,
            "capture_output": True,
            "text": True,
            "check": False,
        }
        return subprocess.CompletedProcess(command, 0, stdout=next(help_outputs), stderr="")

    monkeypatch.setattr(offline_exec.subprocess, "run", fake_run)

    assert offline_exec._setpriv_supports_landlock()
    assert not offline_exec._setpriv_supports_landlock()


def test_filesystem_command_uses_landlock_when_abi_query_succeeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    writable = tmp_path / "writable"
    readonly = tmp_path / "readonly"
    writable.mkdir()
    readonly.mkdir()
    command = [sys.executable, "-c", "pass"]
    monkeypatch.setattr(offline_exec, "_landlock_abi_version", lambda: 6, raising=False)
    monkeypatch.setattr(offline_exec, "_setpriv_supports_landlock", lambda: True)

    argv = offline_exec.filesystem_reexec_argv(command, [writable], [readonly])

    assert argv == landlock_reexec_argv(command, [writable], [readonly])


@pytest.mark.parametrize(("landlock_abi", "setpriv_landlock"), [(2, True), (6, False)])
def test_filesystem_command_uses_bubblewrap_when_landlock_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    landlock_abi: int,
    *,
    setpriv_landlock: bool,
) -> None:
    writable = tmp_path / "writable"
    readonly = tmp_path / "readonly"
    writable.mkdir()
    readonly.mkdir()
    monkeypatch.setattr(offline_exec, "_landlock_abi_version", lambda: landlock_abi)
    monkeypatch.setattr(offline_exec, "_setpriv_supports_landlock", lambda: setpriv_landlock, raising=False)
    monkeypatch.setattr(offline_exec, "_bubblewrap_available", lambda: True, raising=False)
    monkeypatch.setattr(offline_exec, "_nvidia_device_paths", list)

    argv = offline_exec.filesystem_reexec_argv(
        [sys.executable, "-c", "pass"],
        [writable],
        [readonly],
    )

    assert argv[0] == "/usr/bin/bwrap"


def test_filesystem_command_fails_closed_without_supported_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writable = tmp_path / "writable"
    writable.mkdir()
    monkeypatch.setattr(offline_exec, "_landlock_abi_version", lambda: 0)
    monkeypatch.setattr(offline_exec, "_bubblewrap_available", lambda: False, raising=False)

    with pytest.raises(RuntimeError, match="no supported filesystem sandbox"):
        offline_exec.filesystem_reexec_argv(
            [sys.executable, "-c", "pass"],
            [writable],
            [],
        )


def test_filesystem_command_rejects_empty_command_without_supported_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writable = tmp_path / "writable"
    writable.mkdir()
    monkeypatch.setattr(offline_exec, "_landlock_abi_version", lambda: 0)
    monkeypatch.setattr(offline_exec, "_bubblewrap_available", lambda: False)

    with pytest.raises(ValueError, match="command must not be empty"):
        offline_exec.filesystem_reexec_argv([], [writable], [])


def test_filesystem_command_builds_hardened_bubblewrap_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    writable = tmp_path / "writable"
    readonly = tmp_path / "readonly"
    writable.mkdir()
    readonly.mkdir()
    writable_alias = tmp_path / "writable-alias"
    writable_alias.symlink_to(writable, target_is_directory=True)
    command = [sys.executable, "-c", "pass"]
    monkeypatch.setattr(offline_exec, "_landlock_abi_version", lambda: 0, raising=False)
    monkeypatch.setattr(offline_exec, "_bubblewrap_available", lambda: True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    expected_devices = [Path("/dev/nvidia2"), Path("/dev/nvidiactl"), Path("/dev/nvidia-uvm")]
    monkeypatch.setattr(offline_exec, "_nvidia_device_paths", lambda: expected_devices)

    argv = offline_exec.filesystem_reexec_argv(command, [writable_alias], [readonly])

    assert argv[0] == "/usr/bin/bwrap"
    for option in (
        "--unshare-user",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-net",
        "--unshare-uts",
        "--unshare-cgroup-try",
        "--disable-userns",
        "--assert-userns-disabled",
        "--die-with-parent",
        "--new-session",
    ):
        assert argv.count(option) == 1
    assert [arg for arg in argv if arg.endswith("-try")] == ["--unshare-cgroup-try"]

    assert argv[argv.index("--ro-bind") + 1 : argv.index("--ro-bind") + 3] == ["/", "/"]
    assert argv[argv.index("--proc") + 1] == "/proc"
    assert argv[argv.index("--dev") + 1] == "/dev"
    assert argv[argv.index("--tmpfs") + 1] == str(Path("/dev") / "shm")

    device_bindings = [
        tuple(argv[index + 1 : index + 3]) for index, argument in enumerate(argv) if argument == "--dev-bind"
    ]
    assert device_bindings == [(str(path), str(path)) for path in expected_devices]
    assert ("/dev", "/dev") not in device_bindings
    assert all("nvidia-uvm-tools" not in binding for binding in device_bindings)
    assert all("nvidia-caps" not in binding for binding in device_bindings)
    assert "--dev-bind-try" not in argv

    writable_binding = argv[argv.index("--bind") + 1 : argv.index("--bind") + 3]
    assert writable_binding == [str(writable.resolve()), str(writable.resolve())]
    assert argv[-(len(command) + 1) :] == ["--", *command]


@pytest.mark.parametrize("path_kind", ["missing", "file"])
def test_filesystem_command_rejects_non_directory_writable_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path_kind: str
):
    writable = tmp_path / path_kind
    if path_kind == "file":
        writable.write_text("not a directory")
    monkeypatch.setattr(offline_exec, "_landlock_abi_version", lambda: 0, raising=False)

    with pytest.raises(ValueError, match="writable"):
        offline_exec.filesystem_reexec_argv([sys.executable, "-c", "pass"], [writable], [])


@pytest.mark.parametrize(
    "writable",
    [Path("/"), Path("/proc/self"), offline_exec._DEV_ROOT / "shm", Path("/sys/kernel"), Path("/run")],
)
def test_filesystem_command_rejects_writable_system_mounts(writable: Path) -> None:
    with pytest.raises(ValueError, match="protected system path"):
        offline_exec.filesystem_reexec_argv([sys.executable, "-c", "pass"], [writable], [])


def test_filesystem_command_rejects_nested_writable_roots(tmp_path: Path) -> None:
    writable = tmp_path / "writable"
    nested = writable / "nested"
    nested.mkdir(parents=True)

    with pytest.raises(ValueError, match="writable paths overlap"):
        offline_exec.filesystem_reexec_argv(
            [sys.executable, "-c", "pass"],
            [writable, nested],
            [],
        )


@pytest.mark.parametrize("readonly_location", ["inside", "outside"])
def test_filesystem_command_rejects_writable_readonly_overlap(
    tmp_path: Path,
    readonly_location: str,
) -> None:
    writable = tmp_path / "tree" / "writable"
    writable.mkdir(parents=True)
    if readonly_location == "inside":
        readonly = writable / "input.mgf"
        readonly.touch()
    else:
        readonly = tmp_path / "tree"

    with pytest.raises(ValueError, match="writable and read-only paths overlap"):
        offline_exec.filesystem_reexec_argv(
            [sys.executable, "-c", "pass"],
            [writable],
            [readonly],
        )


@pytest.mark.parametrize("visible_devices", [None, "", "GPU-deadbeef", "0,one", "0,,1"])
def test_nvidia_device_discovery_rejects_missing_or_nonnumeric_allocation(
    monkeypatch: pytest.MonkeyPatch,
    visible_devices: str | None,
) -> None:
    if visible_devices is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible_devices)

    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        offline_exec._nvidia_device_paths()


@pytest.mark.parametrize("device_kind", ["symlink", "directory", "missing"])
def test_nvidia_device_discovery_rejects_unsafe_allocated_device(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    device_kind: str,
) -> None:
    monkeypatch.setattr(offline_exec, "_DEV_ROOT", tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    device = tmp_path / "nvidia0"
    if device_kind == "symlink":
        device.symlink_to("/dev/null")
    elif device_kind == "directory":
        device.mkdir()

    with pytest.raises(ValueError, match="NVIDIA device"):
        offline_exec._nvidia_device_paths()


@pytest.mark.skipif(not BUBBLEWRAP_AVAILABLE, reason="/usr/bin/bwrap is unavailable")
def test_bubblewrap_fallback_isolates_writes_or_fails_before_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    allowed = tmp_path / "allowed"
    denied = tmp_path / "denied"
    allowed.mkdir()
    denied.mkdir()
    entered = allowed / "entered"
    blocked = denied / "blocked"
    code = (
        "from pathlib import Path; "
        f"Path({str(entered)!r}).write_text('entered'); "
        f"Path({str(blocked)!r}).write_text('blocked')"
    )
    monkeypatch.setattr(offline_exec, "_landlock_abi_version", lambda: 0, raising=False)
    monkeypatch.setattr(offline_exec, "_nvidia_device_paths", list)

    result = subprocess.run(  # noqa: S603
        offline_exec.filesystem_reexec_argv([sys.executable, "-c", code], [allowed], [denied]),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert not blocked.exists()
    if entered.exists():
        assert entered.read_text() == "entered"
        assert str(blocked) in result.stderr
        assert "Permission denied" in result.stderr or "Read-only file system" in result.stderr
    else:
        known_capability_errors = (
            "No permissions to create new namespace",
            "Creating new namespace failed: No space left on device",
            "Creating new namespace failed: Operation not permitted",
            "Creating new namespace failed: nesting depth or /proc/sys/user/max_*_namespaces exceeded (ENOSPC)",
        )
        assert any(message in result.stderr for message in known_capability_errors), result.stderr
        pytest.skip("host cannot create the required Bubblewrap namespace")


@pytest.mark.parametrize("path_kind", ["missing", "file"])
def test_landlock_command_rejects_non_directory_writable_path(tmp_path: Path, path_kind: str):
    writable = tmp_path / path_kind
    if path_kind == "file":
        writable.write_text("not a directory")
    with pytest.raises(ValueError, match="writable"):
        landlock_reexec_argv([sys.executable, "-c", "pass"], [writable], [])


def test_restricted_environment_drops_credentials_and_preserves_runtime_values(
    tmp_path: Path,
):
    preserved = {
        "PATH": "/bin",
        "LD_LIBRARY_PATH": "/lib",
        "CUDA_VISIBLE_DEVICES": "0",
        "SLURM_JOB_ID": "123",
        "SLURM_ARRAY_JOB_ID": "456",
        "SLURM_ARRAY_TASK_ID": "7",
        "NVIDIA_VISIBLE_DEVICES": "GPU-abc",
    }
    discarded = {
        "HTTP_PROXY": "proxy.invalid:8080",
        "http_proxy": "proxy.invalid:8080",
        "NO_PROXY": "localhost",
        "no_proxy": "localhost",
        "AWS_SECRET_ACCESS_KEY": "secret",
        "GITHUB_TOKEN": "secret",
        "HF_TOKEN": "secret",
        "SSH_AUTH_SOCK": str(tmp_path / "agent.sock"),
        "GOOGLE_APPLICATION_CREDENTIALS": str(tmp_path / "cloud.json"),
        "OPENAI_API_KEY": "secret",
    }

    env = restricted_environment({**preserved, **discarded}, tmp_path)

    assert {name: env[name] for name in preserved} == preserved
    assert discarded.keys().isdisjoint(env)
    assert env["HOME"] == str(tmp_path)
    assert env["TMPDIR"] == str(tmp_path)
    assert env["WANDB_MODE"] == "offline"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["PIP_NO_INDEX"] == "1"

    cache_variables = {
        "XDG_CACHE_HOME",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "TRANSFORMERS_CACHE",
        "HF_DATASETS_CACHE",
        "TORCH_HOME",
        "TORCH_EXTENSIONS_DIR",
        "TRITON_CACHE_DIR",
    }
    for variable in cache_variables:
        assert Path(env[variable]).is_relative_to(tmp_path)


def test_close_inherited_fds_preserves_standard_streams():
    inherited_fd, write_fd = os.pipe()
    code = f"""
import errno
import os
from experiments.benchmark.offline_exec import close_inherited_fds

close_inherited_fds()
try:
    os.fstat({inherited_fd})
except OSError as error:
    if error.errno != errno.EBADF:
        raise
else:
    raise AssertionError("inherited descriptor remained open")
print("standard streams remain open")
"""
    try:
        result = subprocess.run(  # noqa: S603
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
            pass_fds=(inherited_fd,),
        )
    finally:
        os.close(inherited_fd)
        os.close(write_fd)

    assert result.returncode == 0, result.stderr
    assert result.stdout == "standard streams remain open\n"
