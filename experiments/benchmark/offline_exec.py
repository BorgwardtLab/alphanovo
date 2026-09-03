import ctypes
import errno
import os
import stat
import subprocess
from collections.abc import Mapping
from pathlib import Path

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

_AUDIT_ARCH_X86_64 = 0xC000003E
_X32_SYSCALL_BIT = 0x40000000

_BPF_LD = 0x00
_BPF_W = 0x00
_BPF_ABS = 0x20
_BPF_JMP = 0x05
_BPF_JEQ = 0x10
_BPF_JGE = 0x30
_BPF_K = 0x00
_BPF_RET = 0x06

_SECCOMP_RET_KILL_PROCESS = 0x80000000
_SECCOMP_RET_ERRNO = 0x00050000
_SECCOMP_RET_ALLOW = 0x7FFF0000

_PR_SET_NO_NEW_PRIVS = 38
_PR_SET_SECCOMP = 22
_SECCOMP_MODE_FILTER = 2

_LANDLOCK_CREATE_RULESET_X86_64 = 444
_LANDLOCK_CREATE_RULESET_VERSION = 1
_LANDLOCK_REQUIRED_ABI = 3
_DEV_ROOT = Path("/dev")
_DEV_SHM = str(_DEV_ROOT / "shm")
_PROTECTED_SYSTEM_PATHS = tuple(Path(path) for path in ("/proc", "/dev", "/sys", "/run"))
_SETPRIV = Path("/usr/bin/setpriv")
_BUBBLEWRAP = Path("/usr/bin/bwrap")

_LANDLOCK_MUTATION_ACCESS = (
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
)
_SETPRIV_LANDLOCK_HELP_TERMS = (
    "--landlock-access",
    "--landlock-rule",
    *_LANDLOCK_MUTATION_ACCESS,
)

_ENVIRONMENT_ALLOWLIST = (
    "PATH",
    "LD_LIBRARY_PATH",
    "CUDA_VISIBLE_DEVICES",
    "SLURM_JOB_ID",
    "SLURM_ARRAY_JOB_ID",
    "SLURM_ARRAY_TASK_ID",
    "NVIDIA_VISIBLE_DEVICES",
)


class _SockFilter(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_ushort),
        ("jt", ctypes.c_ubyte),
        ("jf", ctypes.c_ubyte),
        ("k", ctypes.c_uint32),
    ]


class _SockFprog(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_ushort),
        ("filters", ctypes.POINTER(_SockFilter)),
    ]


def _statement(code: int, value: int) -> _SockFilter:
    return _SockFilter(code=code, jt=0, jf=0, k=value)


def _jump(code: int, value: int, jump_true: int, jump_false: int) -> _SockFilter:
    return _SockFilter(code=code, jt=jump_true, jf=jump_false, k=value)


def _raise_prctl_error(operation: str) -> None:
    error_number = ctypes.get_errno()
    message = os.strerror(error_number) if error_number else "unknown error"
    raise RuntimeError(f"{operation} failed: {message}")


def install_network_filter() -> None:
    """Install a fail-closed x86_64 seccomp network filter.

    Raises
    ------
    RuntimeError
        If the process is not x86_64 or the kernel rejects ``no_new_privs`` or
        the seccomp filter.
    """
    try:
        machine = os.uname().machine
    except AttributeError as error:
        raise RuntimeError("seccomp isolation requires Linux x86_64") from error
    if machine != "x86_64":
        raise RuntimeError(f"unsupported seccomp architecture: {machine}")

    load_word = _BPF_LD | _BPF_W | _BPF_ABS
    jump_equal = _BPF_JMP | _BPF_JEQ | _BPF_K
    jump_greater_equal = _BPF_JMP | _BPF_JGE | _BPF_K
    return_value = _BPF_RET | _BPF_K
    deny = _SECCOMP_RET_ERRNO | errno.EPERM

    filters = [
        _statement(load_word, 4),
        _jump(jump_equal, _AUDIT_ARCH_X86_64, 1, 0),
        _statement(return_value, _SECCOMP_RET_KILL_PROCESS),
        _statement(load_word, 0),
        _jump(jump_greater_equal, _X32_SYSCALL_BIT, 0, 1),
        _statement(return_value, deny),
    ]
    for syscall_number in sorted(BLOCKED_X86_64_SYSCALLS):
        filters.extend(
            (
                _jump(jump_equal, syscall_number, 0, 1),
                _statement(return_value, deny),
            )
        )
    filters.append(_statement(return_value, _SECCOMP_RET_ALLOW))

    filter_array = (_SockFilter * len(filters))(*filters)
    program = _SockFprog(
        length=len(filter_array),
        filters=ctypes.cast(filter_array, ctypes.POINTER(_SockFilter)),
    )
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.restype = ctypes.c_int

    ctypes.set_errno(0)
    if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        _raise_prctl_error("PR_SET_NO_NEW_PRIVS")

    ctypes.set_errno(0)
    if libc.prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.byref(program), 0, 0) != 0:
        _raise_prctl_error("PR_SET_SECCOMP")


def _resolve_writable_directories(writable: list[Path]) -> list[Path]:
    resolved_writable = []
    for path in writable:
        try:
            resolved = path.resolve(strict=True)
        except (OSError, RuntimeError) as error:
            raise ValueError(f"writable path does not exist: {path}") from error
        if not resolved.is_dir():
            raise ValueError(f"writable path is not a directory: {path}")
        resolved_writable.append(resolved)
    return resolved_writable


def _resolve_readonly_paths(readonly: list[Path]) -> list[Path]:
    resolved_readonly = []
    for path in readonly:
        try:
            resolved = path.resolve(strict=True)
        except (OSError, RuntimeError) as error:
            raise ValueError(f"read-only path does not exist: {path}") from error
        if not (resolved.is_file() or resolved.is_dir()):
            raise ValueError(f"read-only path is not a regular file or directory: {path}")
        resolved_readonly.append(resolved)
    return resolved_readonly


def _paths_overlap(left: Path, right: Path) -> bool:
    return left == right or left.is_relative_to(right) or right.is_relative_to(left)


def _resolve_isolation_paths(writable: list[Path], readonly: list[Path]) -> tuple[list[Path], list[Path]]:
    resolved_writable = _resolve_writable_directories(writable)
    resolved_readonly = _resolve_readonly_paths(readonly)

    for writable_path in resolved_writable:
        for protected_path in _PROTECTED_SYSTEM_PATHS:
            if _paths_overlap(writable_path, protected_path):
                raise ValueError(f"writable path overlaps protected system path {protected_path}: {writable_path}")

    for index, writable_path in enumerate(resolved_writable):
        for other_writable in resolved_writable[index + 1 :]:
            if _paths_overlap(writable_path, other_writable):
                raise ValueError(f"writable paths overlap: {writable_path} and {other_writable}")

    for writable_path in resolved_writable:
        for readonly_path in resolved_readonly:
            if _paths_overlap(writable_path, readonly_path):
                raise ValueError(f"writable and read-only paths overlap: {writable_path} and {readonly_path}")

    return resolved_writable, resolved_readonly


def landlock_reexec_argv(command: list[str], writable: list[Path], readonly: list[Path]) -> list[str]:
    """Construct a fail-closed ``setpriv`` Landlock re-exec command.

    Parameters
    ----------
    command : list[str]
        Command and arguments to execute after applying Landlock.
    writable : list[pathlib.Path]
        Existing directory trees in which filesystem mutation is permitted.
    readonly : list[pathlib.Path]
        Existing trusted input files and directories that must not overlap any
        writable tree.

    Returns
    -------
    list[str]
        Argument vector invoking ``/usr/bin/setpriv`` with Landlock enabled.

    Raises
    ------
    ValueError
        If the command is empty or a writable path is missing or not a
        directory.
    """
    if not command:
        raise ValueError("command must not be empty")

    resolved_writable, _ = _resolve_isolation_paths(writable, readonly)

    mutation_access = ",".join(_LANDLOCK_MUTATION_ACCESS)
    argv = [
        str(_SETPRIV),
        "--no-new-privs",
        "--landlock-access",
        f"fs:{mutation_access}",
    ]
    for path in resolved_writable:
        argv.extend(
            [
                "--landlock-rule",
                f"path-beneath:{mutation_access}:{path}",
            ]
        )
    return [*argv, "--", *command]


def _landlock_abi_version() -> int:
    if not hasattr(os, "uname") or os.uname().machine != "x86_64":
        return 0
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    version = libc.syscall(
        _LANDLOCK_CREATE_RULESET_X86_64,
        0,
        0,
        _LANDLOCK_CREATE_RULESET_VERSION,
    )
    return max(0, version)


def _setpriv_supports_landlock() -> bool:
    if not _SETPRIV.is_file() or not os.access(_SETPRIV, os.X_OK):
        return False
    try:
        result = subprocess.run(  # noqa: S603
            [str(_SETPRIV), "--help"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return False
    return result.returncode == 0 and all(term in result.stdout for term in _SETPRIV_LANDLOCK_HELP_TERMS)


def _bubblewrap_available() -> bool:
    return _BUBBLEWRAP.is_file() and os.access(_BUBBLEWRAP, os.X_OK)


def _nvidia_device_paths() -> list[Path]:
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible_devices:
        raise ValueError("CUDA_VISIBLE_DEVICES must contain numeric allocated devices")
    device_tokens = visible_devices.split(",")
    if any(not token.isascii() or not token.isdecimal() for token in device_tokens):
        raise ValueError("CUDA_VISIBLE_DEVICES must contain only comma-separated numeric devices")
    device_numbers = [int(token) for token in device_tokens]
    if len(device_numbers) != len(set(device_numbers)):
        raise ValueError("CUDA_VISIBLE_DEVICES contains duplicate allocated devices")

    devices = [*(_DEV_ROOT / f"nvidia{number}" for number in device_numbers)]
    devices.extend((_DEV_ROOT / "nvidiactl", _DEV_ROOT / "nvidia-uvm"))
    for path in devices:
        try:
            metadata = path.lstat()
        except OSError as error:
            raise ValueError(f"required NVIDIA device is absent: {path}") from error
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISCHR(metadata.st_mode):
            raise ValueError(f"NVIDIA device is not a character device: {path}")
    return devices


def _bubblewrap_reexec_argv(command: list[str], writable: list[Path], readonly: list[Path]) -> list[str]:
    if not command:
        raise ValueError("command must not be empty")

    resolved_writable, _ = _resolve_isolation_paths(writable, readonly)
    argv = [
        str(_BUBBLEWRAP),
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
        "--ro-bind",
        "/",
        "/",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        _DEV_SHM,
    ]
    for path in _nvidia_device_paths():
        argv.extend(["--dev-bind", str(path), str(path)])
    for path in resolved_writable:
        argv.extend(["--bind", str(path), str(path)])
    return [*argv, "--", *command]


def filesystem_reexec_argv(command: list[str], writable: list[Path], readonly: list[Path]) -> list[str]:
    """Construct the strongest available fail-closed filesystem sandbox command.

    Parameters
    ----------
    command : list[str]
        Command and arguments to execute after applying filesystem isolation.
    writable : list[pathlib.Path]
        Existing directory trees in which filesystem mutation is permitted.
    readonly : list[pathlib.Path]
        Existing trusted input files and directories that must remain outside
        every writable tree.

    Returns
    -------
    list[str]
        A Landlock ``setpriv`` argv when both its userspace support and the
        kernel ABI are available; otherwise a hardened Bubblewrap argv.

    Raises
    ------
    ValueError
        If the command is empty or any isolation path is invalid.
    RuntimeError
        If neither supported filesystem sandbox backend is available.
    """
    if not command:
        raise ValueError("command must not be empty")
    landlock_abi = _landlock_abi_version()
    if landlock_abi >= _LANDLOCK_REQUIRED_ABI and _setpriv_supports_landlock():
        return landlock_reexec_argv(command, writable, readonly)
    if _bubblewrap_available():
        return _bubblewrap_reexec_argv(command, writable, readonly)
    _resolve_isolation_paths(writable, readonly)
    if landlock_abi == 0:
        reason = "the kernel lacks Landlock support and Bubblewrap is unavailable"
    elif landlock_abi < _LANDLOCK_REQUIRED_ABI:
        reason = (
            f"kernel Landlock ABI {landlock_abi} is below required ABI {_LANDLOCK_REQUIRED_ABI} "
            "and Bubblewrap is unavailable"
        )
    else:
        reason = "setpriv lacks Landlock support and Bubblewrap is unavailable"
    raise RuntimeError(f"no supported filesystem sandbox: {reason}")


def restricted_environment(source: Mapping[str, str], temp_dir: Path) -> dict[str, str]:
    """Build an offline environment containing only approved source values.

    Parameters
    ----------
    source : collections.abc.Mapping[str, str]
        Source environment. Only runtime values on the allowlist are copied.
    temp_dir : pathlib.Path
        Writable temporary tree used for home and cache paths.

    Returns
    -------
    dict[str, str]
        Restricted subprocess environment.
    """
    temp_dir = temp_dir.resolve()
    cache_dir = temp_dir / "cache"
    huggingface_dir = cache_dir / "huggingface"
    torch_dir = cache_dir / "torch"

    environment = {name: source[name] for name in _ENVIRONMENT_ALLOWLIST if name in source}
    environment.update(
        {
            "HOME": str(temp_dir),
            "TMPDIR": str(temp_dir),
            "XDG_CACHE_HOME": str(cache_dir),
            "HF_HOME": str(huggingface_dir),
            "HF_HUB_CACHE": str(huggingface_dir / "hub"),
            "HUGGINGFACE_HUB_CACHE": str(huggingface_dir / "hub"),
            "TRANSFORMERS_CACHE": str(huggingface_dir / "transformers"),
            "HF_DATASETS_CACHE": str(huggingface_dir / "datasets"),
            "TORCH_HOME": str(torch_dir),
            "TORCH_EXTENSIONS_DIR": str(torch_dir / "extensions"),
            "TRITON_CACHE_DIR": str(cache_dir / "triton"),
            "WANDB_MODE": "offline",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PIP_NO_INDEX": "1",
        }
    )
    return environment


def close_inherited_fds() -> None:
    """Close every open file descriptor except standard input/output/error.

    Raises
    ------
    RuntimeError
        If open descriptors cannot be enumerated or closed.
    """
    try:
        descriptors = [int(name) for name in os.listdir("/proc/self/fd")]
    except (OSError, ValueError) as error:
        raise RuntimeError("failed to enumerate inherited file descriptors") from error

    for descriptor in descriptors:
        if descriptor < 3:
            continue
        try:
            os.close(descriptor)
        except OSError as error:
            if error.errno != errno.EBADF:
                raise RuntimeError(f"failed to close inherited file descriptor {descriptor}") from error
