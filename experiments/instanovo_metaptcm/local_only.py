"""Run a Python entry point with remote socket access disabled before imports."""

import ipaddress
import runpy
import socket
import sys
from pathlib import Path


def is_loopback(host: str | bytes | None) -> bool:
    if isinstance(host, bytes):
        host = host.decode("ascii")
    if host in {None, "", "localhost"}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def deny_remote_network(event: str, args: tuple) -> None:
    if event == "socket.getaddrinfo" and not is_loopback(args[0]):
        raise PermissionError("Remote DNS is disabled for this local trial")
    if event not in {"socket.connect", "socket.sendto"}:
        return
    connection = args[0]
    assert isinstance(connection, socket.socket)
    if connection.family not in {socket.AF_INET, socket.AF_INET6}:
        return
    address = args[-1]
    assert isinstance(address, tuple)
    if not is_loopback(address[0]):
        raise PermissionError("Remote connections are disabled for this local trial")


def main() -> None:
    assert len(sys.argv) >= 2, "a Python entry point is required"
    entrypoint = Path(sys.argv[1]).resolve(strict=True)
    assert entrypoint.is_file()
    sys.argv = [str(entrypoint), *sys.argv[2:]]
    sys.path.insert(0, str(entrypoint.parent))
    sys.addaudithook(deny_remote_network)
    runpy.run_path(str(entrypoint), run_name="__main__")


if __name__ == "__main__":
    main()
