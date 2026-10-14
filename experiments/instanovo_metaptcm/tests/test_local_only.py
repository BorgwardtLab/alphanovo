import subprocess
import sys
from pathlib import Path


def test_remote_dns_tcp_and_udp_are_blocked_before_connect(tmp_path):
    script = tmp_path / "probe.py"
    script.write_text(
        "import socket\n"
        "checks = [lambda: socket.getaddrinfo('example.com', 443), "
        "lambda: socket.socket().connect(('192.0.2.1', 443)), "
        "lambda: socket.socket(type=socket.SOCK_DGRAM).sendto(b'x', ('192.0.2.1', 53))]\n"
        "for check in checks:\n"
        "    try:\n"
        "        check()\n"
        "    except PermissionError:\n"
        "        print('blocked')\n"
        "    else:\n"
        "        raise AssertionError('remote connection was allowed')\n"
    )
    launcher = Path(__file__).resolve().parents[1] / "local_only.py"
    result = subprocess.run(
        [sys.executable, str(launcher), str(script)],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.stdout.splitlines() == ["blocked"] * 3
    assert result.stderr == ""


def test_loopback_and_unix_sockets_remain_available(tmp_path):
    script = tmp_path / "probe.py"
    script.write_text(
        "import socket\n"
        "with socket.socket() as server:\n"
        "    server.bind(('127.0.0.1', 0))\n"
        "    server.listen(1)\n"
        "    with socket.socket() as client:\n"
        "        client.connect(server.getsockname())\n"
        "        peer, _ = server.accept()\n"
        "        peer.close()\n"
        "left, right = socket.socketpair()\n"
        "left.close()\n"
        "right.close()\n"
        "print('local works')\n"
    )
    launcher = Path(__file__).resolve().parents[1] / "local_only.py"
    result = subprocess.run(
        [sys.executable, str(launcher), str(script)],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.stdout.strip() == "local works"
    assert result.stderr == ""
