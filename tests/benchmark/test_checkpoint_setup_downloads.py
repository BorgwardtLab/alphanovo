import os
import subprocess
from pathlib import Path

ENV_ROOT = Path("experiments/benchmark/envs")


def _read(model: str, script: str) -> str:
    return (ENV_ROOT / model / script).read_text()


def test_instanovo_interruption_cannot_publish_or_seed_cache(tmp_path):
    transformer = b"transformer-checkpoint"
    diffusion = b"diffusion-checkpoint"
    source = _read("instanovo", "fetch.sh")
    replacements = {
        "TRANSFORMER_SIZE=379222924": f"TRANSFORMER_SIZE={len(transformer)}",
        "DIFFUSION_SIZE=690576497": f"DIFFUSION_SIZE={len(diffusion)}",
    }
    for old, new in replacements.items():
        source = source.replace(old, new)

    script = tmp_path / "fetch.sh"
    script.write_text(source)
    script.chmod(0o755)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_curl = bin_dir / "curl"
    fake_curl.write_text(
        """#!/usr/bin/env python3
import os
import sys
from pathlib import Path

args = sys.argv[1:]
output = Path(args[args.index("-o") + 1])
payload = b"diffusion-checkpoint" if "instanovoplus" in output.name else b"transformer-checkpoint"
with Path(os.environ["CURL_LOG"]).open("a") as log:
    log.write(f"{output}\\n")
existing = output.read_bytes() if output.exists() else b""
marker = Path(os.environ["FAIL_MARKER"])
if not marker.exists():
    output.write_bytes(existing + payload[len(existing):len(existing) + 3])
    marker.touch()
    raise SystemExit(56)
output.write_bytes(existing + payload[len(existing):])
"""
    )
    fake_curl.chmod(0o755)

    destination = tmp_path / "weights"
    home = tmp_path / "home"
    marker = tmp_path / "failed-once"
    curl_log = tmp_path / "curl.log"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(home),
        "FAIL_MARKER": str(marker),
        "CURL_LOG": str(curl_log),
    }
    interrupted = subprocess.run([script, destination], env=env, check=False)  # noqa: S603

    assert interrupted.returncode != 0
    assert not (destination / "instanovo-v1.2.0.ckpt").exists()
    assert (destination / "instanovo-v1.2.0.ckpt.partial").read_bytes() == transformer[:3]
    assert not (home / ".cache/instanovo/instanovo-v1.2.0.ckpt").exists()

    subprocess.run([script, destination], env=env, check=True)  # noqa: S603

    assert (destination / "instanovo-v1.2.0.ckpt").read_bytes() == transformer
    assert (destination / "instanovoplus-v1.1.0.ckpt").read_bytes() == diffusion
    assert not list(destination.glob("*.partial"))
    assert (home / ".cache/instanovo/instanovo-v1.2.0.ckpt").resolve() == (
        destination / "instanovo-v1.2.0.ckpt"
    ).resolve()

    calls_after_download = curl_log.read_text().splitlines()
    subprocess.run([script, destination], env=env, check=True)  # noqa: S603
    assert curl_log.read_text().splitlines() == calls_after_download
