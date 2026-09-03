import hashlib
import os
import subprocess
from pathlib import Path

ENV_ROOT = Path("experiments/benchmark/envs")


def _read(model: str, script: str) -> str:
    return (ENV_ROOT / model / script).read_text()


def test_instanovo_pins_release_digests_and_links_only_verified_finals():
    script = _read("instanovo", "fetch.sh")

    assert "TRANSFORMER_SIZE=379222924" in script
    assert 'TRANSFORMER_SHA256="60fc0a964328be8dd07d53eca84ac0b41afedd73ecc3e04cbba2fd4c3b9da51a"' in script
    assert "DIFFUSION_SIZE=690576497" in script
    assert 'DIFFUSION_SHA256="f2ad1cceed907e1a2afe0e7a0d0b09df255f9776e89237ad65f30479a2e1e78a"' in script
    assert 'local partial="${output}.partial"' in script
    assert 'curl -fL --retry 3 --retry-delay 5 -C - -o "$partial" "$url"' in script
    assert script.index('verify_checkpoint "$partial"') < script.index('mv -f -- "$partial" "$output"')
    assert script.count('verify_checkpoint "$partial" "$expected_size" "$expected_sha256"') == 2
    assert "discarding completed but unverified partial before a clean retry" in script
    assert script.index('verify_checkpoint "$DEST/instanovo-v1.2.0.ckpt"') < script.index(
        'ln -sfn "$DEST/instanovo-v1.2.0.ckpt"'
    )
    assert script.index('verify_checkpoint "$DEST/instanovoplus-v1.1.0.ckpt"') < script.index(
        'ln -sfn "$DEST/instanovoplus-v1.1.0.ckpt"'
    )


def test_adanovo_resumes_partial_and_validates_authoritative_size_before_publish():
    script = _read("adanovo", "setup.sh")

    assert "CKPT_SIZE=265411994" in script
    assert 'CKPT_PARTIAL="${CKPT_PATH}.partial"' in script
    assert "publishes no trustworthy checkpoint checksum" in script
    assert 'curl -L --fail --retry 3 --retry-delay 5 -C - -o "${CKPT_PARTIAL}"' in script
    assert script.index('verify_checkpoint_size "$CKPT_PARTIAL"') < script.index(
        'mv -f -- "$CKPT_PARTIAL" "$CKPT_PATH"'
    )
    assert script.count('verify_checkpoint_size "$CKPT_PARTIAL"') == 2
    assert "discarding completed but size-invalid partial before a clean retry" in script


def test_contranovo_never_treats_an_unverifiable_final_as_a_completed_cache():
    script = _read("contranovo", "setup.sh")
    fetch = script[script.index("# Fetch the checkpoint (Google Drive).") : script.index("# Optional:")]

    assert 'CKPT_PARTIAL="${CKPT_PATH}.partial"' in fetch
    assert "publishes no trustworthy checkpoint checksum or exact size" in fetch
    assert '"${GDOWN[@]}" --continue "${CKPT_URL}" -O "${CKPT_PARTIAL}"' in fetch
    assert 'if [[ ! -s "$CKPT_PARTIAL" || -L "$CKPT_PARTIAL" ]]' in fetch
    assert fetch.index('mv -f -- "$CKPT_PARTIAL" "$CKPT_PATH"') < fetch.index('ln -sfn "$CKPT_PATH"')
    assert 'if [[ ! -s "${DEST_DIR}/ContraNovo.ckpt" ]]' not in fetch
    assert 'if [[ -e "$CKPT_PARTIAL" && ( ! -f "$CKPT_PARTIAL" || -L "$CKPT_PARTIAL" ) ]]' in fetch


def test_helixnovo_verifies_pinned_archive_before_atomic_publish():
    script = _read("helixnovo", "setup.sh")

    assert "ARCHIVE_SIZE=1558588729" in script
    assert 'ARCHIVE_SHA256="3fc4d9c1b7774bec43cf664e51ecfc8cebc6fa7aba07da9a6057a5a6d2117f97"' in script
    assert 'ARCHIVE_PARTIAL="${ARCHIVE}.partial"' in script
    assert 'curl -L --fail --retry 3 --retry-delay 10 -C - -o "$ARCHIVE_PARTIAL"' in script
    assert script.index('verify_archive "$ARCHIVE_PARTIAL"') < script.index('mv -f -- "$ARCHIVE_PARTIAL" "$ARCHIVE"')
    assert script.index('mv -f -- "$ARCHIVE_PARTIAL" "$ARCHIVE"') < script.index(
        "experiments.benchmark.pihelixnovo_checkpoint"
    )
    assert script.count('verify_archive "$ARCHIVE_PARTIAL"') == 2
    assert "discarding completed but unverified archive partial before a clean retry" in script


def test_instanovo_interruption_cannot_publish_or_seed_cache(tmp_path):
    transformer = b"transformer-checkpoint"
    diffusion = b"diffusion-checkpoint"
    source = _read("instanovo", "fetch.sh")
    replacements = {
        "TRANSFORMER_SIZE=379222924": f"TRANSFORMER_SIZE={len(transformer)}",
        "60fc0a964328be8dd07d53eca84ac0b41afedd73ecc3e04cbba2fd4c3b9da51a": hashlib.sha256(transformer).hexdigest(),
        "DIFFUSION_SIZE=690576497": f"DIFFUSION_SIZE={len(diffusion)}",
        "f2ad1cceed907e1a2afe0e7a0d0b09df255f9776e89237ad65f30479a2e1e78a": hashlib.sha256(diffusion).hexdigest(),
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

    (destination / "instanovo-v1.2.0.ckpt").write_bytes(b"x" * len(transformer))
    (destination / "instanovo-v1.2.0.ckpt.partial").write_bytes(b"y" * len(transformer))
    subprocess.run([script, destination], env=env, check=True)  # noqa: S603
    assert (destination / "instanovo-v1.2.0.ckpt").read_bytes() == transformer
    assert len(curl_log.read_text().splitlines()) == len(calls_after_download) + 1
