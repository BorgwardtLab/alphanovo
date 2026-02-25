#!/usr/bin/env python3
"""Boot script for Koina inside Apptainer.

Replaces the default ``/models/start.py`` entrypoint to load only the two
Prosit models needed for Winnow scoring (HCD intensity + iRT).  The stock
entrypoint passes ``MODEL_PATTERN`` to ``glob()`` which does not support
``|``-separated patterns, so we call ``recursive_dependency_symlink`` once
per model instead.

Run inside the container via::

    apptainer exec ... python3 /mnt/boot_koina.py
"""

import os
import subprocess
import sys
import time

os.chdir("/models")
sys.path.insert(0, "/models")
from start import clean_repo, find_and_download, recursive_dependency_symlink

MODELS = ["Prosit_2020_intensity_HCD", "Prosit_2019_irt"]

print("=== boot_koina.py ===")
print(f"Setting up models: {MODELS}")

clean_repo(True)
for model in MODELS:
    print(f"Linking {model} and dependencies...")
    recursive_dependency_symlink(model)

print("Downloading model weights...")
find_and_download()

# Start USI proxy
print("Starting USI proxy...")
usi_proxy = subprocess.Popen(["/models/usi_proxy"])
time.sleep(1)

triton_cmd = [
    "tritonserver",
    "--model-repository=/models/repo",
    "--allow-grpc=true",
    "--grpc-port=8500",
    "--allow-http=true",
    "--allow-metrics=true",
    "--allow-cpu-metrics=true",
    "--allow-gpu-metrics=true",
    "--metrics-port=8502",
    "--rate-limit",
    "execution_count",
    "--cuda-memory-pool-byte-size",
    "0:536870912",
    "--grpc-infer-response-compression-level",
    "high",
]

if usi_proxy.poll() is None:
    print("Starting Triton on port 8503...")
    triton = subprocess.Popen(triton_cmd + ["--http-port=8503"])
    while True:
        time.sleep(15)
        if triton.poll() is not None:
            print("Triton exited, killing USI Proxy")
            usi_proxy.kill()
            os._exit(1)
        elif usi_proxy.poll() is not None:
            print("USI Proxy died, restarting")
            usi_proxy = subprocess.Popen(["/models/usi_proxy"])
else:
    print("USI proxy failed, starting Triton on port 8501...")
    subprocess.run(triton_cmd + ["--http-port=8501"], check=True)
