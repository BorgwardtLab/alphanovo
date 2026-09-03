from pathlib import Path

import yaml


def test_suite_launcher_constraints():
    doc = yaml.safe_load(Path("config/inference/benchmark_suite.yaml").read_text())
    s = doc["compute"]["submitit"]
    assert s == {
        "array_parallelism": 4,
        "cpus_per_task": 10,
        "mem_gb": 250,
        "timeout_min": 480,
        "partition": "p.hpcl91,p.hpcl94g",
        "job_name": "bench_alphanovo",
        "folder": "logs/benchmark/submitit",
        "gres": "gpu:h100:1",
    }
