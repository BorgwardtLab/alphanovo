"""Minimal sealed imputer records retain runtime safety boundaries."""

import json

import pytest

from experiments.benchmark.refinenovo_native import ARCHITECTURES, load_artifact


@pytest.mark.parametrize(
    "violation",
    ["architectures", "relative_library", "outside_library", "missing_library", "manifest", "library", "directory"],
)
def test_minimal_artifact_retains_runtime_boundaries(tmp_path, violation):
    directory = tmp_path / "artifact"
    directory.mkdir()
    library = directory / "imputer_fn.so"
    library.write_bytes(b"library fixture; artifact loading does not import native code")
    manifest = directory / "manifest.json"
    payload = {
        "schema_version": 1,
        "kind": "refinenovo_immutable_imputer",
        "library": {"path": str(library)},
        "build": {"architectures": ARCHITECTURES},
    }
    manifest.write_text(json.dumps(payload))
    library.chmod(0o444)
    manifest.chmod(0o444)
    directory.chmod(0o555)
    try:
        # No historical sources or toolchain record is needed to select a sealed
        # library, but relaxing that metadata must not relax runtime safeguards.
        load_artifact(manifest)
        if violation in {"manifest", "library", "directory"}:
            {"manifest": manifest, "library": library, "directory": directory}[violation].chmod(0o755)
        else:
            directory.chmod(0o755)
            manifest.chmod(0o644)
            if violation == "architectures":
                payload["build"]["architectures"] = "8.0"
            elif violation == "relative_library":
                payload["library"]["path"] = "imputer_fn.so"
            elif violation == "outside_library":
                outside = directory / "other"
                outside.mkdir()
                other_library = outside / "imputer_fn.so"
                other_library.write_bytes(library.read_bytes())
                other_library.chmod(0o444)
                outside.chmod(0o555)
                payload["library"]["path"] = str(other_library)
            else:
                library.unlink()
            manifest.write_text(json.dumps(payload))
            manifest.chmod(0o444)
            directory.chmod(0o555)
        error = FileNotFoundError if violation == "missing_library" else ValueError
        with pytest.raises(error):
            load_artifact(manifest)
    finally:
        directory.chmod(0o755)
        if (directory / "other").exists():
            (directory / "other").chmod(0o755)
