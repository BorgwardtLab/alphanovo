"""Prepare an immutable RNoVA null-background repair without editing its runtime.

The author sampler requires a nonempty empirical pool for every allowed block
length. Native discovery can end below its configured upper bound. Removing only
those impossible upper block lengths preserves every feasible decomposition,
empirical window, and RNG draw; it does not supply missing biological evidence.
"""

import ast
import inspect
import json
from collections import Counter
from pathlib import Path

import numpy as np
import typer

app = typer.Typer(add_completion=False)


def _native_supported_max_ngram(nodes_mass: list[np.ndarray], min_ngram: int, max_ngram: int) -> int:
    lengths = Counter()
    for masses in nodes_mass:
        length = len(masses)
        lengths[length] += 1
    native_max = max(lengths, default=0)
    effective_max = min(max_ngram, native_max)
    if effective_max < min_ngram:
        raise ValueError(
            f"Native discovery has no empirical n-grams in [{min_ngram}, {max_ngram}]: "
            f"maximum mass-tag length is {native_max}; no fallback evidence is permitted"
        )
    evidence = {
        "schema_version": 1,
        "kind": "rnova_empirical_ngram_support",
        "selection": "cap_requested_max_at_longest_native_discovery_mass_tag_sequence",
        "source": "stage_three_path_quality_filtered_native_discovery",
        "native_peptides": sum(lengths.values()),
        "native_length_histogram": dict(sorted(lengths.items())),
        "requested": {"min_ngram": min_ngram, "max_ngram": max_ngram},
        "effective": {"min_ngram": min_ngram, "max_ngram": effective_max},
        "pool_counts": {
            k: sum(count * max(0, length - k + 1) for length, count in lengths.items())
            for k in range(min_ngram, max_ngram + 1)
        },
    }
    print("RNOVA_NGRAM_EVIDENCE=" + json.dumps(evidence, sort_keys=True), flush=True)
    return effective_max


def prepare_source(source: Path, destination: Path) -> Path:
    """Create a new read-only patch bundle for a separately staged author runtime.

    The caller must install the returned module only in a new runtime tree.
    The source and any existing bundle are never overwritten. Feasible native
    sampling and inference are preserved.

    Parameters
    ----------
    source : Path
        Unmodified author null-background module.
    destination : Path
        New directory for the prepared module and its provenance.

    Returns
    -------
    Path
        Read-only prepared module in the new bundle.
    """
    source = source.resolve(strict=True)
    original = source.read_bytes()
    text = original.decode("utf-8")
    tree = ast.parse(text)
    builders = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "build_null_distribution"
    ]
    if len(builders) != 1 or any(
        isinstance(node, ast.FunctionDef) and node.name == "_native_supported_max_ngram" for node in tree.body
    ):
        raise ValueError("expected one unmodified author build_null_distribution")
    builder = builders[0]
    expected = ast.parse(
        "ngrams_by_len = build_ngram_pools(nodes_mass, min_ngram=min_ngram, max_ngram=max_ngram)"
    ).body[0]
    assignments = [node for node in builder.body if ast.dump(node) == ast.dump(expected)]
    if len(assignments) != 1:
        raise ValueError("author empirical pool construction differs from the supported native implementation")
    lines = text.splitlines(keepends=True)
    call_line = assignments[0].lineno - 1
    lines.insert(call_line, "    max_ngram = _native_supported_max_ngram(nodes_mass, min_ngram, max_ngram)\n")
    lines.insert(builder.lineno - 1, inspect.getsource(_native_supported_max_ngram) + "\n\n")
    first_function = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
    lines.insert(first_function.lineno - 1, "import json\nfrom collections import Counter\n\n")
    repaired = "".join(lines).encode("utf-8")
    ast.parse(repaired)
    destination.mkdir(parents=True, exist_ok=False)
    module = destination / "null_background_ngram.py"
    module.write_bytes(repaired)
    module.chmod(0o444)
    receipt = {
        "schema_version": 1,
        "kind": "rnova_native_ngram_source_preparation",
        "source": {"path": str(source)},
        "adapter": {"path": str(Path(__file__).resolve())},
        "prepared": {"path": str(module.resolve())},
        "change": "cap maximum n-gram length at native discovery support before unchanged pool construction",
        "evidence_record": "RNOVA_NGRAM_EVIDENCE JSON on native workflow stdout",
    }
    manifest = destination / "manifest.json"
    manifest.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    manifest.chmod(0o444)
    destination.chmod(0o555)
    return module


@app.command()
def main(
    source: Path = typer.Option(..., exists=True, dir_okay=False, help="Read-only author null-background module."),
    destination: Path = typer.Option(..., help="New immutable preparation bundle directory."),
) -> None:
    """Prepare an evidence-derived native sampler in a new immutable bundle."""
    typer.echo(prepare_source(source, destination))


if __name__ == "__main__":
    app()
