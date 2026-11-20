"""Extract selected searched-library rows without loading the whole library."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import typer

app = typer.Typer(add_completion=False)


def _matching_lines(block: bytes, patterns: list[bytes]) -> list[bytes]:
    starts = set()
    for pattern in patterns:
        offset = 0
        for _ in range(len(block) // len(pattern) + 1):
            position = block.find(pattern, offset)
            if position < 0:
                break
            starts.add(block.rfind(b"\n", 0, position) + 1)
            offset = position + len(pattern)
    return [block[start : block.index(b"\n", start) + 1] for start in sorted(starts)]


def _stream_library(library: Path, output: Path, sequences: list[str]) -> None:
    patterns = [f"\t{sequence}\t".encode() for sequence in sequences]
    chunk_size = 16 * 1024 * 1024
    with library.open("rb") as source, output.open("xb") as destination:
        destination.write(source.readline())
        pending = b""
        while True:
            chunk = source.read(chunk_size)
            if not chunk:
                if pending:
                    destination.writelines(_matching_lines(pending + b"\n", patterns))
                return
            block = pending + chunk
            boundary = block.rfind(b"\n") + 1
            if boundary == 0:
                raise ValueError("Library row exceeds streaming buffer")
            destination.writelines(_matching_lines(block[:boundary], patterns))
            pending = block[boundary:]


@app.command()
def library(
    library: Path = typer.Option(...), peptides: Path = typer.Option(...), output: Path = typer.Option(...)
) -> None:
    """Stream a searched library once for an explicit list of peptide sequences."""
    sequences = peptides.read_text().splitlines()
    if not sequences or len(sequences) > 100 or any(not sequence.isalpha() for sequence in sequences):
        raise ValueError("Require one to one hundred plain peptide sequences")
    if output.resolve() == library.resolve():
        raise ValueError("Output must differ from the source library")
    output.parent.mkdir(parents=True, exist_ok=True)
    _stream_library(library, output, sequences)
    subset = pd.read_csv(output, sep="\t")
    subset = subset[subset.StrippedPeptide.isin(sequences)]
    missing = set(sequences) - set(subset.StrippedPeptide)
    if missing:
        raise ValueError(f"Selected peptides absent from searched library: {sorted(missing)}")
    subset.to_csv(output, sep="\t", index=False)
    receipt = {
        "library": str(library.resolve()),
        "peptides": sequences,
    }
    output.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")


def selected_fragments(library: pd.DataFrame, sequence: str, charge: int) -> pd.DataFrame:
    """Select unmodified b/y predictions for the explicitly requested precursor."""
    rows = library.loc[
        library.StrippedPeptide.eq(sequence)
        & library.PrecursorCharge.eq(charge)
        & library.ModifiedPeptide.str.strip("_").eq(sequence)
        & library.FragmentLossType.eq("noloss")
        & library.FragmentType.isin(["b", "y"])
    ].copy()
    if rows.empty:
        raise ValueError(f"No unmodified library precursor for {sequence}/{charge}")
    keys = ["FragmentType", "FragmentNumber", "FragmentCharge"]
    if rows.groupby(keys).FragmentMz.nunique().gt(1).any():
        raise ValueError("Repeated library fragment identities disagree on mass")
    if rows.groupby(keys).RelativeIntensity.nunique().gt(1).any():
        raise ValueError("Repeated library fragment identities disagree on prediction")
    rows = rows.drop_duplicates(keys).sort_values("FragmentMz")
    rows = rows.rename(
        columns={
            "FragmentType": "series",
            "FragmentNumber": "number",
            "FragmentCharge": "charge",
            "FragmentMz": "mz",
            "RelativeIntensity": "intensity",
        }
    )
    rows = rows[["series", "number", "charge", "mz", "intensity"]].reset_index(drop=True)
    if rows.intensity.max() <= 0 or not np.isfinite(rows[["mz", "intensity"]]).all().all():
        raise ValueError("Predicted fragments require positive, finite signal")
    rows["intensity"] /= rows.intensity.max()
    assert not rows.duplicated(["series", "number", "charge"]).any()
    return rows


if __name__ == "__main__":
    app()
