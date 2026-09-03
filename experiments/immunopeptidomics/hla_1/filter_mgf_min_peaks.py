"""Drop near-empty spectra from MGFs so Modanovo does not segfault on them.

Modanovo's encoder crashes on the GPU when a spectrum is empty after its preprocessing (precursor-peak
removal + m/z window), which happens for the sparse spectra at the start of the A375 3ms runs. Casanovo
filters such spectra internally; Modanovo does not. We drop spectra with fewer than ``--min-peaks``
peaks inside the model's [min_mz, max_mz] window and outside ``--precursor-tol`` of the precursor m/z
(the peaks Modanovo would actually keep). At min-peaks 5 this removes ~1% of 3ms and ~0.2% of 10ms
spectra -- all unsequenceable noise that yields no confident peptide, so the unique-peptide counts are
unaffected. TITLE (``Index=``) lines are copied verbatim so the Modanovo->predictions adapter still maps
each PSM back to its spectrum.
"""

from pathlib import Path

import typer
from loguru import logger

app = typer.Typer()


def _valid_peak_count(peak_lines: list[str], pepmass: float, min_mz: float, max_mz: float, prec_tol: float) -> int:
    n = 0
    for line in peak_lines:
        mz = float(line.split()[0])
        if min_mz <= mz <= max_mz and abs(mz - pepmass) > prec_tol:
            n += 1
    return n


def filter_file(  # noqa: PLR0913
    src: Path, dst: Path, min_peaks: int, min_mz: float, max_mz: float, prec_tol: float
) -> tuple[int, int]:
    """Write ``dst`` keeping only spectra with >= ``min_peaks`` model-visible peaks. Returns (kept, total)."""
    kept = total = 0
    block: list[str] = []
    peaks: list[str] = []
    pepmass = 0.0
    in_block = False
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open() as f, dst.open("w") as o:
        for line in f:
            if line.startswith("BEGIN IONS"):
                in_block, block, peaks, pepmass = True, [line], [], 0.0
            elif line.startswith("END IONS"):
                block.append(line)
                total += 1
                if _valid_peak_count(peaks, pepmass, min_mz, max_mz, prec_tol) >= min_peaks:
                    o.writelines(block)
                    kept += 1
                in_block = False
            elif in_block:
                block.append(line)
                if line.startswith("PEPMASS="):
                    pepmass = float(line.split("=", 1)[1].split()[0])
                elif line[:1].isdigit():
                    peaks.append(line)
    return kept, total


@app.command()
def main(  # noqa: PLR0913
    in_dir: Path = typer.Option(..., "--in-dir", help="Directory of source .mgf files."),
    out_dir: Path = typer.Option(..., "--out-dir", help="Directory for filtered .mgf files."),
    min_peaks: int = typer.Option(5, "--min-peaks", help="Minimum model-visible peaks to keep a spectrum."),
    min_mz: float = typer.Option(50.0, "--min-mz"),
    max_mz: float = typer.Option(2500.0, "--max-mz"),
    precursor_tol: float = typer.Option(
        2.0, "--precursor-tol", help="Peaks within this m/z of the precursor are ignored."
    ),
) -> None:
    """Filter every .mgf in ``in_dir`` into ``out_dir``."""
    mgfs = sorted(in_dir.glob("*.mgf"))
    if not mgfs:
        raise typer.BadParameter(f"No .mgf files in {in_dir}")
    for src in mgfs:
        kept, total = filter_file(src, out_dir / src.name, min_peaks, min_mz, max_mz, precursor_tol)
        logger.info(f"{src.name}: kept {kept}/{total} ({(total - kept) / total:.2%} dropped)")


if __name__ == "__main__":
    app()
