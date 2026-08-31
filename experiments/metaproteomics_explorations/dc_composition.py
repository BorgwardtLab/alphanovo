"""Reproduce the collaborator's differential-centrifugation composition table.

Rebuilds the host vs bacterial/dark peptide share per centrifugation fraction directly
from the corrected AlphaNovo inference (2026-07-03), following Peter's method:

  1. Confident peptide per prediction row: ``score >= 0.9``, take
     ``peptide_prediction_detokenized_unmodified``, collapse I->L, keep ``len >= 7``.
  2. Fraction is read from the run filename (500g control wells ``_DC_[A-H]1``, then
     2000g, 6000g, 18000g, Super).
  3. A fraction's peptide set is the union across that fraction's runs.
  4. A peptide is host if it occurs as a substring of any human proteome sequence
     (I->L collapsed), matched with an Aho-Corasick automaton over all DC peptides.

Writes ``<output_root>/summary/dc_composition.csv`` with columns
``speed,total,host,nonhost,host_pct`` ordered 500g,2000g,6000g,18000g,Super.
"""

import glob
import re
from pathlib import Path

import ahocorasick
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.peptides import normalize_peptide_sequence
from alphanovo.utils.predictions import PredictionFilter, read_predictions

DEFAULT_OUTPUT_ROOT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations")
DEFAULT_PREDICTIONS_DIR = Path(
    "/fs/pool/pool-mann-projects/Peter/Masters_Thesis_RAW_files/alphanovo_inference_2026_07_03"
)
DEFAULT_HUMAN_FASTA = Path("/fs/pool/pool-mann-projects/Peter/PeTr_TIMS/fasta/human_gut/uniprot.Homo_sapiens.fasta")
# Increasing-g order; the 500g control wells (_DC_[A-H]1) and Super are both present.
FRACTION_ORDER = ["500g", "2000g", "6000g", "18000g", "Super"]
MIN_SCORE = 0.9
MIN_LENGTH = 7
# Normalization is L->I, matching alphanovo.utils.peptides. Both sides of every comparison
# below go through it: a peptide set collapsed one way and a proteome collapsed the other
# intersect in nothing while looking well-formed.

app = typer.Typer(add_completion=False, help=__doc__)


def _confident_peptides(predictions_csv: Path) -> set[str]:
    """Return the confident I/L-collapsed peptides of one prediction run.

    Parameters
    ----------
    predictions_csv : Path
        AlphaNovo ``*_predictions.csv``.

    Returns
    -------
    set[str]
        Distinct top-beam peptides with ``score >= 0.9``, normalized, length ``>= 7``.
    """
    frame, _counts, _schema = read_predictions(
        predictions_csv,
        PredictionFilter(min_score=MIN_SCORE, min_length=MIN_LENGTH),
    )
    return set(frame["peptide_norm"])


def _fraction_of(filename: str) -> str | None:
    """Map a DC run filename to its centrifugation fraction, or ``None`` if unmatched."""
    if "_Super_" in filename:
        return "Super"
    if "_18000g_" in filename:
        return "18000g"
    if "_6000g_" in filename:
        return "6000g"
    if "_2000g_" in filename:
        return "2000g"
    if re.search(r"_DC_[A-H]1", filename):
        return "500g"
    return None


def _fraction_peptide_sets(predictions_dir: Path) -> dict[str, set[str]]:
    """Union the confident peptides of every run into its centrifugation fraction."""
    fractions: dict[str, set[str]] = {}
    for path_str in sorted(glob.glob(str(predictions_dir / "*_JoMu_SA_DC_*_predictions.csv"))):
        path = Path(path_str)
        fraction = _fraction_of(path.name)
        if fraction is None:
            logger.warning(f"Unmatched DC run skipped: {path.name}")
            continue
        fractions.setdefault(fraction, set()).update(_confident_peptides(path))
    return fractions


def _read_fasta(fasta: Path) -> list[str]:
    """Return the protein sequences of a FASTA file, ignoring headers."""
    sequences: list[str] = []
    current: list[str] = []
    with fasta.open() as handle:
        for line in handle:
            if line.startswith(">"):
                if current:
                    sequences.append("".join(current))
                    current = []
            else:
                current.append(line.strip())
    if current:
        sequences.append("".join(current))
    return sequences


def _host_peptides(all_peptides: set[str], human_fasta: Path) -> set[str]:
    """Return DC peptides that occur as a substring of any human protein.

    An Aho-Corasick automaton over ``all_peptides`` is scanned against every human
    protein sequence with I collapsed to L, so a peptide is host if it appears inside
    any proteome entry.

    Parameters
    ----------
    all_peptides : set[str]
        Union of confident peptides across every DC fraction (I/L collapsed).
    human_fasta : Path
        UniProt human proteome FASTA.

    Returns
    -------
    set[str]
        Subset of ``all_peptides`` found as a substring of the human proteome.
    """
    automaton = ahocorasick.Automaton()
    for peptide in all_peptides:
        automaton.add_word(peptide, peptide)
    automaton.make_automaton()

    host: set[str] = set()
    for sequence in _read_fasta(human_fasta):
        collapsed = normalize_peptide_sequence(sequence)
        for _, peptide in automaton.iter(collapsed):
            host.add(peptide)
    return host


def _composition(fractions: dict[str, set[str]], host_all: set[str]) -> pd.DataFrame:
    """Summarise host vs bacterial/dark peptides per present fraction, in g order."""
    rows: list[dict[str, object]] = []
    for speed in FRACTION_ORDER:
        peptides = fractions.get(speed)
        if not peptides:
            continue
        total = len(peptides)
        host = len(peptides & host_all)
        rows.append(
            {
                "speed": speed,
                "total": total,
                "host": host,
                "nonhost": total - host,
                "host_pct": round(100 * host / total, 1),
            }
        )
    return pd.DataFrame(rows, columns=["speed", "total", "host", "nonhost", "host_pct"])


@app.command()
def build(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    predictions_dir: Path = DEFAULT_PREDICTIONS_DIR,
    human_fasta: Path = DEFAULT_HUMAN_FASTA,
    out: Path | None = typer.Option(
        None,
        help="Destination CSV. Defaults to <output_root>/summary/dc_composition.csv.",
    ),
) -> None:
    """Write the differential-centrifugation composition table (collaborator's method)."""
    fractions = _fraction_peptide_sets(predictions_dir)
    if not fractions:
        raise RuntimeError(f"no DC prediction runs found under {predictions_dir}")
    all_peptides = set().union(*fractions.values())
    logger.info(f"{len(all_peptides):,} distinct DC peptides across {len(fractions)} fractions")

    host_all = _host_peptides(all_peptides, human_fasta)
    logger.info(f"{len(host_all):,} DC peptides substring-match the human proteome")

    table = _composition(fractions, host_all)
    for row in table.itertuples(index=False):
        logger.info(f"DC {row.speed}: total={row.total} host={row.host} host_pct={row.host_pct:.1f}%")

    destination = out if out is not None else output_root / "summary" / "dc_composition.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False)
    logger.info(f"Wrote {destination}")


if __name__ == "__main__":
    app()
