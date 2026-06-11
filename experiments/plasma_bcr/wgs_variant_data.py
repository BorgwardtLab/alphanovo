"""Data layer for the WGS personalized-proteome variant-recovery analysis (E6).

Each WGS donor (``s01`` ... ``s19``, no ``s04``; 18 total) has a personalised
mutated-protein FASTA (``fasta/<sample>_mutated_peptide_sequences.fasta``): one entry
per germline missense variant, the reference UniProt protein with that single amino-acid
change applied. Headers carry the gene and the change, e.g.

    >sp|A8K2U0_M1257V|A2ML1_HUMAN ... p.Met1257Val ... GN=A2ML1 ...

so each entry yields ``(accession, gene, ref, pos, var, mutated_sequence)`` with the
variant residue at ``sequence[pos-1]``. A de novo peptide *recovers* a variant when it
is an I/L-collapsed substring spanning ``pos`` (and is non-canonical, so it cannot come
from the reference allele); see ``wgs_variant_recovery.py``.

Candidate de novo peptides are the non-canonical AlphaNovo calls already categorised by
the plasma pipeline (``peptides_classified.parquet``): a variant peptide differs from the
reference at the variant residue, so it is non-canonical by construction, which also
discards variants invisible to MS (e.g. an I<->L change leaves the I/L-collapsed peptide
canonical).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from bcr import il

WGS_DIR = Path(os.environ.get("PLASMA_BCR_WGS", "/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/wgs"))
FASTA_DIR = WGS_DIR / "fasta"
MAF_DIR = WGS_DIR / "maf"

_HEADER_RE = re.compile(
    r">sp\|(?P<acc>[A-Za-z0-9]+)_(?P<ref>[A-Z])(?P<pos>\d+)(?P<var>[A-Z*])\|(?P<name>\S+).*?GN=(?P<gene>\S+)"
)


def samples() -> list[str]:
    """WGS sample ids from ``samples.txt`` (e.g. ``['s01', 's02', ..., 's19']``)."""
    return [s.strip() for s in (WGS_DIR / "samples.txt").read_text().splitlines() if s.strip()]


@dataclass(frozen=True)
class Variant:
    """One germline missense variant applied to a UniProt protein."""

    acc: str
    gene: str
    ref: str
    pos: int  # 1-based position of the variant residue in ``seq``
    var: str
    seq: str

    @property
    def change(self) -> str:
        """Short protein change, e.g. ``M1257V``."""
        return f"{self.ref}{self.pos}{self.var}"

    @property
    def key(self) -> str:
        """Cohort-wide variant identity (protein + change), for frequency counting."""
        return f"{self.acc}:{self.change}"


def parse_mutated_proteins(sample: str) -> list[Variant]:
    """Parse one donor's mutated-protein FASTA into missense :class:`Variant` records.

    Entries whose header is not a single-residue substitution (a handful of in-frame
    indels, encoded differently) are skipped and counted by the caller via the returned
    list length vs. the raw entry count.
    """
    fp = FASTA_DIR / f"{sample}_mutated_peptide_sequences.fasta"
    if not fp.exists():
        raise FileNotFoundError(f"Missing mutated-protein FASTA for {sample}: {fp}")
    out: list[Variant] = []
    header: str | None = None
    chunk: list[str] = []

    def flush() -> None:
        if header is None:
            return
        m = _HEADER_RE.match(header)
        if m:
            seq = "".join(chunk)
            pos = int(m["pos"])
            if pos - 1 < len(seq) and seq[pos - 1] == m["var"]:
                out.append(Variant(m["acc"], m["gene"], m["ref"], pos, m["var"], seq))

    for line in fp.read_text().splitlines():
        if line.startswith(">"):
            flush()
            header, chunk = line, []
        else:
            chunk.append(line.strip())
    flush()
    return out


def cohort_frequency(by_sample: dict[str, list[Variant]]) -> dict[str, int]:
    """``variant.key -> number of WGS donors carrying it`` (cohort-internal rarity)."""
    freq: dict[str, int] = {}
    for variants in by_sample.values():
        for k in {v.key for v in variants}:
            freq[k] = freq.get(k, 0) + 1
    return freq


def load_noncanonical_denovo(results_dir: Path, score_cutoff: float = 0.9, min_len: int = 7) -> pd.DataFrame:
    """Non-canonical AlphaNovo de novo peptides per plasma donor, from a results dir.

    Returns columns ``individual, peptide, peptide_il, score`` for high-confidence
    non-canonical calls (those absent from the human reference proteome).
    """
    fp = results_dir / "peptides_classified.parquet"
    if not fp.exists():
        raise FileNotFoundError(f"Missing {fp}; run the plasma de novo categorisation first.")
    df = pd.read_parquet(fp, columns=["individual", "peptide", "score", "pep_len", "category"])
    df = df[(df["category"] == "non_canonical") & (df["score"] >= score_cutoff) & (df["pep_len"] >= min_len)].copy()
    df["peptide_il"] = df["peptide"].map(il)
    return df[["individual", "peptide", "peptide_il", "score"]].drop_duplicates(["individual", "peptide_il"])
