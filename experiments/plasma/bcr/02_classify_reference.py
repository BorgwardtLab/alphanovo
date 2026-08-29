"""Categorise unique AlphaNovo peptides against the human reference proteome.

Each peptide is exact-substring matched (I=L collapsed) against UniProt
(Swiss-Prot canonical + isoforms + TrEMBL human). A peptide can match several
proteins; the most informative category wins in priority order:
``variable > constant > ig_other > other > non_canonical``.

Pipeline
--------
::

    results/peptides_all.parquet  +  refs/UP000005640_9606*.fasta
           |
           v
    Aho-Corasick scan (I=L) of every proteome entry
           |
           v
    results/peptide_categories.parquet
    results/peptide_categories_summary.tsv
"""

import re
from pathlib import Path

import ahocorasick
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.peptides import normalize_peptide_sequence as il
from experiments.plasma.bcr.plasma_bcr_data import RESULTS_DIR, UNIPROT_FASTAS

app = typer.Typer(add_completion=False)

IG_CONSTANT_GN = re.compile(r"^IGH[GMAE]|^IGHD$|^IGKC$|^IGLC\d")
IG_VARIABLE_GN = re.compile(r"^IGHV|^IGKV|^IGLV|^IGHD\d|^IGHJ|^IGKJ|^IGLJ")
IG_OTHER_GN = re.compile(r"^JCHAIN$|^PIGR$|^IGLL\d|^IGJ$|^IGLON\d|^IGLL$")
IG_DESC_HINT = re.compile(r"immunoglobulin", re.IGNORECASE)
GN_RE = re.compile(r"GN=(\S+)")
OS_RE = re.compile(r"OS=")

PRIORITY = {
    "canonical_ig_variable": 5,
    "canonical_ig_constant": 4,
    "canonical_ig_other": 3,
    "canonical_other": 2,
    "non_canonical": 1,
}


def parse_header(line: str) -> dict:
    """Parse a UniProt FASTA header into acc/entry/gene/description fields."""
    parts = line[1:].split(None, 1)
    head = parts[0]
    rest = parts[1] if len(parts) > 1 else ""
    db, acc, entry = head.split("|") if head.count("|") == 2 else ("?", head, head)
    m_os = OS_RE.search(rest)
    desc = rest[: m_os.start()].rstrip() if m_os else rest
    m_gn = GN_RE.search(rest)
    gene = m_gn.group(1) if m_gn else ""
    return {"db": db, "acc": acc, "entry": entry, "desc": desc, "gene": gene}


def ig_category(gene: str, desc: str, entry: str) -> str | None:
    """Return the immunoglobulin category for a proteome entry, or ``None``."""
    if gene:
        if IG_VARIABLE_GN.match(gene):
            return "canonical_ig_variable"
        if IG_CONSTANT_GN.match(gene):
            return "canonical_ig_constant"
        if IG_OTHER_GN.match(gene):
            return "canonical_ig_other"
    if re.match(r"^(HV|KV|LV)[0-9D]", entry):
        return "canonical_ig_variable"
    if re.match(r"^(IGH[GMAE]|IGK|IGL[1-9])_HUMAN", entry):
        return "canonical_ig_constant"
    if IG_DESC_HINT.search(desc):
        return "canonical_ig_other"
    return None


def load_proteome(fastas: tuple[Path, ...]) -> list[dict]:
    """Load proteome entries with sequence and immunoglobulin category."""
    proteins: list[dict] = []
    for fp in fastas:
        if not fp.exists():
            raise FileNotFoundError(f"Missing proteome FASTA: {fp}")
        with open(fp) as fh:
            cur: dict | None = None
            seq_parts: list[str] = []
            for line in fh:
                if line.startswith(">"):
                    if cur is not None:
                        cur["seq"] = "".join(seq_parts).replace("*", "")
                        cur["ig_cat"] = ig_category(cur["gene"], cur["desc"], cur["entry"])
                        proteins.append(cur)
                    cur = parse_header(line.rstrip())
                    seq_parts = []
                else:
                    seq_parts.append(line.strip())
            if cur is not None:
                cur["seq"] = "".join(seq_parts).replace("*", "")
                cur["ig_cat"] = ig_category(cur["gene"], cur["desc"], cur["entry"])
                proteins.append(cur)
    return proteins


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Results directory (input and output)"),
) -> None:
    """Assign an origin category to every unique AlphaNovo peptide."""
    peps_path = results_dir / "peptides_all.parquet"
    if not peps_path.exists():
        raise FileNotFoundError(f"Missing {peps_path}; run stage 01 first.")

    logger.info("Loading peptides ...")
    unique_peps = pd.read_parquet(peps_path, columns=["peptide"])["peptide"].drop_duplicates().reset_index(drop=True)
    logger.info(f"  {len(unique_peps):,} unique peptides")

    logger.info("Loading proteome ...")
    proteins = load_proteome(UNIPROT_FASTAS)
    logger.info(f"  {len(proteins):,} protein entries")

    logger.info("Building Aho-Corasick automaton over peptides (I->L collapsed) ...")
    automaton = ahocorasick.Automaton()
    pep_il = unique_peps.map(il)
    pep_to_idx: dict[str, int] = {}
    for idx, p in enumerate(pep_il):
        if p not in pep_to_idx:
            pep_to_idx[p] = idx
            automaton.add_word(p, idx)
    automaton.make_automaton()
    logger.info(f"  Automaton with {len(pep_to_idx):,} distinct (I->L) patterns")

    n_pep = len(unique_peps)
    best_cat = ["non_canonical"] * n_pep
    best_hit = [""] * n_pep
    n_hits = [0] * n_pep

    pil_to_origs: dict[int, list[int]] = {}
    for orig_idx, p in enumerate(pep_il):
        pil_to_origs.setdefault(pep_to_idx[p], []).append(orig_idx)

    logger.info("Scanning proteome ...")
    for prot in proteins:
        seq_il = il(prot["seq"])
        cat = prot["ig_cat"] or "canonical_other"
        prio = PRIORITY[cat]
        hit = f"{prot['db']}|{prot['acc']}|{prot['entry']}"
        for _end_idx, pil_idx in automaton.iter(seq_il):
            for orig in pil_to_origs[pil_idx]:
                n_hits[orig] += 1
                if PRIORITY[best_cat[orig]] < prio:
                    best_cat[orig] = cat
                    best_hit[orig] = hit

    out = pd.DataFrame({"peptide": unique_peps.values, "category": best_cat, "n_hits": n_hits, "example_hit": best_hit})
    out["pep_len"] = out["peptide"].str.len()
    out.to_parquet(results_dir / "peptide_categories.parquet", index=False)

    summary = out["category"].value_counts().rename_axis("category").reset_index(name="n_peptides")
    summary["pct"] = (summary["n_peptides"] / len(out) * 100).round(2)
    summary.to_csv(results_dir / "peptide_categories_summary.tsv", sep="\t", index=False)
    logger.info(f"Category summary:\n{summary.to_string(index=False)}")


if __name__ == "__main__":
    app()
