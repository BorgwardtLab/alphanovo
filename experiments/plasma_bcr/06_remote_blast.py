"""Validate candidate BCR-V-region peptides by remote BLASTp against NCBI nr.

Peptides are batch-submitted as multi-FASTA QBlast jobs with blastp-short
parameters. For each peptide the best non-Ig hit (a 100% coverage + 100% identity
non-immunoglobulin hit invalidates the BCR claim) and the best Ig hit are
extracted. Raw XML is cached per batch so the run is resume-safe.

Pipeline
--------
::

    results/05_bcr_matches/peptides_for_blast.tsv
           |
           v
    results/06_blast/batch_*.fasta + batch_*.xml.gz   (cache)
           |
           v
    results/06_blast/blast_summary.tsv
    results/06_blast/validated_bcr.tsv
"""

from __future__ import annotations

import gzip
import re
import time
from pathlib import Path

import pandas as pd
import requests
import typer
from loguru import logger
from plasma_bcr_data import BCR_MATCH_DIR, BLAST_DIR

app = typer.Typer(add_completion=False)

QBLAST_URL = "https://blast.ncbi.nlm.nih.gov/Blast.cgi"

IG_HINT = re.compile(
    r"immunoglobulin|antibody|antibodies|"
    r"ig\s*heavy|ig\s*light|ig\s*kappa|ig\s*lambda|"
    r"IGHV|IGKV|IGLV|IGHJ|IGKJ|IGLJ|"
    r"variable region|"
    r"heavy[\s-]chain|light[\s-]chain|kappa[\s-]chain|lambda[\s-]chain|"
    r"\bFab\b|\bscFv\b|\bnanobody|\bVHH\b|monoclonal|"
    r"\banti-|"
    r"Lama\s|Camelus\s|Vicugna\s|"
    r"Chain\s+[A-Z],?\s+(?:[Ff]ab|[Vv]ariable|[Hh]eavy|[Ll]ight|"
    r"[Ii]mmunoglobulin|antibody|nanobody|scFv|VHH)",
    re.IGNORECASE,
)
HUMAN_HINT = re.compile(r"\bHomo\s+sapiens\b|\[human\]", re.IGNORECASE)
SYNTH_HINT = re.compile(r"synthetic construct|patent", re.IGNORECASE)


def submit_batch(fasta: str, throttle: float = 12.0) -> str:
    """Submit a multi-FASTA QBlast job and return its request ID."""
    params = {
        "CMD": "Put",
        "PROGRAM": "blastp",
        "DATABASE": "nr",
        "QUERY": fasta,
        "EXPECT": "200000",
        "WORD_SIZE": "2",
        "MATRIX_NAME": "PAM30",
        "GAPCOSTS": "9 1",
        "FILTER": "F",
        "COMPOSITION_BASED_STATISTICS": "0",
        "HITLIST_SIZE": "10",
    }
    r = requests.post(QBLAST_URL, data=params, timeout=60)
    r.raise_for_status()
    m = re.search(r"\bRID\s*=\s*(\S+)", r.text)
    if not m:
        for ln in r.text.splitlines():
            if ln.strip().startswith("RID"):
                m = re.search(r"RID\s*=\s*(\S+)", ln.strip())
                if m:
                    break
    if not m:
        raise RuntimeError(f"No RID found in submission response (head=\n{r.text[:500]!r})")
    time.sleep(throttle)
    return m.group(1)


def _get_resilient(params: dict, timeout: int = 60, max_retries: int = 5) -> requests.Response:
    """GET with exponential backoff on transient network errors."""
    delay, last_exc = 5, None
    for i in range(max_retries):
        try:
            r = requests.get(QBLAST_URL, params=params, timeout=timeout)
            r.raise_for_status()
            return r
        except (
            requests.exceptions.ConnectionError,
            requests.exceptions.ChunkedEncodingError,
            requests.exceptions.ReadTimeout,
            requests.exceptions.HTTPError,
        ) as e:
            last_exc = e
            logger.warning(f"network warn ({type(e).__name__}); retry {i + 1}/{max_retries} in {delay}s")
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise last_exc


def wait(rid: str, poll: float = 30.0, timeout_s: int = 7200) -> None:
    """Block until a QBlast request is READY (or raise on FAILED/timeout)."""
    t0 = time.time()
    while True:
        r = _get_resilient({"CMD": "Get", "RID": rid, "FORMAT_OBJECT": "SearchInfo"})
        if "Status=WAITING" in r.text:
            if time.time() - t0 > timeout_s:
                raise TimeoutError(f"RID {rid} stuck > {timeout_s}s")
            time.sleep(poll)
            continue
        if "Status=READY" in r.text:
            return
        if "Status=FAILED" in r.text or "Status=UNKNOWN" in r.text:
            raise RuntimeError(f"RID {rid} failed:\n{r.text[:500]}")
        time.sleep(poll)


def fetch_xml(rid: str) -> str:
    """Fetch the XML BLAST report for a ready request."""
    return _get_resilient(
        {"CMD": "Get", "RID": rid, "FORMAT_TYPE": "XML", "ALIGNMENT_VIEW": "Pairwise"}, timeout=300
    ).text


def parse_xml_batch(xml: str) -> list[dict]:
    """Parse NCBI BLAST XML into one verdict row per query peptide."""
    rows = []
    for it in re.finditer(
        r"<Iteration>\s*"
        r"<Iteration_iter-num>\d+</Iteration_iter-num>\s*"
        r"<Iteration_query-ID>[^<]+</Iteration_query-ID>\s*"
        r"<Iteration_query-def>(?P<qdef>[^<]+)</Iteration_query-def>\s*"
        r"<Iteration_query-len>(?P<qlen>\d+)</Iteration_query-len>"
        r"(?P<rest>.*?)</Iteration>",
        xml,
        flags=re.DOTALL,
    ):
        qid = it.group("qdef").split()[0]
        qlen = int(it.group("qlen"))
        hits = []
        for h in re.finditer(
            r"<Hit>\s*<Hit_num>\d+</Hit_num>\s*<Hit_id>(?P<hid>[^<]+)</Hit_id>\s*"
            r"<Hit_def>(?P<hdef>[^<]+)</Hit_def>.*?<Hsp_evalue>(?P<ev>[^<]+)</Hsp_evalue>.*?"
            r"<Hsp_identity>(?P<ident>\d+)</Hsp_identity>.*?<Hsp_align-len>(?P<alen>\d+)</Hsp_align-len>.*?</Hit>",
            it.group("rest"),
            flags=re.DOTALL,
        ):
            ident, alen, defn = int(h.group("ident")), int(h.group("alen")), h.group("hdef")
            hits.append(
                {
                    "def": defn,
                    "identity_pct": round(ident / alen * 100, 1) if alen else 0.0,
                    "query_cov_pct": round(alen / qlen * 100, 1) if qlen else 0.0,
                    "is_ig": bool(IG_HINT.search(defn)),
                    "is_synth": bool(SYNTH_HINT.search(defn)),
                }
            )
        contaminating = next(
            (
                h
                for h in hits
                if h["query_cov_pct"] >= 100 and h["identity_pct"] == 100.0 and not h["is_ig"] and not h["is_synth"]
            ),
            None,
        )
        ig_top = next((h for h in hits if h["is_ig"]), None)
        any_top = hits[0] if hits else None
        rows.append(
            {
                "peptide": qid,
                "n_hits": len(hits),
                "best_hit_def": (any_top or {}).get("def", ""),
                "best_nonig_def": (contaminating or {}).get("def", ""),
                "best_nonig_ident_pct": (contaminating or {}).get("identity_pct", ""),
                "best_nonig_qcov_pct": (contaminating or {}).get("query_cov_pct", ""),
                "best_ig_def": (ig_top or {}).get("def", ""),
                "best_ig_ident_pct": (ig_top or {}).get("identity_pct", ""),
                "best_ig_qcov_pct": (ig_top or {}).get("query_cov_pct", ""),
                "validation": (
                    "no_hits"
                    if not hits
                    else "non_ig_full_match"
                    if contaminating is not None
                    else "ig_match_only"
                    if ig_top is not None
                    else "no_full_match_no_ig"
                ),
            }
        )
    return rows


@app.command()
def main(
    input_path: Path = typer.Option(
        BCR_MATCH_DIR / "peptides_for_blast.tsv", "--input", help="Individual-specific peptides TSV"
    ),
    out_dir: Path = typer.Option(BLAST_DIR, "--out-dir", help="Output directory for BLAST results"),
    batch_size: int = typer.Option(50, "--batch-size", help="Peptides per QBlast job"),
    max_peptides: int = typer.Option(0, "--max-peptides", help="Limit total peptides (0 = all)"),
    throttle: float = typer.Option(12.0, "--throttle", help="Seconds to wait after each submission"),
    min_len: int = typer.Option(9, "--min-len", help="Minimum peptide length to BLAST"),
) -> None:
    """Submit individual-specific peptides to NCBI BLAST and record verdicts."""
    if not input_path.exists():
        raise FileNotFoundError(f"Missing {input_path}. Run 05_match_peptides_to_bcr.py first.")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, sep="\t")
    df = df[df["peptide"].str.len() >= min_len].copy()
    peps = df.drop_duplicates("peptide_il").reset_index(drop=True)
    if max_peptides:
        peps = peps.head(max_peptides)
    logger.info(f"After length>={min_len} and I/L dedup: {len(peps)} peptides; submitting in batches of {batch_size}")

    all_rows: list[dict] = []
    n_batches = (len(peps) + batch_size - 1) // batch_size
    for bi in range(n_batches):
        batch = peps.iloc[bi * batch_size : (bi + 1) * batch_size]
        fa_text = "".join(f">{pep}\n{pep}\n" for pep in batch["peptide"])
        (out_dir / f"batch_{bi:02d}.fasta").write_text(fa_text)
        xml_path = out_dir / f"batch_{bi:02d}.xml.gz"
        if xml_path.exists():
            logger.info(f"[batch {bi + 1}/{n_batches}] cached: {xml_path.name}")
            with gzip.open(xml_path, "rt") as f:
                xml = f.read()
        else:
            logger.info(f"[batch {bi + 1}/{n_batches}] submitting {len(batch)} peptides ...")
            rid = submit_batch(fa_text, throttle=throttle)
            logger.info(f"   RID={rid}; waiting...")
            wait(rid)
            xml = fetch_xml(rid)
            with gzip.open(xml_path, "wt", encoding="utf-8") as f:
                f.write(xml)
            logger.info(f"   saved -> {xml_path.name}")
        all_rows.extend(parse_xml_batch(xml))
        pd.DataFrame(all_rows).to_csv(out_dir / "blast_summary.tsv", sep="\t", index=False)

    full = pd.DataFrame(all_rows).merge(df, on="peptide", how="left")
    full.to_csv(out_dir / "blast_summary.tsv", sep="\t", index=False)
    validated = full[full["validation"] == "ig_match_only"]
    validated.to_csv(out_dir / "validated_bcr.tsv", sep="\t", index=False)

    logger.info(f"Validation outcomes:\n{full['validation'].value_counts().to_string()}")
    logger.info(f"Validated BCR-variable-region peptides: {len(validated)} -> {out_dir / 'validated_bcr.tsv'}")


if __name__ == "__main__":
    app()
