"""BCR-seq IgBLAST pipeline: build germline DBs and run IgBLAST per sample.

Subcommands
-----------
- ``build-db``   parse IMGT GENE-DB into human IG V/D/J FASTAs and makeblastdb DBs.
- ``run-sample`` subsample one sample's paired FASTQs, pRESTO assemble + quality
  filter, then IgBLAST to AIRR-format TSV.
- ``run-all``    run ``run-sample`` for a range of samples.

The committed IgBLAST/pRESTO tooling under ``tools/`` is a Windows build. Running
these subcommands requires a Linux IgBLAST 1.22 and pRESTO on ``PATH`` (override
the binary options below) and a writable ``--out-root`` (the default source AIRR
directory is read-only).
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from collections.abc import Iterator
from pathlib import Path

import typer
from loguru import logger
from plasma_bcr_data import FASTQ_DIR, GERMLINE_DIR, IGBLAST_DIR, IGBLAST_LOG_DIR, IMGT_FASTA, TOOLS_DIR

app = typer.Typer(add_completion=False)

SPECIES_RE = re.compile(r"Homo\s+sapiens", re.IGNORECASE)
IGDATA_DIR = TOOLS_DIR / "igblast_dbs"


def parse_imgt_records(fp: Path) -> Iterator[tuple[str, str]]:
    """Yield ``(header, sequence)`` pairs from an IMGT GENE-DB FASTA."""
    cur_head, cur_seq = None, []
    with open(fp) as fh:
        for ln in fh:
            if ln.startswith(">"):
                if cur_head is not None:
                    yield cur_head, "".join(cur_seq)
                cur_head = ln[1:].rstrip()
                cur_seq = []
            else:
                cur_seq.append(ln.strip())
        if cur_head is not None:
            yield cur_head, "".join(cur_seq)


@app.command("build-db")
def build_db(
    imgt_fasta: Path = typer.Option(IMGT_FASTA, "--imgt-fasta", help="IMGT GENE-DB FASTA"),
    out_dir: Path = typer.Option(GERMLINE_DIR, "--out-dir", help="Output germline DB directory"),
    makeblastdb: str = typer.Option("makeblastdb", "--makeblastdb", help="makeblastdb binary"),
) -> None:
    """Build human IG V/D/J germline BLAST databases from IMGT GENE-DB."""
    if not imgt_fasta.exists():
        raise FileNotFoundError(f"Missing {imgt_fasta}")
    out_dir.mkdir(parents=True, exist_ok=True)

    buckets: dict[str, list[tuple[str, str]]] = {"V": [], "D": [], "J": []}
    seen: dict[str, set[str]] = {"V": set(), "D": set(), "J": set()}
    n_total = n_human = 0
    for head, seq in parse_imgt_records(imgt_fasta):
        n_total += 1
        fields = head.split("|")
        if len(fields) < 5:
            continue
        gene, species, region = fields[1], fields[2], fields[4]
        if not SPECIES_RE.search(species) or not gene.startswith(("IGH", "IGK", "IGL")):
            continue
        seg = {"V-REGION": "V", "D-REGION": "D", "J-REGION": "J"}.get(
            next((k for k in ("V-REGION", "D-REGION", "J-REGION") if k in region), ""), ""
        )
        if not seg or gene in seen[seg]:
            continue
        n_human += 1
        seen[seg].add(gene)
        buckets[seg].append((gene, re.sub(r"[.\s]", "", seq).upper()))

    logger.info(f"Parsed {n_total} IMGT records, kept {n_human} human Ig records")
    for seg in ("V", "D", "J"):
        out_fa = out_dir / f"human_IG_{seg}.fasta"
        with open(out_fa, "w") as oh:
            oh.writelines(f">{name}\n{sq}\n" for name, sq in buckets[seg])
        logger.info(f"  {seg}: {len(buckets[seg])} sequences -> {out_fa.name}")
        subprocess.run(  # noqa: S603
            [
                makeblastdb,
                "-parse_seqids",
                "-dbtype",
                "nucl",
                "-in",
                str(out_fa),
                "-out",
                str(out_dir / f"human_IG_{seg}"),
            ],
            check=True,
        )
    logger.info("DB build complete.")


def _subsample_fastq(src: Path, dst: Path, n_reads: int | None) -> int:
    """Decompress and optionally truncate a gzipped FASTQ to ``n_reads`` reads.

    Uses shell ``gunzip``/``head`` (C-speed) rather than a Python read loop, which
    matters at full depth where a single library holds millions of reads.
    """
    q_src, q_dst = shlex.quote(str(src)), shlex.quote(str(dst))
    if n_reads is None:
        cmd = f"gunzip -c {q_src} > {q_dst}"
    else:
        cmd = f"gunzip -c {q_src} | head -n {4 * n_reads} > {q_dst}"
    subprocess.run(["bash", "-c", cmd], check=True)  # noqa: S603, S607
    n_lines = int(
        subprocess.run(["wc", "-l", str(dst)], capture_output=True, text=True, check=True).stdout.split()[0]  # noqa: S603, S607
    )
    return n_lines // 4


def _fastq_to_fasta(fq: Path, fa: Path) -> int:
    """Convert a FASTQ file to FASTA, returning the number of records."""
    n = 0
    with open(fq) as ih, open(fa, "w") as oh:
        block = []
        for ln in ih:
            block.append(ln.rstrip("\n"))
            if len(block) == 4:
                oh.write(f">{block[0][1:].split()[0]}\n{block[1]}\n")
                n += 1
                block = []
    return n


def _find_fastqs(sample: int, fastq_dir: Path) -> tuple[Path, Path]:
    """Locate the R1/R2 gzipped FASTQs for a sample."""
    r1 = [p for p in fastq_dir.iterdir() if re.search(rf"_{sample:02d}_S{sample}_.*R1_001\.fastq\.gz$", p.name)]
    r2 = [p for p in fastq_dir.iterdir() if re.search(rf"_{sample:02d}_S{sample}_.*R2_001\.fastq\.gz$", p.name)]
    if not r1 or not r2:
        raise FileNotFoundError(f"Cannot find R1/R2 fastqs for sample {sample} in {fastq_dir}")
    return r1[0], r2[0]


def _run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    """Run a subprocess, logging the command and raising on failure."""
    logger.info("  $ " + " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)  # noqa: S603
    if proc.returncode != 0:
        logger.error(proc.stdout)
        logger.error(proc.stderr)
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {cmd[0]}")


def run_one_sample(
    sample: int,
    n_reads: int | None,
    threads: int,
    out_root: Path,
    fastq_dir: Path,
    igblastn: str,
    assemble: str,
    filter_seq: str,
    force: bool,
) -> None:
    """Assemble, quality-filter, and IgBLAST one BCR-seq sample to AIRR TSV."""
    r1, r2 = _find_fastqs(sample, fastq_dir)
    work = out_root / f"sample_S{sample:02d}"
    work.mkdir(parents=True, exist_ok=True)
    logger.info(f"=== Sample S{sample:02d} === R1={r1.name} R2={r2.name}")

    r1_fq, r2_fq = work / "sample_R1.fastq", work / "sample_R2.fastq"
    if force or not (r1_fq.exists() and r2_fq.exists()):
        n1 = _subsample_fastq(r1, r1_fq, n_reads)
        n2 = _subsample_fastq(r2, r2_fq, n_reads)
        logger.info(f"Subsampled R1={n1}, R2={n2} reads")

    assembled_fq = work / "assembled_assemble-pass.fastq"
    if force or not assembled_fq.exists():
        _run(
            [
                assemble,
                "align",
                "-1",
                str(r1_fq),
                "-2",
                str(r2_fq),
                "--coord",
                "illumina",
                "--rc",
                "tail",
                "--minlen",
                "8",
                "--maxerror",
                "0.3",
                "--outdir",
                str(work),
                "--outname",
                "assembled",
                "--nproc",
                str(threads),
            ]
        )

    quality_fq = work / "assembled_quality-pass.fastq"
    if force or not quality_fq.exists():
        _run(
            [
                filter_seq,
                "quality",
                "-s",
                str(assembled_fq),
                "-q",
                "20",
                "--outdir",
                str(work),
                "--outname",
                "assembled",
                "--nproc",
                str(threads),
            ]
        )

    fa = work / "assembled.fasta"
    if force or not fa.exists():
        logger.info(f"FASTA: {_fastq_to_fasta(quality_fq, fa)} sequences -> {fa.name}")

    airr = work / "airr.tsv"
    if force or not airr.exists():
        env = {**os.environ, "IGDATA": str(IGDATA_DIR)}
        _run(
            [
                igblastn,
                "-germline_db_V",
                str(GERMLINE_DIR / "human_IG_V"),
                "-germline_db_D",
                str(GERMLINE_DIR / "human_IG_D"),
                "-germline_db_J",
                str(GERMLINE_DIR / "human_IG_J"),
                "-auxiliary_data",
                str(IGDATA_DIR / "optional_file" / "human_gl.aux"),
                "-domain_system",
                "imgt",
                "-ig_seqtype",
                "Ig",
                "-organism",
                "human",
                "-outfmt",
                "19",
                "-query",
                str(fa),
                "-out",
                str(airr),
                "-num_threads",
                str(threads),
            ],
            env=env,
        )
    logger.info(f"=== Done sample S{sample:02d} ===")


@app.command("run-sample")
def run_sample(
    sample: int = typer.Option(..., "--sample", help="Sample number 1-18"),
    n_reads: int = typer.Option(50_000, "--n-reads", help="Subsample to this many paired reads (0 = all)"),
    threads: int = typer.Option(6, "--threads", help="Worker threads"),
    out_root: Path = typer.Option(IGBLAST_DIR, "--out-root", help="Output root (must be writable)"),
    fastq_dir: Path = typer.Option(FASTQ_DIR, "--fastq-dir", help="Directory of raw R1/R2 FASTQs"),
    igblastn: str = typer.Option("igblastn", "--igblastn", help="igblastn binary"),
    assemble: str = typer.Option("AssemblePairs.py", "--assemble", help="pRESTO AssemblePairs entry point"),
    filter_seq: str = typer.Option("FilterSeq.py", "--filter-seq", help="pRESTO FilterSeq entry point"),
    force: bool = typer.Option(False, "--force", help="Recompute existing intermediates"),
) -> None:
    """Run the IgBLAST pipeline for a single sample."""
    run_one_sample(sample, n_reads or None, threads, out_root, fastq_dir, igblastn, assemble, filter_seq, force)


@app.command("run-all")
def run_all(
    samples: str = typer.Option("1-18", "--samples", help="Inclusive sample range, e.g. 1-18"),
    n_reads: int = typer.Option(50_000, "--n-reads", help="Subsample to this many paired reads (0 = all)"),
    threads: int = typer.Option(6, "--threads", help="Worker threads"),
    out_root: Path = typer.Option(IGBLAST_DIR, "--out-root", help="Output root (must be writable)"),
    fastq_dir: Path = typer.Option(FASTQ_DIR, "--fastq-dir", help="Directory of raw R1/R2 FASTQs"),
    igblastn: str = typer.Option("igblastn", "--igblastn", help="igblastn binary"),
    assemble: str = typer.Option("AssemblePairs.py", "--assemble", help="pRESTO AssemblePairs entry point"),
    filter_seq: str = typer.Option("FilterSeq.py", "--filter-seq", help="pRESTO FilterSeq entry point"),
    force: bool = typer.Option(False, "--force", help="Recompute existing intermediates"),
) -> None:
    """Run the IgBLAST pipeline for a range of samples, continuing on failure."""
    IGBLAST_LOG_DIR.mkdir(parents=True, exist_ok=True)
    lo, hi = [*samples.split("-"), samples][:2] if "-" in samples else (samples, samples)
    for s in range(int(lo), int(hi) + 1):
        log_sink = logger.add(IGBLAST_LOG_DIR / f"sample_S{s:02d}.log", level="INFO")
        try:
            run_one_sample(s, n_reads or None, threads, out_root, fastq_dir, igblastn, assemble, filter_seq, force)
        except Exception as exc:  # noqa: BLE001 - one sample's failure must not abort the batch
            logger.error(f"Sample S{s:02d} FAILED: {exc}")
        finally:
            logger.remove(log_sink)


if __name__ == "__main__":
    app()
