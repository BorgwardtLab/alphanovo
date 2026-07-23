"""Optional AIRR target-decoy track for peptide-origin assignment."""

from __future__ import annotations

import csv
import re
from collections.abc import Iterator, Mapping
from pathlib import Path

import pandas as pd

from kaleidoscope.coordinate_map import CoordinateMap
from kaleidoscope.deliverables import PROVENANCE_COLUMNS
from kaleidoscope.orf import Orf, OrfLocus
from kaleidoscope.search import PeptideSearcher, normalize_il

_AMINO_ACID_RUNS = re.compile(r"[ACDEFGHIKLMNPQRSTVWY]+")
_REQUIRED_COLUMNS = {"sequence_alignment_aa", "productive", "locus"}
_IG_LOCI = {"IGH", "IGK", "IGL"}
_REALIZATION_COLUMNS = ["pattern", "resolved_seq", "category", "is_decoy", "locus_type", "allele_path"]
_AIRR_COORDINATE_MAP = CoordinateMap("AIRR", [])


def _is_productive(value: str) -> bool:
    return value.strip().upper() in {"T", "TRUE", "1", "YES"}


def _airr_records(path: str | Path) -> Iterator[str]:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        missing = _REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"AIRR TSV is missing required columns: {sorted(missing)}")
        for row in reader:
            if _is_productive(row["productive"]) and row["locus"].strip().upper() in _IG_LOCI:
                yield from _AMINO_ACID_RUNS.findall(row["sequence_alignment_aa"].upper())


def map_airr_peptides(
    path: str | Path,
    searcher: PeptideSearcher,
    scores: Mapping[str, float],
    seqmap: Mapping[str, str],
    sample: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Search an AIRR repertoire as an optional target-decoy protein track.

    Productive IGH/IGK/IGL amino-acid records are targets and their reversed
    sequences are decoys. Returned realization rows feed the same FDR model as
    genomic matches; target rows use category ``IG`` for the priority
    ``CDS -> IG -> dark``.

    Parameters
    ----------
    path : str or pathlib.Path
        AIRR TSV containing productive immunoglobulin records.
    searcher : PeptideSearcher
        The matcher already built for the genomic search.
    scores : Mapping[str, float]
        De novo score keyed by search pattern.
    seqmap : Mapping[str, str]
        Normalized peptide sequence keyed by search pattern.
    sample : str
        Stable sample label written to provenance.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        AIRR target provenance and target/decoy realization tables.
    """
    provenance_by_match: dict[tuple[str, str], dict] = {}
    realization_keys: dict[tuple[str, str, bool], None] = {}
    for sequence in _airr_records(path):
        for is_decoy, searched_sequence in ((False, sequence), (True, sequence[::-1])):
            locus = OrfLocus(
                "airr",
                "+",
                0,
                len(searched_sequence) * 3,
                _AIRR_COORDINATE_MAP,
                is_decoy=is_decoy,
            )
            for match in searcher.search([Orf(searched_sequence, 0, locus)]):
                resolved = normalize_il(match.resolved_seq)
                realization_keys[(match.pattern, resolved, is_decoy)] = None
                if not is_decoy:
                    provenance_by_match.setdefault(
                        (match.pattern, resolved),
                        {
                            "sample": sample,
                            "peptide": seqmap[match.pattern],
                            "pattern": match.pattern,
                            "resolved_seq": resolved,
                            "order_unverified": match.order_unverified,
                            "length": match.match_len,
                            "score": scores[match.pattern],
                            "locus_type": "airr",
                            "allele_path": "not_applicable",
                            "chrom": "AIRR",
                            "start": -1,
                            "end": -1,
                            "segments": "[]",
                            "strand": "",
                            "frame": -1,
                            "category": "IG",
                            "variant_ids": "",
                            "variant_supported": False,
                        },
                    )
    prov = pd.DataFrame(provenance_by_match.values(), columns=PROVENANCE_COLUMNS)
    real = pd.DataFrame(
        [
            {
                "pattern": pattern,
                "resolved_seq": resolved,
                "category": "IG",
                "is_decoy": is_decoy,
                "locus_type": "airr",
                "allele_path": "not_applicable",
            }
            for pattern, resolved, is_decoy in realization_keys
        ],
        columns=_REALIZATION_COLUMNS,
    )
    return prov, real
