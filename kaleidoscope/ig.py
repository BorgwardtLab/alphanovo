"""Optional AIRR target-decoy track for peptide-origin assignment."""

import csv
import re
from collections.abc import Iterator, Mapping
from pathlib import Path

import pandas as pd

from kaleidoscope.coordinate_map import CoordinateMap
from kaleidoscope.deliverables import PROVENANCE_COLUMNS, REALIZATION_COLUMNS, collapse_match_modes
from kaleidoscope.orf import Orf, OrfLocus
from kaleidoscope.search import PeptideSearcher, normalize_il

_AMINO_ACID_RUNS = re.compile(r"[ACDEFGHIKLMNPQRSTVWY]+")
_REQUIRED_COLUMNS = {"sequence_alignment_aa", "productive", "locus"}
_IG_LOCI = {"IGH", "IGK", "IGL"}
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
    query_scores: Mapping[tuple[str, str], float],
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
    query_scores : Mapping[tuple[str, str], float]
        Maximum de novo score keyed by ``(pattern, query_sequence)``.
    sample : str
        Stable sample label written to provenance.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        AIRR target provenance and target/decoy realization tables.
    """
    provenance_rows: list[dict] = []
    realization_rows: list[dict] = []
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
                realization_rows.append(
                    {
                        "pattern": match.pattern,
                        "query_sequence": match.query_sequence,
                        "resolved_seq": resolved,
                        "match_mode": match.match_mode,
                        "category": "IG",
                        "is_decoy": is_decoy,
                        "locus_type": "airr",
                        "allele_path": "not_applicable",
                    }
                )
                if not is_decoy:
                    provenance_rows.append(
                        {
                            "sample": sample,
                            "peptide": match.query_sequence,
                            "pattern": match.pattern,
                            "query_sequence": match.query_sequence,
                            "resolved_seq": resolved,
                            "match_mode": match.match_mode,
                            "length": match.match_len,
                            "score": query_scores[(match.pattern, match.query_sequence)],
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
                        }
                    )
    provenance = collapse_match_modes(pd.DataFrame(provenance_rows, columns=PROVENANCE_COLUMNS))
    realizations = collapse_match_modes(pd.DataFrame(realization_rows, columns=REALIZATION_COLUMNS))
    return provenance, realizations
