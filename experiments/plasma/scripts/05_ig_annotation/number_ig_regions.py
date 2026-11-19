"""Number and place canonical AIRR representatives using validated IMGT coordinates.

Coordinates are ANARCII IMGT assignments, not a consensus over candidate AIRR
sequences. Homology support never establishes the donor of origin.
"""

import hashlib
import json
import sqlite3
from importlib.metadata import version
from pathlib import Path

from anarcii import Anarcii
from loguru import logger

from alphanovo.constants.imgt import REGIONS

CACHE_SCHEMA = 1


def region(position: int) -> str:
    """Return the IMGT region containing a numeric insertion anchor."""
    return next((name for name, start, end in REGIONS if start <= position <= end), "outside_imgt")


def sequence_id(sequence: str) -> str:
    """Hash the exact ungapped sequence used for model inference."""
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def validate_numbering(sequence: str, result: dict) -> dict:
    """Validate reconstruction before exposing any residue coordinates.

    Parameters
    ----------
    sequence : str
        Exact model input sequence.
    result : dict
        ANARCII result with IMGT numbering and a zero-based query start.

    Returns
    -------
    dict
        JSON-safe result with explicit target indices; gaps consume no residues.
    """
    output = {
        "chain_type": result.get("chain_type", ""),
        "score": float(result.get("score") or 0),
        "error": str(result.get("error") or ""),
        "alignment": [],
        "query_start": result.get("query_start"),
        "numbered_end_exclusive": None,
    }
    if result.get("error") or not result.get("numbering"):
        output["error"] = output["error"] or "no_numbering"
        return output
    if str(result.get("scheme", "")).lower() != "imgt":
        output["error"] = "non_imgt_scheme"
        return output
    entries = result["numbering"]
    residues = "".join(str(residue) for _, residue in entries if residue != "-")
    start = result.get("query_start")
    if start is None or int(start) < 0 or sequence[int(start) : int(start) + len(residues)] != residues:
        output["error"] = "numbered_residues_do_not_reconstruct_input_slice"
        return output
    start = int(start)
    end = start + len(residues)
    if result.get("query_end") is not None and int(result["query_end"]) not in (end - 1, end):
        output["error"] = "query_end_disagrees_with_reconstructed_slice"
        return output
    alignment = []
    index = start
    seen = set()
    for (raw_number, insertion), residue in entries:
        number = int(raw_number)
        label = f"{number}{str(insertion).strip()}"
        if label in seen:
            output["error"] = "duplicate_imgt_coordinate"
            return output
        seen.add(label)
        alignment.append(
            {
                "coordinate": label,
                "number": number,
                "insertion": str(insertion).strip(),
                "residue": str(residue),
                "target_index": index if residue != "-" else None,
                "region": region(number),
            }
        )
        if residue != "-":
            index += 1
    output.update(alignment=alignment, query_start=start, numbered_end_exclusive=end)
    return output


def _schematic_positions(alignment: list[dict]) -> dict[int, tuple[int, ...]]:
    observed = [item for item in alignment if item["residue"] != "-"]
    if not observed:
        return {}
    first, last = observed[0], observed[-1]
    result = {}
    for region, window_start, window_end in REGIONS:
        residues = [item for item in observed if item["region"] == region]
        if not residues:
            continue
        start, end = window_start, window_end
        if region == first["region"]:
            start = max(start, first["number"])
        if region == last["region"]:
            end = min(end, last["number"])
        width = end - start + 1
        assert width > 0
        for index, item in enumerate(residues):
            left = start + index * width // len(residues)
            right = start + ((index + 1) * width - 1) // len(residues)
            positions = tuple(range(left, right + 1))
            assert all(1 <= position <= 128 for position in positions)
            if item["target_index"] in result:
                raise ValueError("A numbered target residue belongs to multiple schematic regions")
            result[item["target_index"]] = positions
    return result


def _prepare_cache(cache: sqlite3.Connection, cache_path: Path, metadata: dict) -> None:
    cache.execute("CREATE TABLE IF NOT EXISTS metadata (value TEXT NOT NULL)")
    cache.execute(
        "CREATE TABLE IF NOT EXISTS numbering (id TEXT PRIMARY KEY, sequence TEXT NOT NULL, result TEXT NOT NULL)"
    )
    previous = cache.execute("SELECT value FROM metadata").fetchone()
    if previous is not None and json.loads(previous[0]) != metadata:
        raise ValueError(
            f"{cache_path}: incompatible model metadata; use a new output directory without --cache-source"
        )
    if previous is None:
        cache.execute("INSERT INTO metadata VALUES (?)", (json.dumps(metadata, sort_keys=True),))
        cache.commit()


def number_sequences(
    sequences: dict[str, str],
    output_dir: Path,
    *,
    batch_size: int,
    cpu: bool,
    workers: int,
) -> tuple[dict, dict]:
    """Number unique sequences with versioned, identity-checked persistent caching.

    Parameters
    ----------
    sequences : dict[str, str]
        SHA256 identifiers mapped to exact ungapped sequences.
    output_dir : pathlib.Path
        Directory containing the versioned numbering cache.
    batch_size : int
        Maximum sequences per model call and inference batch.
    cpu : bool
        Force CPU inference rather than automatic device selection.
    workers : int
        ANARCII CPU worker count.

    Returns
    -------
    tuple[dict, dict]
        Validated numbering records and cache provenance.
    """
    metadata = {
        "schema": CACHE_SCHEMA,
        "anarcii_version": version("anarcii"),
        "seq_type": "antibody",
        "mode": "accuracy",
        "scheme": "imgt",
    }
    cache_path = output_dir / "anarcii_imgt_cache.sqlite3"
    numbered = {}
    pending = []
    with sqlite3.connect(cache_path) as cache:
        _prepare_cache(cache, cache_path, metadata)
        for key, sequence in sorted(sequences.items()):
            record = cache.execute("SELECT sequence, result FROM numbering WHERE id = ?", (key,)).fetchone()
            if record is None:
                pending.append((key, sequence))
            elif record[0] != sequence or sequence_id(record[0]) != key:
                raise ValueError(f"{cache_path}: sequence identity mismatch for {key}")
            else:
                numbered[key] = validate_numbering(sequence, json.loads(record[1]))
        logger.info("Unique sequences: {}; cached: {}; to number: {}", len(sequences), len(numbered), len(pending))
        if not pending:
            return numbered, metadata
        model = Anarcii(
            seq_type="antibody",
            mode="accuracy",
            batch_size=batch_size,
            cpu=cpu,
            ncpu=workers,
            max_seqs_len=max(102400, max(len(sequence) for _, sequence in pending) * batch_size + 1),
        )
        for offset in range(0, len(pending), batch_size):
            batch = pending[offset : offset + batch_size]
            results = model.number(batch)
            if not isinstance(results, dict):
                raise TypeError("ANARCII did not return named numbering records")
            for key, sequence in batch:
                if key not in results:
                    raise RuntimeError(f"ANARCII omitted sequence {key}")
                raw = results[key]
                serializable = {
                    "numbering": raw["numbering"],
                    "chain_type": raw["chain_type"],
                    "score": float(raw["score"] or 0),
                    "query_start": int(raw["query_start"]) if raw["query_start"] is not None else None,
                    "query_end": int(raw["query_end"]) if raw["query_end"] is not None else None,
                    "error": str(raw["error"] or ""),
                    "scheme": raw["scheme"],
                }
                numbered[key] = validate_numbering(sequence, serializable)
                cache.execute("INSERT INTO numbering VALUES (?, ?, ?)", (key, sequence, json.dumps(serializable)))
            cache.commit()
            logger.info("Numbered {}/{} uncached sequences", min(offset + batch_size, len(pending)), len(pending))
    return numbered, metadata


def peptide_letters(row: dict) -> tuple[dict[int, str], str]:
    """Map peptide letters only for a literal or I/L-equivalent target span."""
    peptide = row["peptide"]
    start, end = int(row["peptide_start"]), int(row["peptide_end"])
    target = row["sequence"][start:end]
    if (
        row["method"] in {"exact", "il_equivalent", "mass_equivalent"}
        and len(target) == len(peptide)
        and target.replace("I", "L") == peptide.replace("I", "L")
    ):
        return dict(enumerate(peptide, start)), "letterwise_exact_or_IL_equivalent"
    return {}, "unavailable_for_support_relation"


def place_representative(row: dict, numbered: dict, index: int, donors: set[str]) -> dict:
    """Place one representative occurrence without filling coordinate gaps."""
    start, end = int(row["peptide_start"]), int(row["peptide_end"])
    alignment = numbered["alignment"]
    letters, letter_status = peptide_letters(row)
    mapped = [
        dict(item, peptide_residue=letters.get(item["target_index"], ""))
        for item in alignment
        if item["target_index"] is not None and start <= item["target_index"] < end
    ]
    eligible_target_residues = end - start
    unmapped_peptide_residues = (
        len(row["peptide"]) - sum(bool(item["peptide_residue"]) for item in mapped) if letters else ""
    )
    if not (0 <= start < end <= len(row["sequence"])):
        status, reason = "unplaced", "invalid_target_span"
        mapped = []
    elif numbered["error"]:
        status, reason = "unplaced", "numbering_failed"
    elif not mapped:
        status, reason = "unplaced", "outside_numbered_variable_domain"
    elif len(mapped) < eligible_target_residues or (unmapped_peptide_residues != "" and unmapped_peptide_residues > 0):
        status, reason = "partial", "peptide_or_target_span_not_fully_numbered"
    else:
        status, reason = "placed", "complete_representative_target_span"
    regions = [name for name, _, _ in REGIONS if any(item["region"] == name for item in mapped)]
    return dict(
        row,
        placement_id=f"placement_{index:09d}",
        sequence_id=sequence_id(row["sequence"]),
        observed_plasma_donors=";".join(sorted(donors)),
        status=status,
        reason=reason,
        chain_type=numbered["chain_type"],
        numbering_score=numbered["score"],
        query_start=numbered["query_start"],
        numbered_end_exclusive=numbered["numbered_end_exclusive"],
        numbering_error=numbered["error"],
        imgt_positions=";".join(item["coordinate"] for item in mapped),
        regions=";".join(regions),
        mapped_residues=len(mapped),
        target_span_residues=end - start,
        residue_mapping=json.dumps(mapped, separators=(",", ":")),
        placement_basis="selected_representative_AIRR_not_candidate_consensus",
        peptide_letter_alignment=letter_status,
        unmapped_peptide_residues=unmapped_peptide_residues,
    )
