"""Number and place canonical AIRR representatives using validated IMGT coordinates.

Coordinates are ANARCII IMGT assignments, not a consensus over candidate AIRR
sequences. Homology support never establishes the donor of origin.
"""

import json
from itertools import batched

from anarcii import Anarcii

from alphanovo.constants.imgt import REGIONS
from experiments.plasma.provenance.provenance_common import sequence_id


def region(position: int) -> str:
    """Return the IMGT region containing a numeric insertion anchor."""
    return next((name for name, start, end in REGIONS if start <= position <= end), "outside_imgt")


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


def schematic_positions(alignment: list[dict]) -> dict[int, tuple[int, ...]]:
    """Map each aligned target residue to display positions in its IMGT region."""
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


def number_sequences(sequences: dict[str, str], *, batch_size: int, cpu: bool, workers: int) -> dict:
    """Number each distinct representative and validate its alignment against the input sequence."""
    if not sequences:
        return {}
    model = Anarcii(seq_type="antibody", mode="accuracy", batch_size=batch_size, cpu=cpu, ncpu=workers)
    numbered = {}
    for batch in batched(sequences.items(), batch_size, strict=False):
        results = model.number(list(batch))
        if not isinstance(results, dict):
            raise TypeError("ANARCII did not return named numbering records")
        numbered.update((key, validate_numbering(sequence, results[key])) for key, sequence in batch)
    return numbered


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
