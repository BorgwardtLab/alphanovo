"""Classify NCBI annotations for the canonical cascade and inferred frameworks."""

import re

PATTERNS = {
    "antibody_target": re.compile(
        r"\b(?:auto)?antibod(?:y|ies)[- ](?:reactive|binding|dependent|associated)\b|"
        r"\b(?:identified|recognized|detected|reactive|reacts|bound)\b.*\b(?:by|with|to)\b.*\b(?:auto)?antibod(?:y|ies)\b|"
        r"\bepitope\s+(?:for|of)\b.*\b(?:auto)?antibod(?:y|ies)\b|"
        r"\b(?:fab|fv|fc|scfv)[- ]binding\s+(?:protein|domain|peptide)\b"
    ),
    "antibody": re.compile(r"\b(?:auto)?antibod(?:y|ies)\b"),
    "antibody_fragment": re.compile(
        r"\b(?:fab|f\(ab['\u2032]?\)2|fv|scfv|scfab|nanobod(?:y|ies)|vhh|bence[- ]jones)\b|"
        r"\b(?:antigen[- ]binding fragment|fragment antigen[- ]binding)\b"
    ),
    "non_antibody_ig_related": re.compile(
        r"\b(?:immunoglobulin|ig)[- ](?:like|superfamily|binding|associated|related)\b|"
        r"\b(?:immunoglobulin|ig)\b.*\b(?:domain[- ]containing|domain containing|lectin|"
        r"dna[- ]binding|enhancer[- ]binding|transcription factor|binding protein|binding factor)\b|"
        r"\b(?:immunoglobulin|ig)\b.*\bchain[- ]binding\b|"
        r"\b(?:recombination signal binding protein|immunoglobulin[- ]superfamily)\b|"
        r"\b(?:igg[1-4]?|iga[12]?|igm|igd|ige)[- ](?:binding|dependent|associated)\b"
    ),
    "non_antibody_ig_function": re.compile(
        r"\b(?:transcription factor|hyper[- ]igm|oncoprotein|nephropathy|irta[0-9])\b|"
        r"\b(?:immunoglobulin|ig)\s+(?:lambda[- ]like|iota|omega)\b|"
        r"\biga[- ](?:inducing|regulatory)\b|\big[agmde][1-4]?\)?[- ](?:dependent|activating)\b|"
        r"\bimmunoglobulin\s+production\s+stimulating\b"
    ),
    "target_specific_immunoglobulin": re.compile(
        r"\banti[- ].*\bimmunoglobuline?\b|\b(?:binding|reactive)[- ]+immunoglobuline?\b"
    ),
    "receptor": re.compile(r"\b(?:receptor|immunoreceptor)\b|\btcr[abdg]?\b|\btr[abdg][vdjc][0-9][a-z0-9*-]*\b"),
    "ig_chain_gene": re.compile(
        r"(?<![a-z0-9-])(?:igh(?:[vdj][0-9][a-z0-9-]*|[ag][1-4]?|[mde])|"
        r"ig[kl](?:[vj][0-9][a-z0-9-]*|c[0-9]*))(?![a-z0-9-])"
    ),
    "immunoglobulin": re.compile(r"\b(?:immunoglobuline?|ig)\b"),
    "immunoglobulin_chain_or_variable": re.compile(
        r"\b(?:heavy|light|ligth|kappa|lambda|lamda|gamma|alpha|mu|delta|epsilon|joining)\b|"
        r"\b[hlj][- ]chain\b|\b[hlj] chain\b|\b(?:variable|v)[- ](?:region|domain|gene)\b|"
        r"\bv\(?[hkl]\)?[0-9]*\b|\b[agmde](?:[1-4])?\s+(?:chain|variable|constant)\b|"
        r"\bimmunoglobuline?\s+(?:[agmde][1-4]?|[hl]|fc|fd)\b|\bv[- ]d[- ]j\b|\bv[- ]j\b"
    ),
    "immunoglobulin_isotype": re.compile(r"\b(?:igg[1-4]?|iga[12]?|igm|igd|ige|igh|igk|igl)\b"),
    "non_antibody_chain": re.compile(r"\b(?:myosin|dynein|clathrin|kinesin|ferritin|neurofilament)\b"),
    "ambiguous_chain": re.compile(r"\b(?:heavy|light|kappa|lambda)[- ]+chain\b"),
}


def classify_annotation(description: str) -> tuple[bool, str]:
    """Classify an annotation without inspecting its protein sequence.

    Parameters
    ----------
    description : str
        Original FASTA description, excluding the accession token.

    Returns
    -------
    tuple[bool, str]
        Selection decision and annotation reason.
    """
    primary = re.search(r"RecName:\s*Full=([^;]+)", description)
    text = (primary.group(1) if primary else description).lower()
    text = re.sub(r"\bimmunoglobulin([agmde])\b", r"immunoglobulin \1", text)
    ordered = (
        ("antibody_target", False),
        ("antibody", True),
        ("antibody_fragment", True),
        ("non_antibody_ig_related", False),
        ("non_antibody_ig_function", False),
        ("target_specific_immunoglobulin", True),
        ("receptor", False),
    )
    for reason, selected in ordered:
        if PATTERNS[reason].search(text):
            return selected, reason
    return _classify_ig_description(text)


def _classify_ig_description(text: str) -> tuple[bool, str]:
    if PATTERNS["ig_chain_gene"].search(text):
        return True, "ig_chain_gene"
    if PATTERNS["immunoglobulin"].search(text):
        if PATTERNS["immunoglobulin_chain_or_variable"].search(text):
            return True, "immunoglobulin_chain_or_variable"
        return False, "ambiguous_immunoglobulin"
    if PATTERNS["immunoglobulin_isotype"].search(text):
        return True, "immunoglobulin_isotype_or_locus"
    for reason in ("non_antibody_chain", "ambiguous_chain"):
        if PATTERNS[reason].search(text):
            return False, reason
    return False, "non_antibody_annotation"
