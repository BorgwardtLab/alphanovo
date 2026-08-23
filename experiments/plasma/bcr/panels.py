"""Shared styling and panel drawing for the Plasma BCR-V validation figure.

The compute steps (01-13) write tables under ``RESULTS_DIR``; this module only reads
those tables (and, for the worked examples and the own-vs-other enrichment, the
IgBLAST AIRR records) and draws panels onto caller-supplied matplotlib axes, so the
main figure (``14_main_figure.py``) and the supplements (``15_supplement.py``) share
one visual language.

All peptide/repertoire matching is I/L-collapsed (mass spec cannot distinguish the
isobaric residues), consistent with the rest of the pipeline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.text as mtext
import numpy as np
import pandas as pd
from bcr import il, locate_peptide, region_labels, region_spans
from loguru import logger
from plasma_bcr_data import (
    DEFAULT_MATCH_MIN_LEN,
    DEFAULT_MIN_LEN,
    DEFAULT_SCORE_CUTOFF,
    RESULTS_DIR,
    load_airr,
)

TEXT = "#3f3f3f"
MUTED_TEXT = "#6a747b"
GRID = "#d7d7d7"
AXIS = "#4a4a4a"

DE_NOVO = "#f28e2b"
RETAINED = "#d64a3a"
OWN = RETAINED
PUBLIC = "#c9ced2"
OWN_BCR = "#2f6fb0"
DONOR_SPECIFIC = "#4b9e4d"
PEPTIDE_OUTLINE = "#225aa5"

# No AIRR/IMGT community color standard exists for Ig loci; use the colorblind-safe
# Okabe-Ito palette (Wong 2011, Nat. Methods) so IGK/IGL stay separable under deuteranopia.
LOCUS_COLOR = {"IGH": "#0072B2", "IGK": "#009E73", "IGL": "#D55E00"}
REGION_COLOR = {
    "framework": "#c6d1d8",
    "fwr1": "#d9e1e5",
    "fwr2": "#c6d1d8",
    "fwr3": "#aab9c1",
    "fwr4": "#91a5af",
    "cdr1": "#f4d35e",
    "cdr2": "#f28e2b",
    "cdr3": "#d64a3a",
    "uncertain": "#eceff1",
    "?": "#eceff1",
}
REGION_LABEL = {
    "framework": "Framework",
    "fwr1": "FWR1",
    "fwr2": "FWR2",
    "fwr3": "FWR3",
    "fwr4": "FWR4",
    "cdr1": "CDR1",
    "cdr2": "CDR2",
    "cdr3": "CDR3",
    "uncertain": "Uncertain",
}
FLOW_COLOR = {
    "total": "#607d8b",
    "candidates": DE_NOVO,
    "self_matched": OWN_BCR,
    "specific": DONOR_SPECIFIC,
    "retained": RETAINED,
}

AIRR_ALIGN_COLS = [
    "sequence_id",
    "productive",
    "locus",
    "v_call",
    "j_call",
    "cdr3_aa",
    "sequence_alignment_aa",
    "germline_alignment_aa",
    "fwr1_aa",
    "cdr1_aa",
    "fwr2_aa",
    "cdr2_aa",
    "fwr3_aa",
    "fwr4_aa",
]

GAP = {".", "-", "X", "*", "", None}
POOL_RECORD_COLS = [c for c in AIRR_ALIGN_COLS if c not in {"productive", "germline_alignment_aa"}]


TEXT_SCALE = 0.88


def apply_style() -> None:
    """Set a compact Nature/Science-style visual language."""
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 6.8,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.65,
            "axes.titlesize": 7.4,
            "axes.titleweight": "semibold",
            "axes.labelsize": 7.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "xtick.major.size": 2.0,
            "ytick.major.size": 2.0,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "legend.fontsize": 6.2,
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.035,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def scale_figure_text(fig: mpl.figure.Figure, factor: float = TEXT_SCALE) -> None:
    """Scale all figure text after drawing so labels remain readable in assembled panels."""
    for text in fig.findobj(mtext.Text):
        text.set_fontsize(text.get_fontsize() * factor)


def short_v(v_call: str) -> str:
    """First allele of a (possibly comma-separated) IgBLAST ``v_call``."""
    if not isinstance(v_call, str) or not v_call:
        return ""
    return v_call.split(",", 1)[0]


def load_alphanovo_flow(results_dir: Path = RESULTS_DIR) -> FlowDiagram:
    """Build a detailed AlphaNovo peptide-disposition flow.

    Counts are I/L-collapsed donor-peptide pairs. The flow starts with all AlphaNovo
    peptide calls, explains which calls are already reference-proteome peptides, and
    then follows the high-confidence non-canonical branch through BCR support and
    contaminant filtering.
    """
    clf_path = results_dir / "peptides_classified.parquet"
    if not clf_path.exists():
        raise FileNotFoundError(f"Missing {clf_path}; run 03_per_individual_report.py first.")
    clf = pd.read_parquet(clf_path)
    clf = clf.assign(peptide_il=clf["peptide"].map(il))
    pairs = clf.sort_values("score").drop_duplicates(["individual", "peptide_il"], keep="last")

    total = len(pairs)
    category_counts = pairs["category"].value_counts()
    noncanonical = int(category_counts.get("non_canonical", 0))
    canonical_other = int(category_counts.get("canonical_other", 0))
    canonical_ig_variable = int(category_counts.get("canonical_ig_variable", 0))
    canonical_ig_other = int(
        category_counts.get("canonical_ig_constant", 0) + category_counts.get("canonical_ig_other", 0)
    )
    reference = canonical_other + canonical_ig_variable + canonical_ig_other

    candidate_mask = (
        (pairs["score"] >= DEFAULT_SCORE_CUTOFF)
        & (pairs["category"] == "non_canonical")
        & (pairs["pep_len"] >= DEFAULT_MIN_LEN)
    )
    candidates = int(candidate_mask.sum())
    lower_confidence = noncanonical - candidates

    match_summary = pd.read_csv(results_dir / "05_bcr_matches" / "peptide_match_summary.tsv", sep="\t")
    self_matched = int(match_summary["n_with_self_BCR_hit"].sum())
    donor_specific = int(match_summary["n_individual_specific_BCR_hit"].sum())
    shared = self_matched - donor_specific
    no_same_donor = candidates - self_matched

    val = pd.read_csv(results_dir / "validated_candidates.tsv", sep="\t", usecols=["individual", "peptide"])
    val = val.assign(peptide_il=val["peptide"].map(il))
    retained = int(val[["individual", "peptide_il"]].drop_duplicates().shape[0])
    filtered = donor_specific - retained

    if reference + noncanonical != total:
        raise ValueError("Reference and non-canonical counts do not sum to total AlphaNovo pairs.")
    if lower_confidence < 0 or no_same_donor < 0 or shared < 0 or filtered < 0:
        raise ValueError("AlphaNovo flow counts are inconsistent; cannot draw disposition panel.")
    if shared + donor_specific != self_matched:
        raise ValueError("BCR summary counts are inconsistent; shared + donor-specific must equal self hits.")

    panel_depth = "full-depth" if "fulldepth" in results_dir.name else "50k-read"
    caption = (
        "High-conf = score ≥0.9 and length ≥7 aa; I/L-collapsed donor-peptide pairs. "
        f"BCR matching within the 18-donor {panel_depth} panel.\n"
        "Ribbon widths use sqrt(count) for readability; labels show counts."
    )
    nodes = {
        "total": FlowNode(
            "total",
            "all AlphaNovo\ndonor-peptide\npairs",
            total,
            0.075,
            0.50,
            FLOW_COLOR["total"],
            width=0.145,
            height=0.24,
        ),
        "reference": FlowNode(
            "reference",
            "reference-proteome\nmatch",
            reference,
            0.255,
            0.30,
            "#7c8b96",
            width=0.150,
            height=0.135,
        ),
        "noncanonical": FlowNode(
            "noncanonical",
            "non-canonical",
            noncanonical,
            0.255,
            0.70,
            DE_NOVO,
            width=0.150,
            height=0.135,
        ),
        "canonical_other": FlowNode(
            "canonical_other",
            "non-Ig\nhuman",
            canonical_other,
            0.455,
            0.17,
            "#d8dde1",
            TEXT,
            width=0.130,
            height=0.105,
        ),
        "canonical_ig_variable": FlowNode(
            "canonical_ig_variable",
            "germline\nIg V/D/J",
            canonical_ig_variable,
            0.455,
            0.30,
            "#cbd4dc",
            TEXT,
            width=0.130,
            height=0.105,
        ),
        "canonical_ig_other": FlowNode(
            "canonical_ig_other",
            "Ig constant\n/ other",
            canonical_ig_other,
            0.455,
            0.47,
            "#bcc9d2",
            TEXT,
            width=0.130,
            height=0.105,
        ),
        "lower_confidence": FlowNode(
            "lower_confidence",
            "lower score\nor <7 aa",
            lower_confidence,
            0.455,
            0.64,
            "#f7c37a",
            TEXT,
            width=0.135,
            height=0.110,
        ),
        "candidates": FlowNode(
            "candidates",
            "high-conf\nnon-canonical",
            candidates,
            0.455,
            0.82,
            DE_NOVO,
            width=0.145,
            height=0.120,
        ),
        "no_same_donor": FlowNode(
            "no_same_donor",
            "no same-donor\nBCR hit",
            no_same_donor,
            0.665,
            0.44,
            "#aeb8bf",
            TEXT,
            width=0.150,
            height=0.115,
        ),
        "shared": FlowNode(
            "shared",
            "own BCR hit\n+ also other donors",
            shared,
            0.665,
            0.69,
            PUBLIC,
            TEXT,
            width=0.155,
            height=0.120,
        ),
        "specific": FlowNode(
            "specific",
            "donor-specific\nBCR hit",
            donor_specific,
            0.665,
            0.92,
            DONOR_SPECIFIC,
            width=0.145,
            height=0.115,
        ),
        "retained": FlowNode(
            "retained",
            "retained\nantibody-V",
            retained,
            0.895,
            0.78,
            RETAINED,
            width=0.135,
            height=0.115,
        ),
        "filtered": FlowNode(
            "filtered",
            "short /\ncontaminant",
            filtered,
            0.895,
            0.98,
            "#e7b1a8",
            TEXT,
            width=0.135,
            height=0.105,
        ),
    }
    links = [
        FlowLink("total", "reference", reference, FLOW_COLOR["total"], 0.22),
        FlowLink("total", "noncanonical", noncanonical, DE_NOVO, 0.25),
        FlowLink("reference", "canonical_other", canonical_other, "#a4b0b8", 0.34),
        FlowLink("reference", "canonical_ig_variable", canonical_ig_variable, OWN_BCR, 0.28),
        FlowLink("reference", "canonical_ig_other", canonical_ig_other, "#8fa5b1", 0.28),
        FlowLink("noncanonical", "lower_confidence", lower_confidence, "#f6ad4b", 0.28),
        FlowLink("noncanonical", "candidates", candidates, DE_NOVO, 0.42),
        FlowLink("candidates", "no_same_donor", no_same_donor, "#93a1aa", 0.34),
        FlowLink("candidates", "shared", shared, PUBLIC, 0.48),
        FlowLink("candidates", "specific", donor_specific, DONOR_SPECIFIC, 0.58),
        FlowLink("specific", "retained", retained, RETAINED, 0.78),
        FlowLink("specific", "filtered", filtered, "#d9968b", 0.64),
    ]
    counts = {node_id: node.count for node_id, node in nodes.items()}
    logger.info(f"AlphaNovo disposition flow (I/L donor-peptide pairs): {counts}")
    return FlowDiagram(nodes=nodes, links=links, caption=caption)


def load_region_matrix(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Per-locus consensus-region counts (rows: locus, cols: region classes)."""
    summ = pd.read_csv(results_dir / "cdr_overlap_summary.tsv", sep="\t")
    summ = summ[summ["locus"] != "ALL"].copy()
    summ = summ.set_index("locus")
    mat = summ[["consensus_framework", "consensus_cdr1", "consensus_cdr2", "consensus_cdr3"]].rename(
        columns=lambda c: c.replace("consensus_", "")
    )
    mat.columns = ["framework", "cdr1", "cdr2", "cdr3"]
    mat["uncertain"] = (summ["n_peptides"] - mat.sum(axis=1)).clip(lower=0)
    return mat[["framework", "cdr1", "cdr2", "cdr3", "uncertain"]]


def load_specificity(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Per-individual self-matched candidates split into donor-specific vs public.

    Read straight from ``peptide_match_summary.tsv`` (step 05). ``public`` is the
    self-matched peptides also present in at least one other repertoire.
    """
    summ = pd.read_csv(results_dir / "05_bcr_matches" / "peptide_match_summary.tsv", sep="\t")
    summ = summ.sort_values("individual").reset_index(drop=True)
    summ["public"] = summ["n_with_self_BCR_hit"] - summ["n_individual_specific_BCR_hit"]
    summ["specific"] = summ["n_individual_specific_BCR_hit"]
    return summ[["individual", "n_candidate_peptides", "n_with_self_BCR_hit", "specific", "public"]]


def load_retained_by_donor(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Retained antibody-V peptides per donor and locus for the discovery panel."""
    val = pd.read_csv(results_dir / "validated_candidates.tsv", sep="\t", usecols=["individual", "peptide", "locus"])
    val = val.assign(peptide_il=val["peptide"].map(il))
    grouped = val.groupby(["individual", "locus"])["peptide_il"].nunique().unstack(fill_value=0)
    for locus in ("IGH", "IGK", "IGL"):
        if locus not in grouped.columns:
            grouped[locus] = 0
    grouped = grouped[["IGH", "IGK", "IGL"]].sort_index().reset_index()
    grouped["total"] = grouped[["IGH", "IGK", "IGL"]].sum(axis=1)
    return grouped


def load_individual_common_summary(results_dir: Path = RESULTS_DIR) -> dict[str, object]:
    """Summarize common/public vs donor-specific BCR-supported peptide pairs."""
    specificity = load_specificity(results_dir)
    self_matched = int(specificity["n_with_self_BCR_hit"].sum())
    donor_specific = int(specificity["specific"].sum())
    common = self_matched - donor_specific

    retained = pd.read_csv(
        results_dir / "validated_candidates.tsv", sep="\t", usecols=["individual", "peptide", "locus"]
    )
    retained = retained.assign(peptide_il=retained["peptide"].map(il))
    retained_pairs = int(retained[["individual", "peptide_il"]].drop_duplicates().shape[0])
    locus_counts = retained.groupby("locus")[["individual", "peptide_il"]].nunique()["peptide_il"]
    locus_counts = locus_counts.reindex(["IGH", "IGK", "IGL"], fill_value=0).astype(int)

    return {
        "self_matched": self_matched,
        "common": common,
        "donor_specific": donor_specific,
        "retained": retained_pairs,
        "not_retained": donor_specific - retained_pairs,
        "locus_counts": locus_counts,
    }


def load_bcr_supported_memberships(results_dir: Path = RESULTS_DIR) -> dict[str, pd.DataFrame | pd.Series]:
    """Return sharing patterns for same-donor BCR-supported peptides."""
    matches = pd.read_csv(
        results_dir / "05_bcr_matches" / "peptide_matches.tsv", sep="\t", usecols=["individual", "peptide_il"]
    ).drop_duplicates()
    peptide_members = matches.groupby("peptide_il")["individual"].agg(lambda x: tuple(sorted(set(x.astype(int)))))
    patterns = peptide_members.value_counts().rename_axis("members").reset_index(name="size")
    patterns["degree"] = patterns["members"].map(len)
    patterns = patterns.sort_values(["size", "degree"], ascending=[False, False]).reset_index(drop=True)
    set_sizes = matches.groupby("individual")["peptide_il"].nunique().reindex(range(1, 19), fill_value=0).astype(int)
    return {"patterns": patterns, "set_sizes": set_sizes}


def load_null(
    results_dir: Path = RESULTS_DIR, match_min_len: int = DEFAULT_MATCH_MIN_LEN
) -> tuple[dict[str, list[int]], pd.DataFrame]:
    """Load null draws and the summary table written by ``13_matching_null.py``.

    Parameters
    ----------
    results_dir : Path
        Results tree holding the stage-13 output directory.
    match_min_len : int
        Peptide-length floor the nulls were run at; selects ``13_matching_null_len<n>``.

    Returns
    -------
    tuple[dict[str, list[int]], pd.DataFrame]
        Per-null-type draw counts and the summary table.
    """
    null_dir = results_dir / f"13_matching_null_len{match_min_len}"
    nd = pd.read_csv(null_dir / "null_draws.tsv", sep="\t")
    summ = pd.read_csv(null_dir / "null_summary.tsv", sep="\t")
    draws = {k: g["count"].tolist() for k, g in nd.groupby("null_type")}
    return draws, summ


def load_rarefaction(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Load the per-depth rarefaction totals written by ``12_depth_rarefaction.py``."""
    return pd.read_csv(results_dir / "12_depth_rarefaction" / "rarefaction_by_depth.tsv", sep="\t")


@dataclass(frozen=True)
class FlowNode:
    """A manually positioned node in the AlphaNovo disposition diagram."""

    node_id: str
    label: str
    count: int
    x: float
    y: float
    color: str
    text_color: str = "white"
    width: float = 0.135
    height: float = 0.115


@dataclass(frozen=True)
class FlowLink:
    """A count-bearing transition between two disposition nodes."""

    source: str
    target: str
    count: int
    color: str
    alpha: float = 0.32


@dataclass(frozen=True)
class FlowDiagram:
    """Counts and layout for the AlphaNovo peptide-disposition panel."""

    nodes: dict[str, FlowNode]
    links: list[FlowLink]
    caption: str


@dataclass
class Alignment:
    """One de novo peptide aligned to a representative donor antibody record."""

    individual: int
    peptide: str
    locus: str
    v_call: str
    j_call: str
    cdr3_aa: str
    obs: str
    germ: str | None
    regions: list[str]
    shm: list[int]
    consensus_region: str

    @property
    def n_shm(self) -> int:
        return len(self.shm)


@dataclass
class Track:
    """One retained peptide located on a full V(D)J alignment for track rendering."""

    individual: int
    peptide: str
    locus: str
    v_call: str
    seq: str
    spans: list[tuple[int, int, str]]
    pep_start: int
    pep_end: int
    consensus_region: str


def _pool_meta_path(ind: int, results_dir: Path) -> Path | None:
    """Return a pool metadata artifact path when one is available."""
    candidates: list[Path] = []
    if pool_dir := os.environ.get("PLASMA_BCR_POOL_DIR"):
        candidates.append(Path(pool_dir))
    if "fulldepth" in results_dir.name:
        candidates.append(results_dir.parent / "pools_fulldepth")
    candidates.append(results_dir.parent / "pools")
    for pool_dir in candidates:
        path = pool_dir / f"pool_S{ind:02d}.meta.parquet"
        if path.exists():
            return path
    return None


def _load_needed_airr_records(ind: int, needed: set[str], results_dir: Path) -> pd.DataFrame:
    """Load only AIRR records needed for figure rendering.

    Full-depth AIRR TSVs are multi-GB files. When pool metadata artifacts are
    available, use parquet filters so full-depth figures do not reread the raw AIRR
    tables.
    """
    if not needed:
        return pd.DataFrame(columns=POOL_RECORD_COLS)
    if pool_path := _pool_meta_path(ind, results_dir):
        return pd.read_parquet(pool_path, columns=POOL_RECORD_COLS, filters=[("sequence_id", "in", list(needed))])
    airr = load_airr(ind, usecols=AIRR_ALIGN_COLS)
    return airr[airr["sequence_id"].isin(needed)]


def _alignment_from_record(rec: dict, peptide: str, individual: int, consensus_region: str) -> Alignment | None:
    """Build an :class:`Alignment` by locating ``peptide`` in a record's aligned AA."""
    seq = rec.get("sequence_alignment_aa")
    if not isinstance(seq, str):
        return None
    loc = locate_peptide(peptide, seq)
    if loc is None:
        return None
    start, end = loc
    _, labels = region_labels(rec)
    regions = labels[start:end]
    germ = rec.get("germline_alignment_aa")
    shm: list[int] = []
    if isinstance(germ, str) and len(germ) >= end:
        for i in range(start, end):
            o, g = seq[i], germ[i]
            if o != g and o not in GAP and g not in GAP:
                shm.append(i - start)
    return Alignment(
        individual=individual,
        peptide=peptide,
        locus=rec.get("locus", ""),
        v_call=short_v(rec.get("v_call", "")),
        j_call=short_v(rec.get("j_call", "")),
        cdr3_aa=rec.get("cdr3_aa", "") or "",
        obs=seq[start:end],
        germ=germ[start:end] if isinstance(germ, str) and len(germ) >= end else None,
        regions=regions,
        shm=shm,
        consensus_region=consensus_region,
    )


def representative_alignments(results_dir: Path = RESULTS_DIR) -> list[Alignment]:
    """Build one representative aligned record for each retained peptide.

    Reads each individual's AIRR once, restricted to the sequence_ids that the
    matching step recorded for that individual's retained peptides, and keeps the
    first record in which the peptide locates (with germline available where
    possible).
    """
    val = pd.read_csv(results_dir / "validated_candidates.tsv", sep="\t")
    cdr = pd.read_csv(results_dir / "cdr_overlap.tsv", sep="\t", usecols=["individual", "peptide", "consensus_region"])
    val = val.merge(cdr, on=["individual", "peptide"], how="left")
    matches = pd.read_csv(
        results_dir / "05_bcr_matches" / "peptide_matches.tsv",
        sep="\t",
        usecols=["individual", "peptide", "sequence_id"],
    )
    sids_by_pep = matches.groupby(["individual", "peptide"])["sequence_id"].apply(list).to_dict()

    out: list[Alignment] = []
    for ind in sorted(val["individual"].unique()):
        sub = val[val["individual"] == ind]
        needed: set[str] = set()
        for pep in sub["peptide"]:
            needed.update(s for s in sids_by_pep.get((int(ind), pep), []) if isinstance(s, str))
        airr = _load_needed_airr_records(int(ind), needed, results_dir).set_index("sequence_id")
        recs = airr.to_dict("index")
        for _, r in sub.iterrows():
            pep = r["peptide"]
            consensus = r.get("consensus_region", "") if isinstance(r.get("consensus_region", ""), str) else ""
            picked = None
            for sid in sids_by_pep.get((int(ind), pep), []):
                rec = recs.get(sid)
                if rec is None:
                    continue
                al = _alignment_from_record(rec, pep, int(ind), consensus)
                if al is None:
                    continue
                picked = al
                if al.germ is not None:  # prefer a record we can show germline for
                    break
            if picked is not None:
                out.append(picked)
        logger.info(f"  Ind{int(ind):02d}: {len(sub)} retained peptides, alignments built")
    logger.info(f"Built {len(out)} representative alignments")
    return out


def _track_from_record(rec: dict, peptide: str, individual: int, consensus_region: str) -> Track | None:
    """Build a full-record track row by locating ``peptide`` in one AIRR record."""
    seq = rec.get("sequence_alignment_aa")
    if not isinstance(seq, str):
        return None
    loc = locate_peptide(peptide, seq)
    if loc is None:
        return None
    start, end = loc
    return Track(
        individual=individual,
        peptide=peptide,
        locus=rec.get("locus", ""),
        v_call=short_v(rec.get("v_call", "")),
        seq=seq,
        spans=region_spans(rec),
        pep_start=start,
        pep_end=end,
        consensus_region=consensus_region,
    )


def representative_tracks(results_dir: Path = RESULTS_DIR) -> list[Track]:
    """Build one full V(D)J track for each retained peptide that locates in AIRR."""
    val = pd.read_csv(results_dir / "validated_candidates.tsv", sep="\t")
    cdr = pd.read_csv(results_dir / "cdr_overlap.tsv", sep="\t", usecols=["individual", "peptide", "consensus_region"])
    val = val.merge(cdr, on=["individual", "peptide"], how="left")
    matches = pd.read_csv(
        results_dir / "05_bcr_matches" / "peptide_matches.tsv",
        sep="\t",
        usecols=["individual", "peptide", "sequence_id"],
    )
    sids_by_pep = matches.groupby(["individual", "peptide"])["sequence_id"].apply(list).to_dict()

    out: list[Track] = []
    for ind in sorted(val["individual"].unique()):
        sub = val[val["individual"] == ind]
        needed: set[str] = set()
        for pep in sub["peptide"]:
            needed.update(s for s in sids_by_pep.get((int(ind), pep), []) if isinstance(s, str))
        airr = _load_needed_airr_records(int(ind), needed, results_dir).set_index("sequence_id")
        recs = airr.to_dict("index")
        for _, r in sub.iterrows():
            pep = r["peptide"]
            consensus = r.get("consensus_region", "") if isinstance(r.get("consensus_region", ""), str) else ""
            picked = None
            for sid in sids_by_pep.get((int(ind), pep), []):
                rec = recs.get(sid)
                if rec is None:
                    continue
                tr = _track_from_record(rec, pep, int(ind), consensus)
                if tr is None:
                    continue
                picked = tr
                if tr.spans:
                    break
            if picked is not None:
                out.append(picked)
    logger.info(f"Built {len(out)} full-record tracks")
    return out


def _region_rank(region: str) -> int:
    """Rank retained-peptide regions for visual selection."""
    return {"cdr3": 0, "cdr2": 1, "cdr1": 2, "framework": 3, "uncertain": 4, "": 5}.get(region, 5)


def _peptide_region_counts(row: Track) -> dict[str, int]:
    """Count peptide-overlapped positions by antibody region family."""
    counts: dict[str, int] = {}
    for start, end, region in row.spans:
        overlap = max(0, min(end, row.pep_end) - max(start, row.pep_start))
        if overlap == 0:
            continue
        region_family = "framework" if region.startswith("fwr") else region
        counts[region_family] = counts.get(region_family, 0) + overlap
    return counts


def _track_region_summary(row: Track) -> str:
    """Short region summary for a retained-peptide track."""
    counts = _peptide_region_counts(row)
    cdrs = [region for region in ("cdr1", "cdr2", "cdr3") if counts.get(region, 0) > 0]
    if len(cdrs) >= 2:
        return "→".join(REGION_LABEL[region] for region in cdrs)
    if cdrs:
        return REGION_LABEL[cdrs[0]]
    return REGION_LABEL.get(row.consensus_region, row.consensus_region.upper() if row.consensus_region else "region")


def _track_message(row: Track) -> str:
    """Narrative message for one sequence-gallery row."""
    counts = _peptide_region_counts(row)
    if counts.get("cdr1", 0) and counts.get("cdr2", 0):
        return "CDR1→CDR2 (yellow→orange)"
    if counts.get("cdr3", 0) or row.consensus_region == "cdr3":
        return "CDR3 / V-J junction (red)"
    if counts.get("cdr2", 0) or row.consensus_region == "cdr2":
        return "CDR2 segment (orange)"
    if counts.get("cdr1", 0) or row.consensus_region == "cdr1":
        return "CDR1 segment (yellow)"
    return "framework hit"


def select_tracks(tracks: list[Track], max_tracks: int = 54) -> list[Track]:
    """Choose a locus-balanced, CDR-forward subset for the dense standalone panel."""
    if len(tracks) <= max_tracks:
        return sorted(tracks, key=lambda t: (t.locus, t.v_call, t.individual, t.peptide))

    per_locus = max(1, max_tracks // 3)
    selected: list[Track] = []
    seen: set[int] = set()
    for locus in ("IGH", "IGK", "IGL"):
        ranked = sorted(
            [t for t in tracks if t.locus == locus],
            key=lambda t: (_region_rank(t.consensus_region), -len(t.peptide), t.individual, t.v_call),
        )
        for tr in ranked[:per_locus]:
            selected.append(tr)
            seen.add(id(tr))
    extras = sorted(
        [t for t in tracks if id(t) not in seen],
        key=lambda t: (_region_rank(t.consensus_region), -len(t.peptide), t.locus, t.individual),
    )
    selected.extend(extras[: max(0, max_tracks - len(selected))])
    return sorted(selected[:max_tracks], key=lambda t: (t.locus, t.v_call, t.individual, t.peptide))


def select_track_gallery(tracks: list[Track], max_tracks: int = 3) -> tuple[list[Track], list[Track]]:
    """Select one clear sequence-gallery example each for CDR1, CDR2, and CDR3."""
    if not tracks:
        return [], []

    def best(candidates: list[Track], seen: set[int]) -> Track | None:
        available = [t for t in candidates if id(t) not in seen]
        if not available:
            return None
        return sorted(
            available,
            key=lambda t: (
                -sum(_peptide_region_counts(t).get(region, 0) for region in ("cdr1", "cdr2", "cdr3")),
                _region_rank(t.consensus_region),
                -len(t.peptide),
                t.individual,
            ),
        )[0]

    def add_feature(candidates: list[Track], featured: list[Track], seen: set[int]) -> None:
        pick = best(candidates, seen)
        if pick is not None:
            featured.append(pick)
            seen.add(id(pick))

    featured: list[Track] = []
    seen: set[int] = set()
    add_feature([t for t in tracks if _peptide_region_counts(t).get("cdr1", 0)], featured, seen)
    add_feature([t for t in tracks if _peptide_region_counts(t).get("cdr2", 0)], featured, seen)
    add_feature([t for t in tracks if _peptide_region_counts(t).get("cdr3", 0)], featured, seen)

    if len(featured) < min(3, max_tracks):
        for pick in sorted(tracks, key=lambda t: (_region_rank(t.consensus_region), -len(t.peptide), t.locus)):
            if id(pick) in seen:
                continue
            featured.append(pick)
            seen.add(id(pick))
            if len(featured) == min(3, max_tracks):
                break

    return featured[:max_tracks], []


def select_examples(aligns: list[Alignment]) -> tuple[list[Alignment], list[Alignment]]:
    """Pick two detailed hero examples and a 6-peptide gallery.

    Detailed: a heavy-chain CDR2 peptide carrying somatic mutations, and a
    light-chain peptide reaching CDR3 (a V-J junction). Gallery: a locus/region
    spread, longest peptides first for legibility.
    """
    by = {a.peptide + str(a.individual): a for a in aligns}
    igh_cdr2 = sorted(
        [
            a
            for a in aligns
            if a.locus == "IGH" and a.consensus_region == "cdr2" and a.germ is not None and a.n_shm >= 1
        ],
        key=lambda a: (-a.n_shm, -len(a.obs)),
    )
    light_junction = sorted(
        [a for a in aligns if a.locus in {"IGK", "IGL"} and a.consensus_region == "cdr3"],
        key=lambda a: -len(a.obs),
    )
    detailed: list[Alignment] = []
    if igh_cdr2:
        detailed.append(igh_cdr2[0])
    if light_junction:
        detailed.append(light_junction[0])
    # Fallback: any two SHM-bearing alignments if the preferred classes are empty.
    if len(detailed) < 2:
        extra = sorted([a for a in aligns if a.germ is not None and a.n_shm >= 1], key=lambda a: -a.n_shm)
        for a in extra:
            if a not in detailed:
                detailed.append(a)
            if len(detailed) == 2:
                break

    chosen_keys = {id(a) for a in detailed}
    gallery: list[Alignment] = []
    for locus in ("IGH", "IGK", "IGL"):
        for region in ("cdr2", "cdr1", "cdr3", "framework"):
            pick = sorted(
                [a for a in aligns if a.locus == locus and a.consensus_region == region and id(a) not in chosen_keys],
                key=lambda a: -len(a.obs),
            )
            if pick:
                gallery.append(pick[0])
                chosen_keys.add(id(pick[0]))
                break
    extras = sorted([a for a in aligns if id(a) not in chosen_keys], key=lambda a: -len(a.obs))
    for a in extras:
        if len(gallery) >= 6:
            break
        gallery.append(a)
    _ = by
    return detailed, gallery[:6]


def _draw_flow_link(ax: mpl.axes.Axes, nodes: dict[str, FlowNode], link: FlowLink) -> None:
    """Draw one curved Sankey-style ribbon with a readable nonlinear width."""
    if link.count <= 0:
        return
    source = nodes[link.source]
    target = nodes[link.target]
    x0 = source.x + source.width / 2 - 0.003
    x1 = target.x - target.width / 2 + 0.003
    y0 = source.y
    y1 = target.y
    t = np.linspace(0.0, 1.0, 80)
    c0 = x0 + (x1 - x0) * 0.52
    c1 = x1 - (x1 - x0) * 0.52
    xs = (1 - t) ** 3 * x0 + 3 * (1 - t) ** 2 * t * c0 + 3 * (1 - t) * t**2 * c1 + t**3 * x1
    ys = (1 - t) ** 3 * y0 + 3 * (1 - t) ** 2 * t * y0 + 3 * (1 - t) * t**2 * y1 + t**3 * y1
    linewidth = max(1.5, np.sqrt(link.count) * 0.030)
    ax.plot(xs, ys, color=link.color, alpha=link.alpha, lw=linewidth, solid_capstyle="round", zorder=1)


def _draw_flow_node(ax: mpl.axes.Axes, node: FlowNode) -> None:
    """Draw one labeled node box for the AlphaNovo disposition panel."""
    ax.add_patch(
        mpl.patches.FancyBboxPatch(
            (node.x - node.width / 2, node.y - node.height / 2),
            node.width,
            node.height,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            facecolor=node.color,
            edgecolor="white",
            linewidth=0.85,
            zorder=3,
        )
    )
    count_size = 9.8 if node.count >= 10_000 else 8.5
    label_size = 5.6 if node.height <= 0.12 else 6.0
    ax.text(
        node.x,
        node.y + node.height * 0.15,
        f"{node.count:,}",
        ha="center",
        va="center",
        fontsize=count_size,
        fontweight="bold",
        color=node.text_color,
        zorder=4,
    )
    ax.text(
        node.x,
        node.y - node.height * 0.23,
        node.label,
        ha="center",
        va="center",
        fontsize=label_size,
        color=node.text_color,
        linespacing=0.92,
        zorder=4,
    )


def draw_alphanovo_flow(ax: mpl.axes.Axes, flow: FlowDiagram) -> None:
    """Sankey-style panel explaining the disposition of all AlphaNovo peptide calls."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("AlphaNovo peptide disposition", loc="left")

    for x, label in [
        (0.255, "proteome origin"),
        (0.455, "candidate filter"),
        (0.665, "BCR evidence"),
        (0.895, "final set"),
    ]:
        ax.text(x, 0.985, label, ha="center", va="top", fontsize=5.9, color=MUTED_TEXT)

    for link in flow.links:
        _draw_flow_link(ax, flow.nodes, link)
    for node in flow.nodes.values():
        _draw_flow_node(ax, node)

    ax.text(
        0.01,
        0.015,
        flow.caption,
        ha="left",
        va="bottom",
        fontsize=5.9,
        color=MUTED_TEXT,
        linespacing=1.05,
    )


def draw_region(ax: mpl.axes.Axes, mat: pd.DataFrame) -> None:
    """Johannes-style horizontal region composition of retained peptides."""
    loci = list(mat.index)
    y = np.arange(len(loci))[::-1]
    left = np.zeros(len(loci))
    for region in ["framework", "cdr1", "cdr2", "cdr3", "uncertain"]:
        vals = mat[region].to_numpy()
        ax.barh(
            y,
            vals,
            left=left,
            color=REGION_COLOR[region],
            edgecolor="white",
            linewidth=0.6,
            height=0.86,
            label=REGION_LABEL[region],
        )
        for yi, v, lft in zip(y, vals, left):
            if v >= 10:  # only label segments wide enough to hold the number without colliding
                ax.text(lft + v / 2, yi, int(v), ha="center", va="center", fontsize=5.8, color=TEXT)
        left += vals
    totals = mat.sum(axis=1)
    ax.set_ylim(len(loci) - 0.5, -1.15)  # thicker bars fill the height; top headroom clears the % box
    ax.set_yticks(y)
    ax.set_yticklabels([f"{loc}  n={int(totals.loc[loc])}" for loc in loci])
    ax.set_xlabel("Retained peptides")
    ax.set_title("Retained peptides localize to CDRs", loc="left")
    handles, labels = ax.get_legend_handles_labels()
    shown = [(h, label) for h, label in zip(handles, labels) if label != "Uncertain" or mat["uncertain"].sum() > 0]
    ax.legend(
        [h for h, _ in shown],
        [label for _, label in shown],
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.55, -0.36),
        fontsize=6.3,
        handlelength=1.2,
        columnspacing=0.7,
    )
    cdr_total = int(mat[["cdr1", "cdr2", "cdr3"]].sum().sum())
    total = int(mat.sum().sum())
    pct = 100 * cdr_total / total if total else 0
    ax.text(
        0.98,
        0.92,
        f"{cdr_total:,}/{total:,}\n({pct:.0f}%) overlap CDRs",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": GRID, "alpha": 0.96, "lw": 0.6},
    )


def draw_track_map(ax: mpl.axes.Axes, tracks: list[Track], max_tracks: int = 54) -> None:
    """Compact antibody V(D)J track map in the collaborator's visual language."""
    rows = select_tracks(tracks, max_tracks=max_tracks)
    n = len(rows)
    if n == 0:
        ax.axis("off")
        ax.text(0.5, 0.5, "No locatable retained peptides", ha="center", va="center")
        return

    max_len = max(len(r.seq) for r in rows)
    label_x = -42
    ax.set_xlim(label_x, max_len + 3)
    ax.set_ylim(-0.8, n - 0.2)
    ax.set_yticks([])
    ax.set_xlabel("AA position in V(D)J alignment")
    ax.set_title("Retained de novo peptides sit on donor antibody V(D)J reads", loc="left")
    label_fs = 4.8 if n > 40 else 5.8
    for i, row in enumerate(rows):
        y = n - 1 - i
        for start, end, region in row.spans:
            ax.add_patch(
                mpl.patches.Rectangle(
                    (start, y - 0.30),
                    end - start,
                    0.60,
                    facecolor=REGION_COLOR.get(region, "#eceff1"),
                    edgecolor="none",
                )
            )
        ax.add_patch(
            mpl.patches.Rectangle((0, y - 0.32), len(row.seq), 0.64, facecolor="none", edgecolor=AXIS, linewidth=0.32)
        )
        ax.add_patch(
            mpl.patches.Rectangle(
                (row.pep_start, y - 0.40),
                row.pep_end - row.pep_start,
                0.80,
                facecolor="none",
                edgecolor=PEPTIDE_OUTLINE,
                linewidth=1.15,
            )
        )
        label = f"Ind{row.individual:02d} {row.locus} {row.v_call.split('*')[0]}"
        ax.text(
            -2,
            y,
            label,
            ha="right",
            va="center",
            fontsize=label_fs,
            family="monospace",
            color=LOCUS_COLOR.get(row.locus, "#333333"),
        )
    handles = [
        mpl.patches.Patch(color=REGION_COLOR["framework"], label="FWR"),
        mpl.patches.Patch(color=REGION_COLOR["cdr1"], label="CDR1"),
        mpl.patches.Patch(color=REGION_COLOR["cdr2"], label="CDR2"),
        mpl.patches.Patch(color=REGION_COLOR["cdr3"], label="CDR3"),
        mpl.patches.Patch(facecolor="none", edgecolor=PEPTIDE_OUTLINE, linewidth=1.5, label="retained peptide"),
    ]
    ax.legend(handles=handles, loc="upper right", ncol=5, fontsize=6.5, frameon=False)
    ax.text(
        0.99,
        -0.12,
        f"representative {n}/{len(tracks)} retained peptides",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.6,
        color=MUTED_TEXT,
        clip_on=False,
    )


def _short_peptide(peptide: str, max_len: int = 28) -> str:
    """Truncate long peptide labels for in-panel annotations."""
    return peptide if len(peptide) <= max_len else f"{peptide[: max_len - 1]}..."


def _draw_gallery_track(
    ax: mpl.axes.Axes,
    row: Track,
    y: float,
    scale: float,
    right_label_x: float,
    featured: bool,
) -> None:
    """Draw one proportionally-sized detailed gallery row."""
    track_h = 0.34 * scale
    outline_h = 0.56 * scale
    region_alpha = 1.0 if featured else 0.86
    line_w = 0.52 if featured else 0.32
    peptide_lw = 1.55 if featured else 1.15
    label_fs = 6.2 if featured else 5.0
    peptide_fs = 5.7 if featured else 4.8

    for start, end, region in row.spans:
        ax.add_patch(
            mpl.patches.Rectangle(
                (start, y - track_h / 2),
                end - start,
                track_h,
                facecolor=REGION_COLOR.get(region, "#eceff1"),
                edgecolor="none",
                alpha=region_alpha,
            )
        )
    ax.add_patch(
        mpl.patches.Rectangle(
            (0, y - track_h / 2),
            len(row.seq),
            track_h,
            facecolor="none",
            edgecolor=AXIS,
            linewidth=line_w,
        )
    )
    ax.add_patch(
        mpl.patches.Rectangle(
            (row.pep_start, y - outline_h / 2),
            row.pep_end - row.pep_start,
            outline_h,
            facecolor="#bbdefb33",
            edgecolor=PEPTIDE_OUTLINE,
            linewidth=peptide_lw,
        )
    )
    label = f"Ind{row.individual:02d}  {row.locus}  {row.v_call.split('*')[0]}"
    ax.text(
        -2,
        y + 0.12 * scale,
        label,
        ha="right",
        va="center",
        fontsize=label_fs,
        family="monospace",
        color=LOCUS_COLOR.get(row.locus, "#333333"),
    )
    region = _track_region_summary(row)
    ax.text(
        -2,
        y - 0.20 * scale,
        f"{region} · {len(row.peptide)} aa",
        ha="right",
        va="center",
        fontsize=label_fs - 1.0,
        color=MUTED_TEXT,
    )
    ax.text(
        right_label_x,
        y + (0.12 * scale if featured else 0.08 * scale),
        _short_peptide(row.peptide, 34 if featured else 24),
        ha="left",
        va="center",
        fontsize=peptide_fs,
        family="monospace",
        fontweight="bold" if featured else "normal",
        color=PEPTIDE_OUTLINE,
    )
    if featured:
        ax.text(
            right_label_x,
            y - 0.24 * scale,
            _track_message(row),
            ha="left",
            va="center",
            fontsize=5.0,
            color=MUTED_TEXT,
        )


def draw_track_gallery(ax: mpl.axes.Axes, tracks: list[Track], max_tracks: int = 3) -> None:
    """Asymmetric, lower-density track gallery for the discovery main figure."""
    featured, support = select_track_gallery(tracks, max_tracks=max_tracks)
    rows = featured + support
    if not rows:
        ax.axis("off")
        ax.text(0.5, 0.5, "No locatable retained peptides", ha="center", va="center")
        return

    scales = [1.18] * len(featured) + [0.64] * len(support)
    gaps = [0.18] * len(rows)
    if support:
        gaps[len(featured) - 1] = 0.42
    y_positions: list[float] = []
    y = 0.0
    for i, scale in enumerate(scales):
        y_positions.append(y)
        y -= scale + gaps[i]

    max_len = max(len(r.seq) for r in rows)
    right_label_x = max_len + 4
    x_min = -38
    x_max = max_len + 95  # wide right margin so the (long) peptide labels stay inside panel c, not in d
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y + 0.30, 1.72)  # extra headroom so the region legend clears the first track
    ax.set_yticks([])
    ax.set_xticks(np.arange(0, max_len + 1, 50))
    ax.tick_params(axis="y", left=False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_bounds(0, max_len)
    label_x = (max_len / 2 - x_min) / (x_max - x_min)
    ax.set_xlabel("AA position in V(D)J alignment", x=label_x)
    ax.set_title("Representative peptides on antibody V(D)J reads", loc="left")

    for idx, (row, ypos, scale) in enumerate(zip(rows, y_positions, scales)):
        _draw_gallery_track(ax, row, ypos, scale, right_label_x, featured=idx < len(featured))

    handles = [
        mpl.patches.Patch(color=REGION_COLOR["framework"], label="FWR"),
        mpl.patches.Patch(color=REGION_COLOR["cdr1"], label="CDR1"),
        mpl.patches.Patch(color=REGION_COLOR["cdr2"], label="CDR2"),
        mpl.patches.Patch(color=REGION_COLOR["cdr3"], label="CDR3"),
        mpl.patches.Patch(facecolor="#bbdefb33", edgecolor=PEPTIDE_OUTLINE, linewidth=1.5, label="retained peptide"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.55, 1.03),
        ncol=5,
        fontsize=6.0,
        frameon=False,
        handlelength=1.7,
        columnspacing=1.0,
    )


def _wedge(
    ax: mpl.axes.Axes,
    center: tuple[float, float],
    radius: float,
    width: float,
    theta1: float,
    theta2: float,
    color: str,
    alpha: float = 1.0,
    zorder: int = 1,
) -> None:
    """Add one donut segment to ``ax``."""
    ax.add_patch(
        mpl.patches.Wedge(
            center,
            radius,
            theta1,
            theta2,
            width=width,
            facecolor=color,
            edgecolor="white",
            linewidth=0.9,
            alpha=alpha,
            zorder=zorder,
        )
    )


def _polar_point(center: tuple[float, float], radius: float, angle_deg: float) -> tuple[float, float]:
    """Point on a circle in data coordinates."""
    angle = np.deg2rad(angle_deg)
    return center[0] + radius * np.cos(angle), center[1] + radius * np.sin(angle)


def draw_individual_common_circle(ax: mpl.axes.Axes, summary: dict[str, object]) -> None:
    """Circular individual-vs-common BCR-supported peptide summary."""
    self_matched = int(summary["self_matched"])
    common = int(summary["common"])
    donor_specific = int(summary["donor_specific"])
    retained = int(summary["retained"])
    not_retained = int(summary["not_retained"])
    locus_counts = summary["locus_counts"]
    if not isinstance(locus_counts, pd.Series):
        raise TypeError("locus_counts must be a pandas Series")

    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.55, 2.12)
    ax.set_ylim(-1.22, 1.22)
    ax.set_title("Common BCR hits; donor-specific retained set", loc="left")

    main_center = (-0.52, 0.03)
    main_radius = 0.82
    main_width = 0.24
    specific_span = 360 * donor_specific / self_matched if self_matched else 0
    specific_start = 28
    specific_end = specific_start + specific_span
    _wedge(ax, main_center, main_radius, main_width, specific_end, specific_start + 360, PUBLIC, alpha=0.95)
    _wedge(ax, main_center, main_radius, main_width, specific_start, specific_end, DONOR_SPECIFIC, zorder=3)
    ax.text(
        main_center[0],
        main_center[1] + 0.04,
        f"{self_matched:,}\nsame-donor\nBCR hits",
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=TEXT,
        linespacing=1.05,
    )
    ax.text(
        main_center[0] - 0.35,
        main_center[1] - 0.62,
        f"common / public\n{common:,} ({100 * common / self_matched:.1f}%)",
        ha="center",
        va="center",
        fontsize=7.2,
        color=TEXT,
    )

    sliver_mid = (specific_start + specific_end) / 2
    sliver_xy = _polar_point(main_center, main_radius, sliver_mid)
    ax.annotate(
        f"donor-specific\n{donor_specific:,} ({100 * donor_specific / self_matched:.1f}%)",
        xy=sliver_xy,
        xytext=(0.30, 0.92),
        ha="left",
        va="center",
        fontsize=7.4,
        color=DONOR_SPECIFIC,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": DONOR_SPECIFIC, "lw": 0.9},
    )

    inset_center = (1.18, -0.03)
    inset_radius = 0.64
    inset_width = 0.22
    retained_span = 360 * retained / donor_specific if donor_specific else 0
    retained_start = 95
    retained_end = retained_start + retained_span
    _wedge(ax, inset_center, inset_radius, inset_width, retained_start, retained_end, RETAINED, zorder=3)
    _wedge(ax, inset_center, inset_radius, inset_width, retained_end, retained_start + 360, "#d7dde0", alpha=0.92)

    locus_radius = 0.78
    locus_width = 0.10
    theta = retained_start
    for locus, color in LOCUS_COLOR.items():
        count = int(locus_counts.loc[locus])
        span = retained_span * count / retained if retained else 0
        _wedge(ax, inset_center, locus_radius, locus_width, theta, theta + span, color, zorder=4)
        theta += span

    ax.text(
        inset_center[0],
        inset_center[1] + 0.04,
        f"{retained:,}\nretained\nAb-V",
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=RETAINED,
        linespacing=1.05,
    )
    ax.text(
        inset_center[0],
        inset_center[1] - inset_radius - 0.24,  # below the inset donut, clear of the locus ring and center label
        f"{not_retained:,} filtered",
        ha="center",
        va="center",
        fontsize=6.4,
        color=MUTED_TEXT,
    )
    for x0, y0 in (
        _polar_point(main_center, main_radius, specific_start),
        _polar_point(main_center, main_radius, specific_end),
    ):
        ax.plot([x0, inset_center[0] - 0.60], [y0, inset_center[1] + 0.50], color="#b8c2c8", lw=0.65, zorder=0)

    # common/public, donor-specific and retained are all labelled inline on the donuts, so the
    # legend only needs to key the inset ring's locus sub-arcs (IGH/IGK/IGL); a single compact
    # row under the inset keeps it clear of the "common/public" percentage callout on the left.
    handles = [mpl.patches.Patch(color=LOCUS_COLOR[locus], label=locus) for locus in ("IGH", "IGK", "IGL")]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.74, -0.05),
        ncol=3,
        fontsize=6.4,
        frameon=False,
        handlelength=1.1,
        handletextpad=0.4,
        columnspacing=0.8,
        title="retained, by locus",
        title_fontsize=6.4,
    )


def draw_bcr_supported_upset(
    fig: mpl.figure.Figure, membership_summary: dict[str, pd.DataFrame | pd.Series], top_n: int = 20
) -> None:
    """Draw a lightweight UpSet-style plot for BCR-supported peptide sharing."""
    fig.clear()
    patterns = membership_summary["patterns"]
    set_sizes = membership_summary["set_sizes"]
    if not isinstance(patterns, pd.DataFrame) or not isinstance(set_sizes, pd.Series):
        raise TypeError("membership_summary must contain patterns DataFrame and set_sizes Series")
    patterns = patterns.head(top_n).reset_index(drop=True)
    donors = list(set_sizes.sort_values(ascending=True).index)
    x = np.arange(len(patterns))
    y_lookup = {donor: i for i, donor in enumerate(donors)}

    top_ax = fig.add_axes((0.24, 0.68, 0.72, 0.22))
    matrix_ax = fig.add_axes((0.24, 0.12, 0.72, 0.50), sharex=top_ax)
    left_ax = fig.add_axes((0.05, 0.12, 0.11, 0.50))

    top_ax.bar(x, patterns["size"], color="black", width=0.52)
    for xi, count in zip(x, patterns["size"]):
        top_ax.text(xi, count + max(patterns["size"]) * 0.025, int(count), ha="center", va="bottom", fontsize=7.2)
    top_ax.set_ylabel("Intersection\nsize")
    top_ax.set_xticks([])
    top_ax.grid(axis="y", alpha=0.45)
    top_ax.spines["top"].set_visible(False)
    top_ax.spines["right"].set_visible(False)

    for yi in range(len(donors)):
        if yi % 2 == 0:
            matrix_ax.axhspan(yi - 0.45, yi + 0.45, color="#f4f4f4", zorder=0)
    for xi, members in zip(x, patterns["members"]):
        member_y = [y_lookup[int(donor)] for donor in members]
        matrix_ax.scatter([xi] * len(donors), range(len(donors)), s=20, color="#cfcfcf", zorder=1)
        if len(member_y) > 1:
            matrix_ax.plot([xi, xi], [min(member_y), max(member_y)], color="black", lw=0.65, zorder=2)
        matrix_ax.scatter([xi] * len(member_y), member_y, s=28, color="black", zorder=3)
    matrix_ax.set_yticks(range(len(donors)))
    matrix_ax.set_yticklabels([f"Ind{int(d):02d}" for d in donors])
    matrix_ax.tick_params(axis="x", bottom=False, labelbottom=False)
    matrix_ax.spines["top"].set_visible(False)
    matrix_ax.spines["right"].set_visible(False)
    matrix_ax.spines["bottom"].set_visible(False)
    matrix_ax.set_xlim(-0.5, len(patterns) - 0.5)
    matrix_ax.set_ylim(-0.7, len(donors) - 0.3)

    ordered_sizes = set_sizes.loc[donors]
    left_ax.barh(range(len(donors)), ordered_sizes, color="black", height=0.55)
    max_set_size = max(ordered_sizes)
    left_ax.set_xlim(max_set_size * 1.08, -max_set_size * 0.08)
    left_ax.set_ylim(matrix_ax.get_ylim())
    left_ax.set_xlabel("Set size")
    left_ax.set_yticks([])
    left_ax.spines["top"].set_visible(False)
    left_ax.spines["right"].set_visible(False)

    n_peptides = int(patterns["size"].sum())
    fig.suptitle("BCR-supported peptide sharing", y=0.98, fontsize=8.0, fontweight="bold")
    fig.text(
        0.24,
        0.055,
        f"Top {len(patterns)} intersections; {n_peptides:,} I/L-collapsed peptides shown.",
        fontsize=7.0,
        color=MUTED_TEXT,
    )


def draw_retained_by_donor(ax: mpl.axes.Axes, df: pd.DataFrame) -> None:
    """Stacked per-donor retained peptide counts split by antibody locus."""
    x = np.arange(len(df))
    bottom = np.zeros(len(df))
    for locus in ("IGH", "IGK", "IGL"):
        vals = df[locus].to_numpy()
        ax.bar(x, vals, bottom=bottom, color=LOCUS_COLOR[locus], edgecolor="white", linewidth=0.45, label=locus)
        bottom += vals
    for xi, total in zip(x, df["total"]):
        ax.text(xi, total + 0.8, int(total), ha="center", va="bottom", fontsize=6.0)
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(i)) for i in df["individual"]], fontsize=7)
    ax.set_xlabel("Donor")
    ax.set_ylabel("Retained peptides")
    ax.set_ylim(0, max(df["total"].max() * 1.24, 1))
    ax.set_title("Retained antibody-V peptides by donor", loc="left")
    ax.legend(ncol=3, loc="upper right", fontsize=6.5, handlelength=1.2, columnspacing=0.9)
    ax.text(
        0.02,
        0.94,
        f"total = {int(df['total'].sum()):,} retained",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": GRID, "alpha": 0.96, "lw": 0.6},
    )


def draw_specificity(
    ax: mpl.axes.Axes, df: pd.DataFrame, enrichment: float | None = None, p_value: float | None = None
) -> None:
    """Per-individual donor-specific peptide counts, with the null enrichment callout.

    Donor-specific = matched to the owner's own repertoire and absent from the other
    17. The bulk match rate is non-specific (most candidates are public framework
    peptides); the signal and its rigor live in this own-only count vs the null.
    """
    x = np.arange(len(df))
    ax.bar(x, df["specific"], color=OWN, edgecolor="white")
    for xi, v in zip(x, df["specific"]):
        ax.text(xi, v + 0.8, int(v), ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(i)) for i in df["individual"]], fontsize=7)
    ax.set_xlabel("Individual")
    ax.set_ylabel("Donor-specific peptides")
    ax.set_ylim(0, df["specific"].max() * 1.25)
    ax.set_title("Donor-specific antibody-V peptides in all 18 individuals")
    note = [f"total = {int(df['specific'].sum())}"]
    if enrichment is not None and np.isfinite(enrichment):
        note.append(f"≈{enrichment:.0f}× over repertoire null")  # noqa: RUF001
    if p_value is not None:
        note.append(f"permutation p≈{p_value:.2f} (Fig. S1)")
    ax.text(
        0.97,
        0.95,
        "\n".join(note),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        bbox={"boxstyle": "round", "fc": "white", "ec": "#bbbbbb", "alpha": 0.9},
    )


def _draw_alignment_rows(ax: mpl.axes.Axes, al: Alignment, y_top: float, row_h: float, x0: float, cw: float) -> float:
    """Render one alignment block (germline / observed / region bar). Returns next y."""
    n = len(al.obs)
    label = f"Ind{al.individual:02d}  {al.v_call}/{al.j_call}  [{al.consensus_region}]  {al.n_shm} SHM"
    ax.text(
        x0,
        y_top,
        label,
        fontsize=7.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=LOCUS_COLOR.get(al.locus, "#333333"),
    )
    y_germ = y_top - row_h
    y_obs = y_germ - row_h
    y_bar = y_obs - row_h * 0.55
    has_germ = al.germ is not None
    for i in range(n):
        xc = x0 + i * cw
        reg = al.regions[i] if i < len(al.regions) else "?"
        ax.add_patch(
            mpl.patches.Rectangle(
                (xc, y_bar - row_h * 0.18), cw * 0.92, row_h * 0.36, color=REGION_COLOR.get(reg, "#eceff1"), ec="none"
            )
        )
        g = al.germ[i] if has_germ else "."
        ax.text(xc + cw / 2, y_germ, g, fontsize=7.5, ha="center", va="center", family="monospace", color="#9e9e9e")
        is_shm = i in al.shm
        ax.text(
            xc + cw / 2,
            y_obs,
            al.obs[i],
            fontsize=7.5,
            ha="center",
            va="center",
            family="monospace",
            color=RETAINED if is_shm else TEXT,
            fontweight="bold" if is_shm else "normal",
        )
        if is_shm:
            ax.text(xc + cw / 2, y_obs - row_h * 0.5, "*", fontsize=8, ha="center", va="center", color=RETAINED)
    ax.text(x0 - cw, y_germ, "germ", fontsize=6.5, ha="right", va="center", color="#9e9e9e")
    ax.text(x0 - cw, y_obs, "obs", fontsize=6.5, ha="right", va="center", color=TEXT)
    return y_bar - row_h * 1.4


def draw_examples(ax: mpl.axes.Axes, detailed: list[Alignment]) -> None:
    """Two stacked worked examples with germline comparison and SHM marks."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("De novo peptides carry the donor's somatic mutations", loc="left")
    cw = 0.026
    row_h = 0.085
    y = 0.92
    x0 = 0.10
    for al in detailed:
        y = _draw_alignment_rows(ax, al, y, row_h, x0, cw)
    legend = [
        mpl.patches.Patch(color=REGION_COLOR["cdr2"], label="CDR"),
        mpl.patches.Patch(color=REGION_COLOR["framework"], label="Framework"),
        mpl.lines.Line2D([], [], marker="*", color=RETAINED, ls="none", label="somatic mutation vs germline"),
    ]
    ax.legend(handles=legend, loc="lower left", fontsize=7, ncol=3, bbox_to_anchor=(0.0, -0.02))


def draw_gallery(ax: mpl.axes.Axes, gallery: list[Alignment]) -> None:
    """Compact strip: one residue-colored peptide per row across loci/regions."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Validated antibody-V peptides across loci", loc="left")
    cw = 0.022
    x0 = 0.26
    n = len(gallery)
    for k, al in enumerate(gallery):
        y = 0.90 - k * (0.86 / max(n, 1))
        ax.text(
            0.02,
            y,
            f"Ind{al.individual:02d} {al.locus} {al.v_call}",
            fontsize=7,
            va="center",
            ha="left",
            color=LOCUS_COLOR.get(al.locus, "#333"),
        )
        for i, res in enumerate(al.obs):
            xc = x0 + i * cw
            reg = al.regions[i] if i < len(al.regions) else "?"
            ax.add_patch(
                mpl.patches.Rectangle(
                    (xc, y - 0.028), cw * 0.92, 0.056, color=REGION_COLOR.get(reg, "#eceff1"), ec="white", lw=0.4
                )
            )
            ax.text(
                xc + cw / 2,
                y,
                res,
                fontsize=7,
                ha="center",
                va="center",
                family="monospace",
                color=RETAINED if i in al.shm else TEXT,
                fontweight="bold" if i in al.shm else "normal",
            )
        ax.text(
            x0 + len(al.obs) * cw + 0.01,
            y,
            f"{al.consensus_region}, {al.n_shm} SHM",
            fontsize=6.5,
            va="center",
            ha="left",
            color="#666",
        )


def draw_null(ax: mpl.axes.Axes, draws: dict[str, list[int]], summ: pd.DataFrame) -> None:
    """Permutation null tests as effect-size and p-value evidence (supplement S1)."""

    labels = {"decoy": "shuffled peptide", "repertoire": "shuffled repertoire"}
    kinds = [k for k in ("decoy", "repertoire") if k in draws]
    y_pos = np.arange(len(kinds))[::-1]
    rows = []
    max_obs = 1
    max_null = 0.0
    for y, kind in zip(y_pos, kinds):
        row = summ[summ["null_type"] == kind].iloc[0]
        obs = int(row["observed"])
        vals = np.asarray(sorted(draws[kind]), dtype=float)
        rows.append((y, kind, row, obs, vals))
        max_obs = max(max_obs, obs)
        max_null = max(max_null, float(vals.max()) if vals.size else 0.0)

    if not rows:
        ax.text(0.5, 0.5, "No null draws", ha="center", va="center", transform=ax.transAxes, color=MUTED_TEXT)
        ax.axis("off")
        return

    left_limit = max(10.0, float(np.ceil((max_null + 2.0) / 5.0) * 5.0))
    use_break = max_obs > left_limit * 1.6
    break_gap = max(3.0, left_limit * 0.12)
    right_span = max(6.0, left_limit * 0.22)
    right_start = left_limit + break_gap

    def xform(values: np.ndarray | list[float]) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        if not use_break:
            return arr
        scale = right_span / max(max_obs - left_limit, 1.0)
        right_values = right_start + np.maximum(arr - left_limit, 0.0) * scale
        return np.where(arr <= left_limit, arr, right_values)

    for y, _kind, row, obs, vals in rows:
        xs = xform(vals)
        jitter = np.linspace(-0.10, 0.10, len(vals)) if len(vals) > 1 else np.array([0.0])
        ax.scatter(
            xs, y + jitter, s=18, color=PUBLIC, alpha=0.72, edgecolor="white", linewidth=0.25, label="null draws"
        )
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        ax.plot(xform([q1, q3]), [y, y], color=MUTED_TEXT, lw=5.4, solid_capstyle="round")
        ax.plot(xform([med])[0], y, marker="|", color="white", markersize=10, markeredgewidth=1.4)
        obs_x = xform([obs])[0]
        ax.scatter([obs_x], [y], s=68, marker="D", color=RETAINED, edgecolor="white", linewidth=0.5, zorder=5)

        null_mean = float(row["null_mean"])
        enrichment = obs / null_mean if null_mean else np.inf
        null_max = float(vals.max()) if vals.size else 0.0
        null_range = f"null {int(vals.min())}-{int(vals.max())}, mean {null_mean:.1f}" if vals.size else "null empty"
        null_label_x = min(left_limit - 0.7, xform([max(null_max, null_mean)])[0] + 1.0)
        ax.text(
            null_label_x,
            y + 0.18,
            null_range,
            ha="right",
            va="bottom",
            fontsize=6.1,
            color=MUTED_TEXT,
        )
        obs_label = (
            f"observed {obs:,}\n"
            f"p={float(row['p_value']):.3g}, FDR={float(row['empirical_fdr']):.3g}\n"
            f"{enrichment:.0f}x null mean"
        )
        ax.text(
            obs_x + 0.85,
            y,
            obs_label,
            ha="left",
            va="center",
            fontsize=7.0,
            color=TEXT,
        )

    if use_break:
        left_ticks = [0, 5, 10, 20, 30, 40, 50]
        left_ticks = [t for t in left_ticks if t <= left_limit]
        if int(left_limit) not in left_ticks:
            left_ticks.append(int(left_limit))
        tick_counts = [*left_ticks, max_obs]
        ax.set_xticks(xform(tick_counts))
        ax.set_xticklabels([str(t) for t in tick_counts])
        obs_x = xform([max_obs])[0]
        label_pad = max(8.0, left_limit * 0.42)
        ax.set_xlim(-0.7, obs_x + label_pad)

        trans = mpl.transforms.blended_transform_factory(ax.transData, ax.transAxes)
        break_x = left_limit + break_gap / 2
        ax.text(break_x, -0.04, "//", ha="center", va="top", fontsize=9.0, color=AXIS, transform=trans, clip_on=False)
        ax.text(
            break_x,
            0.98,
            f"{int(left_limit) + 1}-{max_obs - 1} omitted",
            ha="center",
            va="top",
            fontsize=5.6,
            color=MUTED_TEXT,
            transform=trans,
        )
    else:
        tick_counts = [0, 1, 2, 5, 10, 20, 50, 100, max_obs]
        tick_counts = sorted({t for t in tick_counts if t <= max_obs})
        ax.set_xticks(xform(tick_counts))
        ax.set_xticklabels([str(t) for t in tick_counts])
        ax.set_xlim(-0.7, max_obs * 1.08)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([labels.get(k, k) for k in kinds])
    ax.set_ylim(float(y_pos.min()) - 0.32, float(y_pos.max()) + 0.32)
    ax.set_xlabel("Donor-specific pairs (count; broken x-axis)")
    ax.set_title(f"Observed {max_obs:,} pairs; permutation nulls peak at {int(max_null)}", loc="left")
    ax.grid(axis="x", alpha=0.45)


def draw_rarefaction(ax: mpl.axes.Axes, df: pd.DataFrame, baseline_records: int = 34000) -> None:
    """Donor-specific vs public peptide counts against repertoire depth (S2)."""
    df = df.sort_values("mean_realized_records").reset_index(drop=True)
    x = df["mean_realized_records"]
    spec = df["total_individual_specific_BCR_hit"]
    public = df["total_also_in_other_individuals"]
    (l1,) = ax.plot(x, spec, "o-", color=OWN, lw=1.1, ms=4.0, label="donor-specific (left)")
    ax.set_xscale("log")
    ax.set_xlabel("Productive BCR records/donor (mean; log)")
    ax.set_ylabel("Donor-specific peptides", color=OWN)
    ax.tick_params(axis="y", labelcolor=OWN)
    ax.set_ylim(0, spec.max() * 1.18)

    ax2 = ax.twinx()
    (l2,) = ax2.plot(x, public, "s--", color="#8fa5b1", lw=1.1, ms=3.8, label="public/shared (right)")
    ax2.set_ylabel("Peptides in ≥1 other donor", color=PUBLIC)
    ax2.tick_params(axis="y", labelcolor=PUBLIC)
    ax2.spines["right"].set_visible(True)

    ax.axvline(baseline_records, color=TEXT, ls=":", lw=0.9)
    baseline_i = int(np.abs(x.to_numpy() - baseline_records).argmin())
    peak_i = int(spec.to_numpy().argmax())
    final_i = len(df) - 1
    ax.scatter(
        [x.iloc[baseline_i]], [spec.iloc[baseline_i]], s=48, color=OWN, edgecolor="white", linewidth=0.6, zorder=4
    )
    ax.scatter([x.iloc[final_i]], [spec.iloc[final_i]], s=48, color=OWN, edgecolor="white", linewidth=0.6, zorder=4)
    ax.annotate(
        f"50k panel\n{int(spec.iloc[baseline_i])} own-only",
        xy=(x.iloc[baseline_i], spec.iloc[baseline_i]),
        xytext=(0.42, 0.90),
        textcoords="axes fraction",
        ha="left",
        va="bottom",
        fontsize=6.9,
        bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.82},
        arrowprops={"arrowstyle": "->", "color": TEXT, "lw": 0.75},
    )
    ax.annotate(
        f"deeper repertoires make\npublic matches visible\n{int(spec.iloc[final_i])} own-only at {x.iloc[final_i] / 1e6:.1f}M",
        xy=(x.iloc[final_i], spec.iloc[final_i]),
        xytext=(0.56, 0.25),
        textcoords="axes fraction",
        fontsize=6.9,
        arrowprops={"arrowstyle": "->", "color": TEXT, "lw": 0.75},
    )
    ax.text(
        0.98,
        0.05,
        f"peak = {int(spec.iloc[peak_i])} donor-specific pairs",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.0,
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": GRID, "alpha": 0.96, "lw": 0.6},
    )
    ax.set_title("Depth sensitivity", loc="left")
    ax.grid(True, which="both", alpha=0.38)
    ax.legend(handles=[l1, l2], loc="upper left")
