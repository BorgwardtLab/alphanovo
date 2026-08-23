"""Gallery specification for the unexplained-pool panel series.

The specification lives beside the panels rather than inside
:mod:`experiments.plasma.panels.plasma_panel_gallery` so that the manuscript series and this
analysis series do not have to be edited together, and so the claim text sits next to the code that
produces the number it quotes.

Every claim below is a number from ``runs/plasma/unknown/mass_equiv``, produced by
``unknown_pool.py ladder``. Update them together or not at all.

The pool these panels dissect is one wedge of the main figure's origin donut: the 26,830 peptides
the search left unassigned. That donut's outer ring now claims 17,004 of them for the reference
proteome or a donor's antibody repertoire, so "the pool" here always means the block as the search
left it, before any reassignment, and a panel measuring a rung says nothing about whether the ring
is allowed to claim on it.

Three of these panels -- the distance ladder, the protein census and the misread family -- are also
lettered panels of the composite, so their text has to read correctly both as a member of this
series and beside the figure. None of them is a supplement, and nothing here may call them one.
"""

from experiments.plasma.panels.plasma_panel_gallery import GallerySpec

UNKNOWN_POOL_GROUPS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "What the pool is",
        (
            ("unknown_explanation_ladder", "Explanation ladder"),
            ("unknown_source_reach", "Reach of every database"),
            ("unknown_public_evidence", "Observed by anyone else"),
        ),
    ),
    (
        "How the pool was made",
        (
            ("unknown_anchor_families", "One region, many wrong completions"),
            ("unknown_misread_family", "One family residue by residue"),
            ("unknown_protein_census", "Proteins behind the near misses"),
        ),
    ),
    (
        "Modifications and composition",
        (
            ("unknown_mass_shift", "Mass shift of the substitution"),
            ("unknown_composition", "Residue composition"),
        ),
    ),
    (
        "Distance and evidence",
        (("unknown_distance_profile", "Substitution distance by source"),),
    ),
)

UNKNOWN_POOL_EXPLANATIONS: dict[str, tuple[str, str]] = {
    "unknown_explanation_ladder": (
        "18,015 of the 26,830 peptides the search left unassigned (67.1%) come within three "
        "substitutions of some searched source, against 5,224 (19.5%) of a pseudo-reversed pool "
        "that holds length, composition and the cleavage residue fixed. The zero-distance bar is "
        "split because the two halves are not equal evidence: 187 peptides occur verbatim against "
        "8 of the null, but the 156 that need a mass-equivalent rewrite face 95 in the null, so "
        "that category is barely enriched. The donut's outer ring claims on the closest rungs "
        "only: at two and three substitutions the null is within a factor of two of the pool, so "
        "those rungs are measured here and refused there.",
        "Y lists the distance categories in reading order, closest first. X is peptides on a "
        "logarithmic axis. Grey is the observed pool, magenta the pseudo-reversed null; both bars "
        "carry their exact count. Distance is measured over each peptide and its mass-equivalent "
        "variants, so a category is reachable by a rewrite as well as by an exact window.",
    ),
    "unknown_source_reach": (
        "The immunoglobulin germline set reaches 11.5% of the pool at 63x its own coincidence rate "
        "and the curated contaminant set 13.8% at 19x, while non-canonical ORFs reach 16.8% at only "
        "1x. Reach and specificity are different quantities: the largest database is not the most "
        "informative one.",
        "Y lists every searched database. X is the share of the 26,830 peptides within three "
        "substitutions of it. Grey is observed, magenta the pseudo-reversed null; the trailing text "
        "repeats both percentages and their ratio. The reference and repertoire rows start at one "
        "substitution because an exact hit there would not have left the peptide unassigned.",
    ),
    "unknown_public_evidence": (
        "292 of 26,830 peptides (1.1%) have ever been observed in a human plasma dataset by "
        "anyone, against 5 in the null. 5,436 are one substitution away from a peptide that has, "
        "against 86. The pool is not made of sequences the field has been missing. Public "
        "observation is still deliberately not a wedge of the origin donut's outer ring: a peptide "
        "list is evidence that a sequence is real, not a statement of which protein it came from.",
        "X is the distance to the closest of the 288,930 peptides in the PeptideAtlas human plasma "
        "build, which aggregates 158 datasets and 183.7 million PSMs. Y is peptides of 26,830. Grey "
        "is observed, magenta the pseudo-reversed null; every bar carries its count.",
    ),
    "unknown_anchor_families": (
        "One correctly-read region of one abundant protein produces dozens of distinct wrong "
        "completions, each of which entered the predicted library as its own entry and was accepted "
        "at 1% FDR. The largest families sit on immunoglobulin constant regions and albumin.",
        "Y is a seven-residue anchor that the reference proteome contains, labelled with the "
        "terminus it occupies and the gene supplying it. X counts the distinct pool peptides "
        "carrying that anchor. Only anchors shared by at least eight peptides are shown.",
    ),
    "unknown_misread_family": (
        "Within one family the anchors are identical and everything between them differs, which is "
        "what a de novo model produces where consecutive backbone fragments are missing: the mass "
        "of the stretch is known and its order is not. Several members are identified in all 18 "
        "donors, so reproducibility is not evidence of sequence correctness.",
        "Each row is one pool peptide, one cell per residue, aligned on the shared terminus. Grey "
        "cells lie inside an exact run of at least five residues shared with the named protein; "
        "pale magenta cells do not. Five residues is this panel's drawing unit, so that the anchor "
        "reads as one block, and not the ten-residue run the donut's outer ring claims on. The "
        "trailing text gives the donors and PSMs supporting that peptide. Rows are ordered by donor "
        "breadth.",
    ),
    "unknown_protein_census": (
        "The 17,672 peptides within three substitutions of a searched source resolve to 6,695 "
        "genes, led by albumin with 2,059 of the 17,582 that name a protein entry. That ordering is "
        "the abundance ranking of the plasma proteome, not a list of candidate discoveries.",
        "Y is the gene of the entry carrying that peptide's longest exact run, largest at the top. "
        "X counts peptides misreading it on a log scale, of the 17,582 named near misses, and each "
        "bar carries that count as text with no percentage. The axis is logarithmic because "
        "albumin's 2,059 against a twelfth row of 180 spends a linear axis on one bar. Twelve genes "
        "are drawn, which is the depth at which a 5 pt gene symbol still keeps half its own height "
        "clear of its neighbour in this cell.",
    ),
    "unknown_mass_shift": (
        "Where one substitution separates a peptide from the reference, the shift piles up on "
        "unmodelled modifications rather than spreading out: deamidation accounts for 285 peptides "
        "against 0 in the null. The largest remaining pile-up, +57.021 Da, is every case G to N or "
        "A to Q, which carbamidomethylation cannot explain because it is not sanctioned on either "
        "residue; +57.021 Da is exactly a glycine, so it is a residue-merge artifact.",
        "X is the mass of the observed residue minus the mass of the reference residue, binned at "
        "0.02 Da. Upward bars are the observed pool, downward bars the pseudo-reversed null on the "
        "same scale. Labels name a modification only where a curated modification of that mass can "
        "occur on that reference residue; the magenta label marks a pile-up where none can.",
    ),
    "unknown_composition": (
        "The pool is depleted in I/L by 5.4 percentage points against the reference-matching "
        "peptides and enriched in serine, threonine, histidine and aspartate: small hydrophilic "
        "residues are what fills a stretch whose mass is known and whose order is not.",
        "X lists residues with I and L collapsed, ordered by the difference. Y is the percentage-"
        "point difference between the pool and the reference-matching peptides. Grey marks "
        "enrichment, magenta depletion.",
    ),
    "unknown_distance_profile": (
        "At one substitution the repertoires reach 14.3% of the pool against 0.16% of the null and "
        "the reference 13.4% against 1.7%, while the nearest of any source reaches 29.5% against "
        "2.6%. Enrichment falls with every additional substitution, which is why the measurement "
        "stops at three and why the donut's outer ring claims only at one.",
        "X is the number of substitutions to the closest equal-length window, searched over each "
        "peptide and its mass-equivalent variants. Y is the share of the 26,830 peptides. Bars are "
        "grouped reference, repertoires, nearest of any source, each immediately followed by its "
        "pseudo-reversed null in magenta; every bar carries its percentage.",
    ),
}

UNKNOWN_POOL_SERIES = GallerySpec(
    title="Plasma unexplained-pool panel series",
    output_name="unknown_pool_panels.html",
    groups=UNKNOWN_POOL_GROUPS,
    explanations=UNKNOWN_POOL_EXPLANATIONS,
)
