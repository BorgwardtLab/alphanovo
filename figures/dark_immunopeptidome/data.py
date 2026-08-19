"""Source-data access and derivations for the dark-immunopeptidome figures.

The workbook deposited with the manuscript (``Source Data-1.xlsx``) holds one
sheet per panel of Figures HL1 and HL2. Every number drawn by
:mod:`figures.dark_immunopeptidome.panels` comes from those sheets, so the
redrawn panels trace back to the deposited data rather than to the Illustrator
artwork.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# Inputs and rendered output live beside the other figure data on the group share,
# not in the repository: the workbook is a deposited binary and the panels are
# outputs that change on every re-render.
FIGURE_DATA_DIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/dark_immunopeptidome")
SOURCE_DATA_PATH = FIGURE_DATA_DIR / "Source Data-1.xlsx"
ARTIFACTS_DIR = FIGURE_DATA_DIR / "artifacts"

CELL_LINES = ("ST88-14", "ST88-3", "NF90-8", "S462")

AMINO_ACIDS = tuple("ACDEFGHIKLMNPQRSTVWY")

# Weighted log2FC cut that recovers the published screen result exactly: 131
# binders, splitting 78/28/21 across 9-, 10- and 11-mers (the three motif panels)
# plus four 8-mers. The cut itself is not recorded in the source data.
BINDER_LOG2FC_THRESHOLD = 0.3

# Panel HL1g groups the surveyed genes by their role in antigen presentation.
# Enumerated rather than pattern-matched so a change in the sheet's gene set
# fails loudly in :func:`antigen_presentation_response`.
ANTIGEN_PRESENTATION_GROUPS = {
    "Constitutive proteasome": ("PSMB5", "PSMB6", "PSMB7"),
    "Immunoproteasome": ("PSMB8", "PSMB9", "PSMB10"),
    "Antigen processing": (
        "HLA-A",
        "HLA-B",
        "HLA-C",
        "B2M",
        "HLA-DRA",
        "ERAP1",
        "ERAP2",
        "CD74",
        "HLA-E",
        "HLA-F",
        "TAP1",
        "TAP2",
        "TAPBP",
    ),
}

RESIDUE_CLASSES = ("acidic", "polar uncharged", "special", "nonpolar", "hydrophobic", "basic")

_TRANSCRIPT_GROUPS = ("Expressed transcripts", "Canonical ORF", "Non-canonical ORF")


class SourceData:
    """Reader for the published Figure HL1/HL2 source-data workbook.

    Parameters
    ----------
    path : str or pathlib.Path
        Location of ``Source Data-1.xlsx``.

    Example
    -------
    >>> from figures.dark_immunopeptidome.data import SourceData  # doctest: +SKIP
    >>> source = SourceData("Source Data-1.xlsx")  # doctest: +SKIP
    >>> source.sheet("Fig. HL1c").shape  # doctest: +SKIP
    (5, 2)
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._workbook = pd.ExcelFile(self.path)

    def sheet(self, name: str) -> pd.DataFrame:
        """Return one panel sheet.

        Parameters
        ----------
        name : str
            Sheet name, e.g. ``"Fig. HL1c"``.

        Returns
        -------
        pandas.DataFrame
            The sheet with its first row used as the header.
        """
        return self._workbook.parse(name)


def peptide_counts(source: SourceData) -> pd.DataFrame:
    """Identified peptides per cell line, untreated and IFN-gamma treated (HL1a, HL1b).

    The HL1a sheet is a peptide-by-sample detection matrix; the panel plots its
    column sums.

    Parameters
    ----------
    source : SourceData
        Open source-data workbook.

    Returns
    -------
    pandas.DataFrame
        Columns ``cell_line``, ``untreated``, ``ifng``, one row per cell line.
    """
    detections = source.sheet("Fig. HL1a")
    return pd.DataFrame(
        [
            {
                "cell_line": cell_line,
                "untreated": int(detections[cell_line].sum()),
                "ifng": int(detections[f"{cell_line}_IFN"].sum()),
            }
            for cell_line in CELL_LINES
        ]
    )


def ifng_response_pvalue(counts: pd.DataFrame) -> float:
    """Paired t-test on log2 peptide counts across the four cell lines (HL1b).

    Counts span an order of magnitude between cell lines, so the test runs on
    log2 counts: the treatment effect is multiplicative, and testing raw counts
    lets the largest line dominate the paired differences.

    Parameters
    ----------
    counts : pandas.DataFrame
        Output of :func:`peptide_counts`.

    Returns
    -------
    float
        Two-sided p-value.
    """
    return float(stats.ttest_rel(np.log2(counts["ifng"]), np.log2(counts["untreated"])).pvalue)


def peptide_lengths(source: SourceData) -> pd.DataFrame:
    """Length distribution of the class I HLA-bound peptides (HL1c).

    Parameters
    ----------
    source : SourceData
        Open source-data workbook.

    Returns
    -------
    pandas.DataFrame
        Columns ``length`` and ``count``.
    """
    sheet = source.sheet("Fig. HL1c")
    return sheet.rename(columns={"Peptide Length (a.a.)": "length", "# Peptides": "count"})


def dark_fraction(source: SourceData) -> pd.DataFrame:
    """Canonical and dark immunopeptidome shares per cell line (HL1d).

    Parameters
    ----------
    source : SourceData
        Open source-data workbook.

    Returns
    -------
    pandas.DataFrame
        Columns ``cell_line``, ``canonical``, ``dark``; each row sums to one.
    """
    sheet = source.sheet("Fig. HL1d")
    return sheet.rename(
        columns={
            "CellLine": "cell_line",
            "Canonical immunopeptidome": "canonical",
            "Dark immunopeptidome": "dark",
        }
    )


def orf_classes(source: SourceData) -> pd.DataFrame:
    """Peptide counts per source-ORF class (HL1e).

    Parameters
    ----------
    source : SourceData
        Open source-data workbook.

    Returns
    -------
    pandas.DataFrame
        Columns ``orf_class`` and ``count``, in sheet order.
    """
    sheet = source.sheet("Fig. HL1e")
    return sheet.rename(columns={"Class": "orf_class", "# Peptides": "count"})


def transcript_levels(source: SourceData) -> dict[str, np.ndarray]:
    """Transcript levels for expressed, canonical-ORF and non-canonical-ORF genes (HL1f).

    The three columns have different lengths, so they are returned as separate
    arrays rather than a ragged frame.

    Parameters
    ----------
    source : SourceData
        Open source-data workbook.

    Returns
    -------
    dict of str to numpy.ndarray
        Keyed by ``"Expressed transcripts"``, ``"Canonical ORF"`` and
        ``"Non-canonical ORF"``.
    """
    sheet = source.sheet("Fig. HL1f")
    return {
        group: sheet[column].dropna().to_numpy(dtype=float)
        for group, column in zip(_TRANSCRIPT_GROUPS, sheet.columns, strict=True)
    }


def transcript_level_pvalues(levels: dict[str, np.ndarray]) -> dict[str, float]:
    """Mann-Whitney U tests of each ORF group against all expressed transcripts (HL1f).

    Parameters
    ----------
    levels : dict of str to numpy.ndarray
        Output of :func:`transcript_levels`.

    Returns
    -------
    dict of str to float
        Two-sided p-value per ORF group.
    """
    background = levels["Expressed transcripts"]
    return {group: float(stats.mannwhitneyu(levels[group], background).pvalue) for group in _TRANSCRIPT_GROUPS[1:]}


def antigen_presentation_response(source: SourceData) -> pd.DataFrame:
    """IFN-gamma response of the antigen-presentation machinery (HL1g).

    Parameters
    ----------
    source : SourceData
        Open source-data workbook.

    Returns
    -------
    pandas.DataFrame
        One row per gene in sheet order, with the per-cell-line log2 fold changes,
        their mean in ``mean_log2fc``, and the pathway ``group``.

    Raises
    ------
    ValueError
        If the sheet's gene set differs from :data:`ANTIGEN_PRESENTATION_GROUPS`.
    """
    sheet = source.sheet("Fig. HL1g").rename(columns={"CellLine": "gene"})
    gene_to_group = {gene: group for group, genes in ANTIGEN_PRESENTATION_GROUPS.items() for gene in genes}
    unmapped = set(sheet["gene"]) ^ set(gene_to_group)
    if unmapped:
        raise ValueError(f"Gene set mismatch between HL1g and ANTIGEN_PRESENTATION_GROUPS: {sorted(unmapped)}")
    sheet["mean_log2fc"] = sheet[list(CELL_LINES)].mean(axis=1)
    sheet["group"] = sheet["gene"].map(gene_to_group)
    return sheet


def c_terminal_enrichment(source: SourceData) -> pd.DataFrame:
    """IFN-gamma response per C-terminal residue, canonical versus dark (HL1h).

    Parameters
    ----------
    source : SourceData
        Open source-data workbook.

    Returns
    -------
    pandas.DataFrame
        Columns ``residue``, ``canonical``, ``dark``, ``n_dark`` and ``residue_class``.

    Raises
    ------
    ValueError
        If the sheet uses a residue class outside :data:`RESIDUE_CLASSES`.
    """
    sheet = source.sheet("Fig. HL1h").rename(
        columns={
            "C-terminal residue": "residue",
            "Canonical immunopeptidome": "canonical",
            "Dark immunopeptidome": "dark",
            "# Dark immunopeptides": "n_dark",
            "Class": "residue_class",
        }
    )
    # The sheet separates "polar uncharged" with a non-breaking space.
    sheet["residue_class"] = sheet["residue_class"].str.replace("\xa0", " ", regex=False)
    unknown = set(sheet["residue_class"]) - set(RESIDUE_CLASSES)
    if unknown:
        raise ValueError(f"Unknown residue classes in HL1h: {sorted(unknown)}")
    return sheet


def c_terminal_correlation(enrichment: pd.DataFrame) -> tuple[float, float]:
    """Spearman correlation between canonical and dark C-terminal responses (HL1h).

    Parameters
    ----------
    enrichment : pandas.DataFrame
        Output of :func:`c_terminal_enrichment`.

    Returns
    -------
    tuple of float
        Spearman rho and its two-sided p-value.
    """
    result = stats.spearmanr(enrichment["canonical"], enrichment["dark"])
    return float(result.statistic), float(result.pvalue)


def library_screen(source: SourceData) -> pd.DataFrame:
    """Weighted fold changes of the dark-immunopeptidome library screen (HL2c, HL2d).

    Parameters
    ----------
    source : SourceData
        Open source-data workbook.

    Returns
    -------
    pandas.DataFrame
        Columns ``peptide``, ``length``, ``rank``, ``replicate_1``, ``replicate_2``,
        ``weighted_log2fc`` and the boolean ``is_binder``.
    """
    sheet = source.sheet("Fig. HL2a-d")
    screen = sheet.rename(
        columns={
            "Peptide": "peptide",
            "Length": "length",
            "Rank": "rank",
            "weighted log2FC, rep1": "replicate_1",
            "weighted log2FC, rep2": "replicate_2",
            "weighted log2FC, average": "weighted_log2fc",
        }
    )
    screen["is_binder"] = screen["weighted_log2fc"] > BINDER_LOG2FC_THRESHOLD
    return screen


def binder_motifs(screen: pd.DataFrame, lengths: tuple[int, ...] = (9, 10, 11)) -> dict[int, list[str]]:
    """Binder peptide sequences grouped by length, for the motif logos (HL2e).

    Parameters
    ----------
    screen : pandas.DataFrame
        Output of :func:`library_screen`.
    lengths : tuple of int, optional
        Peptide lengths to return.

    Returns
    -------
    dict of int to list of str
        Binder sequences per length.
    """
    binders = screen[screen["is_binder"]]
    return {length: binders.loc[binders["length"] == length, "peptide"].tolist() for length in lengths}
