"""Signed Kullback-Leibler logos with a pooled assay background and Hobohm1 weights.

The calculation follows Thomsen and Nielsen (2012), doi:10.1093/nar/gks469.
Stretched residue glyphs are paths; all axes and annotations remain editable text.
"""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch
from matplotlib.text import TextPath
from matplotlib.transforms import Affine2D

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.dark_immunopeptidome import data
from experiments.dark_immunopeptidome.data import AMINO_ACIDS

AA_COLORS = {
    residue: data.RESIDUE_CLASS_HEX[residue_class] for residue, residue_class in data.RESIDUE_CLASS_BY_RESIDUE.items()
}
GLYPH_WIDTH = 0.88
_GLYPH_FONT = FontProperties(family="sans-serif", weight="bold")


def pooled_background(peptides: list[str]) -> pd.Series:
    """Pool residues across the complete tested population after merging I into L.

    Parameters
    ----------
    peptides : list of str
        Assay-encoded sequences; I is merged into L before counting.

    Returns
    -------
    pandas.Series
        Global amino-acid probabilities in the shared residue order.
    """
    if not peptides or any(not p or set(p) - set(AMINO_ACIDS) for p in peptides):
        raise ValueError("Background requires nonempty standard-amino-acid sequences")
    counts = (
        pd.Series(list(normalize_peptide_sequence("".join(peptides)).replace("I", "L")))
        .value_counts()
        .reindex(AMINO_ACIDS, fill_value=0)
    )
    return counts / counts.sum()


def hobohm1_weights(peptides: list[str], threshold: float = 0.63) -> pd.DataFrame:
    """Cluster ungapped peptides greedily in input order and weight each cluster equally.

    Parameters
    ----------
    peptides : list of str
        Equal-length assay sequences in deterministic order, normalized I-to-L before clustering.
    threshold : float
        Strict sequence-identity threshold for joining a representative's cluster.

    Returns
    -------
    pandas.DataFrame
        Original order, assay sequence, I/L-normalized sequence, cluster and reciprocal-cluster-size weight.
    """
    if not peptides or len({len(p) for p in peptides}) != 1:
        raise ValueError("Peptides must be a nonempty list sharing one length")
    if any(not p or set(p) - set(AMINO_ACIDS) for p in peptides):
        raise ValueError("Only ungapped standard-amino-acid sequences are supported")
    # Use the shared equivalence rule; L is the residue label in the existing logo.
    normalized = [normalize_peptide_sequence(p).replace("I", "L") for p in peptides]
    letters = np.array([list(p) for p in normalized])
    clusters = np.full(len(peptides), -1)
    cluster = 0
    for i in range(len(peptides)):
        if clusters[i] != -1:
            continue
        identity = (letters == letters[i]).mean(axis=1)
        members = (clusters == -1) & (identity > threshold)
        clusters[members] = cluster
        cluster += 1
    sizes = np.bincount(clusters)
    return pd.DataFrame(
        {
            "input_order": np.arange(len(peptides)),
            "assay_peptide": peptides,
            "peptide": normalized,
            "cluster": clusters,
            "weight": 1 / sizes[clusters],
        }
    )


def logo_values(peptides: list[str], background: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Calculate weighted frequencies and signed KL letter heights without pseudocounts.

    Parameters
    ----------
    peptides : list of str
        Ordered positive assay sequences of one length; I is merged into L before weighting and counting.
    background : pandas.Series
        Pooled residue probabilities from all tested sequences.

    Returns
    -------
    tuple of pandas.DataFrame
        Sequence weights, position-specific frequencies and signed letter heights.
        At each position D=sum(p*log2(p/q)); a letter has height D*p*sign(p-q).
        Unobserved residues have zero height.
    """
    weights = hobohm1_weights(peptides)
    letters = np.array([list(p) for p in weights.peptide])
    frequencies = np.stack([np.average(letters == aa, axis=0, weights=weights.weight) for aa in AMINO_ACIDS], axis=1)
    q = background.reindex(AMINO_ACIDS).to_numpy()
    if np.any(q < 0) or not np.isclose(q.sum(), 1) or np.any((q == 0) & (frequencies > 0).any(axis=0)):
        raise ValueError("Background must be normalized and positive for every observed amino acid")
    log_odds = np.zeros_like(frequencies)
    observed = frequencies > 0
    np.log2(np.divide(frequencies, q, out=np.ones_like(frequencies), where=observed), out=log_odds, where=observed)
    divergence = (frequencies * log_odds).sum(axis=1)
    heights = divergence[:, None] * frequencies * np.sign(log_odds)
    index = pd.Index(range(1, letters.shape[1] + 1), name="position")
    return (
        weights,
        pd.DataFrame(frequencies, index=index, columns=AMINO_ACIDS),
        pd.DataFrame(heights, index=index, columns=AMINO_ACIDS),
    )


def _draw_glyph(ax: plt.Axes, letter: str, rect: tuple[float, float, float, float], color: str) -> None:
    x, y, width, height = rect
    path = TextPath((0, 0), letter, size=1, prop=_GLYPH_FONT)
    bbox = path.get_extents()
    transform = Affine2D().translate(-bbox.x0, -bbox.y0).scale(width / bbox.width, height / bbox.height).translate(x, y)
    ax.add_patch(PathPatch(transform.transform_path(path), facecolor=color, edgecolor="none", linewidth=0))


def draw_logo(ax: plt.Axes, info: pd.DataFrame) -> None:
    """Stack all nonzero enriched and depleted letters on their respective sides of zero.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Destination axes.
    info : pandas.DataFrame
        Signed heights returned by :func:`logo_values`.
    """
    for position, row in info.iterrows():
        for sign in (1, -1):
            cumulative = 0.0
            values = row[row * sign > 0].abs().sort_values(kind="stable")
            for residue, height in values.items():
                bottom = cumulative if sign == 1 else -cumulative - height
                _draw_glyph(ax, residue, (position - GLYPH_WIDTH / 2, bottom, GLYPH_WIDTH, height), AA_COLORS[residue])
                cumulative += height
    ax.set_xlim(0.5, len(info) + 0.5)
