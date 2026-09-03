"""HLA motif matrix construction and reference PSSM loading."""

import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr

# MHC Motif Atlas class-II bundle (Gfeller lab, 59 alleles): per allele a TSV of eluted ligands with their
# NetMHCIIpan binding core, which is what a class-II logo is drawn on -- the full peptides are ragged 9-25mers
# sharing a 9-mer core register.
CLASSII_ATLAS_ZIP = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/data/mhc_classII_59alleles.zip")

AMINO_ACIDS = tuple("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

# Proteome amino-acid background frequencies used by NetMHC PSSM scoring.
# Source: standard human-proteome composition; matches NetMHC's `log2(P/Q)` scoring.
PROTEOME_BG = {
    "A": 0.074,
    "R": 0.052,
    "N": 0.045,
    "D": 0.054,
    "C": 0.025,
    "Q": 0.034,
    "E": 0.054,
    "G": 0.074,
    "H": 0.026,
    "I": 0.068,
    "L": 0.099,
    "K": 0.058,
    "M": 0.025,
    "F": 0.047,
    "P": 0.039,
    "S": 0.057,
    "T": 0.051,
    "W": 0.013,
    "Y": 0.032,
    "V": 0.073,
}


def build_pfm(peptides: list[str]) -> np.ndarray:
    """Build a position-frequency matrix from equal-length peptides.

    Parameters
    ----------
    peptides : list[str]
        Equal-length peptide sequences.

    Returns
    -------
    np.ndarray
        Frequency matrix with shape ``(length, 20)``. Each row sums to 1.
    """
    length = len(peptides[0])
    counts = np.zeros((length, len(AMINO_ACIDS)))
    for pep in peptides:
        for pos, aa in enumerate(pep):
            if aa in AA_TO_IDX:
                counts[pos, AA_TO_IDX[aa]] += 1
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return counts / row_sums


def load_reference_pssm(mat_path: Path) -> np.ndarray:
    """Load a DTU MHCMotifViewer .mat file and convert to probabilities.

    The .mat files store NetMHC log-odds scores ``S(a, p) = log2(P(a|p) / Q(a))``
    where ``Q(a)`` is the proteome amino-acid background. We recover
    ``P(a|p) = Q(a) * 2^S(a, p)`` and renormalize each row to sum to 1 to absorb
    pseudocount/regularization residuals. I/L normalization is then applied
    (L merged into I) to match the pipeline's mass-spec convention.

    Parameters
    ----------
    mat_path : Path
        Path to the .mat file.

    Returns
    -------
    np.ndarray
        Probability matrix with shape ``(n_positions, 20)``.
    """
    header_cols: list[str] | None = None
    rows: list[list[float]] = []
    with open(mat_path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", "Last")):
                continue
            parts = stripped.split()
            if all(len(p) == 1 and p.isalpha() for p in parts):
                header_cols = parts
                continue
            scores = [float(x) for x in parts[2:]]
            rows.append(scores)

    if header_cols is None:
        header_cols = list(AMINO_ACIDS)

    pssm = np.array(rows)
    bg = np.array([PROTEOME_BG.get(aa, 0.05) for aa in header_cols])
    probs = bg[None, :] * np.power(2.0, pssm)
    probs = probs / probs.sum(axis=1, keepdims=True)

    col_idx = {aa: i for i, aa in enumerate(header_cols)}
    result = np.zeros((probs.shape[0], len(AMINO_ACIDS)))
    for i, aa in enumerate(AMINO_ACIDS):
        if aa in col_idx:
            result[:, i] = probs[:, col_idx[aa]]

    i_idx = AA_TO_IDX["I"]
    l_idx = AA_TO_IDX["L"]
    result[:, i_idx] += result[:, l_idx]
    result[:, l_idx] = 0.0

    return result


def find_reference_mat(allele: str, reference_dir: Path) -> Path | None:
    """Find the .mat file for an allele in the reference directory.

    Parameters
    ----------
    allele : str
        Allele name (e.g. ``HLA-A02:01``).
    reference_dir : Path
        Directory containing .mat files.

    Returns
    -------
    Path or None
        Path to the .mat file, or None if not found.
    """
    sanitized = allele.replace(":", "").replace("*", "")
    mat_path = reference_dir / f"{sanitized}.mat"
    if mat_path.exists():
        return mat_path
    sanitized_alt = re.sub(r"HLA-([A-C])(\d)", r"HLA-\g<1>0\2", sanitized)
    mat_path_alt = reference_dir / f"{sanitized_alt}.mat"
    return mat_path_alt if mat_path_alt.exists() else None


def probability_to_information_matrix(probabilities: np.ndarray) -> np.ndarray:
    """Convert amino-acid probabilities to information-content logo heights.

    Parameters
    ----------
    probabilities : np.ndarray
        Probability matrix with one position per row and amino acids in columns.

    Returns
    -------
    np.ndarray
        Information-content matrix with the same shape as ``probabilities``.
    """
    probs = np.asarray(probabilities, dtype=float)
    row_sums = probs.sum(axis=1, keepdims=True)
    if np.any(row_sums == 0):
        raise ValueError("Probability rows must have nonzero mass")
    probs = probs / row_sums

    entropy_terms = np.zeros_like(probs)
    positive = probs > 0
    entropy_terms[positive] = probs[positive] * np.log2(probs[positive])
    entropy = -entropy_terms.sum(axis=1)
    information_content = np.log2(len(AMINO_ACIDS)) - entropy
    return probs * information_content[:, None]


DEFAULT_PSEUDOCOUNT = 0.5

_BG_VECTOR = np.array([PROTEOME_BG[aa] for aa in AMINO_ACIDS], dtype=float)
_BG_VECTOR = _BG_VECTOR / _BG_VECTOR.sum()
_L_IDX = AA_TO_IDX["L"]
_I_IDX = AA_TO_IDX["I"]
_NON_L_IDX = [i for i in range(len(AMINO_ACIDS)) if i != _L_IDX]


def merge_il(matrix: np.ndarray) -> np.ndarray:
    """Fold leucine mass into isoleucine, zeroing the L column.

    Mass spectrometry cannot distinguish isobaric I and L, the upstream pipeline
    relabels L as I, and the reference PSSM (:func:`load_reference_pssm`) folds L
    into I. Apply this to any observed or background matrix so all three share
    the convention before comparison.

    Parameters
    ----------
    matrix : np.ndarray
        Position matrix of shape ``(length, 20)`` with amino acids ordered as
        :data:`AMINO_ACIDS`.

    Returns
    -------
    np.ndarray
        A copy with the L column added into I and then set to zero.

    Example
    -------
    >>> import numpy as np
    >>> from motifs import merge_il, AA_TO_IDX
    >>> m = np.zeros((1, 20))
    >>> m[0, AA_TO_IDX["L"]] = 0.3
    >>> m[0, AA_TO_IDX["I"]] = 0.1
    >>> merged = merge_il(m)
    >>> bool(merged[0, AA_TO_IDX["L"]] == 0.0), round(float(merged[0, AA_TO_IDX["I"]]), 3)
    (True, 0.4)
    """
    merged = np.array(matrix, dtype=float, copy=True)
    merged[:, _I_IDX] += merged[:, _L_IDX]
    merged[:, _L_IDX] = 0.0
    return merged


def label_il_as_leucine(info: pd.DataFrame) -> pd.DataFrame:
    """Move the folded I/L mass onto the L glyph for display.

    :func:`merge_il` folds leucine into isoleucine, so a logo drawn from a folded matrix shows ``I`` for a
    stack that actually means "I or L, indistinguishable". Leucine is the commoner residue at class-I anchors
    and reads far more clearly than ``I`` at small glyph sizes, so plots relabel the pair as ``L``. Purely
    cosmetic: the stack height is unchanged, and it is a no-op on an unfolded matrix (class-II atlas cores keep
    real I and L counts, which must not be touched).

    Parameters
    ----------
    info : pd.DataFrame
        Logo heights with :data:`AMINO_ACIDS` columns.

    Returns
    -------
    pd.DataFrame
        A copy with the ``I`` column's height moved to ``L`` where ``L`` is empty.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.immunopeptidomics.shared.motifs import AMINO_ACIDS, label_il_as_leucine
    >>> info = pd.DataFrame({aa: [0.0] for aa in AMINO_ACIDS})
    >>> info.loc[0, "I"] = 1.4
    >>> shown = label_il_as_leucine(info)
    >>> float(shown.loc[0, "L"]), float(shown.loc[0, "I"])
    (1.4, 0.0)
    """
    shown = info.copy()
    folded = shown["L"].to_numpy() == 0.0
    shown.loc[folded, "L"] = shown.loc[folded, "I"]
    shown.loc[folded, "I"] = 0.0
    return shown


def peptides_to_index_array(peptides: list[str]) -> np.ndarray:
    """Encode equal-length peptides as an integer amino-acid index array.

    Parameters
    ----------
    peptides : list of str
        Equal-length peptides over the standard 20 amino acids.

    Returns
    -------
    np.ndarray
        Integer array of shape ``(n_peptides, length)``.

    Raises
    ------
    ValueError
        If ``peptides`` is empty or peptides differ in length.
    KeyError
        If a peptide contains a non-standard amino acid.
    """
    if not peptides:
        raise ValueError("peptides is empty")
    length = len(peptides[0])
    indices = np.empty((len(peptides), length), dtype=np.int64)
    for i, peptide in enumerate(peptides):
        if len(peptide) != length:
            raise ValueError(f"ragged peptide lengths: expected {length}, got {len(peptide)} for {peptide!r}")
        for j, amino_acid in enumerate(peptide):
            indices[i, j] = AA_TO_IDX[amino_acid]
    return indices


def _counts_from_index_array(index_array: np.ndarray) -> np.ndarray:
    length = index_array.shape[1]
    counts = np.zeros((length, len(AMINO_ACIDS)))
    for position in range(length):
        counts[position] = np.bincount(index_array[:, position], minlength=len(AMINO_ACIDS))
    return counts


def _counts_to_probabilities(counts: np.ndarray, pseudocount: float) -> np.ndarray:
    smoothed = counts + pseudocount * _BG_VECTOR[None, :]
    probabilities = smoothed / smoothed.sum(axis=1, keepdims=True)
    return merge_il(probabilities)


def observed_probability_matrix(peptides: list[str], *, pseudocount: float = DEFAULT_PSEUDOCOUNT) -> np.ndarray:
    """Build a position probability matrix from peptides, L folded into I.

    A background-proportional Dirichlet pseudocount (proportional to
    :data:`PROTEOME_BG`) is added to the counts before normalizing so unobserved
    amino acids stay distinguishable rather than collapsing to a single floor.

    Parameters
    ----------
    peptides : list of str
        Equal-length peptides over the standard 20 amino acids.
    pseudocount : float, optional
        Strength of the background-proportional pseudocount.

    Returns
    -------
    np.ndarray
        Probability matrix of shape ``(length, 20)``; rows sum to 1, L column 0.
    """
    counts = _counts_from_index_array(peptides_to_index_array(peptides))
    return _counts_to_probabilities(counts, pseudocount)


def _position_information(reference_row: np.ndarray) -> float:
    positive = reference_row > 0
    return float(np.log2(len(AMINO_ACIDS)) + np.sum(reference_row[positive] * np.log2(reference_row[positive])))


def _position_similarity(observed_row: np.ndarray, reference_row: np.ndarray) -> tuple[float, float]:
    observed = observed_row[_NON_L_IDX]
    reference = reference_row[_NON_L_IDX]
    rho, _pvalue = spearmanr(observed, reference)
    if not np.isfinite(rho):
        # spearmanr returns NaN when a 19-vector is constant (no rank variation). With the
        # background-proportional pseudocount this should not occur for real data; treat a
        # degenerate position as "no monotonic agreement" rather than poisoning the aggregate.
        rho = 0.0
    jsd = jensenshannon(observed, reference, base=2)
    return float(rho), float(jsd)


def compare_pfms(observed: np.ndarray, reference: np.ndarray) -> dict:
    """Compare two probability matrices (L folded into I) position by position.

    Per-position Spearman correlation and Jensen-Shannon distance (base 2, in
    ``[0, 1]``) are computed over the 19 mass-bearing amino-acid classes (the
    structurally-zero L column is dropped). Aggregates are reported both
    unweighted and weighted by the reference position information content so
    anchor positions dominate.

    Parameters
    ----------
    observed, reference : np.ndarray
        Probability matrices of shape ``(length, 20)``, amino acids ordered as
        :data:`AMINO_ACIDS`, L column zero.

    Returns
    -------
    dict
        ``spearman_unweighted``, ``spearman_ic``, ``jsd_unweighted``, ``jsd_ic``
        (scalars), plus ``spearman_per_position`` and ``jsd_per_position`` lists.

    Raises
    ------
    ValueError
        If the two matrices have different numbers of positions.
    """
    n_positions = observed.shape[0]
    if reference.shape[0] != n_positions:
        raise ValueError(f"position mismatch: observed {n_positions} vs reference {reference.shape[0]}")
    spearmans = np.empty(n_positions)
    jsds = np.empty(n_positions)
    information = np.empty(n_positions)
    for position in range(n_positions):
        rho, jsd = _position_similarity(observed[position], reference[position])
        spearmans[position] = rho
        jsds[position] = jsd
        information[position] = _position_information(reference[position])
    weights = information / information.sum() if information.sum() > 0 else np.full(n_positions, 1 / n_positions)
    return {
        "spearman_unweighted": float(spearmans.mean()),
        "spearman_ic": float(np.sum(weights * spearmans)),
        "jsd_unweighted": float(jsds.mean()),
        "jsd_ic": float(np.sum(weights * jsds)),
        "spearman_per_position": spearmans.tolist(),
        "jsd_per_position": jsds.tolist(),
    }


def ic_weighted_similarity(observed: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    """Return the IC-weighted (Spearman r, JS distance) between two matrices.

    Lightweight inner-loop version of :func:`compare_pfms` returning only the
    information-content-weighted aggregates, used in the bootstrap and null loops.

    Parameters
    ----------
    observed, reference : np.ndarray
        Probability matrices of shape ``(length, 20)``.

    Returns
    -------
    tuple of float
        ``(spearman_ic, jsd_ic)``.
    """
    n_positions = observed.shape[0]
    spearmans = np.empty(n_positions)
    jsds = np.empty(n_positions)
    information = np.empty(n_positions)
    for position in range(n_positions):
        rho, jsd = _position_similarity(observed[position], reference[position])
        spearmans[position] = rho
        jsds[position] = jsd
        information[position] = _position_information(reference[position])
    if information.sum() > 0:
        weights = information / information.sum()
        return float(np.sum(weights * spearmans)), float(np.sum(weights * jsds))
    return float(spearmans.mean()), float(jsds.mean())


def bootstrap_similarity_ci(  # noqa: PLR0913
    peptides: list[str],
    reference: np.ndarray,
    *,
    rng: np.random.Generator,
    n_boot: int = 1000,
    pseudocount: float = DEFAULT_PSEUDOCOUNT,
    ci: float = 0.95,
) -> dict:
    """Bootstrap a confidence interval for the IC-weighted similarity.

    Resamples peptides with replacement and recomputes the IC-weighted Spearman r
    and JS distance.

    Parameters
    ----------
    peptides : list of str
        The allele's equal-length peptides.
    reference : np.ndarray
        Reference probability matrix of shape ``(length, 20)``.
    rng : np.random.Generator
        Random generator (pass a seeded one for reproducibility).
    n_boot : int, optional
        Number of bootstrap resamples.
    pseudocount : float, optional
        Background-proportional pseudocount passed to the PFM builder.
    ci : float, optional
        Central interval mass (default 0.95).

    Returns
    -------
    dict
        ``spearman_ic_lo``/``spearman_ic_hi`` and ``jsd_ic_lo``/``jsd_ic_hi``.

    Notes
    -----
    Peptides are treated as independent. They are not (shared source proteins,
    overlapping windows), so this interval is anti-conservative (too narrow);
    disclose this where the interval is reported.

    References
    ----------
    .. [1] Efron, B. and Tibshirani, R. J. (1993). *An Introduction to the
           Bootstrap*. Chapman & Hall. Percentile-method intervals.
    """
    index_array = peptides_to_index_array(peptides)
    n_peptides = index_array.shape[0]
    spearmans = np.empty(n_boot)
    jsds = np.empty(n_boot)
    for b in range(n_boot):
        sample = index_array[rng.integers(0, n_peptides, n_peptides)]
        probabilities = _counts_to_probabilities(_counts_from_index_array(sample), pseudocount)
        spearmans[b], jsds[b] = ic_weighted_similarity(probabilities, reference)
    lo = (1 - ci) / 2 * 100
    hi = (1 + ci) / 2 * 100
    return {
        "spearman_ic_lo": float(np.percentile(spearmans, lo)),
        "spearman_ic_hi": float(np.percentile(spearmans, hi)),
        "jsd_ic_lo": float(np.percentile(jsds, lo)),
        "jsd_ic_hi": float(np.percentile(jsds, hi)),
    }


def background_null_sanity(
    reference: np.ndarray,
    n_peptides: int,
    *,
    rng: np.random.Generator,
    n_null: int = 1000,
    pseudocount: float = DEFAULT_PSEUDOCOUNT,
) -> dict:
    """Background-null sanity check for the IC-weighted Spearman similarity.

    Draws ``n_peptides`` position-i.i.d. peptides from the :data:`PROTEOME_BG`
    composition and measures their IC-weighted Spearman r against the reference.

    This is a labelled floor diagnostic only, **not** a significance test: at the
    binder counts seen here (thousands per allele) the null distribution collapses
    (sd shrinks as ``1/sqrt(n)``), so a permutation p-value would floor at
    ``1/(n_null + 1)`` and a z-score would grow with ``sqrt(n)`` -- tracking sample
    size, not effect. Report the null mean/sd and an observed-minus-null effect
    size instead.

    Parameters
    ----------
    reference : np.ndarray
        Reference probability matrix of shape ``(length, 20)``.
    n_peptides : int
        Peptides per null replicate (match the observed count).
    rng : np.random.Generator
        Random generator.
    n_null : int, optional
        Number of null replicates.
    pseudocount : float, optional
        Background-proportional pseudocount passed to the PFM builder.

    Returns
    -------
    dict
        ``null_mean_r`` and ``null_sd_r`` of the IC-weighted Spearman r.
    """
    length = reference.shape[0]
    null_spearmans = np.empty(n_null)
    for k in range(n_null):
        counts = rng.multinomial(n_peptides, _BG_VECTOR, size=length).astype(float)
        probabilities = _counts_to_probabilities(counts, pseudocount)
        null_spearmans[k], _ = ic_weighted_similarity(probabilities, reference)
    return {
        "null_mean_r": float(null_spearmans.mean()),
        "null_sd_r": float(null_spearmans.std(ddof=1)),
    }


def to_atlas_allele(allele: str) -> str:
    """``DRB1*11:01`` -> ``DRB1_11_01``, the MHC Motif Atlas member-name form."""
    major, minor = allele.split("*")[1].split(":")
    return f"DRB1_{major}_{minor}"


def atlas_cores_by_member(atlas_name: str, zip_path: Path = CLASSII_ATLAS_ZIP) -> list[str]:
    """Binding cores for an allele named in the atlas' own member form (``DRB1_11_01``).

    Split out from :func:`atlas_reference_cores` because the bundle's DQ and DP entries are alpha/beta pairs
    (``DQA1_01_01__DQB1_05_01``) with no ``DQB1*05:01``-style single-gene spelling to convert from.
    """
    with zipfile.ZipFile(zip_path) as zf, zf.open(f"classII_logos/{atlas_name}_peptides.tsv") as f:
        return pd.read_csv(f, sep="\t")["core"].astype(str).tolist()


def atlas_reference_cores(allele: str, zip_path: Path = CLASSII_ATLAS_ZIP) -> list[str]:
    """Eluted-ligand binding cores for one class-II allele, from the MHC Motif Atlas bundle.

    Parameters
    ----------
    allele : str
        Allele in ``DRB1*11:01`` form.
    zip_path : Path
        The atlas class-II zip.

    Returns
    -------
    list[str]
        9-mer cores, one per curated ligand.
    """
    return atlas_cores_by_member(to_atlas_allele(allele), zip_path)


def cores_to_heights(cores: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """9-mer cores -> (logo heights in bits, position frequency matrix).

    Returns
    -------
    tuple[pd.DataFrame, np.ndarray]
        Heights shaped (9, 20) with ``AMINO_ACIDS`` columns, ready for ``logo.plot_logo``, and the raw (9, 20)
        frequency matrix for motif comparisons.
    """
    valid = set(AMINO_ACIDS)
    cores = [c for c in cores if len(c) == 9 and set(c) <= valid]
    counts = np.zeros((9, len(AMINO_ACIDS)))
    for core in cores:
        for pos, aa in enumerate(core):
            counts[pos, AA_TO_IDX[aa]] += 1
    freq = counts / counts.sum(axis=1, keepdims=True)
    safe = np.where(freq > 0, freq, 1.0)
    ic = np.log2(len(AMINO_ACIDS)) + np.sum(freq * np.log2(safe), axis=1)
    return pd.DataFrame(freq * ic[:, None], columns=list(AMINO_ACIDS)), freq
