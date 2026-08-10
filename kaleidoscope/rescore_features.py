"""Match features that score how well a peptide explains its own spectrum.

The pipeline's ``Score`` is the de novo model's confidence in its own call. It is written before
the genome search runs, so a target PSM and a decoy PSM never compete on it: the decoy label is
a property of *where the called peptide lands in the genome*, and the model never saw the
genome. Measured over the 25 completed runs the plasma decoy median score is 0.9771 against a
target median of 0.9949, which is why plasma reaches q = 0.0226 and accepts nothing at 0.01.

pXg (Choi and Paek, Mol Cell Proteomics 2024;23(4):100743) fixes this by rescoring on features
that do depend on the peptide, chief among them how much of the observed fragment spectrum the
peptide accounts for. This module computes the subset of those features that needs no external
model: fragment-ion coverage, precursor mass error, charge and length. Terms used once:

fragment ion
    A peptide breaks at its backbone amide bonds in the mass spectrometer. The piece holding the
    original N-terminus is a ``b`` ion, the piece holding the C-terminus a ``y`` ion. A peptide
    of ``n`` residues has ``n - 1`` bonds, hence ``n - 1`` b ions and ``n - 1`` y ions.
spectrum
    The observed peak list for one precursor: a sorted vector of mass-to-charge ratios (m/z) and
    a matching vector of intensities.
ppm
    Relative mass error in parts per million, ``(observed - theoretical) / theoretical * 1e6``.

Every feature is signed so that larger is more target-like, which is what mokapot expects, so
the two mass errors are emitted negated.

The output is one row per ``(sample, spec_idx)`` carrying the identity columns copied from
``psm_results.parquet`` and one ``feat_*`` column per feature. Every PSM row is emitted, the
unmapped ones included, because a feature that scores unmapped noise as highly as a real CDS hit
is measuring the decoder's output prior rather than match quality and the unmapped rows are what
shows that.

What the match features buy, measured on the 25 runs. Scoring each CDS target spectrum twice,
once with the peptide the model called and once with that peptide's residues reversed, ion
coverage separates the two at AUC 0.95 (plasma) and 0.86 (MPNST); ``Score`` is identical for
both by construction and separates them at 0.50. Against the genome decoy track the gain is
real but far smaller, because the decoy label is mostly carried by non-CDS annotations where
target and decoy are both noise: within CDS at fixed peptide length, coverage reaches 0.85
(plasma) and 0.77 (MPNST) against ``Score`` at 0.91 and 0.83.

Do not read that first number as a promise about the pipeline's own target/decoy problem. The
reversed-peptide control asks whether the peptide explains the spectrum, and these features
answer it very well. The pipeline asks something else: its decoy database is a reversed
*genome*, so the peptide is whatever the decoder produced and the label records only where that
peptide was afterwards found. Nothing the spectrum can say is causally attached to the label
except through how good the call was.

That ceiling is visible per annotation, measured over the 25 runs. In CDS the features work
(MPNST 0.79 to 0.86, ncRNA 0.74 to 0.77). In intronic, intergenic, antisense and off-frame-CDS
every feature sits between 0.42 and 0.55 -- and so does ``Score``, at 0.47 to 0.53. Those four
strata carry 96% of the plasma decoys and 83% of the MPNST decoys, which is why the pooled
numbers are as flat as they are. A better spectrum reader will not move them; a decoy
construction that changes the peptide would.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from alphabase.constants.atom import MASS_H2O, MASS_PROTON
from alphabase.constants.modification import MOD_MASS

from alphanovo.utils.mass_equivalent import AA_MASS, _modified_peptide_components, normalize_il

# 20 ppm is the conventional starting window for Orbitrap MS2, but it is twice as wide as these
# data need. Matching the b/y ladder of every CDS target PSM against its nearest peak inside a
# +/-100 ppm window gives a bimodal error: a core of real ions and a flat background of
# accidental neighbours. All 25 runs sit inside the core with a median offset of at most 1.05
# ppm and a p90 absolute error of 3.3 to 4.1 ppm, so no run is mis-calibrated and no run needs
# the extra width.
#
# Width costs discrimination, because a wrong peptide matches only by accident and accidental
# matches scale with the window. Scoring each CDS target spectrum twice, once with the called
# peptide and once with that peptide's residues reversed, ion coverage separates the two at AUC
# 0.955/0.861 (plasma/MPNST) at 8 ppm, 0.953/0.861 at 10, 0.940/0.847 at 20 and 0.861/0.797 at
# 50. The curve is flat from 5 to 15 ppm and falls away above it, so 10 is its middle.
FRAGMENT_TOLERANCE_PPM = 10.0

# A doubly charged precursor can still throw doubly charged fragments and a 5+ precursor throws
# little else, so both charge states are always generated. Charges above 2 were left out: they
# add theoretical ions faster than they add matches and so dilute coverage.
FRAGMENT_CHARGES = (1, 2)

# Fragment peaks live in one flat array per file, 139 million doubles for a 0.9 GB plasma HDF.
# Reading it whole costs 2.2 GB, so it is read in blocks of this many peaks: 8 million doubles
# is 64 MB for m/z and 64 MB for intensity, and a block spans roughly 3,000 spectra.
FRAGMENT_BLOCK_PEAKS = 8_000_000

_IDENTITY_COLUMNS = ("sample", "spec_idx", "Sequence", "Decoy", "Annotation", "competition_state")

_FEATURE_COLUMNS = (
    "feat_explained_intensity",
    "feat_ion_coverage",
    "feat_longest_ion_series",
    "feat_neg_abs_ppm_model",
    "feat_neg_abs_ppm_theoretical",
    "feat_charge",
    "feat_peptide_length",
)

FEATURE_TABLE_COLUMNS = (*_IDENTITY_COLUMNS, *_FEATURE_COLUMNS)

# The de novo model names its modifications by the Unimod interim name where alphabase indexes
# the short name. Across all 1,308,958 predictions of the 25 runs exactly one token differs:
# GlyGly, the interim name of Unimod 121, which alphabase calls GG. Every other one of the 71
# distinct tokens resolves directly.
_UNIMOD_INTERIM_NAMES = {"GlyGly": "GG"}


# The two halves of one match: a peptide's theoretical ladder and an observed spectrum. Both are
# frozen and slotted because one of each is built per PSM over 1.1 million rows, so neither may
# pay for an instance dict. Equality is left as identity: an ndarray field makes a generated
# ``__eq__`` and ``__hash__`` raise rather than answer.
@dataclass(frozen=True, slots=True, eq=False)
class Ladder:
    """A peptide's theoretical fragments, before they are charged.

    Attributes
    ----------
    residue_masses : numpy.ndarray
        Per-residue masses in sequence order, each including any modification it carries.
    n_terminal_shift : float
        Mass added at the N-terminus, carried by every b ion.
    c_terminal_shift : float
        Mass added at the C-terminus, carried by every y ion.
    """

    residue_masses: np.ndarray
    n_terminal_shift: float
    c_terminal_shift: float


@dataclass(frozen=True, slots=True, eq=False)
class Spectrum:
    """One precursor's observed peak list.

    Attributes
    ----------
    mz : numpy.ndarray
        Observed peak m/z, ascending.
    intensity : numpy.ndarray
        Observed peak intensity, aligned to ``mz``.
    """

    mz: np.ndarray
    intensity: np.ndarray


def _modification_mass(token: str) -> float:
    """Monoisotopic mass a modification token adds.

    Raises
    ------
    KeyError
        If neither the token nor its Unimod interim-name translation is priced by alphabase.
    """
    if token in MOD_MASS:
        return MOD_MASS[token]
    name, location = token.rsplit("@", maxsplit=1)
    translated = f"{_UNIMOD_INTERIM_NAMES.get(name, name)}@{location}"
    if translated not in MOD_MASS:
        raise KeyError(f"alphabase does not price modification [{token}]")
    return MOD_MASS[translated]


def peptide_masses(modified_peptide: str) -> Ladder:
    """Split a detokenized peptide into per-residue masses and terminal mass shifts.

    The de novo model emits modifications as alphabase tokens. A residue-specific token such as
    ``[Oxidation@M]`` stands in for the residue it modifies and shifts only the fragments that
    contain it; a bare terminal token such as ``[Acetyl@Any_N-term]`` names no residue and shifts
    every fragment on that side. Ignoring them is not an option here: a third of the de novo
    calls in these runs carry at least one, and an unmodelled 79.97 Da phospho moves every ion
    past it out of the match window.

    Parameters
    ----------
    modified_peptide : str
        Detokenized peptide, plain residues plus bracketed alphabase modification tokens.

    Returns
    -------
    Ladder
        Residue masses in sequence order and the two terminal shifts.

    Raises
    ------
    KeyError
        If a modification token is absent from the alphabase modification table.
    """
    residues: list[float] = []
    n_terminal_shift = 0.0
    c_terminal_shift = 0.0
    for residue, token, contributes_residue, _protects in _modified_peptide_components(modified_peptide):
        shift = _modification_mass(token) if token is not None else 0.0
        if contributes_residue:
            residues.append(AA_MASS[residue] + shift)
        elif token is not None and "N-term" in token.rsplit("@", maxsplit=1)[1]:
            n_terminal_shift += shift
        else:
            c_terminal_shift += shift
    return Ladder(np.asarray(residues, dtype=np.float64), n_terminal_shift, c_terminal_shift)


def neutral_peptide_mass(ladder: Ladder) -> float:
    """Return the uncharged peptide mass.

    A peptide is its residues joined by amide bonds, each of which expels a water; the residue
    masses already account for that, so one intact water is added back for the free termini.

    Parameters
    ----------
    ladder : Ladder
        Residue masses and terminal shifts of the peptide.

    Returns
    -------
    float
        Neutral monoisotopic mass in daltons.
    """
    return float(ladder.residue_masses.sum()) + MASS_H2O + ladder.n_terminal_shift + ladder.c_terminal_shift


def theoretical_fragment_mz(ladder: Ladder, charges: tuple[int, ...] = FRAGMENT_CHARGES) -> np.ndarray:
    """Build the b and y ion ladder.

    ``b_k`` is the first ``k`` residues, ``y_k`` the last ``k`` plus the water that caps the
    C-terminus. Both are then charged by adding ``z`` protons and dividing by ``z``.

    Parameters
    ----------
    ladder : Ladder
        Residue masses and terminal shifts of the peptide.
    charges : tuple[int, ...]
        Fragment charge states to generate.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(2, n - 1, len(charges))`` holding m/z. Axis 0 is the series, b then y;
        axis 1 walks the ladder from the shortest fragment outwards; axis 2 is charge. It is
        empty on axis 1 for a peptide of fewer than two residues, which has no backbone bond.
    """
    residue_masses = ladder.residue_masses
    n_residues = residue_masses.size
    charge_vector = np.asarray(charges, dtype=np.float64)
    if n_residues < 2:
        return np.empty((2, 0, charge_vector.size), dtype=np.float64)

    prefix = np.cumsum(residue_masses)[:-1]
    b_neutral = prefix + ladder.n_terminal_shift
    # The suffix of length k is everything minus the prefix of length n - k, so reversing the
    # prefix sums walks y1 outwards without a second cumulative sum.
    y_neutral = (residue_masses.sum() - prefix)[::-1] + MASS_H2O + ladder.c_terminal_shift

    neutral = np.stack((b_neutral, y_neutral))
    return (neutral[:, :, None] + charge_vector * MASS_PROTON) / charge_vector


def _longest_true_run(flags: np.ndarray) -> int:
    """Length of the longest run of consecutive ``True`` values."""
    padded = np.concatenate(([False], flags, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    if edges.size == 0:
        return 0
    return int((edges[1::2] - edges[::2]).max())


def fragment_match_features(
    ladder: Ladder, spectrum: Spectrum, tolerance_ppm: float = FRAGMENT_TOLERANCE_PPM
) -> tuple[float, float, float]:
    """Score how much of one spectrum the peptide's b/y ladder accounts for.

    A spectrum with no peaks is a legitimate operating state, not a programmer error: the
    instrument fragmented a precursor and recorded nothing above threshold. It scores zero on all
    three, the same as a peptide that explains nothing.

    Parameters
    ----------
    ladder : Ladder
        The peptide's theoretical b/y ladder.
    spectrum : Spectrum
        The observed peaks it is matched against.
    tolerance_ppm : float
        Half-width of the match window in parts per million.

    Returns
    -------
    tuple[float, float, float]
        Explained intensity fraction, ion coverage fraction, and longest consecutive matched
        series length divided by peptide length. All three are in ``[0, 1]``.
    """
    peak_mz = spectrum.mz
    peak_intensity = spectrum.intensity
    n_residues = ladder.residue_masses.size
    theoretical = theoretical_fragment_mz(ladder)
    total_intensity = float(peak_intensity.sum())
    if theoretical.shape[1] == 0 or peak_mz.size == 0 or total_intensity <= 0.0:
        return 0.0, 0.0, 0.0

    flat = theoretical.reshape(-1)
    relative = tolerance_ppm * 1e-6
    left = np.searchsorted(peak_mz, flat * (1.0 - relative), side="left")
    right = np.searchsorted(peak_mz, flat * (1.0 + relative), side="right")
    counts = right - left

    # One observed peak can fall in the window of several theoretical ions -- the b and y ladders
    # of a palindromic stretch collide, and so do the two charge states of a light fragment. Each
    # peak's intensity may only be claimed once, so the matched peak indices are expanded and
    # deduplicated rather than summed per ion.
    n_hits = int(counts.sum())
    explained_intensity = 0.0
    if n_hits > 0:
        starts = np.repeat(left, counts)
        within_window = np.arange(n_hits) - np.repeat(np.cumsum(counts) - counts, counts)
        matched_peaks = np.unique(starts + within_window)
        explained_intensity = float(peak_intensity[matched_peaks].sum()) / total_intensity

    # A ladder position counts as observed if it was seen at either charge state; that keeps
    # coverage and the longest-run feature on the same denominator, one entry per b/y ion.
    covered = (counts > 0).reshape(theoretical.shape).any(axis=2)
    ion_coverage = float(covered.mean())

    # The two series are concatenated with a False between them so a run cannot bridge the b
    # ladder into the y ladder.
    separated = np.concatenate((covered[0], [False], covered[1]))
    longest_series = _longest_true_run(separated) / n_residues

    return explained_intensity, ion_coverage, longest_series


def iter_spectrum_peaks(
    spectrum_hdf: Path, spec_idx_wanted: np.ndarray
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Stream the requested spectra out of an alphabase spectrum HDF.

    ``library/fragment_df/{mz,intensity}`` are flat over every precursor in the file and
    ``library/precursor_df/{flat_frag_start_idx,flat_frag_stop_idx}`` slice each spectrum out of
    them. The slices are contiguous and ascending, so the flat arrays are read in blocks of
    :data:`FRAGMENT_BLOCK_PEAKS` and each block serves every spectrum that falls inside it.

    Parameters
    ----------
    spectrum_hdf : pathlib.Path
        Path to the spectrum HDF.
    spec_idx_wanted : numpy.ndarray
        Spectrum indices to yield.

    Yields
    ------
    tuple[int, numpy.ndarray, numpy.ndarray]
        Spectrum index, peak m/z and peak intensity, in file order. The arrays are views into the
        current block and are invalidated by the next iteration.

    Raises
    ------
    KeyError
        If a requested spectrum index is absent from the file.
    """
    with h5py.File(spectrum_hdf, "r") as handle:
        precursors = handle["library/precursor_df"]
        spec_idx = np.asarray(precursors["spec_idx"])
        start = np.asarray(precursors["flat_frag_start_idx"])
        stop = np.asarray(precursors["flat_frag_stop_idx"])

        rows = np.flatnonzero(np.isin(spec_idx, spec_idx_wanted))
        missing = np.setdiff1d(spec_idx_wanted, spec_idx[rows])
        if missing.size:
            raise KeyError(f"{spectrum_hdf} is missing {missing.size} requested spectra, first {missing[0]}")

        mz_dataset = handle["library/fragment_df/mz"]
        intensity_dataset = handle["library/fragment_df/intensity"]
        first = 0
        while first < rows.size:
            block_start = int(start[rows[first]])
            last = first
            while last + 1 < rows.size and int(stop[rows[last + 1]]) - block_start <= FRAGMENT_BLOCK_PEAKS:
                last += 1
            block_stop = int(stop[rows[last]])
            block_mz = mz_dataset[block_start:block_stop]
            block_intensity = intensity_dataset[block_start:block_stop]
            for row in rows[first : last + 1]:
                lo = int(start[row]) - block_start
                hi = int(stop[row]) - block_start
                yield int(spec_idx[row]), block_mz[lo:hi], block_intensity[lo:hi]
            first = last + 1


def _load_run_calls(run_dir: Path, predictions_csv: Path) -> pd.DataFrame:
    """Join the searched PSMs to the de novo calls that produced them.

    ``psm_results.parquet`` carries the searched sequence with leucine folded onto isoleucine,
    because the two are isobaric and the genome search cannot tell them apart. The prediction CSV
    carries the same call with its modifications and the model's own precursor m/z, neither of
    which survives into the PSM table.

    Raises
    ------
    ValueError
        If a PSM's sequence does not match its prediction, which would mean the CSV and the run
        directory come from different decodes.
    """
    psms = pd.read_parquet(run_dir / "psm_results.parquet", columns=list(_IDENTITY_COLUMNS))
    predictions = pd.read_csv(
        predictions_csv,
        usecols=[
            "spec_idx",
            "prec_mz",
            "prec_charge",
            "predicted_mz",
            "peptide_prediction_detokenized",
            "peptide_prediction_detokenized_unmodified",
        ],
    )
    calls = psms.merge(predictions, on="spec_idx", how="left", validate="one_to_one")

    unmatched = calls["peptide_prediction_detokenized"].isna()
    if unmatched.any():
        raise ValueError(f"{predictions_csv} has no prediction for {int(unmatched.sum())} PSM spectra")

    searched = calls["Sequence"].map(normalize_il)
    called = calls["peptide_prediction_detokenized_unmodified"].map(normalize_il)
    disagreement = searched != called
    if disagreement.any():
        first = calls.loc[disagreement].iloc[0]
        raise ValueError(
            f"{run_dir.name} spectrum {first['spec_idx']} was searched as {first['Sequence']} "
            f"but {predictions_csv.name} predicts {first['peptide_prediction_detokenized_unmodified']}"
        )
    return calls


def build_run_features(
    run_dir: Path,
    spectrum_hdf: Path,
    predictions_csv: Path,
    tolerance_ppm: float = FRAGMENT_TOLERANCE_PPM,
) -> pd.DataFrame:
    """Build the rescoring feature table for one run.

    Parameters
    ----------
    run_dir : pathlib.Path
        Run directory holding ``psm_results.parquet``.
    spectrum_hdf : pathlib.Path
        Spectrum HDF for the same raw file.
    predictions_csv : pathlib.Path
        De novo prediction CSV for the same raw file. It supplies the modified peptide and the
        model's own precursor m/z, so it is required even though the run directory identifies
        the sequences.
    tolerance_ppm : float
        Fragment match window half-width in parts per million.

    Returns
    -------
    pandas.DataFrame
        One row per PSM in run-directory order, with the columns of
        :data:`FEATURE_TABLE_COLUMNS`. Every ``feat_*`` column is float and oriented so that a
        larger value is more target-like.
    """
    calls = _load_run_calls(Path(run_dir), Path(predictions_csv))
    n_rows = len(calls)

    peptide_length = calls["Sequence"].str.len().to_numpy(dtype=np.float64)
    charge = calls["prec_charge"].to_numpy(dtype=np.float64)
    observed_mz = calls["prec_mz"].to_numpy(dtype=np.float64)
    model_mz = calls["predicted_mz"].to_numpy(dtype=np.float64)

    # The model's m/z is its own arithmetic on its own call, so it cannot disagree with the
    # sequence. The theoretical m/z is recomputed from the bare residues, which does disagree
    # whenever the model placed a modification, and that disagreement is the signal: a call whose
    # precursor only balances once a phospho is invoked is weaker evidence than one that balances
    # on the residues alone.
    theoretical_mz = np.empty(n_rows, dtype=np.float64)
    explained_intensity = np.zeros(n_rows, dtype=np.float64)
    ion_coverage = np.zeros(n_rows, dtype=np.float64)
    longest_series = np.zeros(n_rows, dtype=np.float64)

    parsed: list[Ladder] = []
    for modified, sequence, precursor_charge in zip(
        calls["peptide_prediction_detokenized"], calls["Sequence"], charge, strict=True
    ):
        parsed.append(peptide_masses(modified))
        bare = np.fromiter((AA_MASS[residue] for residue in sequence), dtype=np.float64, count=len(sequence))
        theoretical_mz[len(parsed) - 1] = (
            neutral_peptide_mass(Ladder(bare, 0.0, 0.0)) + precursor_charge * MASS_PROTON
        ) / precursor_charge

    row_of_spectrum = {int(spec): row for row, spec in enumerate(calls["spec_idx"])}
    for spec, peak_mz, peak_intensity in iter_spectrum_peaks(Path(spectrum_hdf), calls["spec_idx"].to_numpy()):
        row = row_of_spectrum[spec]
        explained_intensity[row], ion_coverage[row], longest_series[row] = fragment_match_features(
            parsed[row], Spectrum(peak_mz, peak_intensity), tolerance_ppm
        )

    features = calls.loc[:, list(_IDENTITY_COLUMNS)].copy()
    features["feat_explained_intensity"] = explained_intensity
    features["feat_ion_coverage"] = ion_coverage
    features["feat_longest_ion_series"] = longest_series
    features["feat_neg_abs_ppm_model"] = -np.abs((model_mz - observed_mz) / observed_mz * 1e6)
    features["feat_neg_abs_ppm_theoretical"] = -np.abs((theoretical_mz - observed_mz) / observed_mz * 1e6)
    features["feat_charge"] = charge
    features["feat_peptide_length"] = peptide_length
    return features.loc[:, list(FEATURE_TABLE_COLUMNS)]


def write_run_features(
    run_dir: Path,
    spectrum_hdf: Path,
    predictions_csv: Path,
    destination: Path,
    tolerance_ppm: float = FRAGMENT_TOLERANCE_PPM,
) -> Path:
    """Build one run's feature table and write it as parquet.

    Parameters
    ----------
    run_dir : pathlib.Path
        Run directory holding ``psm_results.parquet``.
    spectrum_hdf : pathlib.Path
        Spectrum HDF for the same raw file.
    predictions_csv : pathlib.Path
        De novo prediction CSV for the same raw file.
    destination : pathlib.Path
        Parquet file to write. Parent directories are created.
    tolerance_ppm : float
        Fragment match window half-width in parts per million.

    Returns
    -------
    pathlib.Path
        The written path.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    build_run_features(run_dir, spectrum_hdf, predictions_csv, tolerance_ppm).to_parquet(destination, index=False)
    return destination
