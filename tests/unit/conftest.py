"""Shared scientific settings for figure calculations and synthetic timsTOF acquisitions."""

import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import pyzstd
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from alphanovo.utils.converters import bruker_to_speclib


@pytest.fixture
def figure_settings():
    with initialize_config_dir(
        version_base="1.3", config_dir=str(Path(__file__).parents[2] / "experiments/dark_immunopeptidome")
    ):
        figures = compose("figures", overrides=["+predicted_error=0.05"])
    return OmegaConf.to_container(figures.figure6.settings, resolve=True)


BRUKER_SCAN_COUNT = 12
BRUKER_ROOT_MZ_FIRST = 10.0
BRUKER_ROOT_MZ_PER_INDEX = 5e-5
BRUKER_INDEX_COUNT = 600_000


def _bruker_frame_block(peaks: list[tuple[int, float, int]]) -> bytes:
    """Encode ``(scan, m/z, intensity)`` peaks as a zstd frame of ``analysis.tdf_bin``."""
    if not peaks:
        return np.array([8, BRUKER_SCAN_COUNT], dtype=np.uint32).tobytes()
    peak_counts = np.zeros(BRUKER_SCAN_COUNT, dtype=np.uint32)
    values = []
    for scan in range(BRUKER_SCAN_COUNT):
        previous = -1
        for _, mz, intensity in sorted(peak for peak in peaks if peak[0] == scan):
            tof = round((np.sqrt(mz) - BRUKER_ROOT_MZ_FIRST) / BRUKER_ROOT_MZ_PER_INDEX)
            values += [tof - previous, intensity]
            previous = tof
            peak_counts[scan] += 1
    words = np.array([BRUKER_SCAN_COUNT, *(2 * peak_counts[:-1]), *values], dtype=np.uint32)
    payload = pyzstd.compress(words.view(np.uint8).reshape(-1, 4).T.tobytes())
    return np.array([8 + len(payload), BRUKER_SCAN_COUNT], dtype=np.uint32).tobytes() + payload


@pytest.fixture
def write_bruker_folder(tmp_path, monkeypatch) -> Callable[..., Path]:
    """Write a timsTOF ``.d`` folder of four frames, to be read without Bruker's library.

    Precursor 7 has a recorded charge and is fragmented in two frames. The instrument recorded no
    charge for precursors 8, 9 and 10. MS1 shows a doubly charged isotope pattern for 8 and a single
    peak for 9, and 10 has no fragment peaks. The precursors from 100 on have no fragment peaks either
    and serve the m/z calibration. The recorded m/z range is slightly off, as in real acquisitions.
    """
    monkeypatch.setattr(bruker_to_speclib, "BRUKER_LIBRARY_AVAILABLE", False)

    def write(
        name: str = "run.d",
        *,
        msms_type: int = 8,
        compression_type: int = 2,
        software: str = "timsTOF",
        mz_range: tuple[float, float] = (100.0005, 1599.99),
        calibrant_mz_range: tuple[float, float] = (300.0, 1500.0),
        calibrant_count: int = 120,
    ) -> Path:
        folder = tmp_path / name
        folder.mkdir()
        calibrant_mzs = np.linspace(*calibrant_mz_range, calibrant_count).tolist()
        frames = [
            (
                0,
                [(5, 600.0, 100), (6, 600.50168, 65), (6, 601.00335, 25), (9, 700.0, 50), (1, 600.33445, 900)]
                + [(11, mz, 100) for mz in calibrant_mzs],
            ),
            (msms_type, [(0, 200.0, 10), (2, 300.0, 20), (3, 250.0, 99), (5, 400.0, 70000)]),
            (msms_type, [(1, 200.0, 5), (2, 350.0, 7), (9, 500.0, 40)]),
            (msms_type, []),
        ]
        blocks = [_bruker_frame_block(peaks) for _, peaks in frames]
        offsets = np.cumsum([0, *map(len, blocks[:-1])]).tolist()
        (folder / "analysis.tdf_bin").write_bytes(b"".join(blocks))
        with closing(sqlite3.connect(folder / "analysis.tdf")) as connection, connection:
            connection.execute("CREATE TABLE GlobalMetadata (Key, Value)")
            connection.executemany(
                "INSERT INTO GlobalMetadata VALUES (?, ?)",
                [
                    ("TimsCompressionType", str(compression_type)),
                    ("AcquisitionSoftware", software),
                    ("MzAcqRangeLower", str(mz_range[0])),
                    ("MzAcqRangeUpper", str(mz_range[1])),
                    ("DigitizerNumSamples", str(BRUKER_INDEX_COUNT - 1)),
                ],
            )
            connection.execute("CREATE TABLE Frames (Id, Time, MsMsType, NumPeaks, NumScans, TimsId)")
            connection.executemany(
                "INSERT INTO Frames VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (number, 60.0 * number, frame_type, len(peaks), BRUKER_SCAN_COUNT, offset)
                    for number, ((frame_type, peaks), offset) in enumerate(zip(frames, offsets, strict=True), start=1)
                ],
            )
            connection.execute("CREATE TABLE Precursors (Id, LargestPeakMz, MonoisotopicMz, Charge, Parent)")
            connection.executemany(
                "INSERT INTO Precursors VALUES (?, ?, ?, ?, 1)",
                [
                    (7, 450.5, 450.0, 2),
                    (8, 600.50168, None, None),
                    (9, 700.0, None, None),
                    (10, 800.0, None, None),
                    *((100 + number, mz, mz, 2) for number, mz in enumerate(calibrant_mzs)),
                ],
            )
            connection.execute(
                "CREATE TABLE PasefFrameMsMsInfo "
                "(Frame, ScanNumBegin, ScanNumEnd, IsolationMz, IsolationWidth, Precursor)"
            )
            connection.executemany(
                "INSERT INTO PasefFrameMsMsInfo VALUES (?, ?, ?, ?, 2.0, ?)",
                [
                    (2, 0, 3, 450.5, 7),
                    (2, 5, 8, 600.5, 8),
                    (3, 0, 3, 450.5, 7),
                    (3, 9, 11, 700.0, 9),
                    (4, 0, 3, 800.0, 10),
                    *((4, 11, 12, mz, 100 + number) for number, mz in enumerate(calibrant_mzs)),
                ],
            )
        return folder

    return write
