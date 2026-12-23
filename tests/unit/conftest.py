"""Shared scientific settings for figure calculations and synthetic timsTOF acquisitions."""

import sqlite3
from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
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


def _bruker_frame_block(peaks: list[tuple[int, float, int]]) -> bytes:
    """Encode ``(scan, m/z, intensity)`` peaks as a zstd frame of ``analysis.tdf_bin``.

    The square root of the m/z starts at 10 and grows by 5e-5 per time-of-flight index.
    """
    table = pd.DataFrame(peaks, columns=["scan", "mz", "intensity"]).sort_values(["scan", "mz"])
    tof = ((np.sqrt(table["mz"]) - 10) / 5e-5).round()
    tof_steps = tof.groupby(table["scan"]).diff().fillna(tof + 1)
    peak_counts = np.bincount(table["scan"], minlength=BRUKER_SCAN_COUNT)
    values = np.column_stack([tof_steps, table["intensity"]]).ravel()
    words = np.concatenate([[BRUKER_SCAN_COUNT], 2 * peak_counts[:-1], values]).astype(np.uint32)
    payload = pyzstd.compress(words.view(np.uint8).reshape(-1, 4).T.tobytes())
    return np.array([8 + len(payload), BRUKER_SCAN_COUNT], dtype=np.uint32).tobytes() + payload


@pytest.fixture
def write_bruker_folder(tmp_path, monkeypatch) -> Callable[..., Path]:
    """Write a timsTOF ``.d`` folder of two MS1 and two MS2 frames, to be read without Bruker's library.

    The instrument recorded a charge for precursor 7, which is fragmented in both MS2 frames, but not for 5, 8
    and 9. Precursor 5 has no fragment peaks. The last frame contains a doubly charged isotope pattern for 8. The
    first contains a single peak for 9, and a peak near 8 at another ion mobility. Precursors from 100 on have no
    fragment peaks and are used to calibrate m/z. Each has a second, weaker MS1 peak just below it, and a recorded
    m/z that is off by ``calibrant_error_ppm``, repeated as often as needed. The recorded m/z range is slightly
    off, as in real acquisitions. MS1 frames are read one at a time.
    """
    monkeypatch.setattr(bruker_to_speclib, "BRUKER_LIBRARY_AVAILABLE", False)
    monkeypatch.setattr(bruker_to_speclib, "PARENT_FRAMES_PER_READ", 1)

    def write(
        name: str = "run.d",
        *,
        msms_type: int = 8,
        compression_type: int = 2,
        software: str = "timsTOF",
        mz_range: tuple[float, float] = (100.0005, 1599.99),
        calibrant_mzs: Sequence[float] = range(300, 1500, 10),
        calibrant_error_ppm: Sequence[float] = (0,),
    ) -> Path:
        folder = tmp_path / name
        folder.mkdir()
        recorded_mzs = np.array(calibrant_mzs) * (1 + 1e-6 * np.resize(calibrant_error_ppm, len(calibrant_mzs)))
        calibrants = list(enumerate(recorded_mzs, start=100))
        frames = [
            [(9, 700.0, 50), (1, 600.16723, 900)]
            + [(11, mz + offset, intensity) for mz in calibrant_mzs for offset, intensity in ((0, 100), (-0.2, 40))],
            [(0, 150.0, 10), (2, 300.0, 20), (3, 250.0, 99), (5, 400.0, 70000)],
            [(1, 150.0, 5), (2, 800.0, 7), (2, 800.014, 3), (2, 800.031, 1), (9, 1500.0, 40)],
            [(5, 600.0, 100), (6, 600.50168, 65), (6, 601.00335, 25)],
        ]
        blocks = [_bruker_frame_block(peaks) for peaks in frames]
        (folder / "analysis.tdf_bin").write_bytes(b"".join(blocks))
        metadata = {
            "TimsCompressionType": compression_type,
            "AcquisitionSoftware": software,
            "MzAcqRangeLower": mz_range[0],
            "MzAcqRangeUpper": mz_range[1],
            "DigitizerNumSamples": 599_999,
        }
        precursors = [(7, 450.5, 450.0, 2), (8, 600.50168, None, None), (9, 700.0, None, None), (5, 800.0, None, None)]
        precursors += [(number, mz, mz, 2) for number, mz in calibrants]
        windows = [(2, 0, 3, 450.5, 7), (2, 5, 8, 600.5, 8), (3, 0, 3, 450.5, 7), (3, 9, 11, 700.0, 9)]
        windows += [(3, 3, 5, 800.0, 5), *((3, 11, 12, mz, number) for number, mz in calibrants)]
        tables = {
            "GlobalMetadata": pd.DataFrame(metadata.items(), columns=["Key", "Value"]).astype(str),
            "Frames": pd.DataFrame(
                {
                    "Id": [1, 2, 3, 4],
                    "Time": [60.0, 120.0, 180.0, 240.0],
                    "MsMsType": [0, msms_type, msms_type, 0],
                    "NumPeaks": [len(peaks) for peaks in frames],
                    "NumScans": BRUKER_SCAN_COUNT,
                    "TimsId": np.cumsum([0, *map(len, blocks[:-1])]),
                }
            ),
            "Precursors": pd.DataFrame(precursors, columns=["Id", "LargestPeakMz", "MonoisotopicMz", "Charge"]).assign(
                Parent=lambda table: np.where(table["Id"] == 8, 4, 1)
            ),
            "PasefFrameMsMsInfo": pd.DataFrame(
                windows, columns=["Frame", "ScanNumBegin", "ScanNumEnd", "IsolationMz", "Precursor"]
            ).assign(IsolationWidth=2.0),
        }
        with closing(sqlite3.connect(folder / "analysis.tdf")) as connection:
            for table_name, table in tables.items():
                table.to_sql(table_name, connection, index=False)
        return folder

    return write
