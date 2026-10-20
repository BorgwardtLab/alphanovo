"""The HLA input builder converts acquisitions and propagates batch failures."""

import shutil
import subprocess
import sys
from pathlib import Path

from alphabase.spectral_library.flat import SpecLibFlat

MZML = Path(__file__).parent / "test_data/conversion/small.mzML"


def _run_builder(source, output):
    return subprocess.run(  # noqa: S603 - the command uses this interpreter and repository-owned CLI.
        [sys.executable, "-m", "experiments.immunopeptidomics.hla_2.build_hdfs", str(source), str(output)],
        check=False,
        text=True,
        capture_output=True,
    )


def test_builder_converts_mzml_and_resumes_without_overwriting(tmp_path):
    output = tmp_path / "hdf"
    result = _run_builder(MZML, output)
    assert result.returncode == 0, result.stdout + result.stderr
    hdf = output / f"{MZML.stem}.hdf"
    library = SpecLibFlat()
    library.load_hdf(str(hdf))
    assert len(library.precursor_df) > 0
    assert (output / "build_hdfs.log").is_file()
    before = hdf.read_bytes(), hdf.stat().st_mtime_ns

    result = _run_builder(MZML, output)

    assert result.returncode == 0, result.stdout + result.stderr
    assert (hdf.read_bytes(), hdf.stat().st_mtime_ns) == before


def test_builder_reports_failure_and_finishes_other_acquisitions(tmp_path):
    source = tmp_path / "mzml"
    source.mkdir()
    (source / "bad.mzML").write_text("invalid XML")
    shutil.copyfile(MZML, source / "good.mzML")
    output = tmp_path / "hdf"

    result = _run_builder(source / "*.mzML", output)

    assert result.returncode != 0
    assert "Failed to convert 1 mzML acquisitions" in result.stderr
    assert not (output / "bad.hdf").exists()
    library = SpecLibFlat()
    library.load_hdf(str(output / "good.hdf"))
    assert len(library.precursor_df) > 0
    assert not list(output.glob(".bad.*"))
