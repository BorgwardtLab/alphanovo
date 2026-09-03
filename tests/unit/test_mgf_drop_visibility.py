"""MGF->HDF conversion must surface dropped spectra (review finding H2).

A spectrum that fails validation is excluded from the HDF, which would shrink
the AlphaNovo evaluation denominator relative to the MGF the competitors are
scored against. The conversion must emit a single visible count of how many
spectra were dropped rather than dropping them silently.
"""

import pytest

from alphanovo.utils.converters.mgf_to_speclib import MGFParser


def test_process_single_file_warns_on_dropped_spectra(tmp_path):
    mgf_path = tmp_path / "two_spectra.mgf"
    mgf_path.write_text(
        "BEGIN IONS\n"
        "TITLE=good\n"
        "PEPMASS=500.0\n"
        "CHARGE=2+\n"
        "RTINSECONDS=100\n"
        "SEQ=PEPTIDE\n"
        "110.0 10.0\n"
        "120.0 20.0\n"
        "END IONS\n"
        "BEGIN IONS\n"
        "TITLE=bad\n"
        "PEPMASS=600.0\n"
        "CHARGE=2+\n"
        "RTINSECONDS=100\n"
        "SEQ=PEPTIDE\n"
        "END IONS\n"
    )
    with pytest.warns(UserWarning, match=r"dropped 1 of 2"):
        kept = MGFParser.process_single_file(mgf_path, tmp_path)
    assert kept == 1
