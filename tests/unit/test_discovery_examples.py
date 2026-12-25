"""Check the source notebook and, after a Space build, the downloaded examples."""

import csv
import gzip
import io
import json
from pathlib import Path

import h5py
import pandas as pd
import pytest

from demo.space.bundles import FILES, REVISION


def test_notebook_uses_the_space_revision_and_has_no_saved_outputs():
    path = Path(__file__).resolve().parents[2] / "demo/AlphaNovo.ipynb"
    cells = json.loads(path.read_text())["cells"]
    for cell in cells:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [], cell["id"]
    urls = [line for cell in cells for line in cell["source"] if "/spaces/MannLabs/alphanovo/resolve/" in line]
    assert urls
    assert all(f"/resolve/{REVISION}" in line for line in urls)


@pytest.fixture(scope="module")
def files():
    if not (FILES / "previews").is_dir():
        pytest.skip("Run uv run demo/space/build.py to fetch the example files")
    return FILES


@pytest.fixture(scope="module")
def landing_spectra(files):
    folder = files / "study/results/iss"
    spectra = pd.read_table(folder / "spectra-4386.tsv.xz", keep_default_na=False)
    scores = pd.read_table(folder / "scores-4386.tsv.xz")
    return spectra.merge(scores, on="spec_idx", validate="one_to_one")


@pytest.mark.parametrize("peptide", ["AVENINNTLGPALLQK", "AVENINSTLGPALLQK", "GENQSPVELHTK", "GENQSPIELHTK"])
def test_enzyme_mirrors_use_the_highest_scoring_spectrum(files, landing_spectra, peptide):
    scans = landing_spectra[landing_spectra.peptide_prediction_detokenized == peptide]
    best = scans.loc[scans.calibrated_score.idxmax()]
    folder = files / "study/figures" / peptide
    (target,) = json.loads((folder / "receipt.json").read_text())["targets"]
    assert target["source_file"] == best.source_file
    assert target["spec_idx"] == best.spec_idx
    assert target["sequence"] == peptide
    assert (folder / f"{target['name']}.svg").is_file()
    fragments = pd.read_csv(folder / f"{target['name']}_fragments.csv")
    assert set(fragments.spec_idx) == {best.spec_idx}
    assert set(fragments.source_file) == {best.source_file}


@pytest.mark.parametrize(
    ("name", "count"), [("unknown", 16), ("muscle-4383", 3), ("muscle-4385", 9), ("muscle-4386", 10)]
)
def test_saved_predictions_cover_the_unlabelled_spectra(files, name, count):
    with h5py.File(files / "examples" / f"{name}.hdf") as hdf:
        precursors = hdf["library/precursor_df"]
        ids = set(precursors["spec_idx"][:])
        assert len(ids) == count
        assert not any(precursors["sequence"][:])
    with gzip.open(files / "previews" / f"{name}-live.json.gz") as stream:
        saved = json.load(stream)
    assert {row["spec_idx"] for row in saved["predictions"]} == ids
    assert {int(key) for key in saved["plots"]} == ids
    rows = list(csv.DictReader(io.StringIO(saved["csv"])))
    assert len(rows) == count * 4
    for prediction in saved["predictions"]:
        ranks = [row for row in rows if int(row["spec_idx"]) == prediction["spec_idx"]]
        assert [int(r["beam_rank"]) for r in ranks] == [0, 1, 2, 3]
        assert ranks[0]["peptide_prediction_detokenized"] == prediction["peptide_prediction_detokenized"]


def test_study_counts_cover_every_acquisition(files):
    reports = files / "study/results/iss-all"
    counts = pd.concat(
        [pd.read_table(p, index_col="peptide", keep_default_na=False) for p in reports.glob("counts-*.tsv.xz")],
        axis=1,
    )
    sheet = pd.read_table(files / "study/data/PXD028435_community_annotated.sdrf.tsv.xz")
    runs = sheet.loc[sheet["characteristics[sample type]"] == "study sample", "assay name"]
    assert set(counts.columns) == set(runs + ".d")
    assert counts.shape == (83_360, 30)
    assert counts.sum().sum() == 1_080_114
