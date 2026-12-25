"""Exercise a running local Space with public example spectra and invalid MGF inputs."""

import base64
import csv
import gzip
import io
import json
import os
from pathlib import Path

import h5py
import pytest
import requests

ROOT = Path(__file__).resolve().parents[2] / "demo/space"
URL = os.environ.get("ALPHANOVO_TEST_URL")
pytestmark = pytest.mark.skipif(not URL, reason="Set ALPHANOVO_TEST_URL to a running local Space")


@pytest.fixture(scope="module")
def submit():
    def post(data, query="", encoding="identity"):
        result = requests.post(
            f"{URL}/api/predict{query}",
            data=data,
            headers={"Content-Type": "application/octet-stream", "Content-Encoding": encoding},
            timeout=130,
        )
        assert result.headers["Cache-Control"] == "no-store"
        return result.status_code, result.json()

    return post


@pytest.fixture(scope="module")
def tau_upload():
    """Make a text upload from the postflight tau spectrum."""
    with h5py.File(ROOT / "examples/muscle-4386.hdf") as hdf:
        p = hdf["library/precursor_df"]
        f = hdf["library/fragment_df"]
        i = p["spec_idx"][:].tolist().index(38343)
        region = slice(p["flat_frag_start_idx"][i], p["flat_frag_stop_idx"][i])
        lines = [
            "BEGIN IONS",
            "TITLE=Example",
            f"SCANS={p['spec_idx'][i]}",
            f"PEPMASS={p['precursor_mz_observed'][i]}",
            f"CHARGE={int(p['charge'][i])}+",
            "RTINSECONDS=120",
            *(f"{mz} {y}" for mz, y in zip(f["mz"][region], f["intensity"][region], strict=True)),
            "END IONS",
        ]
    return ("\n".join(lines) + "\n").encode()


@pytest.mark.parametrize("name", ["muscle-4383", "muscle-4385", "muscle-4386", "unknown"])
def test_try_matches_native_figure_and_inference(submit, name):
    download = requests.get(f"{URL}/examples/{name}.hdf", timeout=10)
    download.raise_for_status()
    payload = download.content
    assert payload == (ROOT / "examples" / (name + ".hdf")).read_bytes()
    with h5py.File(io.BytesIO(payload)) as hdf:
        p = hdf["library/precursor_df"]
        assert not any(p["sequence"][:])
        assert (p["isolation_window_lower_offset"][:] > 0).all()
        assert (p["isolation_window_upper_offset"][:] > 0).all()
        times = dict(zip(p["spec_idx"][:], p["rt"][:], strict=True))
    with gzip.open(ROOT / "previews" / f"{name}-live.json.gz") as stream:
        gold = json.load(stream)
    status, data = submit(b"", f"?example={name}")
    assert status == 200
    assert data["instrument"] == gold["instrument"]
    assert data["nce"] == gold["nce"]
    rows = list(csv.DictReader(io.StringIO(data["csv"])))
    assert len(rows) == 4 * len(data["predictions"]) == 4 * len(times)
    assert set(data["plots"]) == set(gold["plots"])
    for row, expected in zip(data["predictions"], gold["predictions"], strict=True):
        assert row["spec_idx"] == expected["spec_idx"]
        key = str(row["spec_idx"])
        ranks = [r for r in rows if r["spec_idx"] == key]
        assert [int(r["beam_rank"]) for r in ranks] == [0, 1, 2, 3]
        assert (
            ranks[0]["peptide_prediction_detokenized"]
            == row["peptide_prediction_detokenized"]
            == expected["peptide_prediction_detokenized"]
        )
        assert row["calibrated_score"] == pytest.approx(float(ranks[0]["calibrated_score"]))
        plot = data["plots"][key]
        assert b"<svg " in base64.b64decode(plot["svg"], validate=True)
        assert plot["peaks"] == gold["plots"][key]["peaks"]
        assert plot["found"] == gold["plots"][key]["found"]
        fragments = list(csv.DictReader(io.StringIO(plot["fragments"])))
        assert plot["total"] == len(fragments)
        for frag in fragments:
            if frag["apex_rt_min"]:
                assert float(frag["apex_rt_min"]) == pytest.approx(times[row["spec_idx"]])
        assert plot["found"] > 0


def test_examples_have_fixed_paths(submit, tau_upload):
    assert submit(b"", "?example=other")[0] == 404
    assert submit(tau_upload, "?example=muscle-4385")[0] == 400


@pytest.mark.parametrize(
    ("invalid", "code"),
    [
        (lambda x: b"", 422),
        (lambda x: x.split(b"END IONS")[0], 422),
        (lambda x: x * 17, 422),
        (lambda x: b"0" * (2 * 1024**2 + 1), 413),
        (lambda x: x + x, 422),
        (lambda x: x.replace(b"CHARGE=", b"OTHER="), 422),
        (lambda x: x.replace(b"PEPMASS=", b"OTHER="), 422),
        (lambda x: x.replace(b"CHARGE=2+", b"CHARGE=12+"), 422),
        (lambda x: x.replace(b"PEPMASS=", b"PEPMASS=nan\nOTHER="), 422),
        (lambda x: x.replace(b"END IONS", b"200 -1\nEND IONS"), 422),
        (lambda x: x.replace(b"END IONS", b"nan 12\nEND IONS"), 422),
        (lambda x: x.replace(b"END IONS", b"broken line\nEND IONS"), 422),
    ],
)
def test_file_errors(submit, tau_upload, invalid, code):
    status, response = submit(invalid(tau_upload))
    assert status == code, response.get("error")
    assert response["error"]
    assert "csv" not in response


@pytest.mark.parametrize("query", ["?instrument=unknown", "?nce=nan", "?nce=0", "?nce=abc", "?nce=101"])
def test_plot_settings(submit, tau_upload, query):
    assert submit(tau_upload, query)[0] == 400


def test_compressed_upload(submit, tau_upload):
    assert submit(tau_upload, encoding="gzip")[0] == 415


def test_user_upload_and_recovery(submit, tau_upload):
    query = "?instrument=Lumos&nce=31"
    status, response = submit(
        tau_upload.replace(b"SCANS=38343", b"SCANS=913").replace(b"TITLE=", b"SEQ=PEPTIDEK\nTITLE="), query
    )
    assert status == 200
    assert len(response["predictions"]) == 1
    assert response["predictions"][0]["spec_idx"] == 913
    assert response["predictions"][0]["peptide_prediction_detokenized"] == "PATTAYLHTEPESGK"
    assert "PEPTIDEK" not in response["csv"]
    assert list(response["plots"]) == ["913"]
    fragments = response["plots"]["913"]["fragments"]
    times = {f["apex_rt_min"] for f in csv.DictReader(io.StringIO(fragments))}
    assert {float(v) for v in times if v} == {2.0}


@pytest.mark.parametrize("path", ["/runtime/SHA256SUMS", "/app.py", "/plotting/", "/logs/space.log"])
def test_allowlisted_web_root(path):
    assert requests.get(URL + path, timeout=10).status_code == 404
