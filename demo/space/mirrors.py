"""Embed the paper figures and let readers inspect the supporting centroid peaks."""

import json
import math
from base64 import b64encode
from collections.abc import Iterator
from csv import DictReader
from html import escape
from pathlib import Path

from bundles import FILES

FIGURES = FILES / "study/figures"
VISITS = {"Pre": "before flight", "R+0": "after landing", "R+14": "two weeks after landing"}


def targets(study: str) -> Iterator[dict]:
    """Read the actual figure inventory, in rendering order."""
    directory = FIGURES / study
    receipt = json.loads((directory / "receipt.json").read_text())
    for target in receipt["targets"]:
        stem = target["name"]
        with (directory / f"{stem}_peaks.csv").open() as stream:
            peaks = [(float(row["mz"]), float(row["intensity"])) for row in DictReader(stream)]
        scale = max(height for _, height in peaks)
        with (directory / f"{stem}_fragments.csv").open() as stream:
            matches = list(DictReader(stream))
        assert {(r["source_file"], int(r["spec_idx"])) for r in matches} == {
            (target["source_file"], target["spec_idx"])
        }
        labels = (
            {"y6(+1)", "y7(+1)", "y8(+1)"}
            if study == "tau"
            else {
                r["fragment"]
                for r in matches
                if r["fragment"].startswith("b") and r["fragment"].endswith("(+1)") and r["apex_mz"]
            }
        )
        ions = [
            (
                r["fragment"].split("(")[0],
                float(r["apex_mz"]),
                float(r["library_mz"]),
                100 * float(r["observed_intensity"]) / scale,
            )
            for r in matches
            if r["fragment"] in labels
        ]
        run = Path(target["source_file"]).stem.split("_")[-1]
        yield dict(target, directory=directory, run=run, ions=ions, points=[(x, 100 * v / scale) for x, v in peaks])


def run_names() -> dict[str, str]:
    """Name each PXD028435 run by astronaut and biopsy."""
    with (FILES / "assets/forms.tsv").open() as stream:
        return {r["ID"]: f"{r['Astronaut']} {VISITS[r['Visit']]}" for r in DictReader(stream, delimiter="\t")}


def mirror(data: dict) -> str:
    """Use the unaltered manuscript SVG for the mirror and both command outputs for the downloads."""
    name = data["name"]
    path = data["directory"]
    sequence = escape(data["sequence"])
    label = "Scan" if data["source_file"].endswith(".raw") else f"{run_names()[data['run']]}, precursor"
    title = f"{label} {data['spec_idx']} ({data['charge']}+)"
    encoded = b64encode((path / f"{name}.svg").read_bytes()).decode()
    files = []
    for suffix, label in [("fragments", "Fragment table"), ("peaks", "All peaks")]:
        filename = f"{name}_{suffix}.csv"
        payload = b64encode((path / filename).read_bytes()).decode()
        files.append(f'<a href="data:text/csv;base64,{payload}" download="{filename}">{label}</a>')
    return f"""<figure class="mirror">
<div class="inline"><div><strong class="scan-legend">{sequence}</strong> <span>{title}</span></div></div>
<div class="figure-scroller"><button type="button" class="magnify" aria-label="Enlarge the mirror plot" aria-pressed="false"><img alt="{sequence}, {title}. Measured b and y peaks above the AlphaPeptDeep prediction." src="data:image/svg+xml;base64,{encoded}" /></button></div>
<figcaption><span>{data["fragments_found"]} of {data["fragments_predicted"]} plotted ions matched</span><span>{"".join(files)}</span></figcaption>
</figure>"""


def measured(data: dict, *, zoom: bool = False) -> str:
    """Show the original peaks in three diagnostic windows or across the complete scan."""
    if zoom:
        windows = [(int(target) - 2, int(target) + 2) for _, _, target, _ in data["ions"]]
    else:
        windows = [(0, math.ceil(max(p[0] for p in data["points"]) / 200) * 200)]
    width = (682 - 38 * (len(windows) - 1)) / len(windows)
    ranges = [(lo, hi, 42 + i * (width + 38)) for i, (lo, hi) in enumerate(windows)]

    def x_at(mz: float) -> float:
        lo, hi, left = next(row for row in ranges if row[0] <= mz <= row[1])
        return left + (mz - lo) / (hi - lo) * width

    points = [[mz, value] for mz, value in data["points"] if any(lo <= mz <= hi for lo, hi in windows)]
    top = math.ceil(max(p[1] for p in points) / 10) * 10 if zoom else 100
    cap = top * 1.25 if zoom else top

    def y_at(intensity: float) -> float:
        return 193 - intensity / cap * 173

    marks = []
    for level in [0, top // 2, top]:
        y = y_at(level)
        marks.append(f'<text x="34" y="{y + 4}" text-anchor="end" class="charttext">{level}%</text>')
        marks.extend(f'<path d="M{left} {y}h{width}" stroke="#dce8e4"/>' for _, _, left in ranges)
    for lo, hi, _ in ranges:
        marks.extend(
            f'<text x="{x_at(v)}" y="214" text-anchor="middle" class="charttext">{v}</text>'
            for v in range(lo, hi + 1, 2 if zoom else 200)
        )
    peaks = [[mz, value, round(x_at(mz), 3), round(y_at(value), 3)] for mz, value in points]
    paths = "".join(f"M{x} 193V{y}" for _, _, x, y in peaks)
    labels = ""
    caption = (
        "Every recorded peak, relative to the strongest in the scan. Use the pointer or arrow keys to inspect peaks."
    )
    if zoom:
        caption = "Each window spans 4 m/z. All three use the same intensity scale, relative to the strongest peak in the full spectrum."
    for ion, mz, _, value in data["ions"]:
        x, y = x_at(mz), y_at(value)
        labels += f'<path d="M{x} {y}V193" stroke="#ad5111" stroke-width="2.4"/>'
        if zoom:
            labels += f'<path d="M{x} 32V{y}" stroke="#ad5111" stroke-dasharray="3 4" opacity=".8"/><text x="{x}" y="22" text-anchor="middle" class="prediction">{ion} ({mz:.4f})</text>'
        else:
            labels += f'<text x="{x}" y="{y - 9}" text-anchor="middle" fill="#9c460c" font-size="12">{ion}</text>'
    return f"""<figure class="spectrum">
<div class="inline"><div><strong class="scan-legend">{escape(data["sequence"])}</strong> {(run_names()[data["run"]] + ", precursor") if zoom else "Scan"} {data["spec_idx"]}</div><output aria-label="Selected peak"></output></div>
<svg tabindex="0" role="slider" aria-label="Measured peaks in increasing m/z. Use left and right arrows to inspect each peak." aria-valuemin="1" aria-valuemax="{len(points)}" aria-valuenow="1" viewBox="0 0 740 222">{"".join(marks)}<path d="{paths}" stroke="#007464" fill="none" stroke-width="1.6"/>{labels}<line class="pointer" stroke="#b65c15" stroke-width="2.7"/></svg>
<figcaption>{caption}</figcaption>
<script type="application/json">{json.dumps(peaks, separators=(",", ":"))}</script></figure>"""


def spectra_for_tau() -> str:
    """Present the three spectra in their order in the discovery report."""
    with (FILES / "assets/forms.tsv").open() as stream:
        subjects = {r["ID"]: r["Astronaut"] for r in DictReader(stream, delimiter="\t")}
    options = []
    plots = []
    for i, data in enumerate(targets("tau")):
        subject = subjects[data["run"]]
        pressed = "true" if i == 0 else "false"
        hidden = "" if i == 0 else " hidden"
        options.append(
            f'<button type="button" aria-pressed="{pressed}" aria-controls="spec{i}">{subject} ({data["charge"]}+)</button>'
        )
        y6, y7, y8 = (r[1] for r in data["ions"])
        plots.append(f"""<div id="spec{i}" class="ionplot"{hidden}>
<div class="full">{mirror(data)}</div><div class="detail" hidden>{measured(data, zoom=True)}</div>
<p><span>y6 → y7 &nbsp;<strong>+{y7 - y6:.4f} (T)</strong></span> <span>y7 → y8 &nbsp;<strong>+{y8 - y7:.4f} (H)</strong></span></p></div>""")
    return (
        '<div class="recordings"><div class="choices"><div class="selector" role="group" aria-label="Select a spectrum">'
        + "".join(options)
        + '</div><button type="button" class="zoom" aria-pressed="false">Zoom to y6 to y8</button></div>'
        + '<div aria-live="polite">'
        + "".join(plots)
        + "</div></div>"
    )
