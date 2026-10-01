"""Preview layout edits to published vector artwork without loading scientific data."""

import hashlib
import json
import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import typer
from defusedxml.ElementTree import fromstring

ROOT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping")
SVG = "{http://www.w3.org/2000/svg}"
app = typer.Typer(add_completion=False)


def preview_layout(source: Path, changes: Path, output: Path, provenance: Path) -> dict:
    """Apply unscaled group translations, text edits and removals to an SVG draft.

    Parameters
    ----------
    source : Path
        Published SVG listed in the provenance output manifest.
    changes : Path
        JSON with ``translate_mm`` (element ID to [x, y]), ``text`` (element ID
        to replacement text), and ``remove`` (element IDs). All keys are required.
    output : Path
        Draft SVG outside the canonical summary directory.
    provenance : Path
        Published FIGURE_LAYOUT_PROVENANCE.json binding the source SVG.

    Returns
    -------
    dict
        Source and output identities, applied edits and elapsed time. This draft
        record is not a scientific revalidation or publication approval.
    """
    started = time.perf_counter()
    source, output = source.resolve(), output.resolve()
    if output == source or output.is_relative_to((ROOT / "summary").resolve()):
        raise ValueError("Layout previews must not overwrite published artwork")
    if output.suffix != ".svg":
        raise ValueError("Layout previews emit editable SVG, not publication exports")
    manifest = json.loads(provenance.read_text())
    expected = next(record for record in manifest["outputs"].values() if Path(record["path"]).resolve() == source)
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected["sha256"] or len(data) != expected["size"]:
        raise ValueError("Source SVG differs from its published provenance binding")
    edits = json.loads(changes.read_text())
    if set(edits) != {"translate_mm", "text", "remove"}:
        raise ValueError("Specify exactly translate_mm, text and remove")
    tree = fromstring(data)
    width, height = (tree.attrib[key] for key in ("width", "height"))
    viewbox = list(map(float, tree.attrib["viewBox"].split()))
    if (
        not width.endswith("pt")
        or not height.endswith("pt")
        or viewbox[:2] != [0.0, 0.0]
        or viewbox[2:] != [float(width[:-2]), float(height[:-2])]
    ):
        raise ValueError("Preview translations require an SVG authored in point coordinates")
    elements = {node.attrib["id"]: node for node in tree.iter() if "id" in node.attrib}
    parents = {child: node for node in tree.iter() for child in node}
    _validate_targets(elements, parents, edits)
    _apply_edits(elements, parents, edits)
    ET.register_namespace("", SVG[1:-1])
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    rendered = ET.tostring(tree, encoding="utf-8", xml_declaration=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(rendered)
    report = {
        "status": "draft_requires_visual_review",
        "source": str(source),
        "source_sha256": digest,
        "source_generation": manifest["generation"],
        "edits": edits,
        "output": str(output),
        "output_sha256": hashlib.sha256(rendered).hexdigest(),
        "scientific_inputs_read": False,
        "unscaled_vector_artwork": True,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def _validate_targets(elements: dict, parents: dict, edits: dict) -> None:
    targets = set(edits["translate_mm"]) | set(edits["text"]) | set(edits["remove"])
    unknown = targets - elements.keys()
    if unknown:
        raise ValueError(f"Unknown SVG element IDs: {sorted(unknown)}")
    removed = {elements[key] for key in edits["remove"]}
    for key in targets:
        node = elements[key]
        while node in parents:
            node = parents[node]
            if node in removed:
                raise ValueError(f"Edit target belongs to a removed group: {key}")
    if set(edits["remove"]) & (set(edits["translate_mm"]) | set(edits["text"])):
        raise ValueError("A removed element cannot also be edited")


def _apply_edits(elements: dict, parents: dict, edits: dict) -> None:
    for key, delta in edits["translate_mm"].items():
        if len(delta) != 2 or not all(math.isfinite(value) for value in delta):
            raise ValueError(f"Translation must contain two finite millimetre offsets: {key}")
        node = elements[key]
        translation = f"translate({delta[0] * 72 / 25.4:.12g} {delta[1] * 72 / 25.4:.12g})"
        node.set("transform", (translation + " " + node.attrib.get("transform", "")).strip())
    for key, value in edits["text"].items():
        texts = list(elements[key].iter(SVG + "text"))
        if len(texts) != 1 or len(texts[0]):
            raise ValueError(f"Text edits require one plain text node: {key}")
        texts[0].text = value
    for key in edits["remove"]:
        node = elements[key]
        parents[node].remove(node)


@app.command()
def preview(
    changes: Path = typer.Option(..., exists=True, dir_okay=False),
    output: Path = typer.Option(...),
    source: Path = typer.Option(ROOT / "summary/fig5.svg", exists=True, dir_okay=False),
    provenance: Path = typer.Option(ROOT / "summary/FIGURE_LAYOUT_PROVENANCE.json", exists=True, dir_okay=False),
) -> None:
    """Create a fast SVG draft; review it before performing final publication export."""
    typer.echo(json.dumps(preview_layout(source, changes, output, provenance), indent=2))


if __name__ == "__main__":
    app()
