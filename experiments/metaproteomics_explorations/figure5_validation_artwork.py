"""Assemble editable validation panels with the existing system SVG renderer."""

import re
import subprocess
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
from lxml import etree
from PIL import Image

from scripts.dda_search import peptide_inputs

SVG = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"


def add_svg(destination: etree._Element, path: Path | BytesIO, x: float, y: float, prefix: str) -> None:
    """Embed an unscaled tile while isolating its clipping and element identifiers."""
    source = etree.parse(str(path) if isinstance(path, Path) else path).getroot()
    identifiers = {node.attrib["id"]: prefix + node.attrib["id"] for node in source.iter() if "id" in node.attrib}
    for node in source.iter():
        if "id" in node.attrib:
            node.attrib["id"] = identifiers[node.attrib["id"]]
        for name, value in list(node.attrib.items()):
            replaced = re.sub(r"url\(#([^)]*)\)", lambda match: "url(#" + identifiers[match.group(1)] + ")", value)
            if name in ("href", "{" + XLINK + "}href") and replaced.startswith("#") and replaced[1:] in identifiers:
                replaced = "#" + identifiers[replaced[1:]]
            node.attrib[name] = replaced
    source.attrib.update({"x": f"{x:.8f}", "y": f"{y:.8f}"})
    for name in ("width", "height"):
        source.attrib[name] = str(float(source.attrib[name].removesuffix("pt")))
    destination.append(source)


def assemble(panels: dict, output: Path, modules: dict, svg_renderer: Path) -> dict:
    """Place native panels and lettering, then export an embedded-font PDF."""
    common, letters = modules["common"], modules["assembly_letters"]
    renderer = peptide_inputs.file_identity(svg_renderer)
    version = subprocess.run(  # noqa: S603 -- explicitly supplied, SHA-bound installed renderer
        [str(svg_renderer), "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    width, height, placements, lettering = letters.layout(panels)
    if width / 72 * 25.4 > 183 or height / 72 * 25.4 > 170:
        raise ValueError("Supplementary composition exceeds publication dimensions")
    svg = etree.Element(
        "{" + SVG + "}svg",
        nsmap={None: SVG, "xlink": XLINK},
        width=f"{width}pt",
        height=f"{height}pt",
        viewBox=f"0 0 {width} {height}",
    )
    scale = common.plot_settings.resolution["dpi"] / 72
    raster = Image.new("RGB", (round(width * scale), round(height * scale)), "white")
    layout = []
    for index, (name, x, top, metadata) in enumerate(placements):
        add_svg(svg, output / metadata["outputs"]["svg"]["path"], x, top, f"tile{index}_")
        with Image.open(output / metadata["outputs"]["png"]["path"]) as image:
            raster.paste(image.convert("RGB"), (round(x * scale), round(top * scale)))
        layout.append(
            {
                "panel": name,
                "x_pt": x,
                "top_pt": top,
                "width_pt": metadata["width_pt"],
                "height_pt": metadata["height_pt"],
            }
        )
    layer = letters.render_layer(width, height, lettering)
    add_svg(svg, layer["svg"], 0, 0, "assembly_letters_")
    svg[-1].set("id", "assembly-lettering")
    with Image.open(layer["png"]) as image:
        raster.paste(image, (0, 0), image)
    stem = output / "figure5_supplementary"
    etree.ElementTree(svg).write(str(stem.with_suffix(".svg")), encoding="utf-8", xml_declaration=True)
    raster.save(stem.with_suffix(".png"), dpi=(common.plot_settings.resolution["dpi"],) * 2)
    subprocess.run(  # noqa: S603 -- explicitly supplied, SHA-bound installed renderer
        [str(svg_renderer), "--format=pdf", "--output", str(stem.with_suffix(".pdf")), str(stem.with_suffix(".svg"))],
        check=True,
    )
    peptide_inputs.validate_file_identity(renderer, "validation SVG renderer after export")
    ink = common.measure_ink(stem.with_suffix(".png"))
    if min(ink["width"], ink["height"]) < 0.92:
        raise ValueError(f"Composite ink fill below 92%: {ink}")
    return {
        "width_mm": width / 72 * 25.4,
        "height_mm": height / 72 * 25.4,
        "layout": layout,
        "lettering": lettering,
        "ink": ink,
        "svg_renderer": {"binary": renderer, "version": version},
        "producer": peptide_inputs.file_identity(Path(__file__)),
        "outputs": [common.identity(stem.with_suffix("." + suffix)) for suffix in ("pdf", "svg", "png")],
    }


def legend(output: Path, modules: dict) -> dict:
    """Render the unchanged recovery and measured-spectrum semantic keys."""
    common = modules["common"]
    colors, settings = common.COLORS, common.plot_settings
    groups = [
        ("Candidate support", modules["heldout_panels"].RECOVERY_LEGEND),
        (
            "Spectral evidence",
            [
                {"label": "Measured distinguishing fragment", "color": colors["primary"], "linestyle": "-"},
                {"label": "Expected alternative position", "color": colors["ink"], "linestyle": "--"},
                {"label": "Other measured peaks", "color": colors["neutral"], "linestyle": "-"},
            ],
        ),
    ]
    dpi = settings.resolution["dpi"]
    with common.manuscript_style():
        fig = plt.figure(figsize=(1, 1), dpi=dpi)
        probes = []
        for heading, entries in groups:
            probes.append(fig.text(0, 0, heading, fontsize=settings.font_sizes["medium"], weight="bold"))
            probes.extend(fig.text(0, 0, row["label"], fontsize=settings.font_sizes["small"]) for row in entries)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        line = max(item.get_window_extent(renderer).height for item in probes) / dpi * 72
        key_width, gap, pad = line, line / 2, settings.linewidths["small"]
        widths, offset = [], 0
        for _, entries in groups:
            group = probes[offset : offset + len(entries) + 1]
            widths.append(max(item.get_window_extent(renderer).width / dpi * 72 for item in group) + key_width + gap)
            offset += len(entries) + 1
        required = sum(widths) + gap + 2 * pad
        width = next(
            value / 25.4 * 72 for value in sorted(set(settings.preset_sizes.values())) if value / 25.4 * 72 >= required
        )
        height = (1 + max(len(entries) for _, entries in groups)) * line + 2 * pad
        fig.clear()
        fig.set_size_inches(width / 72, height / 72)
        for x, (heading, entries) in zip((pad, width - pad - widths[1]), groups, strict=True):
            fig.text(
                x / width, 1 - pad / height, heading, va="top", fontsize=settings.font_sizes["medium"], weight="bold"
            )
            for index, row in enumerate(entries, 1):
                y = height - pad - index * line
                fig.add_artist(
                    plt.Line2D(
                        [x / width, (x + key_width) / width],
                        [(y - line / 2) / height] * 2,
                        transform=fig.transFigure,
                        color=row["color"],
                        linestyle=row["linestyle"],
                        linewidth=settings.linewidths["large"],
                    )
                )
                fig.text(
                    (x + key_width + gap) / width,
                    y / height,
                    row["label"],
                    va="top",
                    fontsize=settings.font_sizes["small"],
                )
        return common.save_panel(fig, output / "figure5_supplementary_legend")
