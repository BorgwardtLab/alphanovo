"""Assemble manuscript-facing Plasma BCR figure panels from generated PNGs.

Run steps 14 and 15 first so their component figures exist. This script creates
four high-level outputs under ``results/figures``:

- ``main_panel.png``: compact A-D discovery figure assembled from trimmed panels.
- ``story_panel.png``: uneven, higher-readability discovery variant with an extra
  donor-coverage panel.
- ``supplement_panel.png``: null, UpSet, and rarefaction evidence combined.
- ``everything_panel.png``: compact direct mosaic combining discovery and
  statistical evidence without restacking complete panels.
"""

from __future__ import annotations

from pathlib import Path

import typer
from loguru import logger
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from PIL import Image, ImageChops, ImageDraw, ImageFont
from plasma_bcr_data import FIGURES_DIR

app = typer.Typer(add_completion=False)

BACKGROUND = "white"
GAP = 42
TITLE_PAD = 54
PANEL_WIDTH = 3000
TEXT = "#3f3f3f"
MUTED_TEXT = "#6a747b"


def _trim_white(img: Image.Image, pad: int = 8) -> Image.Image:
    """Remove excess white margin while preserving a small print-safe pad."""
    bg = Image.new("RGB", img.size, BACKGROUND)
    diff = ImageChops.difference(img, bg)
    bbox = diff.getbbox()
    if bbox is None:
        return img
    left, top, right, bottom = bbox
    left = max(left - pad, 0)
    top = max(top - pad, 0)
    right = min(right + pad, img.width)
    bottom = min(bottom + pad, img.height)
    return img.crop((left, top, right, bottom))


def _load_image(path: Path) -> Image.Image:
    """Load ``path`` as trimmed RGB image on a white background."""
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; run the generating figure script first.")
    img = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", img.size, BACKGROUND)
    bg.alpha_composite(img)
    return _trim_white(bg.convert("RGB"))


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Return a DejaVu font bundled with matplotlib."""
    prop = FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(prop), size)


def _resize_width(img: Image.Image, width: int) -> Image.Image:
    """Resize image to ``width`` preserving aspect ratio."""
    height = round(img.height * width / img.width)
    return img.resize((width, height), Image.Resampling.LANCZOS)


def _resize_height(img: Image.Image, height: int) -> Image.Image:
    """Resize image to ``height`` preserving aspect ratio."""
    width = round(img.width * height / img.height)
    return img.resize((width, height), Image.Resampling.LANCZOS)


def _fit_box(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Fit image within ``size`` preserving aspect ratio."""
    width, height = size
    return _resize_width(img, width) if img.width / img.height >= width / height else _resize_height(img, height)


def _label(draw: ImageDraw.ImageDraw, text: str, xy: tuple[int, int]) -> None:
    """Draw a bold panel label."""
    draw.text(xy, text, fill="black", font=_font(42, bold=True))


def _title(draw: ImageDraw.ImageDraw, text: str, xy: tuple[int, int]) -> None:
    """Draw a composite title."""
    draw.text(xy, text, fill="black", font=_font(46, bold=True))


def _caption(draw: ImageDraw.ImageDraw, text: str, xy: tuple[int, int]) -> None:
    """Draw a small gray explanatory caption."""
    draw.text(xy, text, fill=MUTED_TEXT, font=_font(25))


def _main_panel(figures_dir: Path, outpath: Path) -> None:
    """Create a compact A-D discovery panel without copying the roomy matplotlib layout."""
    gap = 38
    label_gap = 50
    top_y = TITLE_PAD + 68

    funnel = _resize_width(_load_image(figures_dir / "panel_A_funnel.png"), 1300)
    circle = _resize_width(
        _load_image(figures_dir / "panel_D_individual_common_circle.png"), PANEL_WIDTH - funnel.width - gap
    )
    tracks = _resize_width(_load_image(figures_dir / "panel_B_track_gallery.png"), 1850)
    region = _resize_width(_load_image(figures_dir / "panel_C_region.png"), PANEL_WIDTH - tracks.width - gap)

    row1_h = max(funnel.height, circle.height)
    row2_h = max(tracks.height, region.height)
    y1 = top_y
    y2 = y1 + row1_h + gap + label_gap
    height = y2 + row2_h + 24
    canvas = Image.new("RGB", (PANEL_WIDTH, height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    _title(draw, "De novo MS sequencing reveals personal antibody variable-region peptides in plasma", (0, 0))

    canvas.paste(funnel, (0, y1))
    canvas.paste(circle, (funnel.width + gap, y1))
    _label(draw, "A", (0, y1 - label_gap))
    _label(draw, "D", (funnel.width + gap, y1 - label_gap))

    canvas.paste(tracks, (0, y2))
    canvas.paste(region, (tracks.width + gap, y2))
    _label(draw, "B", (0, y2 - label_gap))
    _label(draw, "C", (tracks.width + gap, y2 - label_gap))
    canvas.save(outpath)
    logger.info(f"saved {outpath}")


def _supplement_panel(figures_dir: Path, outpath: Path) -> None:
    """Combine null, UpSet, and rarefaction figures into one compact supplement panel."""
    rare_w = 1380
    null_w = PANEL_WIDTH - GAP - rare_w
    null_img = _resize_width(_load_image(figures_dir / "supp_null.png"), null_w)
    rarefaction_img = _resize_width(_load_image(figures_dir / "supp_rarefaction.png"), rare_w)
    upset_img = _resize_width(_load_image(figures_dir / "supp_upset_bcr_supported.png"), 2850)

    top_h = max(null_img.height, rarefaction_img.height)
    y_top = TITLE_PAD + 68
    y_upset = y_top + top_h + GAP + 50
    height = y_upset + upset_img.height + 24
    canvas = Image.new("RGB", (PANEL_WIDTH, height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    _title(draw, "Supplementary statistical evidence", (0, 0))

    canvas.paste(null_img, (0, y_top))
    canvas.paste(rarefaction_img, (null_w + GAP, y_top))
    canvas.paste(upset_img, ((PANEL_WIDTH - upset_img.width) // 2, y_upset))

    _label(draw, "S1", (0, y_top - 52))
    _label(draw, "S2", (null_w + GAP, y_top - 52))
    _label(draw, "S3", ((PANEL_WIDTH - upset_img.width) // 2, y_upset - 52))
    canvas.save(outpath)
    logger.info(f"saved {outpath}")


def _story_panel(figures_dir: Path, outpath: Path) -> None:
    """Create a dense story-first discovery panel from the component figures."""
    gap = 38
    label_gap = 50
    top_y = TITLE_PAD + 68

    funnel = _resize_width(_load_image(figures_dir / "panel_A_funnel.png"), 1320)
    circle = _resize_width(
        _load_image(figures_dir / "panel_D_individual_common_circle.png"), PANEL_WIDTH - funnel.width - gap
    )
    tracks = _resize_width(_load_image(figures_dir / "panel_B_track_gallery.png"), 1850)
    right_w = PANEL_WIDTH - tracks.width - gap
    region = _resize_width(_load_image(figures_dir / "panel_C_region.png"), right_w)
    donors = _resize_width(_load_image(figures_dir / "panel_D_retained_by_donor.png"), right_w)

    row1_h = max(funnel.height, circle.height)
    row2_h = max(tracks.height, region.height + gap + donors.height)
    y1 = top_y
    y2 = y1 + row1_h + gap + label_gap
    height = y2 + row2_h + 24
    canvas = Image.new("RGB", (PANEL_WIDTH, height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    _title(draw, "A powerful de novo plasma antibody variable-region signal", (0, 0))
    _caption(
        draw,
        "Discovery flow, sequence-level evidence, biological localization, donor specificity, and cohort breadth.",
        (0, 42),
    )

    canvas.paste(funnel, (0, y1))
    canvas.paste(circle, (funnel.width + gap, y1))
    _label(draw, "A", (0, y1 - label_gap))
    _label(draw, "B", (funnel.width + gap, y1 - label_gap))

    canvas.paste(tracks, (0, y2))
    x_right = tracks.width + gap
    canvas.paste(region, (x_right, y2))
    canvas.paste(donors, (x_right, y2 + region.height + gap))
    _label(draw, "C", (0, y2 - label_gap))
    _label(draw, "D", (x_right, y2 - label_gap))
    _label(draw, "E", (x_right, y2 + region.height + gap - label_gap))
    canvas.save(outpath)
    logger.info(f"saved {outpath}")


def _everything_panel(figures_dir: Path, outpath: Path) -> None:
    """Create a compact all-in-one discovery plus validation mosaic."""
    gap = 38
    label_gap = 50
    top_y = TITLE_PAD + 68

    funnel = _fit_box(_load_image(figures_dir / "panel_A_funnel.png"), (1060, 590))
    circle = _fit_box(_load_image(figures_dir / "panel_D_individual_common_circle.png"), (850, 590))
    null_w = PANEL_WIDTH - funnel.width - circle.width - 2 * gap
    null_img = _fit_box(_load_image(figures_dir / "supp_null.png"), (null_w, 590))

    tracks = _resize_width(_load_image(figures_dir / "panel_B_track_gallery.png"), 1850)
    right_col_w = PANEL_WIDTH - tracks.width - gap
    region = _resize_width(_load_image(figures_dir / "panel_C_region.png"), right_col_w)
    donors = _resize_width(_load_image(figures_dir / "panel_D_retained_by_donor.png"), right_col_w)

    rarefaction = _resize_width(_load_image(figures_dir / "supp_rarefaction.png"), 1350)
    upset = _resize_width(
        _load_image(figures_dir / "supp_upset_bcr_supported.png"), PANEL_WIDTH - rarefaction.width - gap
    )

    row1_h = max(funnel.height, circle.height, null_img.height)
    row2_h = max(tracks.height, region.height + gap + donors.height)
    row3_h = max(rarefaction.height, upset.height)

    y1 = top_y
    y2 = y1 + row1_h + gap + label_gap
    y3 = y2 + row2_h + gap + label_gap
    height = y3 + row3_h + 30
    canvas = Image.new("RGB", (PANEL_WIDTH, height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    _title(draw, "Plasma antibody variable-region peptide discovery and validation", (0, 0))
    _caption(
        draw,
        "Full-depth BCR evidence: discovery funnel, sequence tracks, localization, donor breadth, nulls, depth, and sharing.",
        (0, 42),
    )

    x_circle = funnel.width + gap
    x_null = x_circle + circle.width + gap
    canvas.paste(funnel, (0, y1))
    canvas.paste(circle, (x_circle, y1))
    canvas.paste(null_img, (x_null, y1))
    _label(draw, "A", (0, y1 - label_gap))
    _label(draw, "B", (x_circle, y1 - label_gap))
    _label(draw, "S1", (x_null, y1 - label_gap))

    canvas.paste(tracks, (0, y2))
    x_right = tracks.width + gap
    canvas.paste(region, (x_right, y2))
    canvas.paste(donors, (x_right, y2 + region.height + gap))
    _label(draw, "C", (0, y2 - label_gap))
    _label(draw, "D", (x_right, y2 - label_gap))
    _label(draw, "E", (x_right, y2 + region.height + gap - label_gap))

    canvas.paste(rarefaction, (0, y3))
    canvas.paste(upset, (rarefaction.width + gap, y3))
    _label(draw, "S2", (0, y3 - label_gap))
    _label(draw, "S3", (rarefaction.width + gap, y3 - label_gap))
    canvas.save(outpath)
    logger.info(f"saved {outpath}")


def _stacked_panel(top_path: Path, bottom_path: Path, outpath: Path, title: str) -> None:
    """Stack two panels at a shared width."""
    top = _resize_width(_load_image(top_path), PANEL_WIDTH)
    bottom = _resize_width(_load_image(bottom_path), PANEL_WIDTH)
    height = TITLE_PAD + top.height + GAP + bottom.height
    canvas = Image.new("RGB", (PANEL_WIDTH, height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    _title(draw, title, (0, 0))
    canvas.paste(top, (0, TITLE_PAD))
    canvas.paste(bottom, (0, TITLE_PAD + top.height + GAP))
    canvas.save(outpath)
    logger.info(f"saved {outpath}")


@app.command()
def main(
    figures_dir: Path = typer.Option(FIGURES_DIR, "--figures-dir", help="Directory containing generated figure PNGs"),
) -> None:
    """Create main, story, supplement, and all-in-one panel composites."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    main_panel = figures_dir / "main_panel.png"
    _main_panel(figures_dir, main_panel)

    story_panel = figures_dir / "story_panel.png"
    _story_panel(figures_dir, story_panel)

    supplement_panel = figures_dir / "supplement_panel.png"
    _supplement_panel(figures_dir, supplement_panel)

    _everything_panel(figures_dir, figures_dir / "everything_panel.png")


if __name__ == "__main__":
    app()
