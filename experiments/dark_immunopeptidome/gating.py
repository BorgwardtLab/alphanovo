"""Fit the supplied gating artwork to manuscript typography without changing its plots."""

from pathlib import Path

import pymupdf
from matplotlib.font_manager import findfont
from pypdf import PdfReader, PdfWriter
from pypdf.generic import NameObject

from alphanovo.utils.figures.defaults import plot_settings


def _remove_label_outlines(source: Path, output: Path, text_boxes: list[pymupdf.Rect]) -> None:  # noqa: C901
    """Remove duplicated Illustrator glyph strokes, retaining all other paint operations."""
    text_boxes = [pymupdf.Rect(r.x0 - 0.1, r.y0 - 0.1, r.x1 + 0.1, r.y1 + 0.1) for r in text_boxes]
    reader = PdfReader(source)
    page = reader.pages[0]
    stream = page.get_contents()
    matrix = pymupdf.Matrix(1, 0, 0, 1, 0, 0)
    stack, points, operations = [], [], []
    removed = 0
    for operands, operator in stream.operations:
        output_operator = operator
        if operator == b"q":
            stack.append(pymupdf.Matrix(matrix))
        elif operator == b"Q":
            matrix = stack.pop()
        elif operator == b"cm":
            matrix = pymupdf.Matrix(*map(float, operands)) * matrix
        elif operator in (b"m", b"l", b"c", b"v", b"y"):
            values = list(map(float, operands))
            points.extend(pymupdf.Point(values[i], values[i + 1]) * matrix for i in range(0, len(values), 2))
        elif operator == b"re":
            x, y, w, h = map(float, operands)
            points.extend(pymupdf.Point(a, b) * matrix for a, b in ((x, y), (x + w, y), (x, y + h), (x + w, y + h)))
        elif operator in (b"S", b"s", b"f", b"f*", b"B", b"B*", b"b", b"b*", b"n"):
            if points and operator in (b"S", b"s"):
                box = pymupdf.Rect(
                    min(p.x for p in points),
                    min(p.y for p in points),
                    max(p.x for p in points),
                    max(p.y for p in points),
                )
                if any(text_box.contains(box) for text_box in text_boxes):
                    output_operator = b"n"
                    removed += 1
            points = []
        operations.append((operands, output_operator))
    if not removed:
        raise ValueError("No duplicated label outlines found in the supplied artwork")
    stream.operations = operations
    page[NameObject("/Contents")] = stream
    writer = PdfWriter()
    writer.add_page(page)
    writer.remove_text()
    writer.write(output)


def prepare_gating(source: Path, output_dir: Path) -> Path:  # noqa: PLR0915
    """Retain supplied vector/raster plots and replace only the surrounding text.

    Parameters
    ----------
    source : pathlib.Path
        PDF-compatible Illustrator artwork from the collaborator.
    output_dir : pathlib.Path
        Destination for the styled PDF and image proof.

    Returns
    -------
    pathlib.Path
        Styled, editable PDF path.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    original = pymupdf.open(source)
    document = pymupdf.open()
    width = plot_settings.preset_sizes["double"] / 25.4 * 72
    scale = width / original[0].rect.width
    page = document.new_page(width=width, height=original[0].rect.height * scale)
    page.show_pdf_page(page.rect, original, 0)
    texts = [
        {**span, "dir": line["dir"]}
        for block in page.get_text("dict")["blocks"]
        if "lines" in block
        for line in block["lines"]
        for span in line["spans"]
    ]
    native_boxes = [
        pymupdf.Rect(span["bbox"]) * ~original[0].transformation_matrix
        for block in original[0].get_text("dict")["blocks"]
        if "lines" in block
        for line in block["lines"]
        for span in line["spans"]
    ]
    without_text = output_dir / "gating_without_text.pdf"
    _remove_label_outlines(source, without_text, native_boxes)
    bare = pymupdf.open(without_text)
    document.close()
    document = pymupdf.open()
    page = document.new_page(width=width, height=original[0].rect.height * scale)
    page.show_pdf_page(page.rect, bare, 0)
    regular = findfont("Arimo", fallback_to_default=False)
    bold = findfont("Arimo:weight=bold", fallback_to_default=False)
    page.insert_font(fontname="Arimo", fontfile=regular)
    page.insert_font(fontname="ArimoBold", fontfile=bold)
    fonts = {"Arimo": pymupdf.Font(fontfile=regular), "ArimoBold": pymupdf.Font(fontfile=bold)}
    consumed = set()
    superscripts = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
    for i, span in enumerate(texts):
        if i in consumed:
            continue
        value = span["text"]
        box = pymupdf.Rect(span["bbox"])
        if value.endswith("10"):
            nearby = [
                (j, t)
                for j, t in enumerate(texts)
                if j != i
                and t["text"].isdigit()
                and t["size"] < span["size"]
                and abs(t["bbox"][0] - box.x1) < 2
                and abs(t["origin"][1] - span["origin"][1]) < 5
            ]
            if len(nearby) == 1:
                j, exponent = nearby[0]
                value += exponent["text"].translate(superscripts)
                consumed.add(j)
                box |= pymupdf.Rect(exponent["bbox"])
        if value == "GFP":
            value = "GFP-FITC"
        panel = value in ("a", "b", "c")
        axis = value in ("GFP-FITC", "Anti-β2M-APC", "FSC-A", "FSC-H", "SSC-A", "Count")
        size = plot_settings.font_sizes["large" if panel else "medium" if axis else "small"]
        fontname = "ArimoBold" if panel else "Arimo"
        font = fonts[fontname]
        advance = font.text_length(value, fontsize=size)
        vertical = span["dir"][1] < -0.5
        centre = (box.tl + box.br) / 2
        if panel:
            point = (box.x0, max(size + 1, span["origin"][1]))
        elif vertical:
            point = (centre.x + size * 0.35, centre.y + advance / 2)
        else:
            point = (centre.x - advance / 2, centre.y + size * 0.35)
        page.insert_text(point, value, fontsize=size, fontname=fontname, rotate=90 if vertical else 0)
    output = output_dir / "gating.pdf"
    document.subset_fonts()
    document.save(output, garbage=4, deflate=True)
    page.get_pixmap(dpi=300).save(output_dir / "gating.png")
    document.close()
    bare.close()
    original.close()
    return output
