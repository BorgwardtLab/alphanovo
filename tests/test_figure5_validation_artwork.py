from io import BytesIO

from lxml import etree

from experiments.metaproteomics_explorations import figure5_validation_artwork as artwork


def test_unscaled_svg_embedding_preserves_text_and_isolates_all_references():
    source = b"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
        width="72pt" height="36pt" viewBox="0 0 72 36">
        <defs><clipPath id="clip"><rect width="72" height="36"/></clipPath><path id="mark" d="M 0 0"/></defs>
        <g id="panel" clip-path="url(#clip)"><text id="label">Unicode peptide \xce\xb1</text>
        <use xlink:href="#mark"/></g></svg>"""
    destination = etree.Element("{" + artwork.SVG + "}svg")
    for prefix in ("first_", "second_"):
        artwork.add_svg(destination, BytesIO(source), 7, 11, prefix)
    assert len(destination) == 2
    for tile, prefix in zip(destination, ("first_", "second_"), strict=True):
        assert tile.attrib["width"] == "72.0"
        assert tile.attrib["height"] == "36.0"
        assert tile.attrib["viewBox"] == "0 0 72 36"
        assert tile.attrib["x"] == "7.00000000"
        assert tile.attrib["y"] == "11.00000000"
        assert tile.find(".//{" + artwork.SVG + "}text").text == "Unicode peptide \u03b1"
        assert tile.find(".//{" + artwork.SVG + "}g").attrib["clip-path"] == f"url(#{prefix}clip)"
        assert tile.find(".//{" + artwork.SVG + "}use").attrib["{" + artwork.XLINK + "}href"] == f"#{prefix}mark"
    identifiers = [node.attrib["id"] for node in destination.iter() if "id" in node.attrib]
    assert len(identifiers) == len(set(identifiers))
