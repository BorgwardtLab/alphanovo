"""Contract for :func:`alphanovo.utils.figures.fonts.assert_manuscript_font`."""

from collections.abc import Callable
from pathlib import Path

import pytest
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties

from alphanovo.utils.figures import fonts


def _stub_findfont(paths: dict[str, str]) -> Callable[..., str]:
    """Build a fake ``findfont`` that maps each requested weight/style to a path."""

    def findfont(prop: FontProperties, fallback_to_default: bool = True) -> str:  # noqa: FBT001, FBT002
        if prop.get_weight() == "bold":
            return paths["bold"]
        if prop.get_style() == "italic":
            return paths["italic"]
        return paths["regular"]

    return findfont


def test_raises_when_arimo_is_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    def findfont(prop: FontProperties, fallback_to_default: bool = True) -> str:  # noqa: FBT001, FBT002
        raise ValueError("Failed to find font")

    monkeypatch.setattr(font_manager, "findfont", findfont)

    with pytest.raises(RuntimeError, match="not installed"):
        fonts.assert_manuscript_font()


def test_raises_when_bold_silently_falls_back_to_the_regular_face(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        font_manager,
        "findfont",
        _stub_findfont(
            {"regular": "/fonts/Arimo.ttf", "bold": "/fonts/Arimo.ttf", "italic": "/fonts/Arimo-Italic.ttf"}
        ),
    )

    with pytest.raises(RuntimeError, match="distinct face"):
        fonts.assert_manuscript_font()


def test_returns_the_regular_face_when_all_three_styles_are_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        font_manager,
        "findfont",
        _stub_findfont(
            {"regular": "/fonts/Arimo.ttf", "bold": "/fonts/Arimo-Bold.ttf", "italic": "/fonts/Arimo-Italic.ttf"}
        ),
    )

    assert fonts.assert_manuscript_font() == Path("/fonts/Arimo.ttf")
