"""Paths that inference resolves without a checkout of the repository."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from alphanovo.cli import inference
from alphanovo.utils import dotnet


@pytest.mark.parametrize(
    ("overrides", "dataset_type"),
    [([], "in_memory"), (["data=dais_metaptcm_v083_hf"], "streaming")],
)
def test_inference_config_composes_from_the_package(overrides: list[str], dataset_type: str) -> None:
    """The configs an installed package ships compose, reading input into memory unless a preset streams it."""
    with initialize_config_dir(version_base="1.3", config_dir=str(inference.CONFIG_DIR)):
        cfg = compose(config_name="inference", overrides=overrides)

    assert cfg.data.dataset_type == dataset_type


def test_dotnet_runtime_goes_into_the_checkout() -> None:
    """A source checkout keeps the downloaded runtime in .dotnet/ at its root."""
    checkout = Path(dotnet.__file__).resolve().parents[2]

    assert dotnet.default_install_dir() == checkout / ".dotnet"


@pytest.mark.parametrize("xdg_cache_home", [None, "xdg-cache"])
def test_dotnet_runtime_goes_into_the_user_cache_when_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, xdg_cache_home: str | None
) -> None:
    """An installed package keeps the runtime in the user's cache directory, not in the current directory."""
    site_packages = tmp_path / "site-packages"
    monkeypatch.setattr(dotnet, "__file__", str(site_packages / "alphanovo" / "utils" / "dotnet.py"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    if xdg_cache_home is None:
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
        expected = tmp_path / "home" / ".cache" / "alphanovo" / "dotnet"
    else:
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / xdg_cache_home))
        expected = tmp_path / xdg_cache_home / "alphanovo" / "dotnet"

    assert dotnet.default_install_dir() == expected
