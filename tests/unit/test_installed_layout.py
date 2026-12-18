"""Paths that inference resolves without a checkout of the repository."""

import os
import sys
import warnings
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra._internal.config_search_path_impl import ConfigSearchPathImpl

from alphanovo.cli import inference
from alphanovo.utils import dotnet
from hydra_plugins.alphanovo_experiments import experiments_searchpath


@pytest.mark.parametrize(
    ("overrides", "dataset_type"),
    [([], "in_memory"), (["data=dais_metaptcm_v083_hf"], "streaming")],
)
def test_inference_config_composes_from_the_package(overrides: list[str], dataset_type: str) -> None:
    """The configs an installed package ships compose, reading input into memory unless a preset streams it."""
    with initialize_config_dir(version_base="1.3", config_dir=str(inference.CONFIG_DIR)):
        cfg = compose(config_name="inference", overrides=overrides)

    assert cfg.data.dataset_type == dataset_type


def test_experiment_configs_compose_from_any_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A checkout finds experiments/ by absolute path, so another working directory composes without warnings."""
    monkeypatch.chdir(tmp_path)
    with initialize_config_dir(version_base="1.3", config_dir=str(inference.CONFIG_DIR)), warnings.catch_warnings():
        warnings.simplefilter("error")
        cfg = compose(config_name="inference", overrides=["+plasma=inference"])

    assert cfg.model.n_beams == 10


@pytest.mark.parametrize("layout", ["checkout", "installed"])
def test_experiments_join_the_search_path_only_in_a_checkout(tmp_path: Path, layout: str) -> None:
    """An installed package has no experiments/, so its search path keeps only the packaged configs."""
    (tmp_path / "experiments").mkdir()
    if layout == "checkout":
        (tmp_path / "pyproject.toml").touch()
    search_path = ConfigSearchPathImpl()
    plugin = experiments_searchpath.ExperimentsSearchPathPlugin()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(experiments_searchpath, "CHECKOUT_ROOT", tmp_path)
        plugin.manipulate_search_path(search_path)

    expected = [f"file://{tmp_path / 'experiments'}"] if layout == "checkout" else []
    assert [element.path for element in search_path.get_path()] == expected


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


@pytest.mark.skipif(sys.platform == "win32", reason="Windows keeps the built-in .NET Framework.")
@pytest.mark.parametrize(("machine", "architecture"), [("x86_64", "x64"), ("aarch64", "arm64")])
def test_dotnet_runtime_is_kept_per_processor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, machine: str, architecture: str
) -> None:
    """Nodes of different processors that share a home directory download and use a runtime each."""
    monkeypatch.setattr(dotnet.platform, "machine", lambda: machine)
    monkeypatch.setattr(dotnet, "DOTNET_INSTALL_DIR", tmp_path)
    monkeypatch.setattr(dotnet, "find_dotnet_root", lambda: tmp_path / "no-system-dotnet")
    monkeypatch.delenv("DOTNET_ROOT", raising=False)
    monkeypatch.delenv(dotnet.DOTNET_RUNTIME_ENV, raising=False)
    installed: list[Path] = []
    monkeypatch.setattr(dotnet, "install_dotnet_runtime", installed.append)

    dotnet.ensure_dotnet_runtime()

    expected = tmp_path / f"{dotnet._SYSTEMS[sys.platform]}-{architecture}"
    assert installed == [expected]
    assert os.environ["DOTNET_ROOT"] == str(expected)
