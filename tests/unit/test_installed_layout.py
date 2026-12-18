"""Paths that inference resolves without a checkout of the repository."""

import os
import sys
import warnings
from pathlib import Path
from unittest.mock import patch

import pytest
from hydra import compose, initialize_config_dir

from alphanovo.cli import inference
from alphanovo.utils import checkout, dotnet, resolvers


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


@pytest.mark.parametrize(
    ("pyproject", "layout"),
    [
        ('[project]\nname = "alphanovo"\n', "checkout"),
        ('[project]\nname = "host"\n', "installed"),
        ("[tool.ruff]\n", "installed"),
        (None, "installed"),
    ],
)
def test_checkout_is_recognized_by_its_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pyproject: str | None, layout: str
) -> None:
    """Only AlphaNovo's own pyproject.toml marks a checkout, not one of a project that pip installed it into."""
    if pyproject is not None:
        (tmp_path / "pyproject.toml").write_text(pyproject)
    monkeypatch.setattr(checkout, "__file__", str(tmp_path / "alphanovo" / "utils" / "checkout.py"))

    assert checkout.checkout_root() == (tmp_path if layout == "checkout" else None)


@pytest.mark.parametrize("layout", ["checkout", "installed"])
def test_experiments_join_the_search_path_only_in_a_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """An installed package has no experiments/, so its search path keeps only the packaged configs."""
    monkeypatch.setattr(resolvers, "checkout_root", lambda: tmp_path if layout == "checkout" else None)

    expected = [f"file://{tmp_path / 'experiments'}"] if layout == "checkout" else []
    assert resolvers.experiments_searchpath() == expected


def test_dotnet_runtime_goes_into_the_checkout() -> None:
    """A source checkout keeps the downloaded runtime in .dotnet/ at its root."""
    assert dotnet.default_install_dir() == Path(dotnet.__file__).resolve().parents[2] / ".dotnet"


@pytest.mark.parametrize(
    ("xdg_cache_home", "cache_parent"),
    [(None, "home/.cache"), ("{tmp}/xdg-cache", "xdg-cache"), (".cache", "home/.cache")],
)
def test_dotnet_runtime_goes_into_the_user_cache_when_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, xdg_cache_home: str | None, cache_parent: str
) -> None:
    """An installed package keeps the runtime in the user's cache directory; a relative XDG_CACHE_HOME is ignored."""
    monkeypatch.setattr(dotnet, "checkout_root", lambda: None)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    if xdg_cache_home is None:
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    else:
        monkeypatch.setenv("XDG_CACHE_HOME", xdg_cache_home.format(tmp=tmp_path))

    assert dotnet.default_install_dir() == tmp_path / cache_parent / "alphanovo" / "dotnet"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows keeps the built-in .NET Framework.")
@pytest.mark.parametrize(("machine", "architecture"), [("x86_64", "x64"), ("aarch64", "arm64")])
def test_dotnet_runtime_is_kept_per_processor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, machine: str, architecture: str
) -> None:
    """Nodes of different processors that share a home directory download and use a runtime each."""
    monkeypatch.setattr(dotnet.platform, "machine", lambda: machine)
    monkeypatch.setattr(dotnet, "default_install_dir", lambda: tmp_path)
    monkeypatch.setattr(dotnet, "find_dotnet_root", lambda: tmp_path / "no-system-dotnet")
    installed: list[Path] = []
    monkeypatch.setattr(dotnet, "install_dotnet_runtime", installed.append)

    with patch.dict(os.environ):
        os.environ.pop("DOTNET_ROOT", None)
        os.environ.pop(dotnet.DOTNET_RUNTIME_ENV, None)
        dotnet.ensure_dotnet_runtime()
        dotnet_root = os.environ["DOTNET_ROOT"]

    expected = tmp_path / f"{dotnet._SYSTEMS[sys.platform]}-{architecture}"
    assert installed == [expected]
    assert dotnet_root == str(expected)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows keeps the built-in .NET Framework.")
def test_dotnet_needs_no_home_directory_for_a_given_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A container without a home directory runs when DOTNET_ROOT names a runtime; only a download needs a cache."""
    (tmp_path / "shared" / "Microsoft.NETCore.App" / "8.0.0").mkdir(parents=True)

    def no_home() -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", no_home)
    with patch.dict(os.environ, {"DOTNET_ROOT": str(tmp_path)}):
        os.environ.pop("XDG_CACHE_HOME", None)
        os.environ.pop(dotnet.DOTNET_RUNTIME_ENV, None)
        dotnet.ensure_dotnet_runtime()
