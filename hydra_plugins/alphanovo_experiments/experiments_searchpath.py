"""Add the experiment configs of an AlphaNovo checkout to Hydra's config search path."""

from pathlib import Path

from hydra.core.config_search_path import ConfigSearchPath
from hydra.plugins.search_path_plugin import SearchPathPlugin

# hydra_plugins/ sits at the root of a checkout, next to pyproject.toml and experiments/. An installed package has
# neither, so its entry points compose from the packaged configs alone.
CHECKOUT_ROOT = Path(__file__).resolve().parents[2]


class ExperimentsSearchPathPlugin(SearchPathPlugin):
    """Make the experiment configs of a checkout, such as ``+plasma=inference``, selectable from any directory.

    Hydra appends plugin paths after the primary config directory, so a group in ``config/`` takes precedence over
    one of the same name in ``experiments/``.
    """

    def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
        experiments_dir = CHECKOUT_ROOT / "experiments"
        if (CHECKOUT_ROOT / "pyproject.toml").is_file() and experiments_dir.is_dir():
            search_path.append(provider="alphanovo-experiments", path=f"file://{experiments_dir}")
