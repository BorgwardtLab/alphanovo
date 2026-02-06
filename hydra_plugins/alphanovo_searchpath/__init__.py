"""Hydra search path plugin to include the experiments/ directory."""

from hydra.core.config_search_path import ConfigSearchPath
from hydra.plugins.search_path_plugin import SearchPathPlugin
from pyprojroot import here


class ExperimentsSearchPathPlugin(SearchPathPlugin):
    """Add the experiments/ directory to Hydra's config search path.

    This allows experiment configs (e.g. ``+h_params=hparams_bart_training``)
    to be discovered automatically without copying them into ``config/``.
    """

    provider = "alphanovo-experiments"

    def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
        search_path.append(
            provider=self.provider,
            path=f"file://{here() / 'experiments'}",
        )
