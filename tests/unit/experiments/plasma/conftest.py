import pytest

from experiments.plasma.provenance import framework_matching as framework


@pytest.fixture
def overlap_config(tmp_path):
    def configure(*, min_total, min_per_side):
        return framework.OverlapConfig(
            tmp_path / "hits.tsv",
            tmp_path / "evidence.tsv",
            tmp_path / "airr.tsv",
            tmp_path / "output",
            min_total,
            min_per_side,
            workers=1,
        )

    return configure
