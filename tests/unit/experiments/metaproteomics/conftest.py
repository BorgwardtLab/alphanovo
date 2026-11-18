"""Figure 5 configuration and a synthetic 48-acquisition cohort."""

from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from experiments.metaproteomics_explorations import metaproteome_inputs as inputs


@pytest.fixture(scope="module")
def metaproteome_config() -> dict:
    config = OmegaConf.load(Path(inputs.__file__).with_name("metaproteome.yaml"))
    return OmegaConf.to_container(OmegaConf.masked_copy(config, ["folds", "selection", "discovery"]), resolve=True)


@pytest.fixture
def cohort_path(tmp_path: Path) -> Path:
    cohort = [
        {"sample": f"{group}_{number}", "group": group, "injection": str(number) if group == "Technical" else ""}
        for group, count in (("Technical", 12), ("Workflow", 15), ("Intra", 11), ("Inter", 10))
        for number in range(1, count + 1)
    ]
    for row in cohort:
        for kind, suffix in (("prediction_csv", "csv"), ("mzml", "mzML")):
            path = tmp_path / f"{row['sample']}.{suffix}"
            path.write_text("input\n")
            row[kind] = str(path)
    path = tmp_path / "cohort.csv"
    pd.DataFrame(cohort).to_csv(path, index=False)
    return path


@pytest.fixture
def search_names(cohort_path: Path, metaproteome_config: dict) -> dict[bool, list[str]]:
    populations = inputs.search_populations(inputs.read_cohort(cohort_path), metaproteome_config["folds"])
    return {
        expanded: [row["name"] for row in inputs.select_searches(populations, expanded=expanded)]
        for expanded in (False, True)
    }
