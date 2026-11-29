"""HLA preparation retains curated PSM labels and original input membership."""

import numpy as np
import pandas as pd
import pytest
import yaml
from alphabase.spectral_library.flat import SpecLibFlat

from experiments.benchmark.prepare_hla import prepare
from experiments.immunopeptidomics.shared.input_evidence import cohort_labels


@pytest.fixture(params=[False, True], ids=["selected-run", "broader-reference"])
def hla_inputs(request, tmp_path):
    source = tmp_path / "run.hdf"
    library = SpecLibFlat()
    library._precursor_df = pd.DataFrame(
        {
            "spec_idx": [11, 17],
            "source_file": "run.mzML",
            "sequence": "",
            "mods": "",
            "mod_sites": "",
            "charge": 2,
            "precursor_mz_observed": 500.0,
            "rt": [1.0, 2.0],
            "flat_frag_start_idx": [0, 2],
            "flat_frag_stop_idx": [2, 4],
        }
    )
    library._fragment_df = pd.DataFrame({"mz": [100.0, 200.0, 300.0, 400.0], "intensity": [1.0, 2.0, 3.0, 4.0]})
    library._protein_df = pd.DataFrame()
    library.save_hdf(str(source))
    labels = pd.DataFrame(
        {
            "rawbase": "run",
            "scan": [11, 17, 17],
            "sequence": ["MPEP", "PEPTIDE", "PEPTIDQ"],
            "mods": ["Oxidation@M", "", ""],
            "mod_sites": ["1", "", ""],
            "sample": "patient",
            "hla": "A*02:01",
        }
    )
    heldout = labels.iloc[[2]]
    if request.param:
        other = labels.iloc[[0]].assign(rawbase="unselected", scan=999)
        labels = pd.concat([labels, other], ignore_index=True)
        heldout = pd.concat([heldout, other], ignore_index=True)
    labels.to_parquet(tmp_path / "labels.parquet")
    heldout.to_parquet(tmp_path / "heldout.parquet")
    config = {
        "references": "labels.parquet",
        "references_deleaked": "heldout.parquet",
        "reference_run_column": "rawbase",
        "reference_id_column": "scan",
        "input_id_column": "spec_idx",
        "dataset": "hla1_pxd6939",
        "species": "human",
        "rt_unit": "minutes",
        "output_dir": "prepared",
        "inputs": [{"path": "run.hdf", "run": "run", "name": "run"}],
    }
    path = tmp_path / "prepare.yaml"
    path.write_text(yaml.safe_dump(config))
    return path, source, tmp_path / "prepared"


def test_hla_labels_and_distinct_psms_survive_preparation(hla_inputs):
    config, source, output = hla_inputs
    original = source.read_bytes()
    summary = prepare(config)
    assert summary == {"psms": 3, "spectra": 2}
    references = pd.read_parquet(output / "references.parquet")
    assert references.sequence.tolist() == ["MPEP", "PEPTIDE", "PEPTIDQ"]
    assert references.input_entry_id.tolist() == ["0", "1", "2"]
    assert references.source_input_entry_id.tolist() == ["11", "17", "17"]
    assert references.source_input_position.tolist() == [0, 1, 1]
    assert references.mods.tolist() == ["Oxidation@M", "", ""]
    assert references["sample"].tolist() == ["patient"] * 3
    assert references.hla.tolist() == ["A*02:01"] * 3
    heldout = cohort_labels(output / "references_deleaked.parquet", output / "cohort.json")
    assert heldout.input_entry_id.tolist() == ["2"]
    assert heldout.sequence.tolist() == ["PEPTIDQ"]
    library = SpecLibFlat()
    library.load_hdf(str(output / "hla1_pxd6939/human/run.hdf"))
    np.testing.assert_array_equal(library.fragment_df.mz, [100.0, 200.0, 300.0, 400.0, 300.0, 400.0])
    assert (output / "hla1_pxd6939/human/run.mgf").is_file()
    assert source.read_bytes() == original
