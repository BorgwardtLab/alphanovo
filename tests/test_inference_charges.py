"""Unknown precursor charges remain missing in files and are skipped at inference."""

import numpy as np
import pytest
from alphabase.spectral_library.flat import SpecLibFlat

from alphanovo.model.datamodule import DeNovoDataModule
from alphanovo.utils.converters.mgf_to_speclib import MGFParser
from scripts.preprocessing.convert_hdf_arrow import arrow_to_hdf, hdf_to_arrow


@pytest.fixture(params=["in_memory", "streaming"])
def charge_datamodule(tmp_path, alphabet, request):
    def create(charges, stage):
        source = tmp_path / "charges.mgf"
        source.write_text(
            "".join(
                f"BEGIN IONS\nTITLE=Index={17 + 6 * index}\nPEPMASS=500.0\n"
                + (f"CHARGE={charge}+\n" if charge is not None else "")
                + f"RTINSECONDS={10 * (index + 1)}\nSEQ=PEPTIDE\n"
                + f"{100 + index}.0 10.0\n{200 + index}.0 20.0\nEND IONS\n"
                for index, charge in enumerate(charges)
            )
        )
        assert MGFParser.process_single_file(source, tmp_path) == len(charges)
        hdf = source.with_suffix(".hdf")
        source_paths = [source, hdf]
        path = hdf
        if request.param == "streaming":
            arrow = tmp_path / "arrow"
            hdf_to_arrow(hdf, arrow)
            path = arrow / "validation"
            source_paths.extend(path.glob("*.arrow"))
            restored = tmp_path / "restored.hdf"
            arrow_to_hdf(path, restored)
            library = SpecLibFlat()
            library.load_hdf(str(restored))
            np.testing.assert_equal(library.precursor_df["charge"].to_numpy(), np.asarray(charges, dtype=float))
            assert library.precursor_df["sequence"].tolist() == ["PEPTIDE"] * len(charges)
        path_key = {"fit": "train_paths", "validate": "valid_paths", "test": "test_paths", "predict": "test_paths"}
        datamodule = DeNovoDataModule(
            **{path_key[stage]: str(path)},
            dataset_type=request.param,
            sort_by_precursor_mass=request.param == "in_memory",
            alphabet=alphabet,
            n_workers=0,
            is_preprocessed=True,
            precursor_match_mode="ppm",
            hf_shuffle_buffer_size=10,
            shuffle_train=False,
            include_rt=True,
            train_batch_size=1,
            eval_batch_size=1,
        )
        return datamodule, hdf, source_paths

    return create


@pytest.mark.parametrize("stage", ["test", "predict"])
@pytest.mark.parametrize(
    ("charges", "identities_expected", "charges_expected", "rt_expected"),
    [
        ([2, None, 3, 0], [17, 29], [2, 3], [0.25, 0.75]),
        ([None, None, None, None], [], [], []),
        ([0, 0, 0, 0], [], [], []),
    ],
    ids=["mixed", "all-missing", "all-zero"],
)
def test_inference_skips_unavailable_charges_preserving_inputs(
    charge_datamodule, caplog, stage, charges, identities_expected, charges_expected, rt_expected
):
    datamodule, hdf, source_paths = charge_datamodule(charges, stage)
    source_bytes = {path: path.read_bytes() for path in source_paths}
    library = SpecLibFlat()
    library.load_hdf(str(hdf))
    np.testing.assert_equal(library.precursor_df["charge"].to_numpy(), np.asarray(charges, dtype=float))
    assert library.precursor_df["spec_idx"].tolist() == [17, 23, 29, 35]
    datamodule.setup(stage)
    loader = datamodule.predict_dataloader() if stage == "predict" else datamodule.test_dataloader()
    batches = list(loader)
    assert len(batches) == len(identities_expected)
    assert [batch["precursors"][0, 1].item() for batch in batches] == charges_expected
    assert [batch["precursors"][0, 3].item() for batch in batches] == rt_expected
    positions = np.asarray([batch["spec_idx"].item() for batch in batches], dtype=np.int64)
    if datamodule.dataset_type == "in_memory":
        identity = datamodule.test_dataset.spectrum_identity(positions)
        assert identity["spec_idx"].tolist() == identities_expected
        assert identity["source_file"].tolist() == ["charges.mgf"] * len(identities_expected)
    else:
        assert positions.tolist() == identities_expected
    if batches:
        assert [batch["spectra"][0, :, 0].tolist() for batch in batches] == [[100.0, 200.0], [102.0, 202.0]]
    assert {path: path.read_bytes() for path in source_paths} == source_bytes
    assert (
        f"Skipped {len(charges) - len(identities_expected)}/4 spectra with missing or zero precursor charge"
        in caplog.text
    )


@pytest.mark.parametrize("stage", ["fit", "validate"])
@pytest.mark.parametrize("charge", [None, 0], ids=["missing", "zero"])
def test_training_and_validation_reject_unavailable_charges(charge_datamodule, stage, charge):
    datamodule, _, _ = charge_datamodule([2, charge], stage)
    datamodule.setup(stage)
    loader = datamodule.train_dataloader() if stage == "fit" else datamodule.val_dataloader()
    with pytest.raises(ValueError, match="Precursor charge must be finite and positive"):
        list(loader)
