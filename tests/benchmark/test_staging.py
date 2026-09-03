from experiments.benchmark.staging import bench_root, metrics_path, normalize_species, prediction_dir


def test_normalize_species_strips_suffixes():
    assert normalize_species("Mus-musculus_predictions.mztab") == "mus_musculus"
    assert normalize_species("human_reverse_false.csv") == "human"
    assert normalize_species("yeast.mgf") == "yeast"
    assert normalize_species("homo_sapiens_default.csv") == "homo_sapiens"


def test_normalize_species_canonicalizes_hyphen_underscore():
    assert normalize_species("Chromera-Velia.mgf") == normalize_species("Chromera_Velia.hdf")
    assert normalize_species("Chromera-Velia.mgf") == "chromera_velia"


def test_normalize_species_embedded_dot():
    """H.-sapiens has a dot in the name; the bare stem must match the extensioned form.

    Blind os.path.splitext turns 'H.-sapiens' into ('H', '.-sapiens') -> 'h', which
    silently drops H. sapiens from coverage/scoring pairing on the nine-species cells.
    """
    assert normalize_species("H.-sapiens.mgf") == "h._sapiens"
    assert normalize_species("H.-sapiens.hdf") == "h._sapiens"
    assert normalize_species("H.-sapiens") == "h._sapiens"
    assert normalize_species("H.-sapiens.mgf") == normalize_species("H.-sapiens")


def test_paths_layout(tmp_path):
    root = bench_root("t1", base=tmp_path)
    assert root == tmp_path / "suite_t1"
    assert prediction_dir(root, "Casanovo", "nine_species") == root / "predictions/Casanovo/nine_species"
    assert metrics_path(root, "five_deleaked") == root / "metrics/five_deleaked.csv"
