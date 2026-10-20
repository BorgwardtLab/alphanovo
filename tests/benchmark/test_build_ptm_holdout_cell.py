"""Invariants of the per-modification cell builder.

These cover the failures that produce a *wrong number* rather than a crash: a slug that does not
survive the read path's normalization, an isobaric alias left unmerged, a cap that silently drops
one source project, and a modification encoding the MGF writer would quietly mangle.
"""

import json
import random
from pathlib import Path

import h5py
import pyarrow as pa
import pytest
from typer.testing import CliRunner

from alphanovo.tokenizers.tokenizers import Alphabet
from experiments.benchmark.build_ptm_holdout_cell import (
    MODIFICATION_TOKENS,
    SLUG_PATTERN,
    UNMEASURABLE_TOKENS,
    _materialize,
    _write_mgf,
    allocate_cap,
    app,
    canonical_token,
    parse_row_tokens,
    plan_strata,
    reindex_spectra,
    stratum_slug,
    stratum_tokens,
)
from experiments.benchmark.scoring_validation import annotation_masses
from experiments.benchmark.staging import normalize_species
from external_model_evals.external_model_helpers import prepare_ground_truth


@pytest.fixture(scope="module")
def alphabet_tokens() -> list[str]:
    """Every modification token the model alphabet declares, without its brackets."""
    return [name.strip("[]") for name in Alphabet().masses if name.startswith("[")]


@pytest.fixture
def holdout_table() -> pa.Table:
    """Five PSMs covering the cases stratification has to get right.

    Row 0 carries three modifications, so it must reach three strata. Row 1 uses the ``GlyGly@K``
    spelling of row 2's ``GG@K``. Row 3 is a lone N-terminal acetyl on a different project. Row 4
    carries only a deamidation, which is mass-identical to aspartate and so owns no stratum.
    """
    return pa.table(
        {
            "sequence": ["MCKPEPTIDEK", "AKPEPTIDER", "AKPEPTIDER", "SPEPTIDEK", "ANPEPTIDER"],
            "mods": [
                "Oxidation@M;Carbamidomethyl@C;Phospho@S",
                "GlyGly@K",
                "GG@K",
                "Acetyl@Protein_N-term",
                "Deamidated@N",
            ],
            "mod_sites": ["1;2;0", "2", "2", "0", "2"],
            "metadata_project_name": ["wang_2019", "akimov_2018", "akimov_2018", "muller_2020", "akimov_2018"],
            "charge": [2, 2, 3, 2, 2],
        }
    )


@pytest.fixture
def inference_spectrum() -> pa.Table:
    return pa.table(
        {
            "sequence": ["PEMPTIDE"],
            "mods": ["Oxidation@M"],
            "mod_sites": ["3"],
            "charge": [2],
            "charge_observed": [2],
            "precursor_mz": [500.0],
            "precursor_mz_observed": [500.25],
            "rt": [12.5],
            "mzs": [[100.0, 200.0]],
            "intensities": [[10.0, 20.0]],
        }
    )


def test_ptm_mgf_spectral_payload_is_invariant_to_reference_labels(
    tmp_path: Path, inference_spectrum: pa.Table
) -> None:
    reference = inference_spectrum.to_pylist()[0]
    relabelled = pa.Table.from_pylist(
        [{**reference, "sequence": "ANOTHER", "mods": "", "mod_sites": "", "precursor_mz": 900.0, "charge": 7}]
    )
    original_mgf, relabelled_mgf = tmp_path / "original.mgf", tmp_path / "relabelled.mgf"

    _write_mgf(inference_spectrum, original_mgf, "stratum")
    _write_mgf(relabelled, relabelled_mgf, "stratum")

    original_payload = [line for line in original_mgf.read_text().splitlines() if not line.startswith("SEQ=")]
    relabelled_payload = [line for line in relabelled_mgf.read_text().splitlines() if not line.startswith("SEQ=")]
    assert original_payload == relabelled_payload
    assert "PEPMASS=500.25" in original_payload
    assert "CHARGE=2+" in original_payload
    assert "RTINSECONDS=750.0" in original_payload


@pytest.mark.parametrize("observed_charge", [None, -1, 2.5, float("nan")])
def test_ptm_mgf_refuses_invalid_acquisition_charge(tmp_path: Path, inference_spectrum: pa.Table, observed_charge):
    column = inference_spectrum.schema.get_field_index("charge_observed")
    table = inference_spectrum.set_column(column, "charge_observed", pa.array([observed_charge]))
    output = tmp_path / "spectra.mgf"
    with pytest.raises(ValueError, match="charge_observed must be a nonnegative integer"):
        _write_mgf(table, output, "stratum")
    assert not output.exists()


def test_ptm_mgf_requires_acquisition_charge(tmp_path: Path, inference_spectrum: pa.Table):
    output = tmp_path / "spectra.mgf"
    with pytest.raises(ValueError, match="require charge_observed"):
        _write_mgf(inference_spectrum.drop(["charge_observed"]), output, "stratum")
    assert not output.exists()


def test_ptm_reference_retains_unknown_acquisition_charge(tmp_path: Path, inference_spectrum: pa.Table):
    table = inference_spectrum.set_column(
        inference_spectrum.schema.get_field_index("charge_observed"), "charge_observed", pa.array([0])
    )
    output = tmp_path / "reference.mgf"
    _write_mgf(table, output, "stratum")
    content = output.read_text()
    assert content.count("BEGIN IONS") == 1
    assert "CHARGE=0+\n" in content
    assert "SEQ=PEM[Oxidation@M]PTIDE" in content


@pytest.mark.parametrize("observed_mz", [None, float("nan"), float("inf"), 0.0, -1.0])
def test_ptm_mgf_rejects_invalid_observed_precursor(
    tmp_path: Path, inference_spectrum: pa.Table, observed_mz: float | None
) -> None:
    observed_column = inference_spectrum.schema.get_field_index("precursor_mz_observed")
    invalid = inference_spectrum.set_column(observed_column, "precursor_mz_observed", pa.array([observed_mz]))
    output = tmp_path / "spectra.mgf"

    with pytest.raises(ValueError, match="precursor_mz_observed must be finite and positive"):
        _write_mgf(invalid, output, "stratum")

    assert not output.exists()


def test_ptm_mgf_requires_observed_precursor(tmp_path: Path, inference_spectrum: pa.Table) -> None:
    output = tmp_path / "spectra.mgf"

    with pytest.raises(ValueError, match="require precursor_mz_observed"):
        _write_mgf(inference_spectrum.drop(["precursor_mz_observed"]), output, "stratum")

    assert not output.exists()


def test_default_build_preserves_small_strata_and_uses_acquisition_charge(tmp_path, inference_spectrum):
    reference = inference_spectrum.to_pylist()[0]
    rows = [
        {
            **reference,
            "spec_idx": index,
            "metadata_project_name": "project",
            "charge": 7,
            "mods": "Oxidation@M" if index < 3 else "Acetyl@Any_N-term",
            "mod_sites": "3" if index < 3 else "0",
        }
        for index in range(5)
    ]
    table = pa.Table.from_pylist(rows)
    source = tmp_path / "source"
    source.mkdir()
    with (source / "data-00000-of-00001.arrow").open("wb") as handle, pa.ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)
    output = tmp_path / "observed"

    result = CliRunner().invoke(app, ["build", str(source), str(output)])

    assert result.exit_code == 0, result.output
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["min_psms"] == 3
    assert metadata["strata_built"] == 1
    assert metadata["stratum_rows_emitted"] == 3
    assert {path.stem for path in (output / "mgf").glob("*.mgf")} == {"oxidation_m"}
    assert (output / "mgf" / "oxidation_m.mgf").read_text().count("CHARGE=2+\n") == 3
    with h5py.File(output / "hdf" / "oxidation_m.hdf", "r") as handle:
        assert handle["library/precursor_df/charge"][:].tolist() == [2, 2, 2]
        assert handle["library/precursor_df/charge_observed"][:].tolist() == [2, 2, 2]


@pytest.mark.parametrize(
    ("sequence", "modification", "site"),
    [
        ("AKPEPTIDE", "Crotonaldehyde@K", "2"),
        ("EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term", "1"),
        ("QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term", "1"),
        ("PPEPTIDE", "Pro->(1R,3S,5R)-2-Azabicyclo[3.1.0]hexane-3-carboxylic_acid@P", "1"),
        ("PPEPTIDE", "Pro->(1S,3S,5S)-2-Azabicyclo[3.1.0]hexane-3-carboxylic_acid@P", "1"),
    ],
)
def test_materialized_ptm_references_align_without_relabelling(
    tmp_path, inference_spectrum, sequence, modification, site
):
    source = inference_spectrum.to_pylist()[0]
    table = pa.Table.from_pylist(
        [
            {
                **source,
                "sequence": sequence,
                "mods": modification,
                "mod_sites": site,
                "metadata_project_name": "project",
            }
        ]
    )
    strata, display, references = plan_strata(table)

    manifest, totals = _materialize(references, strata, display, tmp_path, cap=1, min_psms=1, seed=42)

    assert len(manifest) == 1
    record = manifest[0]
    assert totals == {record["stratum"]: 1}
    prepared = prepare_ground_truth(str(tmp_path / record["mgf_path"]), target_hdf=tmp_path / record["hdf_path"])
    assert prepared.sequence == [sequence]
    assert prepared.mods == [modification]
    assert prepared.mod_sites == [site]
    assert prepared.retained_source_rows.tolist() == [0]
    assert prepared.charge.tolist() == [source["charge_observed"]]
    assert prepared.precursor_mz.tolist() == pytest.approx([source["precursor_mz_observed"]])


class TestStratumSlug:
    """A slug is the join key between the filesystem, the SLURM job id and `master_table.csv`."""

    def test_every_alphabet_token_yields_a_safe_slug(self, alphabet_tokens: list[str]) -> None:
        for token in alphabet_tokens:
            slug = stratum_slug(token)
            assert SLUG_PATTERN.match(slug), f"{token} -> {slug}"

    def test_every_slug_survives_the_read_path_normalization(self, alphabet_tokens: list[str]) -> None:
        # Fifteen read paths apply normalize_species; a slug it rewrites desyncs the on-disk name
        # from the name in every scored table.
        for token in alphabet_tokens:
            slug = stratum_slug(token)
            assert normalize_species(slug) == slug
            assert normalize_species(f"{slug}.mgf") == slug

    def test_canonical_tokens_do_not_collide(self, alphabet_tokens: list[str]) -> None:
        canonical = {canonical_token(token) for token in alphabet_tokens}
        slugs = [stratum_slug(token) for token in sorted(t for t in canonical if t is not None)]
        assert len(set(slugs)) == len(slugs)

    @pytest.mark.parametrize(
        ("token", "expected"),
        [
            ("Phospho@S", "phospho_s"),
            ("Gln->pyro-Glu@Q^Any_N-term", "gln_pyro_glu_q_any_n_term"),
            ("Dimethyl:2H(4)13C(2)@K", "dimethyl_2h_4_13c_2_k"),
            ("Pro->(2S,4R)-4-fluoroproline@P", "pro_2s_4r_4_fluoroproline_p"),
        ],
    )
    def test_known_tokens_slugify_stably(self, token: str, expected: str) -> None:
        assert stratum_slug(token) == expected


class TestIsobaricEquivalence:
    """Merges come from `Alphabet.mass_equivalences`, the same map the scorer decodes through."""

    def test_isobaric_tokens_resolve_to_the_alphabet_representative(self) -> None:
        assert canonical_token("GlyGly@K") == "GG@K"
        assert canonical_token("Acetyl@Protein_N-term") == "Acetyl@Any_N-term"
        assert canonical_token("Pro->(2S,4S)-4fluoroproline@P") == "Pro->(2S,4R)-4-fluoroproline@P"
        assert canonical_token("Crotonaldehyde@K") == "Butyryl@K"

    def test_unaliased_tokens_pass_through(self) -> None:
        assert canonical_token("Phospho@S") == "Phospho@S"

    def test_representatives_are_fixed_points(self) -> None:
        for token in MODIFICATION_TOKENS:
            resolved = canonical_token(token)
            if resolved is not None:
                assert canonical_token(resolved) == resolved, token

    def test_tokens_isobaric_with_a_bare_residue_own_no_stratum(self) -> None:
        # Deamidation of N is aspartate to within 1e-5 Da. A per-PTM recall for it would be a
        # recall for aspartate, so it cannot be a stratum for any model.
        assert canonical_token("Deamidated@N") is None
        assert canonical_token("Deamidated@Q") is None
        assert UNMEASURABLE_TOKENS["Deamidated@N"] == "D"
        assert UNMEASURABLE_TOKENS["Deamidated@Q"] == "E"

    def test_no_unmeasurable_token_resolves_to_a_modification(self) -> None:
        for representative in UNMEASURABLE_TOKENS.values():
            assert representative not in MODIFICATION_TOKENS

    def test_isobaric_rows_join_one_stratum(self, holdout_table: pa.Table) -> None:
        strata, display, references = plan_strata(holdout_table)
        assert stratum_slug("GlyGly@K") not in strata
        assert stratum_slug("Acetyl@Protein_N-term") not in strata
        gg_rows = {row for group in strata["gg_k"].values() for row in group}
        assert gg_rows == {1, 2}
        assert display["gg_k"] == "GG@K"
        assert references.column("mods").to_pylist()[1:4] == [
            "GlyGly@K",
            "GG@K",
            "Acetyl@Protein_N-term",
        ]

    def test_cross_residue_isobars_share_a_stratum_without_changing_reference_mass(self, tmp_path) -> None:
        references = pa.table(
            {
                "sequence": ["EPEPTIDE", "QPEPTIDE"],
                "mods": [
                    "Glu->pyro-Glu@E^Any_N-term",
                    "Gln->pyro-Glu@Q^Any_N-term",
                ],
                "mod_sites": ["1", "1"],
                "metadata_project_name": ["project_e", "project_q"],
                "charge": [2, 3],
                "charge_observed": [2, 3],
                "precursor_mz": [456.203272966621, 304.471274133288],
                "precursor_mz_observed": [456.22, 304.49],
                "rt": [0.0, 0.0],
                "mzs": [[100.0], [200.0]],
                "intensities": [[10.0], [20.0]],
            }
        )

        strata, display, planned = plan_strata(references)

        slug = "gln_pyro_glu_q_any_n_term"
        assert {row for group in strata[slug].values() for row in group} == {0, 1}
        assert display[slug] == "Gln->pyro-Glu@Q^Any_N-term"
        assert planned.column("mods").to_pylist() == references.column("mods").to_pylist()
        assert planned.column("mod_sites").to_pylist() == ["1", "1"]
        for row in planned.to_pylist():
            neutral_mass = sum(annotation_masses(row["sequence"], row["mods"], row["mod_sites"])) + 18.010565
            assert neutral_mass == pytest.approx(910.391993, abs=0.00001)
            assert neutral_mass / row["charge"] + 1.007276466621 == pytest.approx(row["precursor_mz"], abs=0.00001)

        mgf_path = tmp_path / "pyro.mgf"
        _write_mgf(planned, mgf_path, slug)
        spectra = mgf_path.read_text().split("END IONS")
        assert "PEPMASS=456.22\n" in spectra[0]
        assert "SEQ=E[Glu->pyro-Glu@E^Any_N-term]PEPTIDE\n" in spectra[0]
        assert "PEPMASS=304.49\n" in spectra[1]
        assert "SEQ=Q[Gln->pyro-Glu@Q^Any_N-term]PEPTIDE\n" in spectra[1]

    def test_a_deamidation_only_psm_reaches_no_stratum(self, holdout_table: pa.Table) -> None:
        strata, _, _ = plan_strata(holdout_table)
        assert stratum_slug("Deamidated@N") not in strata
        assert not any(4 in rows for groups in strata.values() for rows in groups.values())

    def test_stratum_tokens_drops_only_the_unmeasurable(self) -> None:
        pairs = parse_row_tokens("Oxidation@M;Deamidated@N", "1;3", "MPNPEPTIDE")
        assert stratum_tokens(pairs) == {"Oxidation@M"}


class TestStratification:
    """A multi-modification PSM belongs to every stratum it carries; strata deliberately overlap."""

    def test_multi_mod_psm_reaches_every_stratum(self, holdout_table: pa.Table) -> None:
        strata, _, _ = plan_strata(holdout_table)
        for slug in ("oxidation_m", "carbamidomethyl_c", "phospho_s"):
            assert {row for group in strata[slug].values() for row in group} == {0}

    def test_rows_are_grouped_by_project_and_charge(self, holdout_table: pa.Table) -> None:
        strata, _, _ = plan_strata(holdout_table)
        assert set(strata["gg_k"]) == {("akimov_2018", 2), ("akimov_2018", 3)}

    def test_reference_table_preserves_modification_and_site_order(self, holdout_table: pa.Table) -> None:
        _, _, references = plan_strata(holdout_table)
        assert references.column("mods").to_pylist() == holdout_table.column("mods").to_pylist()
        assert references.column("mod_sites").to_pylist() == holdout_table.column("mod_sites").to_pylist()


class TestRowValidation:
    """The MGF writer is fail-quiet, so the builder is where malformed encodings must stop."""

    def test_unknown_modification_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown modification"):
            parse_row_tokens("NotAMod@K", "2", "AKPEPTIDER")

    def test_two_modifications_on_one_site_raise(self) -> None:
        # `format_sequence_with_mods` keys its sites into a dict, so the second silently wins and
        # one real modification vanishes from the ground truth.
        with pytest.raises(ValueError, match="share site"):
            parse_row_tokens("Acetyl@K;Methyl@K", "2;2", "AKPEPTIDER")

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="sites"):
            parse_row_tokens("Acetyl@K;Methyl@K", "2", "AKPEPTIDER")

    def test_site_outside_the_sequence_raises(self) -> None:
        with pytest.raises(ValueError, match="outside"):
            parse_row_tokens("Acetyl@K", "99", "AKPEPTIDER")

    def test_unmodified_row_raises(self) -> None:
        with pytest.raises(ValueError, match="unmodified PSM"):
            parse_row_tokens("", "", "AKPEPTIDER")

    def test_round_trip_preserves_pairs(self) -> None:
        pairs = parse_row_tokens("Oxidation@M;GlyGly@K", "1;3", "MPKPEPTIDE")
        assert pairs == [("Oxidation@M", 1), ("GlyGly@K", 3)]


def _rng(seed: int) -> random.Random:
    """Seeded RNG for the cap draw; subsampling only, never cryptographic."""
    return random.Random(seed)  # noqa: S311


class TestAllocateCap:
    """The cap must keep a stratum's project/charge mix, and must be reproducible."""

    @pytest.fixture
    def groups(self) -> dict[tuple[str, int], list[int]]:
        return {("a", 2): list(range(800)), ("b", 2): list(range(800, 1000)), ("c", 3): [1000, 1001]}

    def test_under_cap_keeps_everything(self, groups: dict[tuple[str, int], list[int]]) -> None:
        drawn = allocate_cap(groups, 5000, _rng(0))
        assert len(drawn) == 1002
        assert drawn == sorted(drawn)

    def test_cap_is_respected_and_sorted(self, groups: dict[tuple[str, int], list[int]]) -> None:
        drawn = allocate_cap(groups, 100, _rng(0))
        assert len(drawn) == 100
        assert drawn == sorted(drawn)

    def test_draw_is_deterministic_for_one_seed(self, groups: dict[tuple[str, int], list[int]]) -> None:
        assert allocate_cap(groups, 100, _rng(7)) == allocate_cap(groups, 100, _rng(7))

    def test_draw_is_proportional_to_group_size(self, groups: dict[tuple[str, int], list[int]]) -> None:
        drawn = set(allocate_cap(groups, 100, _rng(0)))
        total = sum(len(rows) for rows in groups.values())
        for key, rows in groups.items():
            expected = len(rows) * 100 / total
            assert abs(len(drawn & set(rows)) - expected) <= 1, key

    def test_a_group_below_one_drawn_row_rounds_out(self, groups: dict[tuple[str, int], list[int]]) -> None:
        # 2 of 1002 rows at cap 100 is 0.2 of a row. Rounding it up would over-weight the smallest
        # study; the manifest reports diversity from the available rows instead. Pinned because it
        # is a deliberate estimator choice, not an accident.
        drawn = set(allocate_cap(groups, 100, _rng(0)))
        assert not drawn & set(groups[("c", 3)])

    def test_a_small_group_is_kept_when_the_cap_can_afford_it(self) -> None:
        groups = {("a", 2): list(range(90)), ("b", 3): [90, 91]}
        drawn = set(allocate_cap(groups, 46, _rng(0)))
        assert drawn & set(groups[("b", 3)]), "1.0 of a row must not round to zero"


class TestSpectrumReindexing:
    """`spec_idx` is the key the HDF path dedupes on; the MGF numbers rows independently."""

    @pytest.fixture
    def collided(self) -> pa.Table:
        # Two source raw files that each number their spectra from 0 -- the real shape of a
        # stratum, which draws from ~149 files.
        return pa.table(
            {
                "spec_idx": [0, 1, 0, 1],
                "_spec_idx": [0, 1, 0, 1],
                "metadata_raw_name": ["runA", "runA", "runB", "runB"],
                "sequence": ["PEPTIDEK", "PEPTIDER", "PEPTIDEK", "PEPTIDER"],
            }
        )

    def test_reindexing_preserves_spectra_and_assigns_dense_ids(self, collided: pa.Table) -> None:
        out = reindex_spectra(collided)
        assert out.column("spec_idx").to_pylist() == [0, 1, 2, 3]
        assert out.column("_spec_idx").to_pylist() == [0, 1, 2, 3]
        assert out.num_rows == collided.num_rows
        assert out.column("sequence").to_pylist() == collided.column("sequence").to_pylist()
        assert out.column("metadata_raw_name").to_pylist() == collided.column("metadata_raw_name").to_pylist()
