import numpy as np
import pandas as pd
import pytest
from mokapot import Model
from mokapot.qvalues import tdc
from sklearn.svm import LinearSVC

from kaleidoscope import rescore
from kaleidoscope.rescore import (
    CANONICAL,
    LEARNED_MODEL,
    NONCANONICAL,
    Q_CUTOFFS,
    FeaturePolicy,
    FitSpec,
    InputRoots,
    annotation_subset,
    feature_weight_table,
    load_feature_table,
    rescore_table,
    run_rescoring,
    select_features,
    summarize,
)

# Percolator's own model wraps a grid search around the support vector machine and re-fits it ten
# times per fold, which costs about twenty seconds on a table this small. The tests are about the
# module's arithmetic and its refusals, not about hyperparameter selection, so they fit a plain
# linear SVM for two iterations. Every random choice is seeded, so a rerun reproduces the numbers.
SEED = 0


def fast_model(train_fdr: float = 0.05) -> Model:
    return Model(LinearSVC(dual=False, random_state=7), train_fdr=train_fdr, max_iter=2)


def fast_fit(train_fdr: float = 0.05, *, shared_model: bool = False) -> FitSpec:
    """A spec whose model is the cheap SVM, fitted at the same threshold the spec selects at."""
    return FitSpec(train_fdr=train_fdr, seed=SEED, model=fast_model(train_fdr), shared_model=shared_model)


def make_table(
    *,
    canonical_separation: tuple[float, float] = (2.5, 0.0),
    noncanonical_separation: tuple[float, float] = (0.0, 2.5),
    n_canonical: int = 500,
    n_noncanonical: int = 500,
    n_canonical_decoys: int = 200,
    n_noncanonical_decoys: int = 200,
    seed: int = SEED,
) -> pd.DataFrame:
    """Build a feature table with two annotation classes and two informative features.

    Each ``separation`` pair is the mean shift applied to ``feat_a`` and ``feat_b`` on that class's
    target rows, against unit-variance noise. Making the shifts differ between the classes is what
    lets a test see whether the two were fitted separately.
    """
    rng = np.random.default_rng(seed)
    frames = []
    classes = (
        (CANONICAL, "CDS", n_canonical, n_canonical_decoys, canonical_separation),
        (NONCANONICAL, "intronic", n_noncanonical, n_noncanonical_decoys, noncanonical_separation),
    )
    for offset, (tag, annotation, n_targets, n_decoys, (shift_a, shift_b)) in enumerate(classes):
        n_rows = n_targets + n_decoys
        target = np.repeat([True, False], [n_targets, n_decoys])
        frames.append(
            pd.DataFrame(
                {
                    "sample": "s1",
                    "spec_idx": np.arange(n_rows) + offset * 1_000_000,
                    "Sequence": [f"{tag[0].upper()}PEP{index}" for index in range(n_rows)],
                    "Decoy": np.where(target, "T", "D"),
                    "Annotation": annotation,
                    "competition_state": np.where(target, "target", "decoy"),
                    "feat_a": rng.normal(np.where(target, shift_a, 0.0), 1.0),
                    "feat_b": rng.normal(np.where(target, shift_b, 0.0), 1.0),
                    "feat_score": rng.normal(size=n_rows),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_annotation_subset_splits_cds_from_every_other_annotation():
    annotation = pd.Series(["CDS", "intronic", "antisense", None], dtype="string")

    subsets = annotation_subset(annotation)

    assert list(subsets[:3]) == [CANONICAL, NONCANONICAL, NONCANONICAL]
    assert pd.isna(subsets[3])


def test_a_perfectly_separating_feature_accepts_almost_every_target():
    """A feature that orders every target above every decoy leaves no decoy in the tail.

    Target-decoy competition then estimates the FDR of nearly the whole target set as far below
    1%, so nearly the whole target set is accepted. This is the upper end of what the route can do
    and it fixes the direction of the score: larger must mean more target-like.
    """
    table = make_table()
    perfect = np.where(table["Decoy"].eq("T"), 10.0, -10.0)
    table["feat_a"] = perfect + np.linspace(0.0, 0.1, len(table))

    rescoring = rescore_table(table, fit=fast_fit())

    for result in rescoring.subsets:
        assert result.ok
        assert result.accepted[0.01] >= 0.95 * result.n_targets
        assert result.accepted[0.05] >= result.accepted[0.01]


def test_pure_noise_accepts_almost_nothing():
    """With no signal there is nothing to accept, and the route must not pretend otherwise.

    Features drawn identically for targets and decoys put half the decoys above any threshold, so
    the estimated FDR never falls to the cutoff and the accepted set stays near empty. A route that
    accepted a large share here would have leaked its labels into the score.
    """
    table = make_table(canonical_separation=(0.0, 0.0), noncanonical_separation=(0.0, 0.0))

    rescoring = rescore_table(table, fit=fast_fit())

    for result in rescoring.subsets:
        assert result.accepted[0.05] < 0.05 * result.n_targets


def test_canonical_and_noncanonical_are_fitted_separately():
    """The same table must yield two different models, one per annotation class.

    ``feat_a`` separates only the canonical rows and ``feat_b`` only the noncanonical ones. One
    pooled fit could not put the largest weight on both, so a differing top feature is direct
    evidence that two fits happened.
    """
    rescoring = rescore_table(make_table(), fit=fast_fit())

    canonical = rescoring.subset(CANONICAL)
    noncanonical = rescoring.subset(NONCANONICAL)
    assert canonical.weights != noncanonical.weights
    assert max(canonical.weights, key=lambda name: abs(canonical.weights[name])) == "feat_a"
    assert max(noncanonical.weights, key=lambda name: abs(noncanonical.weights[name])) == "feat_b"
    assert canonical.weights["feat_a"] > canonical.weights["feat_score"]
    assert noncanonical.weights["feat_b"] > noncanonical.weights["feat_score"]


def test_every_scored_row_carries_the_q_value_of_its_own_subset():
    rescoring = rescore_table(make_table(), fit=fast_fit())

    scored = rescoring.psms
    assert len(scored) == 1400
    assert not scored.duplicated(["sample", "spec_idx"]).any()
    assert set(scored["subset"]) == {CANONICAL, NONCANONICAL}
    assert scored.loc[scored["Annotation"].eq("CDS"), "subset"].eq(CANONICAL).all()
    assert scored["rescore_q"].between(0.0, 1.0).all()


def test_unmapped_and_collision_rows_never_reach_the_model():
    """Only labelled, annotated rows can compete: the rest have no class or no label."""
    table = make_table()
    strays = table.head(4).copy()
    strays["spec_idx"] = [9_000_001, 9_000_002, 9_000_003, 9_000_004]
    strays["Annotation"] = [None, None, "CDS", "intronic"]
    strays["Decoy"] = [None, "T", None, None]
    strays["competition_state"] = ["unmapped", "unmapped", "target_decoy_collision", "target_decoy_collision"]

    rescoring = rescore_table(pd.concat([table, strays], ignore_index=True), fit=fast_fit())

    assert len(rescoring.psms) == len(table)
    assert not rescoring.psms["spec_idx"].isin(strays["spec_idx"]).any()


def test_a_subset_with_too_few_decoys_is_skipped_and_the_counts_are_named(caplog):
    """A model fitted on a handful of decoys is a model fitted on nothing.

    The subset is refused, both the count it had and the count it needed are logged, and the other
    subset is still fitted: one thin class must not cost the whole run.
    """
    table = make_table(n_noncanonical_decoys=20)

    rescoring = rescore_table(table, fit=fast_fit())

    noncanonical = rescoring.subset(NONCANONICAL)
    assert not noncanonical.ok
    assert noncanonical.reason == "fewer_than_100_decoys"
    assert noncanonical.n_decoys == 20
    assert noncanonical.weights == {}
    assert noncanonical.accepted == dict.fromkeys(Q_CUTOFFS, 0)
    assert noncanonical.psms.empty
    assert rescoring.subset(CANONICAL).ok
    assert "it has 500 targets and 20 decoys, and needs at least 100 and 100 to fit a model" in caplog.text


def test_a_subset_with_too_few_targets_is_skipped():
    rescoring = rescore_table(make_table(n_canonical=30), fit=fast_fit())

    canonical = rescoring.subset(CANONICAL)
    assert canonical.reason == "fewer_than_100_targets"
    assert canonical.n_targets == 30


def test_a_subset_mokapot_cannot_train_is_skipped_rather_than_crashing(monkeypatch):
    """mokapot raises when no target clears the training threshold; that is a refusal, not a bug."""

    def refuse(*_args, **_kwargs):
        raise RuntimeError("No PSMs accepted at train_fdr=0.05. Consider changing it to a higher value.")

    monkeypatch.setattr(rescore, "brew", refuse)

    rescoring = rescore_table(make_table(), fit=fast_fit())

    for result in rescoring.subsets:
        assert not result.ok
        assert result.reason.startswith("mokapot_could_not_train")
        assert "No PSMs accepted at train_fdr=0.05" in result.reason
    assert rescoring.psms.empty


def test_an_unexpected_mokapot_error_is_not_swallowed(monkeypatch):
    def explode(*_args, **_kwargs):
        raise RuntimeError("the sky fell")

    monkeypatch.setattr(rescore, "brew", explode)

    with pytest.raises(RuntimeError, match="the sky fell"):
        rescore_table(make_table(), fit=fast_fit())


def test_select_features_drops_a_mostly_missing_feature_and_keeps_a_mostly_present_one():
    table = make_table(n_canonical=50, n_canonical_decoys=50, n_noncanonical=50, n_noncanonical_decoys=50)
    table["feat_mostly_missing"] = np.where(np.arange(len(table)) < 20, 1.0, np.nan)
    table["feat_mostly_present"] = np.where(np.arange(len(table)) < 20, np.nan, table["feat_a"])
    table["feat_constant"] = 1.0

    usable, dropped = select_features(table, feature_policy=FeaturePolicy(max_missing=0.2))

    assert "feat_mostly_present" in usable
    assert dropped["feat_mostly_missing"] == "missing_in_90.0%_of_rows"
    assert dropped["feat_constant"] == "constant"


def test_rows_missing_a_kept_feature_are_dropped_and_counted():
    table = make_table()
    table.loc[:9, "feat_a"] = np.nan

    rescoring = rescore_table(table, fit=fast_fit())

    assert "feat_a" in rescoring.features
    assert rescoring.n_incomplete_rows == 10
    assert len(rescoring.psms) == len(table) - 10


def test_a_non_numeric_feature_column_is_an_error_not_a_dropped_feature():
    table = make_table(n_canonical=50, n_canonical_decoys=50, n_noncanonical=50, n_noncanonical_decoys=50)
    table["feat_text"] = "high"

    with pytest.raises(ValueError, match="feat_text"):
        select_features(table)


def test_summary_reports_both_cutoffs_for_both_subsets():
    rescoring = rescore_table(make_table(), fit=fast_fit())

    summary = summarize(rescoring)

    assert list(summary["subset"]) == [CANONICAL, NONCANONICAL]
    assert {"accepted_q_0.01", "accepted_q_0.05"} <= set(summary.columns)
    assert (summary["accepted_q_0.05"] >= summary["accepted_q_0.01"]).all()


def test_weight_table_orders_each_subset_by_absolute_weight():
    rescoring = rescore_table(make_table(), fit=fast_fit())

    weights = feature_weight_table(rescoring)

    for _, block in weights.groupby("subset", sort=False):
        assert list(block["abs_weight"]) == sorted(block["abs_weight"], reverse=True)
    assert set(weights["feature"]) == set(rescoring.features)


def test_a_thin_decoy_sample_caps_the_q_value_and_the_cap_is_published():
    """With few decoys the FDR estimate ``(decoys + 1) / targets`` cannot reach a loose cutoff.

    Every target then clears that cutoff whatever the score does, which is a statement about the
    decoy supply and not about the model. 4,000 targets against 120 decoys cap every q-value at
    0.030: above ``train_fdr=0.01`` so the fit still selects and is allowed, but below the 0.05
    cutoff, where the whole target set is therefore accepted. 500 targets against 200 decoys cap at
    0.402 and are unaffected. This is the shape of pooled MPNST canonical, ceiling 0.028.
    """
    thin = rescore_table(make_table(n_canonical=4000, n_canonical_decoys=120), fit=fast_fit(0.01))

    canonical = thin.subset(CANONICAL)
    assert canonical.ok
    assert canonical.q_ceiling == pytest.approx(121 / 4000)
    assert canonical.unconditional_cutoffs == (0.05,)
    assert canonical.accepted[0.05] == canonical.n_targets
    assert thin.subset(NONCANONICAL).unconditional_cutoffs == ()
    summary = summarize(thin).set_index("subset")
    assert summary.loc[CANONICAL, "unconditional_at"] == "0.05"
    assert summary.loc[NONCANONICAL, "unconditional_at"] == ""


def test_excluding_a_feature_withholds_it_and_says_who_withheld_it():
    rescoring = rescore_table(make_table(), fit=fast_fit(), feature_policy=FeaturePolicy(exclude=["feat_a"]))

    assert "feat_a" not in rescoring.features
    assert rescoring.dropped_features["feat_a"] == "excluded_by_caller"
    assert "feat_a" not in set(feature_weight_table(rescoring)["feature"])


def test_a_shared_model_gives_one_score_scale_but_still_two_fdr_estimates():
    """pXg fits one Percolator model and only then splits the FDR estimation.

    The two classes must therefore end up with identical weights, since there is one model, and
    with q-values computed against their own decoys, since there are two competitions. A
    noncanonical row whose q-value came from the canonical decoys is the Woo et al. failure.
    """
    table = make_table()

    shared = rescore_table(table, fit=fast_fit(shared_model=True))
    separate = rescore_table(table, fit=fast_fit())

    assert shared.shared_model
    assert not separate.shared_model
    assert shared.subset(CANONICAL).weights == shared.subset(NONCANONICAL).weights
    assert separate.subset(CANONICAL).weights != separate.subset(NONCANONICAL).weights
    assert len(shared.psms) == len(table)
    # One competition per class: a class's q-values must be reproducible from its own rows alone.
    for name in (CANONICAL, NONCANONICAL):
        rows = shared.psms.loc[shared.psms["subset"].eq(name)]
        expected = tdc(rows["rescore_score"].to_numpy(dtype=float), rows["Decoy"].eq("T").to_numpy())
        assert np.allclose(rows["rescore_q"].to_numpy(), expected)


def test_a_ceiling_at_or_below_train_fdr_refuses_the_fit_rather_than_inverting_it():
    """Percolator's threshold must select; when every target passes it, mokapot silently inverts.

    500 targets against 120 decoys cap every q-value at 0.242, so at ``train_fdr=0.25`` no target
    can fail, every target becomes a training positive, and mokapot's cross-fold rescaling divides
    by a negative number. The subset is refused instead, and the reason names both numbers.
    """
    table = make_table(n_canonical=500, n_canonical_decoys=120)

    rescoring = rescore_table(table, fit=fast_fit(0.25))

    canonical = rescoring.subset(CANONICAL)
    assert not canonical.ok
    assert canonical.reason == "q_ceiling_0.242_at_or_below_train_fdr_0.25"
    assert canonical.psms.empty
    assert rescoring.subset(NONCANONICAL).ok


def test_a_shared_fit_keeps_scoring_a_class_it_cannot_calibrate():
    """A thin class still gets the shared model's score, with no q-value rather than no row.

    A downstream estimator needs one score column covering every row. Dropping the class would
    leave it unscored; giving it a q-value it has no decoys to support would be a fabrication.
    """
    table = make_table(n_canonical_decoys=20)

    rescoring = rescore_table(table, fit=fast_fit(shared_model=True))

    canonical = rescoring.subset(CANONICAL)
    assert canonical.reason == "fewer_than_100_decoys"
    assert len(canonical.psms) == 520
    assert canonical.psms["rescore_score"].notna().all()
    assert canonical.psms["rescore_q"].isna().all()
    assert canonical.accepted == dict.fromkeys(Q_CUTOFFS, 0)
    assert len(rescoring.psms) == len(table)


def test_a_single_feature_fallback_is_named_rather_than_hidden():
    """When one feature already beats the learned model, mokapot ranks by it and drops the model.

    It does so by copying that feature's raw values into the score, negated when smaller was
    better, and only says so in a log line. The published weights then describe a model that did
    not rank the rows, so the fallback is detected by value and named in the summary.
    """
    identity = {"sample": ["s1", "s1", "s1"], "spec_idx": [1, 2, 3]}
    data = pd.DataFrame({**identity, "feat_a": [0.5, 1.5, 2.5], "feat_b": [-1.0, 4.0, 9.0]})
    features = ("feat_a", "feat_b")

    def scored_with(values):
        return pd.DataFrame({**identity, "rescore_score": values})

    assert rescore._scored_by(scored_with([-1.0, 4.0, 9.0]), data, features) == "feat_b"
    assert rescore._scored_by(scored_with([1.0, -4.0, -9.0]), data, features) == "feat_b"
    assert rescore._scored_by(scored_with([0.1, 0.2, 0.3]), data, features) == LEARNED_MODEL


def test_the_summary_says_what_ranked_each_subset():
    rescoring = rescore_table(make_table(), fit=fast_fit())

    legal = {LEARNED_MODEL, *rescoring.features}
    assert set(summarize(rescoring)["scored_by"]) <= legal


def _write_merge_inputs(tmp_path):
    features_root = tmp_path / "features"
    runs_root = tmp_path / "runs"
    spectral_path = features_root / "spectral" / "run_a.parquet"
    koina_path = features_root / "koina" / "run_a.parquet"
    psm_path = runs_root / "run_a" / "psm_results.parquet"
    spectral_path.parent.mkdir(parents=True)
    koina_path.parent.mkdir()
    psm_path.parent.mkdir(parents=True)

    carried = pd.DataFrame(
        {
            "sample": ["run_a", "run_a"],
            "spec_idx": [1, 2],
            "Sequence": ["PEPTIDE", "SEQUENCE"],
            "Decoy": ["T", "D"],
            "Annotation": ["CDS", "intronic"],
            "competition_state": ["target", "decoy"],
        }
    )
    carried.assign(feat_a=[1.0, -1.0]).to_parquet(spectral_path)
    carried.assign(feat_spectral_angle=[0.9, 0.1]).to_parquet(koina_path)
    carried.assign(Score=[0.8, 0.2]).to_parquet(psm_path)
    paths = {"spectral": spectral_path, "koina": koina_path, "psm_results": psm_path}
    return InputRoots(features_root, runs_root), paths


@pytest.mark.parametrize("producer", ["spectral", "koina"])
@pytest.mark.parametrize(
    ("column", "replacement"),
    [
        ("Sequence", "STALEPEPTIDE"),
        ("Decoy", "D"),
        ("Annotation", "intronic"),
        ("competition_state", "decoy"),
    ],
)
def test_stale_feature_carried_fields_are_rejected(tmp_path, producer, column, replacement):
    roots, paths = _write_merge_inputs(tmp_path)
    stale = pd.read_parquet(paths[producer])
    stale.loc[0, column] = replacement
    stale.to_parquet(paths[producer])

    with pytest.raises(ValueError, match=rf"{producer}/run_a\.parquet carried fields differ.*'{column}'"):
        load_feature_table(["run_a"], roots)


@pytest.mark.parametrize("producer", ["spectral", "koina"])
def test_feature_identity_drift_names_the_stale_file(tmp_path, producer):
    roots, paths = _write_merge_inputs(tmp_path)
    stale = pd.read_parquet(paths[producer])
    stale.loc[0, "spec_idx"] = 99
    stale.to_parquet(paths[producer])

    with pytest.raises(ValueError, match=rf"{producer}/run_a\.parquet identities differ.*1 missing and 1 extra"):
        load_feature_table(["run_a"], roots)


@pytest.mark.parametrize("producer", ["spectral", "koina", "psm_results"])
def test_duplicate_merge_identities_name_the_invalid_file(tmp_path, producer):
    roots, paths = _write_merge_inputs(tmp_path)
    duplicated = pd.read_parquet(paths[producer])
    duplicated = pd.concat([duplicated, duplicated.iloc[[0]]], ignore_index=True)
    duplicated.to_parquet(paths[producer])

    with pytest.raises(ValueError, match=rf"{paths[producer].name} has 2 rows with duplicate"):
        load_feature_table(["run_a"], roots)


def test_run_rescoring_reads_the_shared_feature_root_and_writes_three_files(tmp_path):
    """The end-to-end path: two producers' parquets plus the run's own Score, out to one directory.

    Only one of the two runs has Koina features, which is the real situation, so this also pins
    that a run without them is read rather than refused.
    """
    features_root = tmp_path / "features"
    runs_root = tmp_path / "runs"
    (features_root / "spectral").mkdir(parents=True)
    (features_root / "koina").mkdir()

    table = make_table()
    for index, name in enumerate(("run_a", "run_b")):
        part = table.copy()
        part["sample"] = name
        part["spec_idx"] = part["spec_idx"] + index * 10_000_000
        merge_columns = ["sample", "spec_idx", "Sequence", "Decoy", "Annotation", "competition_state"]
        part.drop(columns=["feat_score"]).to_parquet(features_root / "spectral" / f"{name}.parquet")
        (runs_root / name).mkdir(parents=True)
        scores = part[merge_columns].assign(Score=part["feat_score"])
        scores.to_parquet(runs_root / name / "psm_results.parquet")
        if name == "run_a":
            koina = part[merge_columns].assign(feat_spectral_angle=part["feat_b"])
            koina.to_parquet(features_root / "koina" / f"{name}.parquet")

    pooled = load_feature_table(["run_a", "run_b"], InputRoots(features_root, runs_root))
    assert "feat_score" in pooled.columns
    assert list(pooled.columns) == [
        *merge_columns,
        "feat_a",
        "feat_b",
        "feat_spectral_angle",
        "feat_score",
    ]
    # Present on one of two runs, so 50% missing: above MAX_MISSING_FRACTION, hence dropped as a
    # feature rather than costing half the rows.
    assert pooled["feat_spectral_angle"].isna().mean() == 0.5

    written = run_rescoring(
        ["run_a", "run_b"],
        tmp_path / "out",
        roots=InputRoots(features_root, runs_root),
        fit=fast_fit(),
    )

    summary = pd.read_csv(written / "rescore_summary.csv")
    weights = pd.read_csv(written / "rescore_weights.csv")
    scored = pd.read_parquet(written / "rescored_psms.parquet")
    assert list(summary["subset"]) == [CANONICAL, NONCANONICAL]
    assert "feat_spectral_angle" not in set(weights["feature"])
    assert len(scored) == 2 * len(table)
    assert set(scored["sample"]) == {"run_a", "run_b"}
