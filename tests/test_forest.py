import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import cross_val_score

from hdrf import HDRFClassifier, HDRFRegressor, HYPERPARAMETERS, SamplingConfig


def test_classifier_probability_shapes_and_prefix():
    X, y = make_classification(n_samples=180, n_features=10, random_state=1)
    model = HDRFClassifier(n_estimators=20, random_state=42).fit(X, y)
    assert len(model.estimators_) == 20
    assert len(model.tree_params_) == 20
    assert model.predict_proba(X[:5]).shape == (5, 2)
    np.testing.assert_allclose(model.predict_proba(X[:5]).sum(axis=1), 1)
    np.testing.assert_allclose(model.predict_proba(X[:5], n_trees=7).sum(axis=1), 1)
    assert np.isin(model.predict(X[:5]), model.classes_).all()


def test_reproducibility():
    X, y = make_classification(n_samples=160, n_features=6, random_state=2)
    m1 = HDRFClassifier(n_estimators=15, random_state=123).fit(X, y)
    m2 = HDRFClassifier(n_estimators=15, random_state=123).fit(X, y)
    assert m1.tree_params_ == m2.tree_params_
    assert m1.bootstrap_info_ == m2.bootstrap_info_
    np.testing.assert_array_equal(m1.predict_proba(X), m2.predict_proba(X))


def test_no_randomized_params_means_identical_tree_configs():
    X, y = make_classification(n_samples=160, n_features=6, random_state=2)
    model = HDRFClassifier(n_estimators=8, randomize=(), random_state=5).fit(X, y)
    assert all(params == model.tree_params_[0] for params in model.tree_params_)


def test_one_randomized_param_only():
    X, y = make_classification(n_samples=150, n_features=6, random_state=1)
    # Domyslnie BR = 1 (stale), wiec dla testu losowania BR podajemy zakres jawnie.
    model = HDRFClassifier(n_estimators=30, randomize=("max_samples",), random_state=8,
                           sampling_config=SamplingConfig(bootstrap_bounds=(0.7, 1.0))).fit(X, y)
    for parameter in ("mode", "max_depth", "min_samples_leaf", "criterion", "max_features"):
        assert len({str(p[parameter]) for p in model.tree_params_}) == 1
    assert len({p["max_samples"] for p in model.tree_params_}) > 1


def test_missing_bootstrap_class_probabilities():
    X = np.arange(100, dtype=float).reshape(-1, 1)
    y = np.array(["common"] * 99 + ["rare"])
    model = HDRFClassifier(n_estimators=25, random_state=8).fit(X, y)
    probabilities = model.predict_proba(X[:3])
    assert probabilities.shape == (3, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    # Bootstrap przez wagi: kazde drzewo zna wszystkie klasy; klasa spoza
    # bootstrapu ma w tym drzewie prawdopodobienstwo 0.
    assert all(len(tree.classes_) == 2 for tree in model.estimators_)


def test_regression_and_sklearn_clone():
    X, y = make_regression(n_samples=130, n_features=7, noise=5, random_state=1)
    model = HDRFRegressor(n_estimators=15, random_state=3)
    assert clone(model).get_params() == model.get_params()
    model.fit(X, y)
    assert model.predict(X[:4]).shape == (4,)
    assert model.predict(X[:4], n_trees=5).shape == (4,)
    assert np.isfinite(model.predict(X)).all()


def test_cross_val_score():
    X, y = make_classification(n_samples=130, n_features=6, random_state=3)
    model = HDRFClassifier(n_estimators=10, random_state=42)
    scores = cross_val_score(model, X, y, cv=3)
    assert len(scores) == 3
    assert np.isfinite(scores).all()


def test_errors():
    X, y = make_classification(n_samples=100, n_features=5, random_state=2)
    with pytest.raises(ValueError):
        HDRFClassifier(n_estimators=0).fit(X, y)
    with pytest.raises(ValueError):
        HDRFClassifier(randomize=("nonexistent",)).fit(X, y)
    model = HDRFClassifier(n_estimators=5, random_state=1).fit(X, y)
    with pytest.raises(ValueError):
        model.predict(X, n_trees=6)


def test_random_state_instance_like_sklearn():
    """RandomState: fit losuje jedno ziarno (jak sklearn); seed_entropy_ odtwarza las."""
    X, y = make_classification(n_samples=150, n_features=6, random_state=3)
    expected = np.random.RandomState(7).randint(np.iinfo(np.int32).max)
    m_rs = HDRFClassifier(n_estimators=12, random_state=np.random.RandomState(7)).fit(X, y)
    assert m_rs.seed_entropy_ == expected
    m_int = HDRFClassifier(n_estimators=12, random_state=int(m_rs.seed_entropy_)).fit(X, y)
    assert m_rs.tree_params_ == m_int.tree_params_
    assert m_rs.bootstrap_info_ == m_int.bootstrap_info_
    assert m_rs.tree_seeds_ == m_int.tree_seeds_
    np.testing.assert_array_equal(m_rs.predict_proba(X), m_int.predict_proba(X))

    # Ten sam obiekt: kolejne fit zuzywaja jego stan, wiec daja rozne lasy.
    rs = np.random.RandomState(7)
    model = HDRFClassifier(n_estimators=12, random_state=rs)
    first = model.fit(X, y).seed_entropy_
    second = model.fit(X, y).seed_entropy_
    assert first == expected and second != first
    # clone kopiuje stan RandomState (deepcopy w sklearn.base.clone).
    rs = np.random.RandomState(11)
    original = HDRFRegressor(n_estimators=5, random_state=rs)
    copy = clone(original)
    Xr, yr = make_regression(n_samples=120, n_features=5, random_state=0)
    assert original.fit(Xr, yr).seed_entropy_ == copy.fit(Xr, yr).seed_entropy_


def test_random_state_int_and_none_unchanged():
    X, y = make_classification(n_samples=120, n_features=5, random_state=4)
    m = HDRFClassifier(n_estimators=6, random_state=123).fit(X, y)
    assert m.seed_entropy_ == 123
    m64 = HDRFClassifier(n_estimators=6, random_state=np.int64(123)).fit(X, y)
    assert m64.tree_params_ == m.tree_params_ and m64.tree_seeds_ == m.tree_seeds_
    free = HDRFClassifier(n_estimators=6).fit(X, y)
    again = HDRFClassifier(n_estimators=6, random_state=free.seed_entropy_).fit(X, y)
    assert free.tree_params_ == again.tree_params_ and free.tree_seeds_ == again.tree_seeds_


@pytest.mark.parametrize("bad", [-1, 1.5, True, "1", np.random.default_rng(0)])
def test_random_state_errors(bad):
    X, y = make_classification(n_samples=60, n_features=4, random_state=0)
    with pytest.raises(ValueError, match="random_state"):
        HDRFClassifier(n_estimators=3, random_state=bad).fit(X, y)
