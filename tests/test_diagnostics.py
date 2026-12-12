"""Miary lasu i diagnostyka drzew (hdrf.diagnostics): sila, korelacja, ambiguity."""

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error, r2_score

from hdrf import HDRFClassifier, HDRFRegressor
from hdrf.diagnostics import diagnostics_from_outputs, score, tree_diagnostics


def test_krogh_vedelsby_decomposition_regression():
    """Blad^2 lasu = sredni blad^2 drzewa - ambiguity (rozklad Krogha-Vedelsby'ego)."""
    rng = np.random.default_rng(0)
    y = rng.normal(size=300)
    outputs = [y + rng.normal(scale=s, size=300) for s in (0.5, 1.0, 1.5, 2.0)]
    d = diagnostics_from_outputs(outputs, y, classification=False)
    forest_mse = np.mean((y - np.mean(outputs, axis=0)) ** 2)
    tree_mse = np.mean([np.mean((y - o) ** 2) for o in outputs])
    assert forest_mse == pytest.approx(tree_mse - d["ambiguity"])
    assert d["amb_share"] == pytest.approx(d["ambiguity"] / tree_mse)
    assert d["tree_score"] == pytest.approx(np.mean([np.sqrt(np.mean((y - o) ** 2)) for o in outputs]))


def test_identical_trees_full_correlation_no_ambiguity():
    y = np.arange(20.0)
    pred = y + np.sin(y)
    d = diagnostics_from_outputs([pred, pred.copy(), pred.copy()], y, classification=False)
    assert d["tree_corr"] == pytest.approx(1.0)
    assert d["ambiguity"] == pytest.approx(0.0, abs=1e-12)
    assert d["amb_share"] == pytest.approx(0.0, abs=1e-12)


def test_independent_errors_near_zero_correlation():
    rng = np.random.default_rng(1)
    y = np.zeros(20000)
    d = diagnostics_from_outputs([rng.normal(size=20000) for _ in range(5)], y, classification=False)
    assert abs(d["tree_corr"]) < 0.03


def test_classification_uses_true_class_probability():
    target = np.array([0, 1, 2, 1])
    a = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.5, 0.4, 0.1]])  # 3/4 trafien
    b = np.array([[0.2, 0.5, 0.3], [0.3, 0.4, 0.3], [0.5, 0.1, 0.4], [0.1, 0.6, 0.3]])  # 2/4 trafien
    d = diagnostics_from_outputs([a, b], target, classification=True)
    err_a, err_b = 1 - np.array([0.7, 0.8, 0.6, 0.4]), 1 - np.array([0.2, 0.4, 0.4, 0.6])
    assert d["tree_score"] == pytest.approx((0.75 + 0.5) / 2)
    assert d["tree_corr"] == pytest.approx(np.corrcoef(err_a, err_b)[0, 1])
    assert d["ambiguity"] == pytest.approx(np.mean(((err_a - err_b) / 2) ** 2))
    tree_mse = np.mean(np.concatenate([err_a, err_b]) ** 2)
    assert d["amb_share"] == pytest.approx(d["ambiguity"] / tree_mse)


def test_score_matches_sklearn_metrics():
    X, y = make_classification(n_samples=240, n_features=6, random_state=0)
    clf = HDRFClassifier(12, random_state=0).fit(X[:180], y[:180])
    s = score(clf, "classification", X[180:], y[180:])
    assert s["accuracy"] == accuracy_score(y[180:], clf.predict(X[180:]))
    assert s["log_loss"] == pytest.approx(log_loss(y[180:], clf.predict_proba(X[180:])))

    X, y = make_regression(n_samples=240, n_features=6, noise=4, random_state=0)
    reg = HDRFRegressor(12, random_state=0).fit(X[:180], y[:180])
    s = score(reg, "regression", X[180:], y[180:])
    pred = reg.predict(X[180:])
    assert s["rmse"] == pytest.approx(np.sqrt(mean_squared_error(y[180:], pred)))
    assert s["r2"] == pytest.approx(r2_score(y[180:], pred))


@pytest.mark.parametrize("make_model", [
    lambda: HDRFClassifier(10, random_state=3),
    lambda: RandomForestClassifier(10, random_state=3),  # te same diagnostyki dla RF domyslnego
])
def test_tree_diagnostics_from_fitted_model(make_model):
    X, y = make_classification(n_samples=300, n_features=8, n_classes=3, n_informative=4, random_state=2)
    y = np.array(["a", "b", "c"])[y]  # etykiety tekstowe
    model = make_model().fit(X[:200], y[:200])
    d = tree_diagnostics(model, X[200:], y[200:], classification=True)
    accuracies = [np.mean(model.classes_[t.predict(X[200:].astype(np.float32)).astype(int)] == y[200:])
                  for t in model.estimators_]
    assert d["tree_score"] == pytest.approx(np.mean(accuracies))
    assert -1 <= d["tree_corr"] <= 1
    assert 0 <= d["amb_share"] <= 1


def test_tree_diagnostics_regression_matches_outputs():
    X, y = make_regression(n_samples=200, n_features=5, noise=3, random_state=4)
    model = HDRFRegressor(8, random_state=1).fit(X[:150], y[:150])
    d = tree_diagnostics(model, X[150:], y[150:], classification=False)
    outputs = [t.predict(X[150:].astype(np.float32)) for t in model.estimators_]
    assert d == pytest.approx(diagnostics_from_outputs(outputs, y[150:], classification=False))
    forest_mse = mean_squared_error(y[150:], model.predict(X[150:]))
    tree_mse = np.mean([np.mean((y[150:] - o) ** 2) for o in outputs])
    assert forest_mse == pytest.approx(tree_mse - d["ambiguity"])
