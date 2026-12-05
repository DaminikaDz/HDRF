"""Krzywa zbieznosci (hdrf.evaluation)."""

import dataclasses
import tracemalloc

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.exceptions import NotFittedError
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error, r2_score

import hdrf
from hdrf import HDRFClassifier, HDRFRegressor
from hdrf.evaluation import ConvergenceCurve, convergence_curve, default_ks
from hdrf.metrics import METRICS, evaluate, score_predictions

K_GRID_E1 = (1, 2, 5, 10, 20, 30, 40)


@pytest.fixture(scope="module")
def klasyfikacja():
    """Model uczony bez klasy 'delta'; labels zbioru maja 4 klasy (jak w E1)."""
    X, y = make_classification(n_samples=500, n_features=8, n_informative=5, n_classes=4,
                               random_state=0)
    y = np.array(["alfa", "beta", "delta", "gamma"])[y]
    trening = np.arange(500) < 250
    bez_delty = trening & (y != "delta")
    model = HDRFClassifier(n_estimators=40, random_state=1).fit(X[bez_delty], y[bez_delty])
    test = ~trening & (y != "delta")
    return model, X[test], y[test], np.unique(y)


@pytest.fixture(scope="module")
def regresja():
    X, y = make_regression(n_samples=400, n_features=6, noise=10.0, random_state=4)
    model = HDRFRegressor(n_estimators=40, random_state=5).fit(X[:200], y[:200])
    return model, X[200:], y[200:]


def _krzywa_e1(model, X, y, labels, grid):
    """Odtworzenie e1.tree_outputs + e1.curve (repozytorium pracy, tag thesis-e1)."""
    X = np.asarray(X, dtype=np.float32)
    trees = model.estimators_
    if labels is None:
        outputs = [t.predict(X) for t in trees]
    else:
        to_labels = np.searchsorted(labels, model.classes_)
        outputs = []
        for t in trees:
            out = np.zeros((len(X), len(labels)))
            out[:, to_labels[t.classes_.astype(int)]] = t.predict_proba(X)
            outputs.append(out)
    rows, total = [], np.zeros_like(outputs[0])
    for i, out in enumerate(outputs, start=1):
        total += out
        if i not in grid:
            continue
        pred = total / i
        if labels is None:
            rows.append({"rmse": float(np.sqrt(mean_squared_error(y, pred))),
                         "r2": r2_score(y, pred)})
        else:
            onehot = np.searchsorted(labels, y)[:, None] == np.arange(len(labels))
            rows.append({"log_loss": log_loss(y, pred, labels=labels),
                         "brier": float(np.mean(np.sum((pred - onehot) ** 2, axis=1))),
                         "accuracy": accuracy_score(y, labels[pred.argmax(axis=1)])})
    return rows


# --- zgodnosc z E1 i predict ------------------------------------------------------------


def test_classification_curve_matches_e1_bitwise(klasyfikacja):
    model, X, y, labels = klasyfikacja
    krzywa = convergence_curve(model, X, y, ks=K_GRID_E1, labels=labels)
    e1 = _krzywa_e1(model, X, y, labels, K_GRID_E1)
    assert krzywa.metrics == ("log_loss", "brier", "accuracy")
    for i, wiersz in enumerate(e1):
        assert {m: krzywa.values[m][i] for m in krzywa.metrics} == wiersz


def test_regression_curve_matches_e1_bitwise(regresja):
    model, X, y = regresja
    krzywa = convergence_curve(model, X, y, ks=K_GRID_E1)
    e1 = _krzywa_e1(model, X, y, None, K_GRID_E1)
    assert krzywa.metrics == ("rmse", "r2")
    for i, wiersz in enumerate(e1):
        assert {m: krzywa.values[m][i] for m in krzywa.metrics} == wiersz


def test_points_equal_predict_with_n_trees(klasyfikacja, regresja):
    model, X, y, _ = klasyfikacja
    metryki = ["log_loss", "brier", "accuracy", "roc_auc"]
    krzywa = convergence_curve(model, X, y, metryki, ks="all")
    for i, k in enumerate(krzywa.ks):
        oczekiwane = score_predictions(y, y_proba=model.predict_proba(X, n_trees=int(k)),
                                       metrics=metryki)
        assert {m: krzywa.values[m][i] for m in metryki} == oczekiwane
        assert krzywa.values["accuracy"][i] == accuracy_score(y, model.predict(X, n_trees=int(k)))
    model, X, y = regresja
    krzywa = convergence_curve(model, X, y, ["rmse", "mae", "r2"], ks=[3, 17, 40])
    for i, k in enumerate(krzywa.ks):
        assert {m: krzywa.values[m][i] for m in krzywa.metrics} == score_predictions(
            y, y_pred=model.predict(X, n_trees=int(k)), metrics=["rmse", "mae", "r2"])


def test_last_point_equals_evaluate(klasyfikacja, regresja):
    model, X, y, labels = klasyfikacja
    krzywa = convergence_curve(model, X, y, labels=labels)
    assert krzywa.ks[-1] == model.n_estimators
    assert {m: krzywa.values[m][-1] for m in krzywa.metrics} == evaluate(model, X, y,
                                                                          labels=labels)
    model, X, y = regresja
    krzywa = convergence_curve(model, X, y)
    assert {m: krzywa.values[m][-1] for m in krzywa.metrics} == evaluate(model, X, y)


@pytest.mark.parametrize("klasa", [RandomForestClassifier, ExtraTreesClassifier,
                                   RandomForestRegressor, ExtraTreesRegressor])
def test_sklearn_forests_last_point_equals_evaluate(klasyfikacja, regresja, klasa):
    if klasa in (RandomForestClassifier, ExtraTreesClassifier):
        _, X, y, _ = klasyfikacja
    else:
        _, X, y = regresja
    model = klasa(n_estimators=12, random_state=0, n_jobs=1).fit(X, y)
    krzywa = convergence_curve(model, X, y)
    assert {m: krzywa.values[m][-1] for m in krzywa.metrics} == evaluate(model, X, y)
    assert list(krzywa.ks) == [1, 2, 5, 10, 12]


def test_independent_of_n_jobs(klasyfikacja):
    model, X, y, labels = klasyfikacja
    a = convergence_curve(model, X, y, labels=labels, ks="all", n_jobs=1)
    b = convergence_curve(model, X, y, labels=labels, ks="all", n_jobs=3)
    for m in a.metrics:
        assert np.array_equal(a.values[m], b.values[m])


# --- siatka i wybor drzew ---------------------------------------------------------------


def test_default_ks():
    assert list(default_ks(700)) == [1, 2, 5, 10, 20, 50, 100, 200, 500, 700]
    assert list(default_ks(1000)) == [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    assert list(default_ks(1)) == [1]
    assert list(default_ks(30)) == [1, 2, 5, 10, 20, 30]


def test_ks_variants_and_errors(regresja):
    model, X, y = regresja
    assert list(convergence_curve(model, X, y, ks="all").ks) == list(range(1, 41))
    assert list(convergence_curve(model, X, y, ks=[20, 3, 20, 7]).ks) == [3, 7, 20]
    assert list(convergence_curve(model, X, y, ks=40).ks) == [40]
    for zle in (0, 41, [], [1.0, 2.0], True, "log", [[1, 2]], np.array([True, False])):
        with pytest.raises(ValueError, match="ks"):
            convergence_curve(model, X, y, ks=zle)


def test_tree_selection(klasyfikacja):
    model, X, y, _ = klasyfikacja
    perm = np.random.default_rng(0).permutation(model.n_estimators)
    krzywa = convergence_curve(model, X, y, "log_loss", ks=[1, 5, 40], trees=perm)
    for i, k in enumerate((1, 5, 40)):
        las = np.mean([model.estimators_[j].predict_proba(X.astype(np.float32))
                       for j in perm[:k]], axis=0)
        assert krzywa.values["log_loss"][i] == pytest.approx(log_loss(y, las), rel=1e-12)
    pierwsze = convergence_curve(model, X, y, "log_loss", trees=10)
    assert pierwsze.n_selected == 10 and pierwsze.n_trees == 40
    assert list(pierwsze.ks) == [1, 2, 5, 10]
    with pytest.raises(ValueError, match="ks"):
        convergence_curve(model, X, y, ks=[20], trees=10)


def test_memory_is_one_accumulator(klasyfikacja):
    model, X, y, labels = klasyfikacja
    X_duze = np.tile(X, (40, 1))
    y_duze = np.tile(y, 40)
    n, c = X_duze.shape[0], len(labels)
    convergence_curve(model, X_duze[:50], y_duze[:50], ks=[1, 2], labels=labels, n_jobs=1)
    tracemalloc.start()
    convergence_curve(model, X_duze, y_duze, ks="all", labels=labels, n_jobs=1)
    _, szczyt = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    wszystkie_k = 40 * n * c * 8
    assert szczyt < wszystkie_k / 4


# --- wynik i pozostale ------------------------------------------------------------------


def test_result_object(klasyfikacja):
    model, X, y, labels = klasyfikacja
    krzywa = convergence_curve(model, X, y, labels=labels)
    assert isinstance(krzywa, ConvergenceCurve)
    assert dict(krzywa.greater_is_better) == {"log_loss": False, "brier": False, "accuracy": True}
    tabela = krzywa.to_frame()
    assert list(tabela.columns) == ["k", "log_loss", "brier", "accuracy"]
    assert tabela["k"].tolist() == krzywa.ks.tolist()
    slownik = krzywa.to_dict()
    assert slownik["ks"] == krzywa.ks.tolist() and slownik["task"] == "classification"
    assert slownik["values"]["brier"] == krzywa.values["brier"].tolist()
    with pytest.raises(ValueError, match="read-only"):
        krzywa.values["brier"][0] = 0.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        krzywa.task = "regression"


def test_dict_of_models_weights_and_custom_metric(klasyfikacja):
    model, X, y, labels = klasyfikacja
    rf = RandomForestClassifier(n_estimators=15, random_state=0).fit(X, y)
    krzywe = convergence_curve({"hdrf": model, "rf": rf}, X, y, labels=labels, ks=[1, 5])
    assert list(krzywe) == ["hdrf", "rf"]
    assert krzywe["rf"].n_trees == 15
    sw = np.linspace(0.2, 2.0, len(y))
    wazona = convergence_curve(model, X, y, ["brier"], ks=[3], sample_weight=sw)
    assert wazona.values["brier"][0] == score_predictions(
        y, y_proba=model.predict_proba(X, n_trees=3), metrics="brier", sample_weight=sw)["brier"]
    pewnosc = dataclasses.replace(METRICS["accuracy"], name="sr_pewnosc", input="proba",
                                  func=lambda y_, p, *, labels, sample_weight: p.max(1).mean())
    krzywa = convergence_curve(model, X, y, [pewnosc], ks=[2])
    assert krzywa.values["sr_pewnosc"][0] == model.predict_proba(X, n_trees=2).max(1).mean()
    with pytest.raises(ValueError, match="pusty"):
        convergence_curve({}, X, y)


def test_errors(klasyfikacja, regresja):
    model, X, y, labels = klasyfikacja
    with pytest.raises(ValueError, match="Scorery sklearn"):
        convergence_curve(model, X, y, ["f1_macro"])
    with pytest.raises(ValueError, match="dotyczy zadania regression"):
        convergence_curve(model, X, y, ["rmse"])
    with pytest.raises(ValueError, match="Powtorzone"):
        convergence_curve(model, X, y, ["brier", "brier"])
    with pytest.raises(ValueError, match="pusta"):
        convergence_curve(model, X, y, [])
    with pytest.raises(ValueError, match="nie zawiera klas modelu"):
        convergence_curve(model, X, y, labels=["alfa", "beta"])
    with pytest.raises(ValueError, match="spoza labels"):
        y2 = y.copy()
        y2[0] = "omega"
        convergence_curve(model, X, y2, labels=labels)
    with pytest.raises(ValueError, match="obserwacji"):
        convergence_curve(model, X, y[:-1])
    with pytest.raises(TypeError, match="DecisionTree"):
        gb = GradientBoostingClassifier(n_estimators=3).fit(X, y)
        convergence_curve(gb, X, y)
    with pytest.raises(NotFittedError):
        convergence_curve(HDRFClassifier(), X, y)
    reg, Xr, yr = regresja
    with pytest.raises(ValueError, match="tylko klasyfikacji"):
        convergence_curve(reg, Xr, yr, labels=[0, 1])


def test_evaluation_module_is_exported():
    assert hdrf.evaluation.convergence_curve is convergence_curve
    assert "evaluation" in hdrf.__all__
