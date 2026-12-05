"""Metryki jakosci (hdrf.metrics): definicje z E1, zgodnosc ze sklearn, straty jednostkowe."""

import dataclasses

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss, get_scorer, log_loss,
    mean_absolute_error, mean_squared_error, r2_score, roc_auc_score,
)

import hdrf
from hdrf import HDRFClassifier, HDRFRegressor
from hdrf.metrics import (
    DEFAULT_METRICS, METRICS, Metric, evaluate, get_metric, list_metrics, sample_losses,
    score_predictions,
)

NAZWY = np.array(["alfa", "beta", "gamma", "delta"])


@pytest.fixture(scope="module")
def klasyfikacja():
    """Model uczony na 3 klasach, labels zbioru maja 4 (jak w E1, gdy klasy brak w foldzie)."""
    X, y = make_classification(n_samples=500, n_features=8, n_informative=5, n_classes=4,
                               random_state=0)
    y = NAZWY[y]
    bez_delty = y != "delta"
    X, y = X[bez_delty], y[bez_delty]
    model = HDRFClassifier(n_estimators=25, random_state=1).fit(X[:250], y[:250])
    return model, X[250:], y[250:], np.unique(NAZWY)


@pytest.fixture(scope="module")
def binarna():
    X, y = make_classification(n_samples=400, n_features=6, random_state=2)
    y = np.array(["nie", "tak"])[y]
    model = HDRFClassifier(n_estimators=20, random_state=3).fit(X[:200], y[:200])
    return model, X[200:], y[200:]


@pytest.fixture(scope="module")
def regresja():
    X, y = make_regression(n_samples=400, n_features=6, noise=10.0, random_state=4)
    model = HDRFRegressor(n_estimators=20, random_state=5).fit(X[:200], y[:200])
    return model, X[200:], y[200:]


def _rozszerz(proba, classes, labels):
    out = np.zeros((proba.shape[0], len(labels)))
    out[:, np.searchsorted(labels, classes)] = proba
    return out


def _proba_z_zerami(rng, n=300, klasy=3):
    proba = rng.dirichlet(np.ones(klasy), size=n)
    proba[rng.random(n) < 0.2] = np.eye(klasy)[rng.integers(0, klasy, size=1)]
    y = rng.integers(0, klasy, size=n)
    return y, proba


# --- zgodnosc z E1 ----------------------------------------------------------------------


def test_classification_matches_e1_formulas_bitwise(klasyfikacja):
    model, X, y, labels = klasyfikacja
    pred = _rozszerz(model.predict_proba(X), model.classes_, labels)
    onehot = np.searchsorted(labels, y)[:, None] == np.arange(len(labels))
    e1 = {"log_loss": log_loss(y, pred, labels=labels),
          "brier": float(np.mean(np.sum((pred - onehot) ** 2, axis=1))),
          "accuracy": accuracy_score(y, labels[pred.argmax(axis=1)])}

    assert evaluate(model, X, y, labels=labels) == e1
    assert score_predictions(y, y_proba=pred, labels=labels) == e1
    assert list(e1) == list(DEFAULT_METRICS["classification"])


def test_regression_matches_e1_formulas_bitwise(regresja):
    model, X, y = regresja
    pred = model.predict(X)
    e1 = {"rmse": float(np.sqrt(mean_squared_error(y, pred))), "r2": r2_score(y, pred)}
    assert evaluate(model, X, y) == e1
    assert score_predictions(y, y_pred=pred) == e1


# --- zgodnosc ze sklearn ----------------------------------------------------------------


@pytest.mark.parametrize("wagi", [False, True])
def test_classification_metrics_match_sklearn(klasyfikacja, wagi):
    model, X, y, _ = klasyfikacja
    proba = model.predict_proba(X)
    labels = model.classes_
    sw = np.random.default_rng(0).uniform(0.1, 2, len(y)) if wagi else None
    wynik = score_predictions(y, y_proba=proba, metrics=list_metrics("classification"),
                              sample_weight=sw)
    etykiety = model.predict(X)
    assert wynik["log_loss"] == log_loss(y, proba, labels=labels, sample_weight=sw)
    assert wynik["accuracy"] == accuracy_score(y, etykiety, sample_weight=sw)
    assert wynik["balanced_accuracy"] == balanced_accuracy_score(y, etykiety, sample_weight=sw)
    assert wynik["roc_auc"] == roc_auc_score(y, proba, multi_class="ovr", average="macro",
                                             labels=labels, sample_weight=sw)
    onehot = (y[:, None] == labels).astype(float)
    straty = ((proba - onehot) ** 2).sum(axis=1)
    assert wynik["brier"] == pytest.approx(np.average(straty, weights=sw), rel=1e-14)


def test_binary_metrics_match_sklearn(binarna):
    model, X, y = binarna
    proba = model.predict_proba(X)
    wynik = score_predictions(y, y_proba=proba, metrics=["roc_auc", "brier", "log_loss"])
    assert wynik["roc_auc"] == roc_auc_score(y, proba[:, 1])
    assert wynik["brier"] == pytest.approx(2 * brier_score_loss(y, proba[:, 1], pos_label="tak"),
                                           rel=1e-12)
    assert wynik["log_loss"] == log_loss(y, proba)


@pytest.mark.parametrize("wagi", [False, True])
def test_regression_metrics_match_sklearn(regresja, wagi):
    model, X, y = regresja
    pred = model.predict(X)
    sw = np.random.default_rng(1).uniform(0.1, 2, len(y)) if wagi else None
    wynik = score_predictions(y, y_pred=pred, metrics=list_metrics("regression"),
                              sample_weight=sw)
    assert wynik == {"rmse": float(np.sqrt(mean_squared_error(y, pred, sample_weight=sw))),
                     "mae": mean_absolute_error(y, pred, sample_weight=sw),
                     "r2": r2_score(y, pred, sample_weight=sw)}


def test_results_are_python_floats(klasyfikacja, regresja):
    model, X, y, _ = klasyfikacja
    for wartosc in evaluate(model, X, y, list_metrics("classification")).values():
        assert type(wartosc) is float
    model, X, y = regresja
    for wartosc in evaluate(model, X, y, list_metrics("regression")).values():
        assert type(wartosc) is float


# --- straty jednostkowe -----------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_sample_log_loss_mean_equals_sklearn_with_clipping(dtype):
    y, proba = _proba_z_zerami(np.random.default_rng(6))
    proba = proba.astype(dtype)
    straty = sample_losses(y, proba, "log_loss")
    assert straty.shape == (len(y),)
    assert np.isfinite(straty).all()
    assert np.mean(straty) == pytest.approx(log_loss(y, proba), rel=1e-12)
    assert straty.max() == pytest.approx(-np.log(np.finfo(dtype).eps))


def test_sample_log_loss_without_clip_marks_zero_probabilities():
    y, proba = _proba_z_zerami(np.random.default_rng(7))
    zera = proba[np.arange(len(y)), y] == 0
    assert zera.any() and not zera.all()
    straty = sample_losses(y, proba, "log_loss", clip=False)
    assert np.array_equal(np.isinf(straty), zera)
    przyciete = sample_losses(y, proba, "log_loss")
    p = proba[np.arange(len(y)), y]
    eps = np.finfo(float).eps
    srodek = (p > eps) & (p < 1 - eps)
    assert np.array_equal(straty[srodek], przyciete[srodek])
    assert np.all(straty[p == 1] == 0) and np.all(przyciete[p == 1] == -np.log(1 - eps))


def test_sample_losses_aggregate_to_metrics(klasyfikacja, regresja):
    model, X, y, labels = klasyfikacja
    proba = _rozszerz(model.predict_proba(X), model.classes_, labels)
    wynik = score_predictions(y, y_proba=proba, labels=labels)
    assert np.mean(sample_losses(y, proba, "log_loss", labels=labels)) == pytest.approx(
        wynik["log_loss"], rel=1e-12)
    assert np.mean(sample_losses(y, proba, "brier", labels=labels)) == wynik["brier"]
    assert 1 - np.mean(sample_losses(y, proba, "zero_one", labels=labels)) == pytest.approx(
        wynik["accuracy"], rel=1e-12)
    assert np.array_equal(sample_losses(y, model.predict(X), "zero_one"),
                          sample_losses(y, proba, "zero_one", labels=labels))

    model, X, y = regresja
    pred = model.predict(X)
    wynik = score_predictions(y, y_pred=pred, metrics=["rmse", "mae"])
    assert np.sqrt(np.mean(sample_losses(y, pred, "squared_error"))) == pytest.approx(
        wynik["rmse"], rel=1e-12)
    assert np.mean(sample_losses(y, pred, "absolute_error")) == pytest.approx(
        wynik["mae"], rel=1e-12)


def test_sample_losses_rejects_unknown_loss_and_labels_for_regression():
    with pytest.raises(ValueError, match="Nieznana strata"):
        sample_losses([0, 1], [[0.5, 0.5]] * 2, "hinge")
    with pytest.raises(ValueError, match="tylko strat klasyfikacji"):
        sample_losses([1.0, 2.0], [1.0, 2.5], "squared_error", labels=[0, 1])


def test_sample_log_loss_warns_for_unnormalized_rows():
    with pytest.warns(UserWarning, match="nie sumuja sie do 1"):
        sample_losses([0, 1], [[0.5, 0.6], [0.2, 0.8]], "log_loss")


# --- rejestr ----------------------------------------------------------------------------


def test_registry_contents_and_directions():
    oczekiwane = {
        "log_loss": ("classification", "proba", False, "log_loss"),
        "brier": ("classification", "proba", False, "brier"),
        "accuracy": ("classification", "labels", True, "zero_one"),
        "balanced_accuracy": ("classification", "labels", True, None),
        "roc_auc": ("classification", "proba", True, None),
        "rmse": ("regression", "values", False, "squared_error"),
        "mae": ("regression", "values", False, "absolute_error"),
        "r2": ("regression", "values", True, None),
    }
    assert {n: (m.task, m.input, m.greater_is_better, m.sample_loss)
            for n, m in METRICS.items()} == oczekiwane
    assert list_metrics("classification") == list(oczekiwane)[:5]
    assert list_metrics("regression") == ["rmse", "mae", "r2"]
    assert all(m.description for m in METRICS.values())


def test_registry_is_read_only():
    with pytest.raises(TypeError):
        METRICS["moja"] = METRICS["brier"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        METRICS["brier"].greater_is_better = True


def test_get_metric_and_list_metrics_errors():
    assert get_metric("rmse") is METRICS["rmse"]
    assert get_metric(METRICS["r2"]) is METRICS["r2"]
    with pytest.raises(ValueError, match="dostepne: \\['log_loss'"):
        get_metric("f1")
    with pytest.raises(ValueError, match="task"):
        list_metrics("ranking")


@pytest.mark.parametrize("pola, komunikat", [
    (dict(task="ranking"), "Metric.task"),
    (dict(task="regression", input="proba"), "Metric.input"),
    (dict(input="values"), "Metric.input"),
    (dict(greater_is_better=1), "greater_is_better"),
    (dict(func=None), "Metric.func"),
    (dict(sample_loss="hinge"), "sample_loss"),
    (dict(name=""), "Metric.name"),
])
def test_metric_validation(pola, komunikat):
    bazowe = dict(name="moja", task="classification", input="labels", greater_is_better=True,
                  func=lambda y, p, *, labels, sample_weight: 0.0)
    with pytest.raises(ValueError, match=komunikat):
        Metric(**{**bazowe, **pola})


def test_custom_metric_is_used(klasyfikacja):
    model, X, y, _ = klasyfikacja
    trafienia_beta = Metric(
        "trafienia_beta", "classification", "labels", True,
        lambda y_true, y_pred, *, labels, sample_weight: np.mean(
            (y_pred == "beta") & (y_true == "beta")))
    wynik = evaluate(model, X, y, ["accuracy", trafienia_beta])
    pred = model.predict(X)
    assert list(wynik) == ["accuracy", "trafienia_beta"]
    assert wynik["trafienia_beta"] == np.mean((pred == "beta") & (y == "beta"))


# --- evaluate ---------------------------------------------------------------------------


@pytest.mark.parametrize("klasa", [RandomForestClassifier, ExtraTreesClassifier])
def test_evaluate_sklearn_forests(klasyfikacja, klasa):
    _, X, y, _ = klasyfikacja
    model = klasa(n_estimators=15, random_state=0).fit(X, y)
    wynik = evaluate(model, X, y, ["log_loss", "accuracy"])
    assert wynik == {"log_loss": log_loss(y, model.predict_proba(X)),
                     "accuracy": accuracy_score(y, model.predict(X))}


@pytest.mark.parametrize("klasa", [RandomForestRegressor, ExtraTreesRegressor, LinearRegression])
def test_evaluate_regressors(regresja, klasa):
    _, X, y = regresja
    model = klasa().fit(X, y)
    assert evaluate(model, X, y) == score_predictions(y, y_pred=model.predict(X))


def test_evaluate_dict_of_models(klasyfikacja):
    model, X, y, labels = klasyfikacja
    rf = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, y)
    wynik = evaluate({"hdrf": model, "rf": rf}, X, y, labels=labels)
    assert list(wynik) == ["hdrf", "rf"]
    assert wynik["hdrf"] == evaluate(model, X, y, labels=labels)
    assert wynik["rf"] == evaluate(rf, X, y, labels=labels)
    with pytest.raises(ValueError, match="pusty"):
        evaluate({}, X, y)


def test_evaluate_sklearn_scorer_fallback(klasyfikacja):
    model, X, y, _ = klasyfikacja
    wynik = evaluate(model, X, y, ["brier", "f1_macro", "neg_log_loss"])
    assert list(wynik) == ["brier", "f1_macro", "neg_log_loss"]
    assert wynik["f1_macro"] == get_scorer("f1_macro")(model, X, y)
    assert wynik["neg_log_loss"] == pytest.approx(-evaluate(model, X, y, "log_loss")["log_loss"],
                                                  rel=1e-12)
    sw = np.linspace(0.5, 1.5, len(y))
    assert evaluate(model, X, y, "f1_macro", sample_weight=sw)["f1_macro"] == get_scorer(
        "f1_macro")(model, X, y, sample_weight=sw)
    with pytest.raises(ValueError, match="ani wsrod scorerow sklearn"):
        evaluate(model, X, y, ["nie_ma_takiej"])


def test_evaluate_calls_predict_proba_once_for_forests(klasyfikacja, monkeypatch):
    model, X, y, _ = klasyfikacja
    wywolania = []
    oryginal = model.predict_proba

    def licz(X_):
        wywolania.append(1)
        return oryginal(X_)

    def zabronione(X_):
        raise AssertionError("predict nie powinno byc wolane dla lasu")

    monkeypatch.setattr(model, "predict_proba", licz)
    monkeypatch.setattr(model, "predict", zabronione)
    evaluate(model, X, y, list_metrics("classification"))
    assert len(wywolania) == 1
    evaluate(model, X, y, "accuracy")
    assert len(wywolania) == 2


class _StalaEtykieta(LogisticRegression):
    """predict rozni sie od argmax(predict_proba): zawsze pierwsza klasa."""

    def predict(self, X):
        return np.full(len(X), self.classes_[0])


def test_evaluate_other_estimators_use_predict(klasyfikacja):
    _, X, y, _ = klasyfikacja
    model = _StalaEtykieta(max_iter=500).fit(X, y)
    wynik = evaluate(model, X, y, ["accuracy", "log_loss"])
    assert wynik["accuracy"] == np.mean(y == model.classes_[0])
    assert wynik["log_loss"] == log_loss(y, model.predict_proba(X))


def test_evaluate_labels_superset_and_errors(klasyfikacja, regresja):
    model, X, y, labels = klasyfikacja
    with pytest.raises(ValueError, match="nie zawiera klas modelu"):
        evaluate(model, X, y, labels=["alfa", "beta"])
    with pytest.raises(ValueError, match="dotyczy zadania regression"):
        evaluate(model, X, y, ["rmse"])
    with pytest.raises(ValueError, match="Powtorzone"):
        evaluate(model, X, y, ["brier", "brier"])
    reg, Xr, yr = regresja
    with pytest.raises(ValueError, match="tylko klasyfikacji"):
        evaluate(reg, Xr, yr, labels=[0, 1])
    with pytest.raises(Exception, match="not fitted"):
        evaluate(HDRFClassifier(), X, y)


def test_metrics_module_is_exported():
    assert hdrf.metrics.evaluate is evaluate
    assert "metrics" in hdrf.__all__


# --- przypadki brzegowe -----------------------------------------------------------------


def test_unknown_label_in_y_raises():
    with pytest.raises(ValueError, match="spoza labels: \\['c'\\]"):
        score_predictions(["a", "c"], y_proba=[[0.5, 0.5], [0.4, 0.6]], labels=["a", "b"])
    with pytest.raises(ValueError, match="spoza labels"):
        sample_losses(["a", "c"], ["a", "a"], "zero_one", labels=["a", "b"])


def test_unsorted_labels_reorder_columns():
    rng = np.random.default_rng(8)
    y = rng.choice(["x", "y", "z"], size=100)
    proba = rng.dirichlet(np.ones(3), size=100)
    wynik = score_predictions(y, y_proba=proba, labels=["x", "y", "z"])
    permutacja = [2, 0, 1]
    assert score_predictions(y, y_proba=proba[:, permutacja],
                             labels=np.array(["x", "y", "z"])[permutacja]) == wynik
    assert np.array_equal(
        sample_losses(y, proba[:, permutacja], labels=np.array(["x", "y", "z"])[permutacja]),
        sample_losses(y, proba, labels=["x", "y", "z"]))
    with pytest.raises(ValueError, match="powtorzone"):
        score_predictions(y, y_proba=proba, labels=["x", "y", "y"])


def test_binary_one_dimensional_proba(binarna):
    model, X, y = binarna
    proba = model.predict_proba(X)
    assert score_predictions(y, y_proba=proba[:, 1]) == score_predictions(y, y_proba=proba)
    assert np.allclose(sample_losses(y, proba[:, 1]), sample_losses(y, proba), rtol=1e-15)
    with pytest.raises(ValueError, match="dokladnie 2 etykiet"):
        score_predictions([0, 1, 2], y_proba=[0.2, 0.5, 0.9])


def test_proba_shape_errors():
    with pytest.raises(ValueError, match="podaj labels"):
        score_predictions([0, 1, 1], y_proba=np.full((3, 3), 1 / 3))
    with pytest.raises(ValueError, match="wierszy"):
        score_predictions([0, 1, 1], y_proba=np.full((2, 2), 0.5))
    with pytest.raises(ValueError, match="ksztalt"):
        score_predictions([0, 1], y_proba=np.full((2, 2, 1), 0.5))


def test_nan_in_proba_raises():
    proba = np.array([[0.5, 0.5], [np.nan, np.nan]])
    with pytest.raises(ValueError, match="NaN"):
        score_predictions([0, 1], y_proba=proba)
    with pytest.raises(ValueError, match="NaN"):
        sample_losses([0, 1], proba)


def test_single_label_log_loss_raises_but_single_class_y_works():
    with pytest.raises(ValueError):
        score_predictions([0, 0], y_proba=np.ones((2, 1)))
    with pytest.raises(ValueError, match="co najmniej 2 etykiet"):
        sample_losses([0, 0], np.ones((2, 1)))
    wynik = score_predictions([1, 1], y_proba=[[0.2, 0.8], [0.4, 0.6]], labels=[0, 1])
    assert wynik["log_loss"] == log_loss([1, 1], [[0.2, 0.8], [0.4, 0.6]], labels=[0, 1])
    # sklearn 1.7: ROC AUC przy jednej klasie w y to ostrzezenie i NaN; nie maskujemy tego.
    with pytest.warns(UndefinedMetricWarning, match="Only one class"):
        auc = score_predictions([1, 1], y_proba=[[0.2, 0.8], [0.4, 0.6]], labels=[0, 1],
                                metrics="roc_auc")
    assert np.isnan(auc["roc_auc"])


def test_unnormalized_rows_warn_like_sklearn():
    with pytest.warns(UserWarning):
        score_predictions([0, 1], y_proba=[[0.5, 0.6], [0.2, 0.8]], metrics="log_loss")


def test_weighted_brier_is_weighted_average():
    rng = np.random.default_rng(9)
    y = rng.integers(0, 3, size=50)
    proba = rng.dirichlet(np.ones(3), size=50)
    sw = rng.uniform(0, 3, size=50)
    wynik = score_predictions(y, y_proba=proba, metrics="brier", sample_weight=sw)
    assert wynik["brier"] == np.average(sample_losses(y, proba, "brier"), weights=sw)
    with pytest.raises(ValueError):
        score_predictions(y, y_proba=proba, sample_weight=sw[:10])


def test_score_predictions_task_and_input_errors():
    with pytest.raises(ValueError, match="y_pred albo y_proba"):
        score_predictions([0, 1])
    with pytest.raises(ValueError, match="roznych zadan"):
        score_predictions([0, 1], y_proba=[0.3, 0.6], metrics=["brier", "rmse"])
    with pytest.raises(ValueError, match="wymagaja y_proba"):
        score_predictions([0, 1], y_pred=[0, 1], metrics=["accuracy", "log_loss"])
    with pytest.raises(ValueError, match="nie jest liczbowe"):
        score_predictions(["a", "b"], y_pred=["a", "a"])
    with pytest.raises(ValueError, match="tylko klasyfikacji"):
        score_predictions([1.0, 2.0], y_pred=[1.0, 2.0], labels=[0, 1])
    with pytest.raises(ValueError, match="pusty"):
        score_predictions([], y_pred=[])
    with pytest.raises(ValueError, match="pusta"):
        score_predictions([0, 1], y_pred=[0, 1], metrics=[])


def test_labels_metrics_from_given_predictions():
    wynik = score_predictions(["a", "b", "b"], y_pred=["a", "a", "b"],
                              metrics=["accuracy", "balanced_accuracy"])
    assert wynik == {"accuracy": 2 / 3, "balanced_accuracy": 0.75}
