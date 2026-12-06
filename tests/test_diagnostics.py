"""Diagnostyka drzew (hdrf.diagnostics) i blokowy dostep do wyjsc drzew w silniku."""

import dataclasses
import json
import os
import subprocess
import sys
import textwrap
import tracemalloc

import numpy as np
import pytest
import sklearn
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.exceptions import NotFittedError
from joblib import cpu_count

import hdrf
from hdrf import HDRFClassifier, HDRFRegressor
from hdrf._outputs import TreeOutputs
from hdrf.diagnostics import TreeDiagnostics, _ErrorGram, _block_sizes, _over_trees, tree_diagnostics
from hdrf.metrics import evaluate

MALA_PAMIEC = 0.02  # MiB: wymusza wiele blokow wierszy


# --- dane -----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def klasyfikacja():
    """Model bez klasy 'delta'; test zawiera delte, labels zbioru maja 4 klasy (jak w E1)."""
    X, y = make_classification(n_samples=600, n_features=8, n_informative=5, n_classes=4,
                               random_state=0)
    y = np.array(["alfa", "beta", "delta", "gamma"])[y]
    trening = np.arange(600) < 300
    uczace = trening & (y != "delta")
    model = HDRFClassifier(n_estimators=40, random_state=1).fit(X[uczace], y[uczace])
    return model, X[~trening], y[~trening], np.unique(y)


@pytest.fixture(scope="module")
def binarna():
    X, y = make_classification(n_samples=500, n_features=6, random_state=2)
    model = HDRFClassifier(n_estimators=30, random_state=3).fit(X[:250], y[:250])
    return model, X[250:], y[250:]


@pytest.fixture(scope="module")
def regresja():
    X, y = make_regression(n_samples=500, n_features=6, noise=10.0, random_state=4)
    model = HDRFRegressor(n_estimators=40, random_state=5).fit(X[:250], y[:250])
    return model, X[250:], y[250:]


# --- wzorzec E1 (repozytorium pracy, tag thesis-e1) -------------------------------------------

def _wyjscia_e1(model, X, labels):
    """e1.tree_outputs bez watkow."""
    X = np.asarray(X, dtype=np.float32)
    if labels is None:
        return [t.predict(X) for t in model.estimators_]
    to_labels = np.searchsorted(labels, model.classes_)
    outputs = []
    for t in model.estimators_:
        out = np.zeros((len(X), len(labels)))
        out[:, to_labels[t.classes_.astype(int)]] = t.predict_proba(X)
        outputs.append(out)
    return outputs


def _diagnostyka_e1(outputs, target, classification):
    """hdrf.diagnostics.diagnostics_from_outputs z tagu thesis-e1, bez zmian."""
    errors, scores = [], []
    if classification:
        rows = np.arange(len(target))
        for proba in outputs:
            errors.append(1.0 - proba[rows, target])
            scores.append(np.mean(proba.argmax(axis=1) == target))
    else:
        for pred in outputs:
            resid = target - pred
            errors.append(resid)
            scores.append(np.sqrt(np.mean(resid ** 2)))
    errors = np.vstack(errors)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(errors)
    off_diag = corr[~np.eye(len(errors), dtype=bool)]
    tree_mse = float(np.mean(errors ** 2))
    ambiguity = float(np.mean(errors.var(axis=0)))
    return {"tree_score": float(np.mean(scores)), "tree_corr": float(np.nanmean(off_diag)),
            "ambiguity": ambiguity, "amb_share": ambiguity / tree_mse if tree_mse > 0 else 0.0}


def _jak_e1(d):
    return {"tree_score": d.mean_tree_score, "tree_corr": d.correlation,
            "ambiguity": d.ambiguity, "amb_share": d.ambiguity_share}


def _macierz_bledow(model, X, y, labels, error="soft"):
    outputs = _wyjscia_e1(model, X, labels)
    if labels is None:
        return np.vstack([y - out for out in outputs])
    target = np.searchsorted(labels, y)
    rows = np.arange(len(y))
    if error == "soft":
        return np.vstack([1.0 - out[rows, target] for out in outputs])
    return np.vstack([(out.argmax(axis=1) != target).astype(float) for out in outputs])


# --- zgodnosc z E1 ----------------------------------------------------------------------------

@pytest.mark.parametrize("pamiec", [None, MALA_PAMIEC])
def test_e1_klasyfikacja(klasyfikacja, pamiec):
    """E1 = soft + true_class z labels zbioru; y zawiera klase nieznana modelowi."""
    model, X, y, labels = klasyfikacja
    assert "delta" in set(y) and "delta" not in set(model.classes_)
    wzor = _diagnostyka_e1(_wyjscia_e1(model, X, labels), np.searchsorted(labels, y), True)
    with sklearn.config_context(**({} if pamiec is None else {"working_memory": pamiec})):
        d = tree_diagnostics(model, X, y, labels=labels, component="true_class")
    wynik = _jak_e1(d)
    # Identyczne co do bitu: liczby trafien / n oraz wariancja po drzewach dla kazdej
    # obserwacji (ta sama kolejnosc sumowania, niezaleznie od blokow).
    assert wynik["tree_score"] == wzor["tree_score"]
    assert wynik["ambiguity"] == wzor["ambiguity"]
    # Inna kolejnosc sumowania (Gram blokami, srednia z drzew): tolerancja zaokraglen.
    np.testing.assert_allclose(wynik["tree_corr"], wzor["tree_corr"], rtol=1e-12)
    np.testing.assert_allclose(wynik["amb_share"], wzor["amb_share"], rtol=1e-12)


def test_e1_binarna_i_bez_labels(binarna):
    model, X, y = binarna
    labels = model.classes_
    wzor = _diagnostyka_e1(_wyjscia_e1(model, X, labels), np.searchsorted(labels, y), True)
    wynik = _jak_e1(tree_diagnostics(model, X, y, component="true_class"))
    assert wynik["tree_score"] == wzor["tree_score"]
    assert wynik["ambiguity"] == wzor["ambiguity"]
    for klucz in ("tree_corr", "amb_share"):
        np.testing.assert_allclose(wynik[klucz], wzor[klucz], rtol=1e-12)


@pytest.mark.parametrize("pamiec", [None, MALA_PAMIEC])
def test_e1_regresja(regresja, pamiec):
    model, X, y = regresja
    wzor = _diagnostyka_e1(_wyjscia_e1(model, X, None), y, False)
    with sklearn.config_context(**({} if pamiec is None else {"working_memory": pamiec})):
        d = tree_diagnostics(model, X, y)
    wynik = _jak_e1(d)
    assert wynik["ambiguity"] == wzor["ambiguity"]
    if pamiec is None:  # jeden blok: RMSE drzewa sumuje reszty jak E1
        assert wynik["tree_score"] == wzor["tree_score"]
    for klucz in ("tree_score", "tree_corr", "amb_share"):
        np.testing.assert_allclose(wynik[klucz], wzor[klucz], rtol=1e-12)


# --- definicje miar -------------------------------------------------------------------------

@pytest.mark.parametrize("component", ["brier", "true_class"])
@pytest.mark.parametrize("error", ["soft", "hard"])
def test_tozsamosc_krogha_vedelsbyego(klasyfikacja, component, error):
    model, X, y, labels = klasyfikacja
    d = tree_diagnostics(model, X, y, labels=labels, error=error, component=component)
    np.testing.assert_allclose(d.forest_loss, d.mean_tree_loss - d.ambiguity, atol=1e-12)
    assert 0 < d.ambiguity < d.mean_tree_loss
    assert d.ambiguity_share == pytest.approx(d.ambiguity / d.mean_tree_loss)


def test_forest_loss_brier_rowny_brierowi_lasu(klasyfikacja):
    model, X, y, labels = klasyfikacja
    d = tree_diagnostics(model, X, y, labels=labels, component="brier")
    brier = evaluate(model, X, y, ["brier"], labels=labels)["brier"]
    np.testing.assert_allclose(d.forest_loss, brier, rtol=1e-12)


def test_forest_loss_true_class_rowny_stracie_prawdziwej_klasy(klasyfikacja):
    model, X, y, labels = klasyfikacja
    d = tree_diagnostics(model, X, y, labels=labels, component="true_class")
    proba = model.predict_proba(X)
    pozycje = np.searchsorted(model.classes_, y)
    znane = model.classes_[np.minimum(pozycje, len(model.classes_) - 1)] == y
    p_y = np.where(znane, proba[np.arange(len(y)), np.minimum(pozycje, proba.shape[1] - 1)],
                   0.0)
    np.testing.assert_allclose(d.forest_loss, np.mean((1.0 - p_y) ** 2), rtol=1e-12)
    # inna skala niz Brier lasu (4 klasy)
    assert d.forest_loss < evaluate(model, X, y, ["brier"], labels=labels)["brier"]


def test_forest_loss_regresja_rowny_mse(regresja):
    model, X, y = regresja
    d = tree_diagnostics(model, X, y)
    np.testing.assert_allclose(d.forest_loss, np.mean((y - model.predict(X)) ** 2),
                               rtol=1e-12)
    np.testing.assert_allclose(d.forest_loss, d.mean_tree_loss - d.ambiguity, rtol=1e-12)
    np.testing.assert_allclose(np.sqrt(d.tree_loss), d.tree_score, rtol=1e-14)


def test_binarna_brier_to_dwa_razy_true_class(binarna):
    model, X, y = binarna
    pelny = tree_diagnostics(model, X, y, component="brier")
    prawdziwa = tree_diagnostics(model, X, y, component="true_class")
    for pole in ("ambiguity", "mean_tree_loss", "forest_loss"):
        np.testing.assert_allclose(getattr(pelny, pole), 2 * getattr(prawdziwa, pole),
                                   rtol=1e-12)
    np.testing.assert_allclose(pelny.ambiguity_share, prawdziwa.ambiguity_share, rtol=1e-12)
    assert pelny.correlation == prawdziwa.correlation  # component nie zmienia korelacji


@pytest.mark.parametrize("error", ["soft", "hard"])
def test_korelacja_rowna_corrcoef(klasyfikacja, error):
    model, X, y, labels = klasyfikacja
    with sklearn.config_context(working_memory=MALA_PAMIEC):
        d = tree_diagnostics(model, X, y, labels=labels, error=error, return_matrix=True)
    bledy = _macierz_bledow(model, X, y, labels, error)
    with np.errstate(invalid="ignore", divide="ignore"):
        wzor = np.corrcoef(bledy)
    np.testing.assert_allclose(d.correlation_matrix, wzor, atol=1e-12)
    poza = wzor.copy()
    np.fill_diagonal(poza, np.nan)
    np.testing.assert_allclose(d.tree_correlation, np.nanmean(poza, axis=1), atol=1e-12)
    np.testing.assert_allclose(d.correlation, np.nanmean(poza), atol=1e-12)


def test_sila_drzew_per_drzewo(klasyfikacja, regresja):
    model, X, y, labels = klasyfikacja
    d = tree_diagnostics(model, X, y, labels=labels)
    Xf = X.astype(np.float32)
    trafnosc = [np.mean(model.classes_[t.predict(Xf).astype(int)] == y)
                for t in model.estimators_]
    np.testing.assert_array_equal(d.tree_score, trafnosc)
    model, X, y = regresja
    d = tree_diagnostics(model, X, y)
    rmse = [np.sqrt(np.mean((y - t.predict(X.astype(np.float32))) ** 2))
            for t in model.estimators_]
    np.testing.assert_allclose(d.tree_score, rmse, rtol=1e-14)
    assert d.score_name == "rmse" and d.mean_tree_score == pytest.approx(np.mean(rmse))


def test_regresja_korelacja_i_tabela(regresja):
    model, X, y = regresja
    d = tree_diagnostics(model, X, y, return_matrix=True)
    wzor = np.corrcoef(_macierz_bledow(model, X, y, None))
    np.testing.assert_allclose(d.correlation_matrix, wzor, atol=1e-12)
    assert (d.task, d.error, d.component, d.classes) == (
        "regression", "residual", "squared_error", None)


# --- przypadki brzegowe korelacji -------------------------------------------------------------

def test_jedno_drzewo(klasyfikacja):
    model, X, y, labels = klasyfikacja
    d = tree_diagnostics(model, X, y, labels=labels, trees=1, return_matrix=True)
    assert (d.n_selected, d.n_pairs, d.n_valid_pairs) == (1, 0, 0)
    assert np.isnan(d.correlation) and np.isnan(d.tree_correlation).all()
    np.testing.assert_array_equal(d.correlation_matrix, [[1.0]])
    assert d.ambiguity == 0.0 and d.forest_loss == pytest.approx(d.mean_tree_loss)


def test_jedna_obserwacja(klasyfikacja):
    model, X, y, labels = klasyfikacja
    d = tree_diagnostics(model, X[:1], y[:1], labels=labels, return_matrix=True)
    assert d.n_constant_trees == d.n_selected and d.n_valid_pairs == 0
    assert np.isnan(d.correlation) and np.isnan(d.tree_correlation).all()
    assert np.isnan(d.correlation_matrix).all()
    np.testing.assert_allclose(d.forest_loss, d.mean_tree_loss - d.ambiguity, atol=1e-12)


def test_wszystkie_drzewa_bezbledne():
    """Bledy 0/1 stale (zero) dla kazdego drzewa: korelacja nieokreslona, nie 0 ani 1."""
    X = np.r_[np.zeros((20, 2)), np.ones((20, 2))]
    y = np.r_[np.zeros(20), np.ones(20)]
    model = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, y)
    d = tree_diagnostics(model, X, y, error="hard", return_matrix=True)
    assert d.n_constant_trees == 5 and d.n_valid_pairs == 0 and d.n_pairs == 10
    assert np.isnan(d.correlation) and np.isnan(d.correlation_matrix).all()
    assert d.mean_tree_score == 1.0
    # bledy miekkie tez stale (p = 1): ambiguity i straty rowne 0, udzial NaN (E1: 0.0)
    soft = tree_diagnostics(model, X, y)
    assert soft.mean_tree_loss == 0.0 and soft.ambiguity == 0.0
    assert np.isnan(soft.ambiguity_share)


def test_gram_brzegi_i_scalanie():
    """Akumulator: wzor Chana po dowolnym podziale = corrcoef; drzewa stale wykluczone."""
    rng = np.random.default_rng(0)
    bledy = rng.normal(size=(6, 101)) + rng.normal(size=101)  # skorelowane
    bledy[2] = 0.3   # stale drzewo
    bledy[4] = 7.0
    for granice in ([101], [1, 100], [50, 1, 50], [10] * 10 + [1]):
        gram, start = _ErrorGram(6), 0
        for rozmiar in granice:
            gram.update(np.ascontiguousarray(bledy[:, start:start + rozmiar]))
            start += rozmiar
        corr, valid = gram.correlations()
        np.testing.assert_array_equal(valid, [1, 1, 0, 1, 0, 1])
        with np.errstate(invalid="ignore", divide="ignore"):
            wzor = np.corrcoef(bledy)
        np.testing.assert_allclose(corr[np.ix_(valid, valid)], wzor[np.ix_(valid, valid)],
                                   atol=1e-13)
        assert np.all(corr[~valid] == 0) and np.all(corr[:, ~valid] == 0)
    # brak poprawnych par: jedno drzewo niestale
    gram = _ErrorGram(3)
    gram.update(np.array([[0.0, 0.0], [1.0, 2.0], [5.0, 5.0]]))
    _, valid = gram.correlations()
    assert valid.tolist() == [False, True, False]


def test_redukcje_po_drzewach_po_kolei():
    """Kawalek o szerokosci 1: srednia i wariancja po drzewach jak dla calej macierzy (E1)."""
    bledy = np.random.default_rng(3).random((700, 40))
    srednia, wariancja = bledy.mean(axis=0), bledy.var(axis=0)
    for j in range(40):
        for szerokosc in (1, 2):
            s, v = _over_trees(np.ascontiguousarray(bledy[:, j:j + szerokosc]))
            np.testing.assert_array_equal(s, srednia[j:j + szerokosc])
            np.testing.assert_array_equal(v, wariancja[j:j + szerokosc])


def test_srednia_bez_przekatnej(binarna):
    model, X, y = binarna
    d = tree_diagnostics(model, X, y, trees=2, return_matrix=True)
    assert d.n_pairs == 1 and d.correlation == pytest.approx(d.correlation_matrix[0, 1])
    np.testing.assert_allclose(d.tree_correlation, d.correlation_matrix[0, 1])


# --- determinizm, modele sklearn, wybor drzew -----------------------------------------------

def test_niezaleznosc_od_n_jobs(klasyfikacja):
    model, X, y, labels = klasyfikacja
    a = tree_diagnostics(model, X, y, labels=labels, n_jobs=1, return_matrix=True)
    b = tree_diagnostics(model, X, y, labels=labels, n_jobs=3, return_matrix=True)
    assert a.to_dict() == b.to_dict()
    for pole in ("tree_score", "tree_loss", "tree_correlation", "correlation_matrix"):
        np.testing.assert_array_equal(getattr(a, pole), getattr(b, pole))


def test_bloki_zgodne_z_jednym_blokiem(klasyfikacja):
    model, X, y, labels = klasyfikacja
    jeden = tree_diagnostics(model, X, y, labels=labels)
    with sklearn.config_context(working_memory=MALA_PAMIEC):
        wiele = tree_diagnostics(model, X, y, labels=labels)
    np.testing.assert_array_equal(jeden.tree_score, wiele.tree_score)
    assert jeden.ambiguity == wiele.ambiguity
    for pole in ("correlation", "mean_tree_loss", "forest_loss", "ambiguity_share"):
        np.testing.assert_allclose(getattr(wiele, pole), getattr(jeden, pole), rtol=1e-12)


@pytest.mark.parametrize("Model", [RandomForestClassifier, ExtraTreesClassifier])
def test_modele_sklearn_klasyfikacja(klasyfikacja, Model):
    _, X, y, labels = klasyfikacja
    model = Model(n_estimators=15, max_depth=5, random_state=0).fit(X, y)
    d = tree_diagnostics(model, X, y, component="true_class")
    wzor = _diagnostyka_e1(_wyjscia_e1(model, X, labels), np.searchsorted(labels, y), True)
    assert d.mean_tree_score == wzor["tree_score"] and d.ambiguity == wzor["ambiguity"]
    np.testing.assert_allclose(d.correlation, wzor["tree_corr"], rtol=1e-12)


@pytest.mark.parametrize("Model", [RandomForestRegressor, ExtraTreesRegressor])
def test_modele_sklearn_regresja(regresja, Model):
    _, X, y = regresja
    model = Model(n_estimators=15, max_depth=6, random_state=0).fit(X, y)
    d = tree_diagnostics(model, X, y)
    np.testing.assert_allclose(d.forest_loss, np.mean((y - model.predict(X)) ** 2),
                               rtol=1e-12)


def test_wybor_i_permutacja_drzew(klasyfikacja):
    model, X, y, labels = klasyfikacja
    perm = np.random.default_rng(1).permutation(40)
    d = tree_diagnostics(model, X, y, labels=labels, return_matrix=True)
    p = tree_diagnostics(model, X, y, labels=labels, trees=perm, return_matrix=True)
    np.testing.assert_array_equal(p.tree_index, perm)
    np.testing.assert_array_equal(p.tree_score, d.tree_score[perm])
    np.testing.assert_allclose(p.correlation_matrix, d.correlation_matrix[np.ix_(perm, perm)],
                               atol=1e-13)
    for pole in ("correlation", "ambiguity", "mean_tree_loss"):
        np.testing.assert_allclose(getattr(p, pole), getattr(d, pole), rtol=1e-12)
    pierwsze = tree_diagnostics(model, X, y, labels=labels, trees=10)
    assert pierwsze.n_selected == 10 and pierwsze.n_trees == 40
    np.testing.assert_array_equal(pierwsze.tree_index, np.arange(10))


# --- slownik modeli ---------------------------------------------------------------------------

def test_slownik_modeli(klasyfikacja):
    model, X, y, labels = klasyfikacja
    rf = RandomForestClassifier(n_estimators=12, random_state=0).fit(X, y)  # zna delte
    wyniki = tree_diagnostics({"hdrf": model, "rf": rf}, X, y)
    assert set(wyniki) == {"hdrf", "rf"}
    assert all(isinstance(w, TreeDiagnostics) for w in wyniki.values())
    # wspolna przestrzen klas: suma classes_ (HDRF bez delty, RF z delta)
    assert wyniki["hdrf"].classes == wyniki["rf"].classes == tuple(labels.tolist())
    assert wyniki["hdrf"].to_dict() == tree_diagnostics(model, X, y, labels=labels).to_dict()
    assert (wyniki["hdrf"].n_trees, wyniki["rf"].n_trees) == (40, 12)


def test_slownik_wybor_drzew(klasyfikacja):
    model, X, y, labels = klasyfikacja
    rf = RandomForestClassifier(n_estimators=12, random_state=0).fit(X, y)
    modele = {"hdrf": model, "rf": rf}
    wyniki = tree_diagnostics(modele, X, y, trees=10)
    assert [w.n_selected for w in wyniki.values()] == [10, 10]
    with pytest.raises(ValueError, match="Model 'rf'.*\\[1, 12\\]"):
        tree_diagnostics(modele, X, y, trees=20)
    wyniki = tree_diagnostics(modele, X, y, trees={"hdrf": 30, "rf": slice(None)})
    assert (wyniki["hdrf"].n_selected, wyniki["rf"].n_selected) == (30, 12)
    with pytest.raises(ValueError, match="Klucze trees"):
        tree_diagnostics(modele, X, y, trees={"hdrf": 5})


def test_slownik_bledy(klasyfikacja, regresja):
    model, X, y, _ = klasyfikacja
    reg, Xr, _ = regresja
    with pytest.raises(ValueError, match="pusty"):
        tree_diagnostics({}, X, y)
    with pytest.raises(ValueError, match="klasyfikacje i regresje"):
        tree_diagnostics({"a": model, "b": reg}, X, y)
    with pytest.raises(ValueError, match="Model 'a'"):
        tree_diagnostics({"a": model}, X, y, labels=["alfa"])


# --- walidacja --------------------------------------------------------------------------------

def test_walidacja(klasyfikacja, regresja):
    model, X, y, labels = klasyfikacja
    with pytest.raises(ValueError, match="podaj labels"):
        tree_diagnostics(model, X, y)  # delta nieznana modelowi
    with pytest.raises(ValueError, match="powtorzone drzewa"):
        tree_diagnostics(model, X, y, labels=labels, trees=[0, 1, 1])
    with pytest.raises(ValueError, match="error dla zadania classification"):
        tree_diagnostics(model, X, y, labels=labels, error="residual")
    with pytest.raises(ValueError, match="component dla zadania classification"):
        tree_diagnostics(model, X, y, labels=labels, component="log_loss")
    with pytest.raises(ValueError, match="obserwacji"):
        tree_diagnostics(model, X, y[:-1], labels=labels)
    with pytest.raises(ValueError, match="labels nie zawiera klas modelu"):
        tree_diagnostics(model, X, y, labels=["alfa", "delta"])
    with pytest.raises(TypeError, match="return_matrix"):
        tree_diagnostics(model, X, y, labels=labels, return_matrix=1)
    with pytest.raises(TypeError, match="slownika modeli"):
        tree_diagnostics(model, X, y, labels=labels, trees={"a": 1})
    with pytest.raises(TypeError):
        tree_diagnostics(model, X, y, True)  # dawna sygnatura (classification) nie przechodzi
    reg, Xr, yr = regresja
    with pytest.raises(ValueError, match="error dla zadania regression"):
        tree_diagnostics(reg, Xr, yr, error="soft")
    with pytest.raises(ValueError, match="component dla zadania regression"):
        tree_diagnostics(reg, Xr, yr, component="brier")
    with pytest.raises(ValueError, match="tylko klasyfikacji"):
        tree_diagnostics(reg, Xr, yr, labels=[0, 1])
    with pytest.raises(ValueError, match="NaN"):
        tree_diagnostics(reg, Xr, np.r_[np.nan, yr[1:]])
    with pytest.raises(NotFittedError):
        tree_diagnostics(HDRFClassifier(), X, y)
    gb = GradientBoostingClassifier(n_estimators=3).fit(X[:100], y[:100])
    with pytest.raises(TypeError, match="DecisionTree"):
        tree_diagnostics(gb, X, y)


# --- obiekt wynikowy --------------------------------------------------------------------------

def test_wynik_zamrozony(klasyfikacja):
    model, X, y, labels = klasyfikacja
    d = tree_diagnostics(model, X, y, labels=labels, return_matrix=True)
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.correlation = 0.0
    for pole in ("tree_index", "tree_score", "tree_loss", "tree_correlation",
                 "correlation_matrix"):
        tablica = getattr(d, pole)
        assert not tablica.flags.writeable
        with pytest.raises(ValueError):
            tablica[0] = 0
    assert d.to_frame()["tree_score"].to_numpy() is not d.tree_score


def test_to_dict_i_to_frame(klasyfikacja):
    model, X, y, labels = klasyfikacja
    d = tree_diagnostics(model, X, y, labels=labels)
    slownik = d.to_dict()
    json.dumps(slownik)  # zwykle typy Pythona
    assert "correlation_matrix" not in slownik and "tree_score" not in slownik
    assert slownik["classes"] == labels.tolist() and d.correlation_matrix is None
    assert set(slownik) >= {"mean_tree_score", "correlation", "n_pairs", "n_valid_pairs",
                            "n_constant_trees", "mean_tree_loss", "ambiguity", "forest_loss",
                            "ambiguity_share"}
    tabela = d.to_frame()
    assert list(tabela.columns) == ["tree_index", "tree_score", "tree_loss",
                                    "tree_correlation"]
    assert len(tabela) == 40


def test_bez_pandas():
    """Diagnostyka i to_dict bez pandas; pandas potrzebny dopiero w to_frame()."""
    kod = textwrap.dedent("""
        import sys
        class Blokada:
            def find_spec(self, name, path=None, target=None):
                if name == "pandas" or name.startswith("pandas."):
                    raise ImportError("pandas zablokowany w tescie")
        sys.meta_path.insert(0, Blokada())
        import numpy as np
        from sklearn.datasets import make_classification
        from hdrf import HDRFClassifier
        from hdrf.diagnostics import tree_diagnostics
        X, y = make_classification(n_samples=200, random_state=0)
        d = tree_diagnostics(HDRFClassifier(n_estimators=5, random_state=0).fit(X, y), X, y)
        assert "pandas" not in sys.modules and d.to_dict()["n_selected"] == 5
        try:
            d.to_frame()
        except ImportError as err:
            assert "pip install pandas" in str(err)
        else:
            raise AssertionError("to_frame bez pandas powinno dac ImportError")
        print("OK")
    """)
    wynik = subprocess.run([sys.executable, "-c", kod], capture_output=True, text=True,
                           env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert wynik.returncode == 0 and wynik.stdout.strip() == "OK", wynik.stderr


def test_stare_api_usuniete_score_estymatora_bez_zmian(binarna):
    assert not hasattr(hdrf.diagnostics, "score")
    assert not hasattr(hdrf.diagnostics, "diagnostics_from_outputs")
    model, X, y = binarna
    assert model.score(X, y) == np.mean(model.predict(X) == y)


# --- silnik: bloki wierszy i pamiec -----------------------------------------------------------

@pytest.mark.parametrize("wiersze", [1, 7, 250, 10_000])
def test_iter_row_blocks(klasyfikacja, wiersze):
    model, X, _, _ = klasyfikacja
    silnik = TreeOutputs(model, X, n_jobs=2)
    wybor = [5, 0, 39]
    wzor = np.stack([out for _, out in silnik.iter_tree_outputs(wybor)])
    zebrane = np.empty_like(wzor)
    for rows, blok in silnik.iter_row_blocks(wiersze, wybor):
        assert blok.flags.c_contiguous and blok.shape[1] <= wiersze
        zebrane[:, rows] = blok
    np.testing.assert_array_equal(zebrane, wzor)
    with pytest.raises(ValueError):
        next(silnik.iter_row_blocks(0))
    with pytest.raises(TypeError):
        next(silnik.iter_row_blocks(2.5))


def test_rozmiar_bloku_w_budzecie():
    """Blok, macierz bledow i bufory kawalkow wszystkich watkow mieszcza sie w budzecie."""
    rdzenie = cpu_count()
    for m, C in [(700, 5), (700, None), (5000, 26), (40, 3), (2000, 2)]:
        with sklearn.config_context(working_memory=64):
            wiersze, kawalek = _block_sizes(m, C)
        if C is None:
            zajete = 8 * wiersze * 6 * m
            assert kawalek is None
        else:
            zajete = 8 * (wiersze * (m * C + m) + rdzenie * kawalek * m * (C + 6))
        assert zajete <= 64 * 2**20 and wiersze >= 1
    with sklearn.config_context(working_memory=1e-6):
        assert _block_sizes(700, 5) == (1, 1)


def test_pamiec_ograniczona_budzetem():
    """Szczyt pamieci (tracemalloc) ponizej macierzy wyjsc drzew m x n x C z E1."""
    X, y = make_classification(n_samples=6000, n_features=6, n_informative=4, n_classes=5,
                               random_state=0)
    model = HDRFClassifier(n_estimators=60, random_state=0, n_jobs=1).fit(X[:400], y[:400])
    pelna = 60 * 6000 * 5 * 8
    tracemalloc.start()
    with sklearn.config_context(working_memory=2):
        tree_diagnostics(model, X, y, n_jobs=1)
    _, szczyt = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert szczyt < 2 * 2**20 + pelna / 4, (szczyt, pelna)
