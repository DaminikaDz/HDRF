"""Predykcje liczone paczkami (pamiec, determinizm) i ocena OOB."""

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score

import hdrf._outputs as outputs
from hdrf import HDRFClassifier, HDRFRegressor
from hdrf.forest import _ordered_batches, bootstrap_weights


def _regresja(n=200):
    return make_regression(n_samples=n, n_features=6, noise=5.0, random_state=0)


def _klasyfikacja(n=200):
    X, y = make_classification(n_samples=n, n_features=6, n_classes=3, n_informative=3,
                               random_state=0)
    return X, np.array(["c", "a", "b"])[y]


# --- predykcje paczkami ----------------------------------------------------------

def test_paczki_liczone_leniwie_i_w_kolejnosci():
    wykonane = []

    def zadanie(i):
        wykonane.append(i)
        return i

    for n_jobs, paczka in [(1, 2), (2, 4)]:
        wykonane.clear()
        wyniki = _ordered_batches([(zadanie, (i,)) for i in range(21)], n_jobs)
        assert next(wyniki) == 0
        assert len(wykonane) == paczka  # w pamieci najwyzej jedna paczka wynikow
        assert [0] + list(wyniki) == list(range(21))


def test_predykcje_identyczne_dla_n_jobs_i_rozmiaru_paczki(monkeypatch):
    X, y = _klasyfikacja()
    model = HDRFClassifier(23, random_state=0).fit(X, y)
    # Odniesienie: suma drzew po kolei, bez rownoleglosci.
    reczne = np.zeros((len(X), 3))
    for drzewo in model.estimators_:
        reczne[:, drzewo.classes_.astype(int)] += drzewo.predict_proba(X.astype(np.float32))
    reczne /= len(model.estimators_)
    for n_jobs in (1, 2, 3, -1):
        for na_watek in (1, 2, 7):
            monkeypatch.setattr(outputs, "_TREES_PER_JOB", na_watek)
            np.testing.assert_array_equal(model.set_params(n_jobs=n_jobs).predict_proba(X), reczne)


def test_regresja_identyczna_dla_n_jobs():
    X, y = _regresja()
    model = HDRFRegressor(17, random_state=1).fit(X, y)
    wyniki = [model.set_params(n_jobs=j).predict(X, n_trees=11) for j in (1, 2, -1)]
    for w in wyniki[1:]:
        np.testing.assert_array_equal(w, wyniki[0])


# --- OOB --------------------------------------------------------------------------

def _reczne_oob_regresji(model, X):
    X = X.astype(np.float32)
    suma, licznik = np.zeros(len(X)), np.zeros(len(X))
    for drzewo, info in zip(model.estimators_, model.bootstrap_info_):
        maska = bootstrap_weights(info["seed"], info["size"], info["train_size"]) == 0
        if maska.any():
            suma[maska] += drzewo.predict(X[maska])
            licznik[maska] += 1
    return suma / licznik


def test_oob_regresji_zgodne_z_obliczeniem_recznym():
    X, y = _regresja()
    model = HDRFRegressor(40, random_state=0, oob_score=True).fit(X, y)
    np.testing.assert_allclose(model.oob_prediction_, _reczne_oob_regresji(model, X), rtol=1e-12)
    assert model.oob_score_ == pytest.approx(r2_score(y, model.oob_prediction_))
    assert 0 < model.oob_score_ < model.score(X, y)  # OOB jest pesymistyczne wzgledem treningu


def test_oob_klasyfikacji_z_etykietami_tekstowymi():
    X, y = _klasyfikacja()
    model = HDRFClassifier(40, random_state=0, oob_score=True).fit(X, y)
    oob = model.oob_decision_function_
    assert oob.shape == (len(y), 3)
    np.testing.assert_allclose(oob.sum(axis=1), 1.0)
    przewidziane = model.classes_[oob.argmax(axis=1)]
    assert model.oob_score_ == pytest.approx(accuracy_score(y, przewidziane))
    assert model.oob_score_ > 1 / 3


def test_oob_z_wlasna_metryka():
    X, y = _regresja()
    model = HDRFRegressor(40, random_state=0, oob_score=mean_absolute_error).fit(X, y)
    assert model.oob_score_ == pytest.approx(mean_absolute_error(y, model.oob_prediction_))


def test_oob_nie_zmienia_modelu_i_nie_zalezy_od_n_jobs():
    X, y = _klasyfikacja()
    bez = HDRFClassifier(15, random_state=2).fit(X, y)
    z1 = HDRFClassifier(15, random_state=2, oob_score=True, n_jobs=1).fit(X, y)
    z2 = HDRFClassifier(15, random_state=2, oob_score=True, n_jobs=2).fit(X, y)
    assert bez.tree_params_ == z1.tree_params_
    np.testing.assert_array_equal(bez.predict_proba(X), z1.predict_proba(X))
    np.testing.assert_array_equal(z1.oob_decision_function_, z2.oob_decision_function_)
    assert z1.oob_score_ == z2.oob_score_


def test_malo_drzew_daje_nan_i_ostrzezenie():
    X, y = _regresja()
    with pytest.warns(UserWarning, match="Zwieksz n_estimators"):
        model = HDRFRegressor(2, random_state=0, oob_score=True).fit(X, y)
    brak = np.isnan(model.oob_prediction_)
    assert 0 < brak.sum() < len(y)
    assert model.oob_score_ == pytest.approx(r2_score(y[~brak], model.oob_prediction_[~brak]))


def test_atrybuty_oob_tylko_przy_oob_score():
    X, y = _regresja(80)
    model = HDRFRegressor(10, random_state=0)
    assert not hasattr(model.fit(X, y), "oob_score_")
    model.set_params(oob_score=True).fit(X, y)
    assert hasattr(model, "oob_score_") and hasattr(model, "oob_prediction_")
    model.set_params(oob_score=False).fit(X, y)
    assert not hasattr(model, "oob_score_") and not hasattr(model, "oob_prediction_")
    with pytest.raises(ValueError, match="oob_score"):
        model.set_params(oob_score="tak").fit(X, y)


def _reczne_liczniki_oob(model):
    licznik = np.zeros(model.bootstrap_info_[0]["train_size"], dtype=np.int64)
    for info in model.bootstrap_info_:
        licznik += bootstrap_weights(info["seed"], info["size"], info["train_size"]) == 0
    return licznik


@pytest.mark.parametrize("zadanie", ["klasyfikacja", "regresja"])
def test_oob_counts_jak_liczniki_reczne(zadanie):
    if zadanie == "klasyfikacja":
        X, y = _klasyfikacja()
        model = HDRFClassifier(30, random_state=4, oob_score=True).fit(X, y)
    else:
        X, y = _regresja()
        model = HDRFRegressor(30, random_state=4, oob_score=True).fit(X, y)
    liczniki = model.oob_counts_
    assert liczniki.shape == (len(y),) and liczniki.dtype == np.int64
    np.testing.assert_array_equal(liczniki, _reczne_liczniki_oob(model))
    # Bootstrap o rozmiarze n pomija obserwacje z prawd. ok. (1 - 1/n)^n ~ 0,37.
    assert 0.25 < liczniki.mean() / 30 < 0.5


def test_oob_counts_zero_oznacza_nan():
    X, y = _regresja()
    with pytest.warns(UserWarning, match="Zwieksz n_estimators"):
        model = HDRFRegressor(2, random_state=0, oob_score=True).fit(X, y)
    np.testing.assert_array_equal(model.oob_counts_ == 0, np.isnan(model.oob_prediction_))
    X, y = _klasyfikacja()
    with pytest.warns(UserWarning):
        model = HDRFClassifier(2, random_state=0, oob_score=True).fit(X, y)
    np.testing.assert_array_equal(model.oob_counts_ == 0,
                                  np.isnan(model.oob_decision_function_).all(axis=1))


def test_oob_counts_przy_wagach_liczy_tylko_bootstrap():
    """Obserwacja z sample_weight = 0 nie jest OOB, jesli bootstrap ja wylosowal."""
    X, y = _regresja()
    wagi = np.ones(len(y))
    wagi[::5] = 0.0
    model = HDRFRegressor(20, random_state=1, oob_score=True).fit(X, y, sample_weight=wagi)
    np.testing.assert_array_equal(model.oob_counts_, _reczne_liczniki_oob(model))


def test_oob_counts_znika_bez_oob_score():
    X, y = _regresja(80)
    model = HDRFRegressor(10, random_state=0, oob_score=True).fit(X, y)
    assert hasattr(model, "oob_counts_")
    model.set_params(oob_score=False).fit(X, y)
    assert not hasattr(model, "oob_counts_")
