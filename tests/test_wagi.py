"""sample_weight w fit oraz feature_importances_."""

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.exceptions import NotFittedError

from hdrf import HDRFClassifier, HDRFRegressor


def _regresja(n=200):
    return make_regression(n_samples=n, n_features=6, n_informative=2, noise=1.0,
                           shuffle=False, random_state=0)


def _klasyfikacja(n=200):
    return make_classification(n_samples=n, n_features=6, n_informative=2, n_redundant=0,
                               shuffle=False, random_state=0)


# --- sample_weight ---------------------------------------------------------------

@pytest.mark.parametrize("klasa, dane", [(HDRFRegressor, _regresja), (HDRFClassifier, _klasyfikacja)])
def test_wagi_jednostkowe_rowne_brakowi_wag(klasa, dane):
    X, y = dane()
    a = klasa(15, random_state=3).fit(X, y)
    b = klasa(15, random_state=3).fit(X, y, sample_weight=np.ones(len(y)))
    assert a.tree_params_ == b.tree_params_ and a.d_full_ == b.d_full_
    np.testing.assert_array_equal(a.predict(X), b.predict(X))


def test_zerowa_waga_wyklucza_obserwacje():
    X, y = _regresja()
    X = np.vstack([X, X[:5]])
    y = np.concatenate([y, np.full(5, 1e6)])  # odstajace obserwacje z waga 0
    waga = np.r_[np.ones(200), np.zeros(5)]
    model = HDRFRegressor(20, random_state=0).fit(X, y, sample_weight=waga)
    assert model.predict(X).max() <= y[:200].max()


def test_wagi_przesuwaja_prawdopodobienstwa():
    X, y = _klasyfikacja()
    bez = HDRFClassifier(20, random_state=0).fit(X, y).predict_proba(X)[:, 1].mean()
    waga = np.where(y == 1, 10.0, 1.0)
    z = HDRFClassifier(20, random_state=0).fit(X, y, sample_weight=waga).predict_proba(X)[:, 1].mean()
    assert z > bez + 0.02


def test_wagi_niezalezne_od_n_jobs_i_niezmienione():
    X, y = _regresja()
    waga = np.random.default_rng(0).uniform(0.1, 3, len(y))
    kopia = waga.copy()
    a = HDRFRegressor(12, random_state=1, n_jobs=1).fit(X, y, sample_weight=waga)
    b = HDRFRegressor(12, random_state=1, n_jobs=2).fit(X, y, sample_weight=waga)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    np.testing.assert_array_equal(waga, kopia)


def test_walidacja_wag():
    X, y = _regresja(50)
    model = HDRFRegressor(5, random_state=0)
    with pytest.raises(ValueError, match="Negative values"):
        model.fit(X, y, sample_weight=np.r_[-1.0, np.ones(49)])
    with pytest.raises(ValueError, match="sample_weight.shape"):
        model.fit(X, y, sample_weight=np.ones(10))
    with pytest.raises(ValueError, match="Suma sample_weight"):
        model.fit(X, y, sample_weight=np.zeros(50))
    # Jedna obserwacja z dodatnia waga: czesc bootstrapow ma same zera -> czytelny blad.
    with pytest.raises(ValueError, match="sample_weight = 0"):
        model.set_params(n_estimators=30).fit(X, y, sample_weight=np.r_[1.0, np.zeros(49)])


# --- feature_importances_ ---------------------------------------------------------

@pytest.mark.parametrize("klasa, dane", [(HDRFRegressor, _regresja), (HDRFClassifier, _klasyfikacja)])
def test_waznosci_cech(klasa, dane):
    X, y = dane()
    model = klasa(30, random_state=0).fit(X, y)
    imp = model.feature_importances_
    assert imp.shape == (6,) and np.all(imp >= 0)
    assert imp.sum() == pytest.approx(1.0)
    # shuffle=False: cechy informatywne to dwie pierwsze kolumny.
    assert set(np.argsort(imp)[-2:]) == {0, 1}
    reczne = np.mean([t.feature_importances_ for t in model.estimators_], axis=0)
    np.testing.assert_allclose(imp, reczne / reczne.sum())


def test_waznosci_bez_podzialow_to_zera():
    X, y = _regresja(60)
    model = HDRFRegressor(5, random_state=0, randomize=(),
                          fixed_params={"min_samples_leaf": 60}).fit(X, y)
    assert all(t.tree_.node_count == 1 for t in model.estimators_)
    np.testing.assert_array_equal(model.feature_importances_, np.zeros(6))


def test_waznosci_przed_fit():
    model = HDRFClassifier()
    assert not hasattr(model, "feature_importances_")
    with pytest.raises(NotFittedError):
        model.feature_importances_
