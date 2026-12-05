"""Wspolny silnik wyjsc drzew (hdrf._outputs)."""

import tracemalloc

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn import config_context
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeClassifier

import hdrf._outputs as outputs
from hdrf import HDRFClassifier, HDRFRegressor
from hdrf._outputs import TreeOutputs, encode_targets, labels_from_proba

KS = [1, 2, 5, 13, 30]


def _klasyfikacja(n=200, klasy=3):
    X, y = make_classification(n_samples=n, n_features=8, n_classes=klasy, n_informative=4,
                               random_state=0)
    return X, np.array(["zeta", "alfa", "mi"])[y]


def _regresja(n=200):
    return make_regression(n_samples=n, n_features=8, noise=5.0, random_state=0)


@pytest.fixture(scope="module")
def hdrf_cls():
    X, y = _klasyfikacja()
    return HDRFClassifier(30, random_state=0).fit(X, y), X, y


@pytest.fixture(scope="module")
def hdrf_reg():
    X, y = _regresja()
    return HDRFRegressor(30, random_state=0).fit(X, y), X, y


# --- zgodnosc co do bitu z predict HDRF --------------------------------------------------

def test_hdrf_klasyfikacja_identyczna_z_predict_proba(hdrf_cls):
    model, X, _ = hdrf_cls
    wyjscia = TreeOutputs(model, X)
    np.testing.assert_array_equal(wyjscia.mean(), model.predict_proba(X))
    for k in KS:
        np.testing.assert_array_equal(wyjscia.mean(trees=k), model.predict_proba(X, n_trees=k))
    prefiksy = wyjscia.prefix_means(KS)
    assert prefiksy.shape == (len(KS), len(X), 3)
    for i, k in enumerate(KS):
        np.testing.assert_array_equal(prefiksy[i], model.predict_proba(X, n_trees=k))
    assert [k for k, _ in wyjscia.iter_prefix_means(KS)] == KS


def test_hdrf_regresja_identyczna_z_predict(hdrf_reg):
    model, X, _ = hdrf_reg
    wyjscia = TreeOutputs(model, X)
    assert wyjscia.output_shape == (len(X),)
    np.testing.assert_array_equal(wyjscia.mean(), model.predict(X))
    for k, srednia in wyjscia.iter_prefix_means(KS):
        np.testing.assert_array_equal(srednia, model.predict(X, n_trees=k))


def test_hdrf_binarna_ma_dwie_kolumny():
    X, y = make_classification(n_samples=150, n_features=5, random_state=1)
    model = HDRFClassifier(10, random_state=1).fit(X, y)
    wyjscia = TreeOutputs(model, X)
    assert wyjscia.output_shape == (150, 2)
    np.testing.assert_array_equal(wyjscia.mean(), model.predict_proba(X))


def test_hdrf_z_brakami_danych(hdrf_cls):
    model, X, _ = hdrf_cls
    X = X.copy()
    X[::7, 2] = np.nan
    np.testing.assert_array_equal(TreeOutputs(model, X).mean(), model.predict_proba(X))


# --- RandomForest i ExtraTrees ------------------------------------------------------------

@pytest.mark.parametrize("klasa", [RandomForestClassifier, ExtraTreesClassifier])
def test_lasy_sklearn_klasyfikacja(klasa):
    X, y = _klasyfikacja()
    model = klasa(n_estimators=25, random_state=0, n_jobs=1).fit(X, y)
    np.testing.assert_array_equal(TreeOutputs(model, X).mean(), model.predict_proba(X))
    # RF przy n_jobs > 1 sumuje w kolejnosci konca watkow: zgodnosc tylko numeryczna.
    model.set_params(n_jobs=-1)
    np.testing.assert_allclose(TreeOutputs(model, X).mean(), model.predict_proba(X),
                               rtol=0, atol=1e-14)


@pytest.mark.parametrize("klasa", [RandomForestRegressor, ExtraTreesRegressor])
def test_lasy_sklearn_regresja(klasa):
    X, y = _regresja()
    model = klasa(n_estimators=25, random_state=0, n_jobs=1).fit(X, y)
    np.testing.assert_array_equal(TreeOutputs(model, X).mean(), model.predict(X))


# --- wyrownanie kolumn --------------------------------------------------------------------

class _SztucznyLas(ClassifierMixin, BaseEstimator):
    """Las z drzewami uczonymi na roznych podzbiorach kodow klas (wymaga tylko estimators_)."""

    def __init__(self, podzbiory=((0, 2), (1, 2), (0, 1, 2), (1,))):
        self.podzbiory = podzbiory

    def fit(self, X, y):
        self.classes_ = np.array(["a", "b", "c"])
        self.n_features_in_ = X.shape[1]
        kody = np.searchsorted(self.classes_, y)
        self.estimators_ = []
        for i, podzbior in enumerate(self.podzbiory):
            maska = np.isin(kody, podzbior)
            drzewo = DecisionTreeClassifier(max_depth=3, random_state=i)
            self.estimators_.append(drzewo.fit(X[maska], kody[maska].astype(float)))
        return self


def test_wyrownanie_kolumn_drzew_z_brakujacymi_klasami():
    X, kody = make_classification(n_samples=300, n_features=6, n_classes=3, n_informative=4,
                                  random_state=2)
    las = _SztucznyLas().fit(X, np.array(["a", "b", "c"])[kody])
    wyjscia = TreeOutputs(las, X)
    X32 = X.astype(np.float32)
    for (i, wyjscie), drzewo in zip(wyjscia.iter_tree_outputs(), las.estimators_):
        assert i == las.estimators_.index(drzewo)
        reczne = np.zeros((len(X), 3))
        reczne[:, drzewo.classes_.astype(int)] = drzewo.predict_proba(X32)
        np.testing.assert_array_equal(wyjscie, reczne)
        brakujace = np.setdiff1d(np.arange(3), drzewo.classes_.astype(int))
        assert np.all(wyjscie[:, brakujace] == 0)
    np.testing.assert_allclose(wyjscia.mean().sum(axis=1), 1.0)


def test_drzewa_nie_na_kodach_klas_daja_blad():
    X, kody = make_classification(n_samples=100, n_features=4, random_state=0)
    las = _SztucznyLas(podzbiory=((0, 1),)).fit(X, np.array(["a", "b"])[kody])
    las.estimators_[0].classes_ = np.array([0.5, 1.0])
    with pytest.raises(ValueError, match="kodach klas"):
        TreeOutputs(las, X)


# --- determinizm, paczki, bloki wierszy, pamiec -------------------------------------------

def test_wynik_niezalezny_od_n_jobs_paczki_i_blokow_wierszy(monkeypatch, hdrf_cls):
    model, X, _ = hdrf_cls
    zero = lambda o: (o == 0).astype(np.float64)
    wzorzec = TreeOutputs(model, X, n_jobs=1)
    oczekiwane = (wzorzec.mean(), wzorzec.tree_sum(transform=zero), wzorzec.prefix_means(KS))
    for n_jobs in (1, 2, -1):
        for na_watek in (1, 3):
            monkeypatch.setattr(outputs, "_TREES_PER_JOB", na_watek)
            # Druga pamiec: bloki po ok. 70 wierszy, czyli 3 bloki dla 200 obserwacji.
            paczka = min(outputs._batch_size(n_jobs), 30)
            for pamiec in (1024, paczka * 3 * 8 * 70 / 2**20):
                with config_context(working_memory=pamiec):
                    wyjscia = TreeOutputs(model, X, n_jobs=n_jobs)
                    if pamiec < 1:
                        assert len(wyjscia._row_blocks(30, 3)) == 3
                    wynik = (wyjscia.mean(), wyjscia.tree_sum(transform=zero), wyjscia.prefix_means(KS))
                for a, b in zip(wynik, oczekiwane):
                    np.testing.assert_array_equal(a, b)


def test_srednia_nie_zbiera_wyjsc_wszystkich_drzew():
    X, y = _klasyfikacja(n=20000)
    model = HDRFClassifier(40, random_state=0, n_jobs=1).fit(X, y)
    wyjscia = TreeOutputs(model, X)
    jedna_macierz = 20000 * 3 * 8
    tracemalloc.start()
    wyjscia.mean()
    szczyt = tracemalloc.get_traced_memory()[1]
    tracemalloc.reset_peak()
    with config_context(working_memory=0.05):
        wyjscia.mean()
    szczyt_bloki = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert szczyt < 8 * jedna_macierz  # wszystkie drzewa naraz: 40 macierzy
    assert szczyt_bloki < 2 * jedna_macierz


def test_iterator_liczy_leniwie(monkeypatch, hdrf_reg):
    model, X, _ = hdrf_reg
    wywolania = []
    oryginal = outputs._tree_output

    def liczacy(*args, **kwargs):
        wywolania.append(1)
        return oryginal(*args, **kwargs)

    monkeypatch.setattr(outputs, "_tree_output", liczacy)
    iterator = TreeOutputs(model, X, n_jobs=1).iter_tree_outputs()
    next(iterator)
    assert len(wywolania) == outputs._TREES_PER_JOB  # jedna paczka, nie 30 drzew


# --- wybor drzew --------------------------------------------------------------------------

def test_formy_wyboru_drzew(hdrf_cls):
    model, X, _ = hdrf_cls
    wyjscia = TreeOutputs(model, X)
    maska = np.zeros(30, dtype=bool)
    maska[[3, 7, 8]] = True
    assert wyjscia.tree_indices(5).tolist() == [0, 1, 2, 3, 4]
    assert wyjscia.tree_indices(slice(10, 16, 2)).tolist() == [10, 12, 14]
    assert wyjscia.tree_indices(maska).tolist() == [3, 7, 8]
    assert wyjscia.tree_indices([9, 2, 2]).tolist() == [9, 2, 2]
    np.testing.assert_array_equal(wyjscia.mean(maska), wyjscia.mean([3, 7, 8]))
    pojedyncze = dict(wyjscia.iter_tree_outputs([4]))[4]
    np.testing.assert_array_equal(wyjscia.mean([4, 4]), pojedyncze)
    # Inna kolejnosc: ta sama srednia z dokladnoscia do zaokraglen.
    np.testing.assert_allclose(wyjscia.mean([8, 3, 7]), wyjscia.mean([3, 7, 8]), rtol=1e-14)


@pytest.mark.parametrize("zle, blad", [
    (0, ValueError), (31, ValueError), ([], ValueError), ([0, 30], ValueError),
    ([-1], ValueError), (np.ones(29, dtype=bool), ValueError), (np.zeros(30, dtype=bool), ValueError),
    (True, TypeError), ([0.0, 1.0], TypeError), (slice(40, 50), ValueError), ([[0, 1]], ValueError),
])
def test_bledny_wybor_drzew(hdrf_cls, zle, blad):
    model, X, _ = hdrf_cls
    with pytest.raises(blad):
        TreeOutputs(model, X).tree_indices(zle)


@pytest.mark.parametrize("ks", [[], [0, 2], [3, 2], [2, 2], [1, 31], [1.0, 2.0]])
def test_bledne_ks(hdrf_cls, ks):
    model, X, _ = hdrf_cls
    with pytest.raises(ValueError):
        TreeOutputs(model, X).prefix_means(ks)


def test_prefiksy_na_podzbiorze_i_pojedyncze_k(hdrf_cls):
    model, X, _ = hdrf_cls
    wyjscia = TreeOutputs(model, X)
    wybor = [5, 1, 9, 2]
    prefiksy = wyjscia.prefix_means([1, 3], trees=wybor)
    np.testing.assert_array_equal(prefiksy[1], wyjscia.mean([5, 1, 9]))
    assert wyjscia.prefix_means(4, trees=wybor).shape == (1, len(X), 3)


# --- map_trees i tree_sum -----------------------------------------------------------------

def test_map_trees_i_tree_sum_z_transformacja(hdrf_cls):
    model, X, y = hdrf_cls
    wyjscia = TreeOutputs(model, X)
    pelne = [w for _, w in wyjscia.iter_tree_outputs()]
    assert wyjscia.map_trees(np.sum) == [w.sum() for w in pelne]
    kody = encode_targets(model.classes_, y)
    wiersze = np.arange(len(y))
    # Odsetek drzew, ktore daly prawdziwej klasie p = 0 (statystyka zer z audytu).
    zera = wyjscia.tree_sum(transform=lambda o: (o == 0).astype(float))[wiersze, kody] / 30
    reczne = np.mean([w[wiersze, kody] == 0 for w in pelne], axis=0)
    np.testing.assert_array_equal(zera, reczne)
    with pytest.raises(ValueError, match="pierwszym wymiarem"):
        wyjscia.tree_sum(transform=np.sum)
    with pytest.raises(TypeError):
        wyjscia.map_trees("nie funkcja")


# --- walidacja modelu i X -----------------------------------------------------------------

def test_walidacja_modelu_i_danych(hdrf_cls):
    model, X, y = hdrf_cls
    with pytest.raises(NotFittedError):
        TreeOutputs(RandomForestClassifier(), X)
    Y2 = np.c_[np.arange(200) % 2, np.arange(200) % 3]
    with pytest.raises(ValueError, match="wielowyjsciowe"):
        TreeOutputs(RandomForestClassifier(n_estimators=3).fit(X, Y2), X)
    gb = GradientBoostingClassifier(n_estimators=3).fit(X, np.arange(200) % 2)
    with pytest.raises(TypeError, match="DecisionTree"):
        TreeOutputs(gb, X)
    with pytest.raises(ValueError, match="features"):
        TreeOutputs(model, X[:, :5])
    with pytest.raises(ValueError, match="rzadkie"):
        TreeOutputs(model, csr_matrix(X))
    with pytest.raises(ValueError, match="infinity"):
        TreeOutputs(model, np.where(X > 2, np.inf, X))


def test_nazwy_cech_jak_w_predict():
    pd = pytest.importorskip("pandas")
    X, y = _regresja(80)
    ramka = pd.DataFrame(X, columns=[f"c{i}" for i in range(8)])
    model = HDRFRegressor(5, random_state=0).fit(ramka, y)
    np.testing.assert_array_equal(TreeOutputs(model, ramka).mean(), model.predict(ramka))
    with pytest.raises(ValueError, match="feature names"):
        TreeOutputs(model, ramka[ramka.columns[::-1]])


def test_ponowny_fit_nie_zmienia_wyjsc():
    X, y = _regresja()
    model = HDRFRegressor(10, random_state=0).fit(X, y)
    wyjscia = TreeOutputs(model, X)
    przed = wyjscia.mean()
    model.set_params(random_state=1).fit(X, y)
    np.testing.assert_array_equal(wyjscia.mean(), przed)


def test_etykiety(hdrf_cls):
    model, X, y = hdrf_cls
    kody = encode_targets(model.classes_, y)
    assert kody.dtype == np.intp and np.array_equal(model.classes_[kody], y)
    with pytest.raises(ValueError, match="spoza classes_"):
        encode_targets(model.classes_, np.array(["alfa", "omega", "zzz"]))
    with pytest.raises(ValueError):
        encode_targets(model.classes_, y.reshape(-1, 1))
    np.testing.assert_array_equal(labels_from_proba(model.classes_, TreeOutputs(model, X).mean()),
                                  model.predict(X))
