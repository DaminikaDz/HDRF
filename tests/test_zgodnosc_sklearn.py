"""Testy zgodnosci ze scikit-learn (check_estimator) i atrybutow walidacji wejscia.

Od v0.1 testy check_estimator przechodza; jedyny wyjatek to rownowaznosc wag (ponizej).
"""

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.utils.estimator_checks import parametrize_with_checks

from hdrf import HDRFClassifier, HDRFRegressor


def _oczekiwane_niezgodnosci(estimator):
    # Jak RandomForest w scikit-learn: bootstrap losuje wiersze z rownym prawdopodobienstwem,
    # wiec waga calkowita k nie jest rownowazna k kopiom wiersza (inne n i inne losowania).
    return {"check_sample_weight_equivalence_on_dense_data":
            "sample_weight nie jest rownowazne powtarzaniu wierszy (bootstrap jak w RandomForest)"}


@parametrize_with_checks(
    [HDRFClassifier(n_estimators=5, random_state=0), HDRFRegressor(n_estimators=5, random_state=0)],
    expected_failed_checks=_oczekiwane_niezgodnosci,
)
def test_zgodnosc_ze_sklearn(estimator, check):
    check(estimator)


def test_n_classes_i_kolejnosc_klas():
    X, y = make_classification(n_samples=120, n_features=5, n_classes=3, n_informative=3, random_state=0)
    etykiety = np.array(["z", "a", "m"])[y]
    model = HDRFClassifier(5, random_state=0).fit(X, etykiety)
    assert model.n_classes_ == 3
    assert model.classes_.tolist() == ["a", "m", "z"]


def test_feature_names_in_z_dataframe():
    pd = pytest.importorskip("pandas")
    X, y = make_regression(n_samples=80, n_features=4, random_state=0)
    ramka = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    model = HDRFRegressor(5, random_state=0).fit(ramka, y)
    assert model.feature_names_in_.tolist() == ["a", "b", "c", "d"]
    # Te same liczby bez nazw: identyczne predykcje, ostrzezenie o brakujacych nazwach.
    with pytest.warns(UserWarning, match="feature names"):
        np.testing.assert_array_equal(model.predict(X), model.predict(ramka))
    with pytest.raises(ValueError, match="feature names"):
        model.predict(ramka[["b", "a", "c", "d"]])
    # Uczenie na tablicy usuwa nazwy z poprzedniego fit.
    assert not hasattr(model.fit(X, y), "feature_names_in_")


def test_komunikaty_walidacji():
    X, y = make_classification(n_samples=60, n_features=4, random_state=0)
    model = HDRFClassifier(5, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="X has 3 features"):
        model.predict(X[:, :3])
    with pytest.raises(ValueError, match="Unknown label type"):
        HDRFClassifier(5).fit(X, np.linspace(0, 1, 60))
    with pytest.raises(ValueError, match="1 sample"):
        HDRFRegressor(5).fit(X[:1], [0.5])
    with pytest.raises(ValueError, match="infinity"):
        HDRFRegressor(5).fit(np.where(X > 2, np.inf, X), np.zeros(60))
