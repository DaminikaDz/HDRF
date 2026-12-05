"""Testy zgodnosci ze scikit-learn (check_estimator).

Znane niezgodnosci z wersji thesis-e1 sa oznaczone jako oczekiwane (xfail). Naprawa
w v0.1: validate_data, __sklearn_tags__ (allow_nan), check_classification_targets.
Po naprawie check przechodzi jako XPASS i trzeba usunac go z listy.
"""

from sklearn.utils.estimator_checks import parametrize_with_checks

from hdrf import HDRFClassifier, HDRFRegressor

_WSPOLNE = {
    "check_n_features_in_after_fitting": "komunikat przy zlej liczbie cech w predict (v0.1: validate_data)",
    "check_estimators_nan_inf": "brak tagu allow_nan; NaN jest obslugiwany (v0.1: __sklearn_tags__)",
    "check_fit2d_1sample": "inny komunikat bledu przy 1 probce (v0.1: validate_data)",
}
_KLASYFIKATOR = {
    "check_classifiers_regression_target": "ciagly y nie jest odrzucany (v0.1: check_classification_targets)",
}


def oczekiwane_bledy(estymator):
    if isinstance(estymator, HDRFClassifier):
        return {**_WSPOLNE, **_KLASYFIKATOR}
    return dict(_WSPOLNE)


@parametrize_with_checks(
    [HDRFClassifier(n_estimators=5, random_state=0), HDRFRegressor(n_estimators=5, random_state=0)],
    expected_failed_checks=oczekiwane_bledy,
)
def test_zgodnosc_ze_sklearn(estimator, check):
    check(estimator)
