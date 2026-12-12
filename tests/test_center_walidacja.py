"""RF ze srodka bez gotowego modelu odniesienia i walidacja argumentow estymatorow."""

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression

from hdrf import HDRFClassifier, HDRFRegressor, empirical_center


def test_center_trains_pilot_reference_when_missing():
    X, y = make_regression(n_samples=200, n_features=6, noise=3, random_state=0)
    center, info = empirical_center(X, y, "regression", n_reference_trees=20, random_state=1)
    assert info["target_leaves"] > 1 and info["d_full"] >= 1
    assert center["max_leaf_nodes"] == max(2, round(info["target_leaves"]))
    assert center["max_features"] <= X.shape[1] and center["max_samples"] == 1.0


def test_center_rejects_bad_limit_and_reference_without_complexity():
    X, y = make_classification(n_samples=150, n_features=5, random_state=0)
    with pytest.raises(ValueError, match="limit"):
        empirical_center(X, y, "classification", limit="nodes")
    ref = HDRFClassifier(5, randomize=("criterion",), random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="complexity"):
        empirical_center(X, y, "classification", reference=ref)


@pytest.mark.parametrize("randomize", ["criterion", 5])
def test_randomize_must_be_sequence_of_names(randomize):
    X, y = make_classification(n_samples=100, n_features=5, random_state=0)
    with pytest.raises(ValueError, match="randomize"):
        HDRFClassifier(5, randomize=randomize).fit(X, y)


def test_prediction_rejects_wrong_number_of_features():
    X, y = make_regression(n_samples=100, n_features=5, random_state=0)
    model = HDRFRegressor(5, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="cech"):
        model.predict(X[:, :4])
    with pytest.raises(ValueError, match="n_trees"):
        model.predict(X, n_trees=0)
    assert np.isfinite(model.predict(X, n_trees=5)).all()
