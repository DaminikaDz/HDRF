"""SamplingConfig: pola zalezne od zadania (None), presety, sampling_config_."""

from dataclasses import replace

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification, make_regression

from hdrf import HDRFClassifier, HDRFRegressor, SamplingConfig, default_config
from hdrf.sampling import sample_params


def _regresja():
    return make_regression(n_samples=150, n_features=6, noise=5, random_state=0)


def _klasyfikacja():
    return make_classification(n_samples=150, n_features=6, random_state=0)


def test_domyslnie_pola_zadania_sa_none():
    cfg = SamplingConfig()
    assert cfg.depth_mode_prob is None and cfg.leaf_max is None and not cfg.is_resolved()


@pytest.mark.parametrize("task, depth, leaf", [("classification", 0.5, 5), ("regression", 0.7, 3)])
def test_resolve_i_default_config(task, depth, leaf):
    cfg = SamplingConfig().resolve(task)
    assert (cfg.depth_mode_prob, cfg.leaf_max) == (depth, leaf) and cfg.is_resolved()
    assert default_config(task) == cfg
    # Rozwiazanie jest idempotentne i nie nadpisuje jawnych wartosci.
    assert cfg.resolve(task) is cfg
    jawna = SamplingConfig(depth_mode_prob=0.2).resolve(task)
    assert (jawna.depth_mode_prob, jawna.leaf_max) == (0.2, leaf)


def test_czesciowa_konfiguracja_w_regresji_zachowuje_stale_regresji():
    """Blad z audytu: SamplingConfig(features_down=3) w regresji dawal P(depth) = 0,5 i L_max = 5."""
    X, y = _regresja()
    model = HDRFRegressor(10, random_state=0, sampling_config=SamplingConfig(features_down=3.0)).fit(X, y)
    cfg = model.sampling_config_
    assert (cfg.depth_mode_prob, cfg.leaf_max, cfg.features_down) == (0.7, 3, 3.0)
    assert all(p["min_samples_leaf"] <= 3 for p in model.tree_params_)


def test_brak_konfiguracji_rowna_sie_pustej_konfiguracji():
    X, y = _regresja()
    a = HDRFRegressor(10, random_state=4).fit(X, y)
    b = HDRFRegressor(10, random_state=4, sampling_config=SamplingConfig()).fit(X, y)
    assert a.tree_params_ == b.tree_params_ and a.sampling_config_ == b.sampling_config_
    np.testing.assert_array_equal(a.predict(X), b.predict(X))


def test_preset_classic_daje_klasyczne_stale_w_obu_zadaniach():
    classic = SamplingConfig.preset("classic")
    for task in ("classification", "regression"):
        cfg = classic.resolve(task)
        assert (cfg.depth_mode_prob, cfg.leaf_max) == (0.5, 5)
    assert SamplingConfig.preset("classic", leaf_max=7).leaf_max == 7
    assert SamplingConfig.preset("final") == SamplingConfig()
    with pytest.raises(ValueError, match="Nieznany preset"):
        SamplingConfig.preset("asym")


def test_w_klasyfikacji_final_rowna_sie_classic():
    X, y = _klasyfikacja()
    a = HDRFClassifier(10, random_state=1).fit(X, y)
    b = HDRFClassifier(10, random_state=1, sampling_config=SamplingConfig.preset("classic")).fit(X, y)
    assert a.tree_params_ == b.tree_params_
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))


def test_fit_nie_zmienia_parametru_i_klon_jest_zgodny():
    X, y = _regresja()
    cfg = SamplingConfig(features_down=3.0)
    model = HDRFRegressor(5, random_state=0, sampling_config=cfg)
    model.fit(X, y)
    assert model.sampling_config is cfg and cfg.leaf_max is None
    assert clone(model).get_params()["sampling_config"] == cfg


def test_sampler_bez_konfiguracji_uzywa_stalych_zadania():
    rng = np.random.default_rng(0)
    leafs = {sample_params(rng, "regression", 1000, 5, ("complexity",), d_full=20)["min_samples_leaf"]
             for _ in range(2000)}
    assert leafs == {1, 2, 3}


def test_walidacja_pol_zadania():
    with pytest.raises(ValueError):
        SamplingConfig(leaf_max=0)
    with pytest.raises(ValueError):
        SamplingConfig(depth_mode_prob=1.5)
    with pytest.raises(ValueError):
        SamplingConfig().resolve("ranking")
    assert replace(SamplingConfig(), leaf_max=None).leaf_max is None
