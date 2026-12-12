"""Funkcje samplera (hdrf.sampling) i rozklady modelu koncowego (default_config)."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from hdrf import SamplingConfig, default_config, default_params
from hdrf.sampling import (
    HYPERPARAMETERS, apply_signal_rule, depth_bounds, log_uniform_int, sample_bootstrap,
    sample_leaf, sample_params, sklearn_max_features, tree_kwargs,
)


def test_default_params_are_sklearn_defaults():
    cls = default_params("classification", 500, 10)
    assert cls["max_features"] == 3 and cls["criterion"] == "gini"
    reg = default_params("regression", 500, 10)
    assert reg["max_features"] == 10 and reg["criterion"] == "squared_error"
    for p in (cls, reg):
        assert p["max_depth"] is None and p["min_samples_leaf"] == 1 and p["min_samples_split"] == 2
        assert p["splitter"] == "best" and p["max_samples"] == 1.0 and p["max_leaf_nodes"] is None
    assert sklearn_max_features("classification", 1) == 1
    assert sklearn_max_features("classification", 99) == 9


@pytest.mark.parametrize("args", [("clustering", 100, 5), ("regression", 1, 5), ("regression", 100, 0)])
def test_default_params_rejects_bad_input(args):
    with pytest.raises(ValueError):
        default_params(*args)


def test_default_config_rejects_unknown_task():
    with pytest.raises(ValueError):
        default_config("ranking")


@pytest.mark.parametrize("change", [
    {"depth_mode_prob": 1.5}, {"splitter_random_prob": -0.1}, {"leaf_max": 0}, {"leaf_max": 2.5},
    {"n_pilot_trees": 0}, {"depth_low_coef": -1.0}, {"narrow_probs": (0.5, 0.2)},
    {"classification_criteria": ()}, {"depth_distribution": "normal"}, {"leaf_distribution": "exp"},
    {"complexity_scheme": "both"}, {"features_distribution": "sqrt"}, {"features_around": (2.0, 1.0)},
    {"bootstrap_bounds": (1.2, 1.0)}, {"bootstrap_distribution": "beta"}, {"signal_rule": "always"},
    {"signal_depth_prob": (0.3, 1.2)}, {"signal_leaf_max": (0, 2)}, {"n_signal_trees": 0},
])
def test_config_validation(change):
    with pytest.raises(ValueError):
        SamplingConfig(**change)


def test_sample_params_errors():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="d_full"):
        sample_params(rng, "classification", 100, 5, ("complexity",))
    with pytest.raises(ValueError, match="Nieznane hiperparametry"):
        sample_params(rng, "classification", 100, 5, ("max_leaf_nodes",))
    with pytest.raises(ValueError, match="fixed_params"):
        sample_params(rng, "classification", 100, 5, (), fixed={"n_estimators": 3})


def test_tree_kwargs_accepted_by_sklearn_tree():
    params = sample_params(np.random.default_rng(1), "classification", 1000, 8, HYPERPARAMETERS,
                           config=default_config("classification"), d_full=12)
    kwargs = tree_kwargs(params)
    assert "max_samples" not in kwargs and "mode" not in kwargs
    DecisionTreeClassifier(**kwargs)  # nie rzuca wyjatku: same poprawne argumenty drzewa


def test_depth_bounds():
    cfg = SamplingConfig()
    assert depth_bounds(1024, 25, cfg) == (10, 25)       # d_min = ceil(log2 n)
    assert depth_bounds(1000, 25, cfg) == (10, 25)
    assert depth_bounds(1000, 6, cfg) == (6, 6)          # d_min nie wieksze niz D_full
    assert depth_bounds(2, 4, cfg) == (1, 4)
    assert depth_bounds(1000, 25, replace(cfg, depth_low_coef=0.0)) == (1, 25)


def test_log_uniform_int_degenerate_and_range():
    rng = np.random.default_rng(2)
    assert log_uniform_int(rng, 4, 4) == 4
    draws = {log_uniform_int(rng, 3, 7) for _ in range(3000)}
    assert draws == set(range(3, 8))


@pytest.mark.parametrize("leaf_max", [3, 5])
def test_leaf_log_uniform_probabilities(leaf_max):
    """P(L = l) = ln((l+1)/l) / ln(L_max + 1); L_max = 5 (klas.) i 3 (regr.)."""
    rng = np.random.default_rng(3)
    cfg = SamplingConfig(leaf_max=leaf_max)
    counts = Counter(sample_leaf(rng, cfg) for _ in range(60000))
    assert set(counts) == set(range(1, leaf_max + 1))
    for leaf in range(1, leaf_max + 1):
        expected = np.log((leaf + 1) / leaf) / np.log(leaf_max + 1)
        assert counts[leaf] / 60000 == pytest.approx(expected, abs=0.01)


def test_sample_bootstrap_bounds():
    rng = np.random.default_rng(4)
    assert sample_bootstrap(rng, SamplingConfig()) == 1.0  # model koncowy: BR = 1
    draws = [sample_bootstrap(rng, SamplingConfig(bootstrap_bounds=(0.7, 1.3))) for _ in range(2000)]
    assert 0.7 <= min(draws) and max(draws) <= 1.3
    assert np.mean(draws) == pytest.approx(1.0, abs=0.02)


def test_apply_signal_rule():
    cfg = SamplingConfig()
    assert apply_signal_rule(cfg, 0.9) is cfg  # signal_rule='none': bez zmian
    leaf = SamplingConfig(signal_rule="leaf", signal_threshold=0.8)
    assert apply_signal_rule(leaf, 0.5).leaf_max == 12
    assert apply_signal_rule(leaf, 0.8).leaf_max == 2
    both = SamplingConfig(signal_rule="leaf_depth", signal_threshold=0.8)
    assert apply_signal_rule(both, 0.5).depth_mode_prob == 0.3
    assert apply_signal_rule(both, 0.9).depth_mode_prob == 0.7


@pytest.mark.parametrize("task, depth_prob, leaf_max, criteria", [
    ("classification", 0.5, 5, {"gini", "entropy"}),
    ("regression", 0.7, 3, {"squared_error", "friedman_mse"}),
])
def test_final_model_distributions(task, depth_prob, leaf_max, criteria):
    """Rozklady ostatecznego HDRF (tabela rozkladow z dokumentu) na 20 000 losowaniach."""
    rng = np.random.default_rng(5)
    n, p, d_full = 5000, 40, 25
    cfg = default_config(task)
    draws = [sample_params(rng, task, n, p, HYPERPARAMETERS, config=cfg, d_full=d_full)
             for _ in range(20000)]
    modes = Counter(d["mode"] for d in draws)
    assert modes["depth"] / len(draws) == pytest.approx(depth_prob, abs=0.015)
    leaves = {d["min_samples_leaf"] for d in draws if d["mode"] == "leaf"}
    assert leaves == set(range(1, leaf_max + 1))
    d_min = int(np.ceil(np.log2(n)))
    depths = [d["max_depth"] for d in draws if d["mode"] == "depth"]
    assert {d for d in depths if d is not None} <= set(range(d_min, d_full))
    # D_full + 1 - d log-jednostajne na {1, ..., D_full - d_min + 1}: pelne drzewo najczestsze.
    full_share = np.mean([d is None for d in depths])
    assert full_share == pytest.approx(np.log(2) / np.log(d_full - d_min + 2), abs=0.015)
    assert np.mean([d["splitter"] == "random" for d in draws]) == pytest.approx(0.5, abs=0.015)
    ks = np.array([d["max_features"] for d in draws])
    assert np.mean(ks == p) == pytest.approx(0.65, abs=0.015)
    assert set(ks[ks < p]) == set(range(p // 2, p))
    assert {d["criterion"] for d in draws} == criteria
    assert {d["max_samples"] for d in draws} == {1.0}
