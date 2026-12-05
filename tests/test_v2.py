"""Rozklady v3: tryby zlozonosci, F4+F1 dla max_features, BR, srodek empiryczny."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification, make_regression

from hdrf import HDRFClassifier, HDRFRegressor, SamplingConfig, empirical_center
from hdrf.sampling import depth_bounds, log_uniform_int, sample_params


def _classification():
    return make_classification(n_samples=300, n_features=16, random_state=19)


def test_streams_do_not_shift_across_ablations():
    X, y = _classification()
    a = HDRFClassifier(18, randomize=("max_features",), random_state=42).fit(X, y)
    b = HDRFClassifier(18, randomize=("max_features", "criterion"), random_state=42).fit(X, y)
    assert [p["max_features"] for p in a.tree_params_] == [p["max_features"] for p in b.tree_params_]
    assert a.bootstrap_info_ == b.bootstrap_info_
    assert a.tree_seeds_ == b.tree_seeds_


def test_log_uniform_int_endpoints_not_halved():
    rng = np.random.default_rng(0)
    counts = Counter(log_uniform_int(rng, 1, 10) for _ in range(200000))
    for k in range(1, 11):
        expected = np.log((k + 1) / k) / np.log(11)
        assert abs(counts[k] / 200000 - expected) < 0.005


def test_complexity_modes_never_limit_twice():
    rng = np.random.default_rng(1)
    cfg = SamplingConfig().resolve("classification")
    modes = Counter()
    for _ in range(5000):
        p = sample_params(rng, "classification", 10000, 20, ("complexity",), cfg, d_full=30)
        modes[p["mode"]] += 1
        assert p["min_samples_split"] == 2
        if p["mode"] == "depth":
            assert p["min_samples_leaf"] == 1
            assert p["max_depth"] is None or 14 <= p["max_depth"] < 30
        else:
            assert p["max_depth"] is None and 1 <= p["min_samples_leaf"] <= cfg.leaf_max
    assert abs(modes["depth"] / 5000 - cfg.depth_mode_prob) < 0.03
    assert depth_bounds(10000, 30, cfg) == (14, 30)
    assert depth_bounds(10000, 10, cfg) == (10, 10)


def test_max_features_range_and_mass_at_p():
    rng = np.random.default_rng(2)
    for task in ("classification", "regression"):
        for a, w in ((2.0, 0.65), (4.0, 0.3)):
            cfg = SamplingConfig(features_down=a, features_full_prob=w)
            ks = np.array([sample_params(rng, task, 1000, 100, ("max_features",), cfg)["max_features"]
                           for _ in range(8000)])
            assert ks.min() == int(np.ceil(100 / a)) and ks.max() == 100
            assert abs(np.mean(ks == 100) - w) < 0.02
            # Reszta jednostajnie na {ceil(p/a), ..., p-1}: srednia w srodku zakresu.
            rest = ks[ks < 100]
            assert abs(rest.mean() - (np.ceil(100 / a) + 99) / 2) < 1.5
            # Wariant 'log': polowa ponizej sredniej geometrycznej p/a i p.
            cfg_log = SamplingConfig(features_down=a, features_full_prob=w, features_distribution="log")
            ks = np.array([sample_params(rng, task, 1000, 100, ("max_features",), cfg_log)["max_features"]
                           for _ in range(8000)])
            rest = ks[ks < 100]
            assert abs(np.mean(rest < 100 / np.sqrt(a)) - 0.5) < 0.04


def test_max_features_small_p():
    rng = np.random.default_rng(3)
    for p in (1, 2, 3):
        ks = {sample_params(rng, "regression", 100, p, ("max_features",))["max_features"]
              for _ in range(500)}
        assert ks <= set(range(1, p + 1)) and p in ks


def test_fixed_params_and_defaults():
    X, y = _classification()
    m = HDRFClassifier(5, randomize=(), random_state=0).fit(X, y)
    assert all(p["max_features"] == 4 and p["max_depth"] is None for p in m.tree_params_)
    m = HDRFClassifier(5, randomize=(), random_state=0,
                       fixed_params={"min_samples_leaf": 3, "max_samples": 0.8}).fit(X, y)
    assert all(p["min_samples_leaf"] == 3 for p in m.tree_params_)
    assert all(info["size"] == 240 for info in m.bootstrap_info_)
    with pytest.raises(ValueError):
        HDRFClassifier(5, fixed_params={"bogus": 1}).fit(X, y)


def test_d_full_estimated_only_for_complexity():
    X, y = _classification()
    assert HDRFClassifier(5, randomize=("criterion",), random_state=0).fit(X, y).d_full_ is None
    m = HDRFClassifier(5, random_state=0).fit(X, y)
    assert m.d_full_ >= 1


def test_bootstrap_ratio_above_one():
    X, y = _classification()
    cfg = SamplingConfig(bootstrap_bounds=(1.5, 1.5))
    m = HDRFClassifier(n_estimators=10, random_state=17, sampling_config=cfg).fit(X, y)
    assert all(info["size"] == 450 for info in m.bootstrap_info_)


def test_empirical_center():
    X, y = _classification()
    ref = HDRFClassifier(40, random_state=0, n_jobs=2).fit(X, y)
    for limit in ("leaves", "leaf", "depth"):
        center, info = empirical_center(X, y, "classification", reference=ref, limit=limit)
        assert center["criterion"] == "gini"
        assert center["max_features"] == X.shape[1]
        assert 0.7 <= center["max_samples"] <= 1.0
        assert info["target_leaves"] > 1
        model = HDRFClassifier(5, randomize=(), fixed_params=center, random_state=0).fit(X, y)
        assert np.isfinite(model.predict_proba(X)).all()
        if limit == "leaves":
            assert center["max_leaf_nodes"] == round(info["target_leaves"])
            assert all(t.get_n_leaves() <= center["max_leaf_nodes"] for t in model.estimators_)


def test_depth_log_full_has_fat_tail_at_full_tree():
    rng = np.random.default_rng(0)
    cfg = SamplingConfig(depth_mode_prob=1.0, depth_distribution="log_full")
    draws = [sample_params(rng, "classification", 10000, 10, ("complexity",), config=cfg,
                           d_full=30)["max_depth"] for _ in range(20000)]
    counts = Counter(draws)
    assert set(counts) <= set(range(14, 30)) | {None}
    assert counts[None] / len(draws) == pytest.approx(np.log(2) / np.log(18), abs=0.01)
    assert counts[None] > counts[29] > counts[20] > counts[14]


def test_sklearn_clone_with_config():
    cfg = SamplingConfig(features_down=3.0)
    m = HDRFRegressor(n_estimators=11, sampling_config=cfg, fixed_params={"min_samples_leaf": 2})
    assert clone(m).get_params() == m.get_params()


def test_input_validation():
    X, y = _classification()
    with pytest.raises(ValueError):
        SamplingConfig(bootstrap_bounds=(0, 2))
    with pytest.raises(ValueError):
        SamplingConfig(features_down=0.5)
    with pytest.raises(ValueError):
        SamplingConfig(features_full_prob=1.5)
    with pytest.raises(ValueError):
        HDRFClassifier(random_state=-1).fit(X, y)
    with pytest.raises(ValueError):
        HDRFClassifier(sampling_config={}).fit(X, y)
    Xr, yr = make_regression(n_samples=120, n_features=5, random_state=1)
    HDRFRegressor(5, random_state=0, sampling_config=replace(SamplingConfig(), features_down=3.0)).fit(Xr, yr)


def test_splitter_group():
    X, y = _classification()
    base = HDRFClassifier(30, random_state=3,
                          sampling_config=SamplingConfig(splitter_random_prob=0.0)).fit(X, y)
    assert all(p["splitter"] == "best" for p in base.tree_params_)
    cfg = SamplingConfig(splitter_random_prob=0.5)
    mixed = HDRFClassifier(30, random_state=3, sampling_config=cfg).fit(X, y)
    kinds = {p["splitter"] for p in mixed.tree_params_}
    assert kinds == {"best", "random"}
    assert {t.splitter for t in mixed.estimators_} == kinds
    # Pozostale grupy i D_full nie zmieniaja sie po wlaczeniu losowego splittera.
    strip = lambda ps: [{k: v for k, v in p.items() if k != "splitter"} for p in ps]
    assert strip(base.tree_params_) == strip(mixed.tree_params_)
    assert base.d_full_ == mixed.d_full_


def test_seed_streams_backward_compatible():
    root = np.random.SeedSequence(42)
    old = root.spawn(7)
    new = np.random.SeedSequence(42).spawn(8)
    assert all(a.generate_state(2).tolist() == b.generate_state(2).tolist()
               for a, b in zip(old, new))


def test_signal_rule_off_by_default_and_paired():
    X, y = _classification()
    base = HDRFClassifier(20, random_state=3).fit(X, y)
    assert base.signal_ is None and base.sampling_config_ == SamplingConfig.preset("classic")
    for rule, leaf, depth in [("leaf", 2, 0.5), ("leaf_depth", 2, 0.7)]:
        cfg = SamplingConfig(signal_rule=rule, signal_threshold=0.0)  # zawsze "silny sygnal"
        m = HDRFClassifier(20, random_state=3, sampling_config=cfg).fit(X, y)
        assert 0 <= m.signal_ <= 1
        assert m.sampling_config_.leaf_max == leaf
        assert m.sampling_config_.depth_mode_prob == depth
        # Pozostale strumienie bez zmian: te same K, bootstrapy, ziarna, D_full.
        assert [p["max_features"] for p in m.tree_params_] == [p["max_features"] for p in base.tree_params_]
        assert m.bootstrap_info_ == base.bootstrap_info_ and m.d_full_ == base.d_full_
    weak = HDRFClassifier(20, random_state=3,
                          sampling_config=SamplingConfig(signal_rule="leaf", signal_threshold=1.01)).fit(X, y)
    assert weak.sampling_config_.leaf_max == 12


def test_signal_estimate_tracks_noise():
    from hdrf.forest import estimate_signal
    from sklearn.tree import DecisionTreeRegressor
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 5))
    clean = X[:, 0] * 3 + X[:, 1]
    seq = np.random.SeedSequence(1)
    s_clean = estimate_signal(DecisionTreeRegressor, X.astype(np.float32), clean, "regression", 30, seq)
    s_noisy = estimate_signal(DecisionTreeRegressor, X.astype(np.float32),
                              clean + rng.normal(scale=6, size=600), "regression", 30, seq)
    assert s_clean > 0.8 and s_noisy < 0.4


def _draw(cfg, group, n=20000, task="classification", n_samples=10000, p=100, d_full=30, seed=0):
    rng = np.random.default_rng(seed)
    return [sample_params(rng, task, n_samples, p, (group,), cfg, d_full=d_full) for _ in range(n)]


def test_narrow_depth_and_leaf():
    probs = (0.8, 0.17, 0.03)
    depth = Counter(d["max_depth"] for d in _draw(SamplingConfig(depth_mode_prob=1.0,
                                                                  depth_distribution="narrow"), "complexity"))
    for value, prob in zip((None, 29, 28), probs):  # None = pelne drzewo (D_full = 30)
        assert abs(depth[value] / 20000 - prob) < 0.01
    leaf = Counter(d["min_samples_leaf"] for d in _draw(SamplingConfig(depth_mode_prob=0.0,
                                                                        leaf_distribution="narrow"), "complexity"))
    assert set(leaf) == {1, 2, 3}
    for value, prob in zip((1, 2, 3), probs):
        assert abs(leaf[value] / 20000 - prob) < 0.01
    # Przyciecie do zakresu: leaf_max = 2, d_min = D_full - 1.
    leaf = {d["min_samples_leaf"] for d in _draw(SamplingConfig(depth_mode_prob=0.0, leaf_max=2,
                                                                 leaf_distribution="narrow"), "complexity", 2000)}
    assert leaf == {1, 2}
    depth = {d["max_depth"] for d in _draw(SamplingConfig(depth_mode_prob=1.0, depth_distribution="narrow"),
                                           "complexity", 2000, n_samples=2**29)}
    assert depth == {None, 29}


def test_leaf_uniform_and_low_coef_zero():
    leaf = Counter(d["min_samples_leaf"] for d in _draw(SamplingConfig(depth_mode_prob=0.0,
                                                                        leaf_distribution="uniform"), "complexity"))
    assert set(leaf) == set(range(1, 6)) and all(abs(c / 20000 - 0.2) < 0.01 for c in leaf.values())
    depths = [d["max_depth"] for d in _draw(SamplingConfig(depth_mode_prob=1.0, depth_distribution="uniform",
                                                            depth_low_coef=0.0), "complexity")]
    assert min(d for d in depths if d is not None) == 1
    assert depth_bounds(10000, 30, SamplingConfig(depth_low_coef=0.0)) == (1, 30)


def test_joint_complexity_scheme():
    draws = _draw(SamplingConfig(complexity_scheme="joint"), "complexity")
    assert {d["mode"] for d in draws} == {"joint"}
    full_depth = np.mean([d["max_depth"] is None for d in draws])
    leaf_one = np.mean([d["min_samples_leaf"] == 1 for d in draws])
    both = np.mean([d["max_depth"] is None and d["min_samples_leaf"] == 1 for d in draws])
    assert abs(full_depth - np.log(2) / np.log(18)) < 0.01 and abs(leaf_one - np.log(2) / np.log(6)) < 0.01
    assert abs(both - full_depth * leaf_one) < 0.01  # niezaleznie


def test_features_distributions_without_spike():
    for dist in ("uniform_full", "reverse_log"):
        ks = np.array([d["max_features"] for d in _draw(SamplingConfig(features_full_prob=0.0,
                                                                        features_distribution=dist),
                                                         "max_features")])
        assert ks.min() == 50 and ks.max() == 100
        if dist == "uniform_full":
            assert abs(np.mean(ks == 100) - 1 / 51) < 0.005
        else:  # p + 1 - K log-jednostajne na {1, ..., 51}: masa przy p
            assert abs(np.mean(ks == 100) - np.log(2) / np.log(52)) < 0.01
            assert np.mean(ks >= 90) > 0.5


def test_bootstrap_triangular_high():
    br = np.array([d["max_samples"] for d in _draw(SamplingConfig(bootstrap_distribution="triangular_high",
                                                                  bootstrap_bounds=(0.7, 1.0)),
                                                   "max_samples")])
    assert br.min() >= 0.7 and br.max() <= 1.0
    assert abs(br.mean() - (0.7 + 2 * 1.0) / 3) < 0.003


def test_features_around_default_and_full_range():
    import numpy as np
    from dataclasses import replace
    from hdrf import SamplingConfig
    from hdrf.sampling import sample_features
    base = SamplingConfig(features_full_prob=0.0)
    rng = np.random.default_rng(0)
    around = replace(base, features_distribution="around_default")
    k = [sample_features(rng, 50, around, "classification") for _ in range(2000)]
    assert min(k) == 4 and max(k) == 14  # [sqrt(50)/2, 2 sqrt(50)]
    k = [sample_features(rng, 30, around, "regression") for _ in range(2000)]
    assert min(k) == 5 and max(k) == 20  # [p/6, 2p/3]
    full = replace(base, features_distribution="uniform_full", features_down=float("inf"))
    k = [sample_features(rng, 30, full) for _ in range(5000)]
    assert min(k) == 1 and max(k) == 30


def test_default_config_is_final_asym_model():
    # Model koncowy (30.11.2026): klasyfikacja jak klasyczny, regresja P(depth) = 0,7, L_max = 3.
    Xc, yc = make_classification(n_samples=120, n_features=5, random_state=0)
    Xr, yr = make_regression(n_samples=120, n_features=5, random_state=0)
    c = HDRFClassifier(5, random_state=0).fit(Xc, yc).sampling_config_
    r = HDRFRegressor(5, random_state=0).fit(Xr, yr).sampling_config_
    assert c == SamplingConfig.preset("classic")
    assert (r.depth_mode_prob, r.leaf_max) == (0.7, 3)
    assert replace(r, depth_mode_prob=0.5, leaf_max=5) == SamplingConfig.preset("classic")
