"""Testy hdrf.inspection.tree_table."""

import dataclasses
import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import (
    ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeClassifier

from hdrf import HDRFClassifier, HDRFRegressor, SamplingConfig
from hdrf.diagnostics import tree_diagnostics
from hdrf.forest import bootstrap_weights
from hdrf.inspection import TREE_COLUMNS, TreeTable, tree_table

pd = pytest.importorskip("pandas")


@pytest.fixture(scope="module")
def dane_klas():
    X, y = make_classification(n_samples=300, n_features=8, n_informative=5, n_classes=3,
                               random_state=0)
    return X, y


@pytest.fixture(scope="module")
def hdrf_klas(dane_klas):
    X, y = dane_klas
    return HDRFClassifier(n_estimators=40, random_state=1).fit(X, y)


@pytest.fixture(scope="module")
def hdrf_reg():
    X, y = make_regression(n_samples=250, n_features=6, noise=5, random_state=0)
    return HDRFRegressor(n_estimators=30, random_state=2).fit(X, y)


@pytest.mark.parametrize("nazwa", ["hdrf_klas", "hdrf_reg"])
def test_hdrf_kolumny_jak_atrybuty_modelu(nazwa, request):
    model = request.getfixturevalue(nazwa)
    t = tree_table(model)
    c = t.columns
    assert isinstance(t, TreeTable) and tuple(c) == TREE_COLUMNS
    assert t.n_trees == len(model.estimators_) and t.estimator == type(model).__name__
    assert t.task == model._task and t.d_full == model.d_full_
    assert t.n_train == model.bootstrap_info_[0]["train_size"]
    np.testing.assert_array_equal(c["tree_index"], np.arange(t.n_trees))
    for i, (tree, p, info, seed) in enumerate(zip(model.estimators_, model.tree_params_,
                                                  model.bootstrap_info_, model.tree_seeds_)):
        for key in ("mode", "max_depth", "min_samples_leaf", "max_leaf_nodes", "criterion",
                    "splitter", "max_features", "max_samples"):
            assert c[key][i] == p[key], key
        assert c["bootstrap_size"][i] == info["size"]
        assert c["bootstrap_seed"][i] == info["seed"]
        assert c["tree_seed"][i] == seed
        assert c["depth"][i] == tree.get_depth()
        assert c["n_leaves"][i] == tree.get_n_leaves()
        assert c["n_nodes"][i] == tree.tree_.node_count
    # Losowanie complexity daje oba tryby, a max_depth = None oznacza pelne drzewo.
    assert set(c["mode"]) == {"depth", "leaf"}
    assert any(v is None for v in c["max_depth"])


def test_mediany_jak_w_e1(hdrf_klas):
    """median_leaves i median_depth liczone w e1.evaluate (tag thesis-e1, e1.py:105-108)."""
    leaves = [t.get_n_leaves() for t in hdrf_klas.estimators_]
    depths = [t.get_depth() for t in hdrf_klas.estimators_]
    c = tree_table(hdrf_klas).columns
    assert float(np.median(c["n_leaves"])) == float(np.median(leaves))
    assert float(np.median(c["depth"])) == float(np.median(depths))


def test_n_inbag_z_bootstrapu_i_wag(dane_klas):
    X, y = dane_klas
    wagi = np.ones(len(y))
    wagi[::7] = 0.0
    config = SamplingConfig(bootstrap_bounds=(0.6, 1.6))  # BR takze > 1
    model = HDRFClassifier(n_estimators=25, random_state=3, sampling_config=config)
    model.fit(X, y, sample_weight=wagi)
    c = tree_table(model).columns
    assert (c["max_samples"] > 1).any() and (c["max_samples"] < 1).any()
    for i, info in enumerate(model.bootstrap_info_):
        liczby = bootstrap_weights(info["seed"], info["size"], info["train_size"])
        assert c["n_inbag"][i] == int(((liczby * wagi) > 0).sum())
        assert c["bootstrap_size"][i] == max(1, int(round(c["max_samples"][i] * len(y))))
    bez_wag = HDRFClassifier(n_estimators=10, random_state=3).fit(X, y)
    for n_inbag, info in zip(tree_table(bez_wag).columns["n_inbag"], bez_wag.bootstrap_info_):
        liczby = bootstrap_weights(info["seed"], info["size"], info["train_size"])
        assert n_inbag == int((liczby > 0).sum())


def test_odtworzenie_drzewa_z_tabeli(hdrf_klas, dane_klas):
    """Wiersz tabeli (parametry, ziarna, bootstrap) wystarcza do odtworzenia drzewa."""
    X, y = dane_klas
    t = tree_table(hdrf_klas)
    kody = np.unique(y, return_inverse=True)[1].astype(np.float64)
    for i in (0, 7, 23):
        row = {name: t.columns[name][i] for name in TREE_COLUMNS}
        wagi = bootstrap_weights(row["bootstrap_seed"], row["bootstrap_size"], t.n_train)
        drzewo = DecisionTreeClassifier(
            max_depth=row["max_depth"], min_samples_leaf=row["min_samples_leaf"],
            max_leaf_nodes=row["max_leaf_nodes"], criterion=row["criterion"],
            splitter=row["splitter"], max_features=row["max_features"],
            random_state=row["tree_seed"],
        ).fit(X.astype(np.float32), kody, sample_weight=wagi)
        oryginal = hdrf_klas.estimators_[i].tree_
        np.testing.assert_array_equal(drzewo.tree_.threshold, oryginal.threshold)
        np.testing.assert_array_equal(drzewo.tree_.value, oryginal.value)


def test_rf_i_et(dane_klas):
    X, y = dane_klas
    rf = RandomForestClassifier(n_estimators=12, max_samples=0.5, random_state=0).fit(X, y)
    et = ExtraTreesClassifier(n_estimators=8, random_state=0).fit(X, y)  # bez bootstrapu
    for model in (rf, et):
        t = tree_table(model)
        c = t.columns
        assert t.estimator == type(model).__name__ and t.n_train is None and t.d_full is None
        assert all(v is None for v in c["mode"])
        assert np.isnan(c["max_samples"]).all()
        assert all(v is None for v in c["bootstrap_size"])
        assert all(v is None for v in c["bootstrap_seed"])
        assert (c["max_features"] == int(np.sqrt(X.shape[1]))).all()
        for i, tree in enumerate(model.estimators_):
            assert c["tree_seed"][i] == tree.random_state
            assert c["criterion"][i] == "gini" and c["max_depth"][i] is None
            assert c["depth"][i] == tree.get_depth()
    assert set(tree_table(rf).columns["splitter"]) == {"best"}
    assert set(tree_table(et).columns["splitter"]) == {"random"}
    assert (tree_table(et).columns["n_inbag"] == len(y)).all()
    assert (tree_table(rf).columns["n_inbag"] < len(y) // 2 + 1).all()


def test_ulamek_min_samples_leaf(dane_klas):
    X, y = dane_klas
    rf = RandomForestClassifier(n_estimators=3, min_samples_leaf=0.05, random_state=0)
    c = tree_table(rf.fit(X, y)).columns
    assert c["min_samples_leaf"].dtype == np.float64 and (c["min_samples_leaf"] == 0.05).all()
    assert tree_table(RandomForestClassifier(n_estimators=2).fit(X, y)).columns[
        "min_samples_leaf"].dtype == np.int64


def test_bez_losowania_i_fixed_params(dane_klas):
    X, y = dane_klas
    model = HDRFClassifier(n_estimators=6, randomize=(), random_state=0,
                           fixed_params={"max_depth": np.int64(3), "min_samples_leaf": 2})
    t = tree_table(model.fit(X, y))
    c = t.columns
    assert t.d_full is None
    assert all(v is None for v in c["mode"])
    assert all(v == 3 and type(v) is int for v in c["max_depth"])
    assert (c["min_samples_leaf"] == 2).all() and (c["max_samples"] == 1.0).all()
    assert (c["depth"] <= 3).all()


def test_drzewo_bez_podzialu():
    X = np.random.default_rng(0).normal(size=(40, 3))
    model = HDRFRegressor(n_estimators=4, random_state=0).fit(X, np.full(40, 2.5))
    c = tree_table(model).columns
    assert (c["depth"] == 0).all() and (c["n_leaves"] == 1).all() and (c["n_nodes"] == 1).all()


def test_zamrozony_i_niezalezny_od_modelu(dane_klas):
    X, y = dane_klas
    model = HDRFClassifier(n_estimators=5, random_state=0).fit(X, y)
    t = tree_table(model)
    with pytest.raises(dataclasses.FrozenInstanceError):
        t.n_trees = 3
    with pytest.raises(TypeError):
        t.columns["depth"] = np.zeros(5)
    for name, values in t.columns.items():
        assert not values.flags.writeable, name
        with pytest.raises(ValueError):
            values[0] = values[1]
    przed = t.to_dict()
    model.set_params(n_estimators=9, random_state=5).fit(X, y)
    assert t.to_dict() == przed and t.n_trees == 5


def test_to_dict_json(hdrf_klas, dane_klas):
    X, y = dane_klas
    rf = RandomForestClassifier(n_estimators=3, random_state=0).fit(X, y)
    for model in (hdrf_klas, rf):
        d = tree_table(model).to_dict()
        tekst = json.dumps(d, allow_nan=False)  # NaN -> None, typy numpy -> Python
        assert json.loads(tekst) == d
        assert list(d["columns"]) == list(TREE_COLUMNS)
    assert tree_table(rf).to_dict()["columns"]["max_samples"] == [None] * 3


def test_to_frame_typy_i_braki(hdrf_klas, dane_klas):
    X, y = dane_klas
    df = tree_table(hdrf_klas).to_frame()
    assert list(df.columns) == list(TREE_COLUMNS) and len(df) == 40
    for name in ("max_depth", "max_leaf_nodes", "bootstrap_size", "bootstrap_seed", "tree_seed"):
        assert str(df[name].dtype) == "Int64", name
    assert df.max_depth.isna().any() and df.max_leaf_nodes.isna().all()
    assert df.depth.dtype == np.int64 and df.max_samples.dtype == np.float64
    rf = RandomForestClassifier(n_estimators=3, random_state=0).fit(X, y)
    df_rf = tree_table(rf).to_frame()
    # df.mode to metoda DataFrame, kolumne czytamy przez df["mode"].
    assert df_rf.bootstrap_seed.isna().all() and df_rf["mode"].isna().all()
    assert df_rf.tree_seed.notna().all()


def test_laczenie_z_tree_diagnostics(hdrf_klas, dane_klas):
    X, y = dane_klas
    tabela = tree_table(hdrf_klas).to_frame()
    diag = tree_diagnostics(hdrf_klas, X, y).to_frame()
    razem = tabela.merge(diag, on="tree_index")
    assert len(razem) == 40
    np.testing.assert_array_equal(razem.depth, tabela.depth)
    assert set(razem.groupby("mode").tree_score.mean().index) == {"depth", "leaf"}


def test_slownik_modeli(hdrf_klas, hdrf_reg, dane_klas):
    X, y = dane_klas
    rf = RandomForestClassifier(n_estimators=4, random_state=0).fit(X, y)
    wynik = tree_table({"hdrf": hdrf_klas, "reg": hdrf_reg, "rf": rf})
    assert list(wynik) == ["hdrf", "reg", "rf"]
    assert wynik["reg"].task == "regression" and wynik["rf"].n_trees == 4
    assert wynik["hdrf"].to_dict() == tree_table(hdrf_klas).to_dict()
    dlugo = pd.concat({k: v.to_frame() for k, v in wynik.items()}, names=["model"])
    assert len(dlugo) == 40 + 30 + 4
    with pytest.raises(ValueError, match="pusty"):
        tree_table({})
    with pytest.raises(NotFittedError, match="Model 'nowy'"):
        tree_table({"hdrf": hdrf_klas, "nowy": HDRFClassifier()})
    with pytest.raises(TypeError, match="Model 'gb'"):
        tree_table({"gb": GradientBoostingClassifier(n_estimators=2).fit(X, y)})


def test_walidacja(dane_klas):
    X, y = dane_klas
    with pytest.raises(NotFittedError):
        tree_table(HDRFClassifier())
    with pytest.raises(NotFittedError):
        tree_table(RandomForestRegressor())
    with pytest.raises(TypeError, match="GradientBoosting"):
        tree_table(GradientBoostingClassifier(n_estimators=2).fit(X, y))
    with pytest.raises(TypeError):
        tree_table([DecisionTreeClassifier().fit(X, y)])
    model = HDRFClassifier(n_estimators=4, random_state=0).fit(X, y)
    model.tree_params_ = model.tree_params_[:3]
    with pytest.raises(ValueError, match="nie pasuja"):
        tree_table(model)


def test_bez_pandas():
    """tree_table i to_dict bez pandas; pandas potrzebny dopiero w to_frame()."""
    kod = textwrap.dedent("""
        import sys
        class Blokada:
            def find_spec(self, name, path=None, target=None):
                if name == "pandas" or name.startswith("pandas."):
                    raise ImportError("pandas zablokowany w tescie")
        sys.meta_path.insert(0, Blokada())
        from sklearn.datasets import make_classification
        from hdrf import HDRFClassifier
        from hdrf.inspection import tree_table
        X, y = make_classification(n_samples=80, random_state=0)
        t = tree_table(HDRFClassifier(n_estimators=5, random_state=0).fit(X, y))
        assert "pandas" not in sys.modules and len(t.to_dict()["columns"]["depth"]) == 5
        try:
            t.to_frame()
        except ImportError as err:
            assert "pip install pandas" in str(err)
        else:
            raise AssertionError("to_frame bez pandas powinno dac ImportError")
        print("OK")
    """)
    wynik = subprocess.run([sys.executable, "-c", kod], capture_output=True, text=True,
                           env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert wynik.returncode == 0 and wynik.stdout.strip() == "OK", wynik.stderr
