"""Skrypt E1 (e1.py) i konwencje analizy wynikow (wyniki.py) na malych sztucznych zbiorach."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error, r2_score

import e1
import wyniki
from data_loader import E0Task, OpenMLFold
from hdrf import HDRFClassifier, SamplingConfig, empirical_center


def synthetic_task(task_type, n=150, p=6):
    if task_type == "classification":
        X, y = make_classification(n_samples=n, n_features=p, n_informative=4, n_classes=3,
                                   random_state=0)
        y = np.array(["a", "b", "c"])[y]
    else:
        X, y = make_regression(n_samples=n, n_features=p, noise=5, random_state=0)
    idx = np.arange(n)
    folds = tuple(OpenMLFold(0, f, np.setdiff1d(idx, test), test)
                  for f, test in enumerate(np.array_split(idx, 10)))
    return E0Task(task_id=1, name="syn", task_type=task_type,
                  feature_names=tuple(f"x{i}" for i in range(p)), X=X, y=y, folds=folds)


def test_curve_regression_matches_direct_metrics():
    rng = np.random.default_rng(0)
    y = rng.normal(size=50)
    outputs = [y + rng.normal(size=50) for _ in range(6)]
    rows = e1.curve(outputs, y, None, {1, 3, 6})
    assert [r["k"] for r in rows] == [1, 3, 6]
    for r in rows:
        pred = np.mean(outputs[:r["k"]], axis=0)
        assert r["rmse"] == pytest.approx(np.sqrt(mean_squared_error(y, pred)))
        assert r["r2"] == pytest.approx(r2_score(y, pred))


def test_curve_classification_matches_direct_metrics():
    rng = np.random.default_rng(1)
    labels = np.array(["a", "b", "c"])
    y = labels[rng.integers(0, 3, size=40)]
    outputs = [rng.dirichlet(np.ones(3), size=40) for _ in range(5)]
    rows = e1.curve(outputs, y, labels, {2, 5})
    onehot = (y[:, None] == labels).astype(float)
    for r in rows:
        pred = np.mean(outputs[:r["k"]], axis=0)
        assert r["log_loss"] == pytest.approx(log_loss(y, pred, labels=labels))
        assert r["brier"] == pytest.approx(np.mean(np.sum((pred - onehot) ** 2, axis=1)))
        assert r["accuracy"] == pytest.approx(accuracy_score(y, labels[pred.argmax(axis=1)]))


def test_tree_outputs_map_missing_class_to_zero():
    """Klasa nieobecna w czesci treningowej dostaje kolumne zer w pelnej liscie etykiet."""
    X, y = make_classification(n_samples=120, n_features=5, n_classes=3, n_informative=3,
                               random_state=2)
    labels = np.array(["a", "b", "c"])
    y = labels[y]
    keep = y != "b"
    model = HDRFClassifier(6, random_state=0).fit(X[keep], y[keep])
    outputs = e1.tree_outputs(model, X[:10], labels)
    assert len(outputs) == 6
    for out in outputs:
        assert out.shape == (10, 3)
        np.testing.assert_array_equal(out[:, 1], 0.0)
        np.testing.assert_allclose(out.sum(axis=1), 1.0)
    np.testing.assert_allclose(np.mean(outputs, axis=0)[:, [0, 2]], model.predict_proba(X[:10]))


def test_last_point_of_curve_is_the_forest():
    task = synthetic_task("classification")
    labels = np.unique(task.y)
    X_tr, X_te, y_tr, y_te = task.get_fold(0)
    model = HDRFClassifier(8, random_state=0).fit(X_tr, y_tr)
    rows, info = e1.evaluate(model, X_te, y_te, labels, {1, 8})
    assert rows[-1]["log_loss"] == pytest.approx(log_loss(y_te, model.predict_proba(X_te), labels=labels))
    assert {"predict_seconds", "median_leaves", "median_depth", "tree_score", "tree_corr",
            "ambiguity", "amb_share"} <= set(info)


@pytest.mark.parametrize("task_type", ["classification", "regression"])
def test_run_fold_trains_all_models(task_type):
    task = synthetic_task(task_type)
    models = e1.MODELS + (e1.ASYM_NAME,)
    curves, infos = e1.run_fold(task, fold=3, n_trees=6, grid={1, 6}, models=models)
    assert len(curves) == len(models) * 2
    assert {i["model"] for i in infos} == set(models)
    assert all(c["fold"] == 3 for c in curves)
    by = {i["model"]: i for i in infos}
    # RF i ET ze srodka maja te same parametry srodka; rozni je tylko splitter.
    for key in ("center_leaves", "center_K", "center_BR"):
        assert by[e1.CENTER_NAME][key] == by[e1.ET_CENTER_NAME][key]
    assert by[e1.HDRF_NAME]["d_full"] >= 1


def test_rebuild_center_matches_empirical_center():
    task = synthetic_task("regression")
    X_tr, _, y_tr, _ = task.get_fold(0)
    seed = e1.BASE_SEED
    ref = e1.HDRFRegressor(10, random_state=seed, sampling_config=SamplingConfig()).fit(X_tr, y_tr)
    center, _ = empirical_center(X_tr, y_tr, "regression", reference=ref, random_state=seed)
    record = SimpleNamespace(**e1.center_info(center))
    assert e1.rebuild_center("regression", X_tr, record, seed) == center
    with pytest.raises(ValueError, match="rozny od zapisanego"):
        e1.rebuild_center("regression", X_tr, SimpleNamespace(**{**vars(record), "center_K": 1}), seed)


def test_run_task_resumes_missing_et_only(tmp_path, monkeypatch):
    task = synthetic_task("regression")
    monkeypatch.setattr(e1, "load_e1_task", lambda task_id: task)
    row = SimpleNamespace(task_id=1)
    e1.run_task(row, n_trees=5, n_folds=2, out_dir=tmp_path)
    folds = pd.read_csv(tmp_path / "1_folds.csv")
    curves = pd.read_csv(tmp_path / "1_curves.csv")
    assert len(folds) == 2 * len(e1.MODELS) and set(folds.model) == set(e1.MODELS)

    # Usuwamy ET ze srodka z foldu 1: wznowienie liczy tylko ten model, reszta zostaje bez zmian.
    drop = lambda d: d[~((d.fold == 1) & (d.model == e1.ET_CENTER_NAME))]
    drop(folds).to_csv(tmp_path / "1_folds.csv", index=False)
    drop(curves).to_csv(tmp_path / "1_curves.csv", index=False)
    e1.run_task(row, n_trees=5, n_folds=2, out_dir=tmp_path)
    resumed = pd.read_csv(tmp_path / "1_folds.csv")
    assert len(resumed) == len(folds)
    key = ["fold", "model"]
    before = folds.set_index(key).sort_index()
    after = resumed.set_index(key).sort_index()
    pd.testing.assert_series_equal(before.fit_seconds.drop((1, e1.ET_CENTER_NAME)),
                                   after.fit_seconds.drop((1, e1.ET_CENTER_NAME)))
    for col in ("center_leaves", "center_K", "center_BR"):
        assert after.loc[(1, e1.ET_CENTER_NAME), col] == before.loc[(1, e1.ET_CENTER_NAME), col]
    # Pelny komplet: trzecie wywolanie nic nie liczy.
    monkeypatch.setattr(e1, "load_e1_task", lambda task_id: pytest.fail("nie powinno wczytywac"))
    e1.run_task(row, n_trees=5, n_folds=2, out_dir=tmp_path)


def test_copy_rf_copies_only_default_rf(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir(), out.mkdir()
    frame = pd.DataFrame({"fold": [0, 0], "model": [e1.RF_NAME, e1.HDRF_NAME], "rmse": [1.0, 0.9]})
    for kind in ("curves", "folds"):
        frame.to_csv(src / f"7_{kind}.csv", index=False)
    e1.copy_rf(7, src, out)
    for kind in ("curves", "folds"):
        assert set(pd.read_csv(out / f"7_{kind}.csv").model) == {e1.RF_NAME}


def test_gain_sign_conventions():
    means = pd.DataFrame({"HDRF": [0.9, 2.0], "RF": [1.0, 2.0]})
    np.testing.assert_allclose(wyniki.gain(means, "HDRF", "RF", lower_better=True), [0.1, 0.0])
    np.testing.assert_allclose(wyniki.gain(means, "HDRF", "RF", lower_better=False), [-0.1, 0.0])


def test_test_row_counts_and_wilcoxon():
    g = pd.Series([0.02, 0.01, 0.03, -0.01, 0.0, 0.04, 0.05])
    row = wyniki.test_row(g)
    assert (row["wins"], row["ties"], row["losses"], row["n"]) == (5, 1, 1, 7)
    assert row["median"] == pytest.approx(0.02)
    assert 0 < row["p"] < 1
    assert np.isnan(wyniki.test_row(pd.Series([0.1, 0.2, 0.3]))["p"])  # za malo zbiorow
    assert np.isnan(wyniki.test_row(pd.Series([0.0] * 6))["p"])         # same remisy
