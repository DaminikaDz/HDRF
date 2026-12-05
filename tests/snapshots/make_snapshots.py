"""Migawki (golden tests) zachowania HDRF z tagu thesis-e1.

Zapisuje dla kazdego przypadku: dane (X, y, X_test), konfiguracje estymatora oraz
wynik treningu - tree_params_, bootstrap_info_, tree_seeds_, d_full_, classes_ - i
predykcje na X_test. Test tests/test_snapshots.py uczy model od nowa i porownuje.
Te same pliki maja przejsc testy biblioteki HDRF (przypadki niezalezne od generatorow
danych, bo X i y sa zapisane).

Generowac tylko z kodu z tagu thesis-e1 (albo swiadomie, z wpisem w historii zmian):

    .\\.venv\\Scripts\\python.exe tests\\snapshots\\make_snapshots.py
"""

import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import make_classification, make_regression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hdrf import HDRFClassifier, HDRFRegressor, SamplingConfig  # noqa: E402

OUT = Path(__file__).resolve().parent
NAME = "thesis_e1"
N_ESTIMATORS = 25


def _classification(seed, n_classes=2, nan=False, labels=None):
    X, y = make_classification(n_samples=500, n_features=12, n_informative=6, n_classes=n_classes,
                               random_state=seed)
    if nan:
        X[::9, 3] = np.nan
        X[::13, 7] = np.nan
    if labels is not None:
        y = np.asarray(labels)[y]
    return X[:400], y[:400], X[400:]


def _regression(seed):
    X, y = make_regression(n_samples=500, n_features=8, n_informative=5, noise=10.0, random_state=seed)
    return X[:400], y[:400], X[400:]


# Konfiguracja: nazwa -> (estymator, dane, argumenty konstruktora w formie JSON).
# sampling_config: None = domyslny model koncowy; slownik = SamplingConfig(**slownik).
CASES = {
    "cls_binary_final": ("HDRFClassifier", _classification(1), {"random_state": 7}),
    "cls_multiclass_nan_labels_final": (
        "HDRFClassifier", _classification(2, n_classes=3, nan=True, labels=["a", "b", "c"]),
        {"random_state": 11}),
    "cls_bootstrap_range": ("HDRFClassifier", _classification(3),
                            {"random_state": 5, "sampling_config": {"bootstrap_bounds": [0.7, 1.0]}}),
    "cls_rf_like": ("HDRFClassifier", _classification(4), {"random_state": 3, "randomize": []}),
    "reg_final": ("HDRFRegressor", _regression(5), {"random_state": 7}),
    "reg_classic": ("HDRFRegressor", _regression(5), {"random_state": 7, "sampling_config": {}}),
    "reg_ablation_k_splitter": ("HDRFRegressor", _regression(6),
                                {"random_state": 13, "randomize": ["max_features", "splitter"]}),
    "reg_fixed_center": ("HDRFRegressor", _regression(7),
                         {"random_state": 2, "randomize": [],
                          "fixed_params": {"max_leaf_nodes": 20, "max_features": 5, "max_samples": 1.0}}),
}


def build(estimator, kwargs, n_jobs=None):
    """Estymator z argumentow JSON (wspolne dla generatora i testu)."""
    kwargs = dict(kwargs)
    if "sampling_config" in kwargs:
        cfg = dict(kwargs["sampling_config"])
        if "bootstrap_bounds" in cfg:
            cfg["bootstrap_bounds"] = tuple(cfg["bootstrap_bounds"])
        kwargs["sampling_config"] = SamplingConfig(**cfg)
    if "randomize" in kwargs:
        kwargs["randomize"] = tuple(kwargs["randomize"])
    cls = {"HDRFClassifier": HDRFClassifier, "HDRFRegressor": HDRFRegressor}[estimator]
    return cls(n_estimators=N_ESTIMATORS, n_jobs=n_jobs, **kwargs)


def _plain(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Nie da sie zapisac {type(value)}")


def fitted_state(model):
    """Stan po treningu w postaci porownywalnej (JSON)."""
    state = {
        "tree_params": model.tree_params_,
        "bootstrap_info": model.bootstrap_info_,
        "tree_seeds": model.tree_seeds_,
        "d_full": model.d_full_,
    }
    if hasattr(model, "classes_"):
        state["classes"] = model.classes_.tolist()
    return json.loads(json.dumps(state, default=_plain))


def predictions(model, X_test):
    out = {"predict": model.predict(X_test)}
    if hasattr(model, "predict_proba"):
        out["predict_proba"] = model.predict_proba(X_test)
    return out


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    meta = {
        "commit": _git("rev-parse", "HEAD"),
        "tag": _git("describe", "--tags", "--exact-match"),
        "dirty": bool(_git("status", "--porcelain", "--", "hdrf")),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "n_estimators": N_ESTIMATORS,
    }
    if meta["dirty"]:
        print("UWAGA: hdrf/ ma niezacommitowane zmiany; migawka nie odpowiada zadnemu commitowi.")
    cases, arrays = {}, {}
    for name, (estimator, (X, y, X_test), kwargs) in CASES.items():
        model = build(estimator, kwargs).fit(X, y)
        cases[name] = {"estimator": estimator, "kwargs": kwargs, "state": fitted_state(model)}
        arrays[f"{name}/X"] = X
        arrays[f"{name}/y"] = y
        arrays[f"{name}/X_test"] = X_test
        for key, value in predictions(model, X_test).items():
            arrays[f"{name}/{key}"] = value
        print(f"{name}: {estimator}, d_full={model.d_full_}")
    (OUT / f"{NAME}.json").write_text(json.dumps({"meta": meta, "cases": cases}, indent=1),
                                      encoding="utf-8")
    np.savez_compressed(OUT / f"{NAME}.npz", **arrays)
    print(f"Zapisano {len(cases)} przypadkow do {OUT / NAME}.json/.npz ({meta})")


if __name__ == "__main__":
    main()
