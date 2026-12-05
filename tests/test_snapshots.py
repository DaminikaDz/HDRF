"""Zgodnosc z migawkami z tagu thesis-e1 (tests/snapshots/make_snapshots.py).

Wylosowane konfiguracje, bootstrapy, ziarna i D_full musza byc identyczne; predykcje
z tolerancja 1e-12 (dopuszcza tylko inna kolejnosc sumowania drzew).
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SNAPSHOTS = Path(__file__).resolve().parent / "snapshots"
_spec = importlib.util.spec_from_file_location("make_snapshots", SNAPSHOTS / "make_snapshots.py")
make_snapshots = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_snapshots)

_DATA = json.loads((SNAPSHOTS / f"{make_snapshots.NAME}.json").read_text(encoding="utf-8"))
_ARRAYS = np.load(SNAPSHOTS / f"{make_snapshots.NAME}.npz")


@pytest.mark.parametrize("name", sorted(_DATA["cases"]))
@pytest.mark.parametrize("n_jobs", [1, 2])
def test_matches_thesis_snapshot(name, n_jobs):
    case = _DATA["cases"][name]
    X, y, X_test = (_ARRAYS[f"{name}/{k}"] for k in ("X", "y", "X_test"))
    model = make_snapshots.build(case["estimator"], case["kwargs"], n_jobs=n_jobs).fit(X, y)

    state = make_snapshots.fitted_state(model)
    for key, expected in case["state"].items():
        assert state[key] == expected, f"{name}: zmienil sie {key}"

    for key, value in make_snapshots.predictions(model, X_test).items():
        expected = _ARRAYS[f"{name}/{key}"]
        if value.dtype.kind in "fc":
            np.testing.assert_allclose(value, expected, rtol=0, atol=1e-12, err_msg=f"{name}: {key}")
        else:
            np.testing.assert_array_equal(value, expected, err_msg=f"{name}: {key}")
