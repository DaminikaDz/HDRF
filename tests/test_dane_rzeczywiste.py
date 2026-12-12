"""Testy integracyjne potoku na prawdziwych danych (16 zbiorow E0 i 74 zbiory E1).

Wymagaja pobranych danych (data/e0/raw oraz ../dane/openml); bez nich sa pomijane.
Trwaja ok. 2 min; pominiecie: python -m pytest -m "not dane".
"""

from pathlib import Path

import numpy as np
import pytest

from data_loader import DEFAULT_ROOT, J7_MAX_ROWS, load_e0_task
from e1_data import DATA, e1_tasks, load_e1_task
from fetch_e0 import TASKS

HERE = Path(__file__).resolve().parents[1]
E0_ROOT = HERE / DEFAULT_ROOT
pytestmark = pytest.mark.dane

E1 = e1_tasks()


def check_folds(task):
    """10 oryginalnych foldow OpenML: rozlaczne trening/test, kazda obserwacja w tescie raz."""
    n = len(task.y)
    assert len(task.folds) == 10 and {f.fold for f in task.folds} == set(range(10))
    for f in task.folds:
        assert len(f.train_idx) + len(f.test_idx) == n
        assert not np.intersect1d(f.train_idx, f.test_idx).size
    tests = np.concatenate([f.test_idx for f in task.folds])
    np.testing.assert_array_equal(np.sort(tests), np.arange(n))


@pytest.mark.skipif(not (DATA / "zadania").is_dir(), reason="brak danych E1 (../dane/openml)")
@pytest.mark.parametrize("row", list(E1.itertuples()), ids=lambda r: f"{r.task_id}-{r.nazwa[:20]}")
def test_e1_dataset(row):
    task = load_e1_task(row.task_id)
    assert task.task_type == row.zadanie
    assert task.X.shape == (min(row.n, J7_MAX_ROWS), row.p_po_J1)
    assert task.X.dtype == np.float64 and not np.isinf(task.X).any()
    assert len(task.y) == len(task.X)
    if row.zadanie == "classification":
        assert len(np.unique(task.y)) == int(row.klasy)
    else:
        assert task.y.dtype == np.float64 and np.isfinite(task.y).all()
    check_folds(task)


@pytest.mark.skipif(not E0_ROOT.is_dir(), reason="brak danych E0 (data/e0/raw)")
@pytest.mark.parametrize("task_id", sorted(TASKS), ids=lambda t: f"{t}-{TASKS[t][1][:20]}")
def test_e0_dataset(task_id):
    task_type, name, rows, features = TASKS[task_id]
    task = load_e0_task(task_id, root=E0_ROOT)
    assert (task.task_type, task.name) == (task_type, name)
    assert task.X.shape == (min(rows, J7_MAX_ROWS), features)
    check_folds(task)


def test_development_and_experimental_sets_disjoint():
    """Zbiory deweloperskie E0 (strojenie) nie wchodza do E1 (ocena)."""
    dev = {name.lower() for _, name, _, _ in TASKS.values()}
    assert len(TASKS) == 16 and sum(t == "classification" for t, *_ in TASKS.values()) == 8
    assert not dev & set(E1.nazwa.str.lower())
    assert not set(TASKS) & set(E1.task_id)
