"""Odtwarzalnosc tabel wynikow: raport liczony od nowa z surowych wynikow daje te same tabele
co zapisane raporty, z ktorych biora sie liczby w pracy.

- E1: results/e1_v2/*_curves.csv, *_folds.csv -> results/e1_v2/raport,
- E0 (kroki 1-6): results/E0/B150_F10/<wariant>/<task_id>.csv -> results/E0/B150_F10/raport.

Raporty liczymy w katalogach tymczasowych (zapisane raporty zostaja nietkniete).
"""

import shutil
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import wyniki

E1_DIR = Path(__file__).resolve().parents[1] / "results" / "e1_v2"
pytestmark = [pytest.mark.dane,
              pytest.mark.skipif(not (E1_DIR / "raport").is_dir(), reason="brak results/e1_v2")]

TABLES = [f"{task}_{metric}_{kind}" for task, metrics in
          (("classification", ("log_loss", "accuracy", "brier")), ("regression", ("rmse", "r2")))
          for metric in metrics for kind in ("zysk", "wartosci")]
TABLES += ["krzywe_k_rownowazne", "sila_korelacja"]


@pytest.fixture(scope="module")
def recomputed(tmp_path_factory):
    out = tmp_path_factory.mktemp("e1_v2")
    for path in E1_DIR.glob("*_*.csv"):
        shutil.copy(path, out / path.name)
    wyniki.raport_e1(SimpleNamespace(katalog=out, k=500, bez_wykresow=True))
    return out / "raport"


@pytest.mark.parametrize("name", TABLES)
def test_e1_table_reproduced(recomputed, name):
    saved = pd.read_csv(E1_DIR / "raport" / f"{name}.csv")
    fresh = pd.read_csv(recomputed / f"{name}.csv")
    pd.testing.assert_frame_equal(fresh, saved, check_exact=False, rtol=1e-9)


# ---------------------------------------------------------------- E0 (kroki 1-6, B = 150, 10 foldow)

E0_DIR = Path(__file__).resolve().parents[1] / "results" / "E0" / "B150_F10"
E0_TABLES = sorted(p.name for p in (E0_DIR / "raport").glob("krok[1-6]*.csv")) if E0_DIR.is_dir() else []


@pytest.fixture(scope="module")
def recomputed_e0(tmp_path_factory):
    import sys
    sys.path.insert(0, str(E0_DIR.parents[2] / "E0"))
    import wspolne
    out = tmp_path_factory.mktemp("B150_F10")
    for folder in E0_DIR.iterdir():
        if folder.is_dir() and folder.name != "raport":
            shutil.copytree(folder, out / folder.name)
    original = wspolne.results_dir
    wspolne.results_dir = lambda n_trees, n_folds: out
    try:
        wyniki.raport_e0(SimpleNamespace(trees=150, folds=10, k=500, krok=[str(s) for s in range(1, 7)]))
    finally:
        wspolne.results_dir = original
    return out / "raport"


@pytest.mark.skipif(not E0_TABLES, reason="brak results/E0/B150_F10")
@pytest.mark.parametrize("name", E0_TABLES)
def test_e0_table_reproduced(recomputed_e0, name):
    saved = pd.read_csv(E0_DIR / "raport" / name)
    fresh = pd.read_csv(recomputed_e0 / name)
    pd.testing.assert_frame_equal(fresh, saved, check_exact=False, rtol=1e-9)
