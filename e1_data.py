"""Zbiory eksperymentalne E1 (74 zadania OpenML z kamienia 2, lista w e1_zbiory.csv).

Dane:
- ARFF i opisy zbiorow z kamienia 2: dane/openml/arff/<data_id>.arff, opis/<data_id>.json
  (pkl/<data_id>.pkl to pamiec podreczna wczytanego ARFF),
- oryginalne podzialy OpenML: dane/openml/zadania/<task_id>/{task.json, splits.arff}
  (pobierane przez ``python e1_data.py --fetch``).

Przetwarzanie jak w kamieniu 2 i w data_loader.py (E0):
- usuwamy kolumny ignorowane i identyfikator wiersza wskazane przez OpenML,
- J1: kolumny z > 50% brakow, stale, typu ID (lista z raportu jakosci) i tekstowe,
- cechy nominalne: kody porzadkowe w kolejnosci poziomow z naglowka ARFF, braki -> NaN,
- J7: n > 50 000 -> podprobka 50 000 wierszy (ziarno 0), wiersze zachowuja swoje foldy,
- foldy: 10-krotna CV z OpenML; przy kilku powtorzeniach CV tylko pierwsze (repeat 0).

Uzycie::

    python e1_data.py --fetch   # pobiera task.json i splits.arff (pomija juz pobrane)
    python e1_data.py --check   # wczytuje wszystkie zbiory i sprawdza zgodnosc z kamieniem 2

    from e1_data import e1_tasks, load_e1_task
    task = load_e1_task(6)
    X_train, X_test, y_train, y_test = task.get_fold(0)
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import J7_MAX_ROWS, J7_SEED, E0Task, _load_splits
from fetch_e0 import API, download, fetch_json, task_input

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "dane" / "openml"
LIST = HERE / "e1_zbiory.csv"


def e1_tasks() -> pd.DataFrame:
    """Lista 74 zadan E1 (task_id, data_id, nazwa, zadanie, target, n, p_po_J1, ...)."""
    return pd.read_csv(LIST, keep_default_na=False, dtype={"kol_id": str})


# ---------------------------------------------------------------- ARFF (jak w kamieniu 2)

_ATTR = re.compile(r"@attribute\s+('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|\S+)\s+(.*)$", re.I)


def _unquote(s):
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        s = s[1:-1]
    return s.replace("\\'", "'").replace('\\"', '"')


def _split(line):
    quote = '"' if '"' in line and "'" not in line else "'"
    return next(csv.reader([line], quotechar=quote, skipinitialspace=True, escapechar="\\"))


def _parse_arff(path: Path) -> pd.DataFrame:
    """ARFF gesty lub rzadki -> DataFrame (nominalne jako 'category', '?' -> NaN)."""
    names, kinds, levels, rows, sparse = [], [], [], [], None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            low = s.lower()
            if not s or s.startswith("%") or low.startswith("@relation"):
                continue
            if low.startswith("@attribute"):
                m = _ATTR.match(s)
                names.append(_unquote(m.group(1)))
                t = m.group(2).strip()
                if t.startswith("{"):
                    kinds.append("nom")
                    levels.append([_unquote(v) for v in _split(t.strip("{} \t"))])
                else:
                    kinds.append(t.split()[0].lower())
                    levels.append(None)
                continue
            if low.startswith("@data"):
                break
        for line in f:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            if sparse is None:
                sparse = s.startswith("{")
            if sparse:
                row = ["0"] * len(names)
                body = s.strip("{}").strip()
                for item in (_split(body) if body else []):
                    i, v = item.strip().split(" ", 1)
                    row[int(i)] = v.strip()
                rows.append(row)
            else:
                rows.append(_split(s))
    df = pd.DataFrame(rows, columns=names)
    for c, kind, lv in zip(names, kinds, levels):
        col = df[c].map(lambda v: np.nan if v is None or v.strip() in ("?", "") else _unquote(v))
        if kind in ("numeric", "real", "integer"):
            df[c] = pd.to_numeric(col, errors="coerce").astype(float)
        elif kind == "nom":
            df[c] = pd.Categorical(col, categories=lv)
        else:  # string, date
            df[c] = col.astype("object")
    return df


def read_dataset(data_id: int) -> tuple[pd.DataFrame, dict]:
    """Surowa ramka zbioru (z pamieci podrecznej pkl, jesli istnieje) i jego opis z OpenML."""
    desc = json.loads((DATA / "opis" / f"{data_id}.json").read_text(encoding="utf-8"))
    pkl = DATA / "pkl" / f"{data_id}.pkl"
    if pkl.is_file():
        return pd.read_pickle(pkl), desc
    frame = _parse_arff(DATA / "arff" / f"{data_id}.arff")
    pkl.parent.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(pkl)
    return frame, desc


# ---------------------------------------------------------------- pobieranie podzialow

def fetch_task(row) -> None:
    """task.json i oryginalny plik podzialow jednego zadania (z kontrola zgodnosci)."""
    folder = DATA / "zadania" / str(row.task_id)
    folder.mkdir(parents=True, exist_ok=True)
    meta_path = folder / "task.json"
    if meta_path.is_file():
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        payload = fetch_json(f"{API}/task/{row.task_id}")
        meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    source = task_input(payload["task"], "source_data")["data_set"]
    if int(source["data_set_id"]) != int(row.data_id):
        raise ValueError(f"Zadanie {row.task_id}: zbior {source['data_set_id']} zamiast {row.data_id}")
    if source.get("target_feature") != row.target:
        raise ValueError(f"Zadanie {row.task_id}: cel {source.get('target_feature')!r} zamiast {row.target!r}")
    procedure = task_input(payload["task"], "estimation_procedure")["estimation_procedure"]
    download(procedure["data_splits_url"], folder / "splits.arff")


# ---------------------------------------------------------------- wczytywanie

def load_e1_task(task_id: int) -> E0Task:
    """Jedno zadanie E1: przetwarzanie jak w kamieniu 2, J7 i oryginalne foldy OpenML."""
    tasks = e1_tasks()
    row = tasks[tasks.task_id == int(task_id)]
    if len(row) != 1:
        raise ValueError(f"Zadania {task_id} nie ma w {LIST.name}")
    row = row.iloc[0]
    frame, desc = read_dataset(int(row.data_id))

    drop = []
    for key in ("ignore_attribute", "row_id_attribute"):
        value = desc.get(key)
        if value:
            drop += value if isinstance(value, list) else [value]
    if row.target not in frame.columns:
        raise ValueError(f"Brak kolumny celu {row.target!r}")
    features = frame.drop(columns=[c for c in drop + [row.target] if c in frame.columns])
    target = frame[row.target]

    # J1: > 50% brakow, stale, typu ID (z raportu jakosci), tekstowe.
    j1 = [c for c in features.columns
          if features[c].isna().mean() > 0.5 or features[c].nunique(dropna=True) <= 1
          or features[c].dtype == object]
    j1 += [c for c in row.kol_id.split(";") if c]
    features = features.drop(columns=sorted(set(j1)))
    if len(features) != row.n or features.shape[1] != row.p_po_J1:
        raise ValueError(f"Rozmiar po J1 {features.shape} rozny od kamienia 2 ({row.n}, {row.p_po_J1})")

    # Nominalne -> kody porzadkowe (kolejnosc z ARFF), braki zostaja NaN.
    for c in features.columns:
        if isinstance(features[c].dtype, pd.CategoricalDtype):
            features[c] = features[c].cat.codes.replace(-1, np.nan).astype(np.float64)
    X = features.to_numpy(dtype=np.float64)
    if np.isinf(X).any():
        raise ValueError("Cechy zawieraja +/- nieskonczonosc")

    if target.isna().any():
        raise ValueError("Brakujace wartosci celu")
    if row.zadanie == "regression":
        y = target.astype(np.float64).to_numpy()
    else:
        y = target.astype(str).to_numpy()
        if len(np.unique(y)) < 2:
            raise ValueError("Klasyfikacja wymaga co najmniej dwoch klas")

    keep = None
    if len(X) > J7_MAX_ROWS:
        keep = np.sort(np.random.RandomState(J7_SEED).choice(len(X), J7_MAX_ROWS, replace=False))
        X, y = X[keep], y[keep]
    # Zadania CTR23 z n < 1000 maja 10 powtorzen 10-krotnej CV; bierzemy pierwsze (jak w reszcie).
    folds = _load_splits(DATA / "zadania" / str(row.task_id), n_rows=int(row.n), keep=keep, repeat=0)
    return E0Task(task_id=int(task_id), name=row.nazwa, task_type=row.zadanie,
                  feature_names=tuple(features.columns), X=X, y=y, folds=folds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fetch", action="store_true", help="pobierz task.json i splits.arff")
    parser.add_argument("--check", action="store_true", help="wczytaj wszystkie zbiory")
    args = parser.parse_args()
    tasks = e1_tasks()
    errors = []
    for row in tasks.itertuples():
        try:
            if args.fetch:
                fetch_task(row)
            if args.check:
                task = load_e1_task(row.task_id)
                sizes = [len(f.test_idx) for f in task.folds]
                print(f"{row.task_id:>7} {row.nazwa[:34]:<34} {task.task_type[:5]} "
                      f"X={task.X.shape} brakiX={int(np.isnan(task.X).sum())} "
                      f"test={min(sizes)}-{max(sizes)}", flush=True)
        except Exception as exc:
            errors.append(row.task_id)
            print(f"{row.task_id:>7} {row.nazwa[:34]:<34} BLAD {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
    print(f"\nGotowe: {len(tasks) - len(errors)}/{len(tasks)}")
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
