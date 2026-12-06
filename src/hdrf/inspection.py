"""Tabela drzew wytrenowanego lasu: parametry i zrealizowana struktura kazdego drzewa.

``tree_table(model)`` daje jeden wiersz na drzewo z ``estimators_`` (HDRF, RandomForest*,
ExtraTrees*). Nie wymaga danych ani predykcji: wszystko pochodzi z dopasowanych drzew i
atrybutow modelu, wiec liczy sie w milisekundach.

Kolumny (kolejnosc stala, ``tree_index`` laczy tabele z ``tree_diagnostics(...).to_frame()``):

- ``tree_index``: pozycja drzewa w ``estimators_``.
- ``mode``: tryb zlozonosci HDRF, "depth" albo "leaf"; brak, gdy ``complexity`` nie jest
  losowane, oraz w RF/ET.
- ``max_depth``, ``min_samples_leaf``, ``max_leaf_nodes``, ``criterion``, ``splitter``:
  parametry dopasowanego drzewa. W ``max_depth`` i ``max_leaf_nodes`` brak oznacza "bez
  limitu". ``min_samples_leaf`` jest float tylko wtedy, gdy podano je jako ulamek.
- ``max_features``: zrealizowane K (``tree.max_features_``), takze gdy las podal "sqrt".
- ``max_samples``: BR (bootstrap ratio) wylosowane dla drzewa HDRF; NaN w RF/ET.
- ``bootstrap_size``, ``bootstrap_seed``: liczba losowan i ziarno bootstrapu HDRF (z
  ``bootstrap_info_``); brak w RF/ET. Razem z ``n_train`` odtwarzaja wagi bootstrapu
  (``hdrf.forest.bootstrap_weights``).
- ``tree_seed``: ``random_state`` drzewa (w HDRF rowne ``tree_seeds_``).
- ``depth``, ``n_leaves``, ``n_nodes``: zrealizowana glebokosc, liczba lisci i wezlow.
- ``n_inbag``: liczba roznych obserwacji z dodatnia waga w drzewie (liczebnosc korzenia).
  Bez ``sample_weight`` to liczba roznych obserwacji wylosowanych do bootstrapu; w ET bez
  bootstrapu rowna n. Obserwacje z ``sample_weight`` = 0 nie sa liczone.

Parametry drzewa sa czytane z samego drzewa, a nie z ``tree_params_``, wiec kolumny
konfiguracji sa wypelnione takze dla RF i ET. Z atrybutow HDRF pochodza tylko ``mode``,
``max_samples``, bootstrap oraz pola ``n_train`` i ``d_full``.

Braki: kolumny calkowite z mozliwym brakiem (``max_depth``, ``max_leaf_nodes``,
``bootstrap_size``, ``bootstrap_seed``, ``tree_seed``) maja w ``columns`` typ object (int albo
None), a w ``to_frame()`` typ pandas "Int64" z <NA>. Napisy maja typ object (str albo None).
"""

from dataclasses import dataclass
from numbers import Integral
from typing import Mapping, Optional

import numpy as np
from sklearn.base import is_classifier
from sklearn.tree import BaseDecisionTree
from sklearn.utils.validation import check_is_fitted

from ._results import _Result, _columns, _pandas
from .forest import _HDRFBase

__all__ = ["TreeTable", "tree_table", "TREE_COLUMNS"]

# Rodzaj kolumny: "int" (bez brakow), "nullable_int" (int albo None), "str" (str albo None),
# "float" (NaN jako brak), "number" (int, a float tylko gdy ktoras wartosc jest ulamkiem).
_KINDS = {
    "tree_index": "int",
    "mode": "str",
    "max_depth": "nullable_int",
    "min_samples_leaf": "number",
    "max_leaf_nodes": "nullable_int",
    "criterion": "str",
    "splitter": "str",
    "max_features": "int",
    "max_samples": "float",
    "bootstrap_size": "nullable_int",
    "bootstrap_seed": "nullable_int",
    "tree_seed": "nullable_int",
    "depth": "int",
    "n_leaves": "int",
    "n_nodes": "int",
    "n_inbag": "int",
}
TREE_COLUMNS = tuple(_KINDS)


@dataclass(frozen=True, eq=False)
class TreeTable(_Result):
    """Wynik ``tree_table``: jeden wiersz na drzewo; opis kolumn w dokumentacji modulu.

    task      - "classification" albo "regression".
    estimator - nazwa klasy modelu, np. "HDRFClassifier".
    n_trees   - liczba drzew (wierszy).
    n_train   - liczba obserwacji treningowych (tylko HDRF; w RF/ET None).
    d_full    - D_full z pilotazu HDRF (None, gdy complexity nie jest losowane, oraz w RF/ET).
    columns   - nazwa -> tablica (n_trees,) tylko do odczytu, w kolejnosci TREE_COLUMNS.
    """

    task: str
    estimator: str
    n_trees: int
    n_train: Optional[int]
    d_full: Optional[int]
    columns: Mapping[str, np.ndarray]

    def to_dict(self):
        """Zwykle typy Pythona (gotowe do JSON): pola skalarne i listy kolumn, None jako brak."""
        out = {"task": self.task, "estimator": self.estimator, "n_trees": self.n_trees,
               "n_train": self.n_train, "d_full": self.d_full, "columns": {}}
        for name, values in self.columns.items():
            if _KINDS[name] == "float":
                out["columns"][name] = [None if np.isnan(v) else float(v) for v in values]
            else:
                out["columns"][name] = values.tolist()
        return out

    def to_frame(self):
        """DataFrame: wiersz na drzewo; kolumny calkowite z brakami jako pandas "Int64"."""
        pd = _pandas()
        data = {}
        for name, values in self.columns.items():
            if _KINDS[name] == "nullable_int":
                data[name] = pd.array(values.tolist(), dtype="Int64")
            else:
                data[name] = values
        return pd.DataFrame(data, columns=list(TREE_COLUMNS))


def _optional_int(value):
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        return None
    return int(value)


def _column(kind, values):
    if kind == "int":
        return np.asarray(values, dtype=np.int64)
    if kind == "float":
        return np.asarray(values, dtype=np.float64)
    if kind == "number":
        if all(isinstance(v, Integral) and not isinstance(v, (bool, np.bool_)) for v in values):
            return np.asarray(values, dtype=np.int64)
        return np.asarray(values, dtype=np.float64)
    array = np.empty(len(values), dtype=object)  # nullable_int, str: elementy Pythona
    array[:] = values
    return array


def _hdrf_rows(model, n_trees):
    """Kolumny znane tylko z atrybutow HDRF (po jednej wartosci na drzewo)."""
    params, infos = list(model.tree_params_), list(model.bootstrap_info_)
    if len(params) != n_trees or len(infos) != n_trees:
        raise ValueError("tree_params_ i bootstrap_info_ nie pasuja do estimators_ "
                         "(model zmieniony po fit?)")
    return {
        "mode": [None if p.get("mode") is None else str(p["mode"]) for p in params],
        "max_samples": [float(p["max_samples"]) for p in params],
        "bootstrap_size": [int(info["size"]) for info in infos],
        "bootstrap_seed": [int(info["seed"]) for info in infos],
    }


def _table(model):
    check_is_fitted(model, "estimators_")
    trees = model.estimators_
    if (not isinstance(trees, list) or not trees
            or not all(isinstance(tree, BaseDecisionTree) for tree in trees)):
        raise TypeError("estimators_ modelu musi byc niepusta lista drzew DecisionTree* "
                        "(np. HDRF, RandomForest, ExtraTrees; nie GradientBoosting)")
    m = len(trees)
    rows = {
        "tree_index": list(range(m)),
        "max_depth": [_optional_int(t.max_depth) for t in trees],
        "min_samples_leaf": [int(t.min_samples_leaf) if isinstance(t.min_samples_leaf, Integral)
                             else float(t.min_samples_leaf) for t in trees],
        "max_leaf_nodes": [_optional_int(t.max_leaf_nodes) for t in trees],
        "criterion": [str(t.criterion) for t in trees],
        "splitter": [str(t.splitter) for t in trees],
        "max_features": [int(t.max_features_) for t in trees],
        "tree_seed": [_optional_int(t.random_state) for t in trees],
        "depth": [int(t.tree_.max_depth) for t in trees],
        "n_leaves": [int(t.tree_.n_leaves) for t in trees],
        "n_nodes": [int(t.tree_.node_count) for t in trees],
        "n_inbag": [int(t.tree_.n_node_samples[0]) for t in trees],
    }
    n_train = d_full = None
    if isinstance(model, _HDRFBase):
        rows.update(_hdrf_rows(model, m))
        n_train = int(model.bootstrap_info_[0]["train_size"])
        d_full = None if model.d_full_ is None else int(model.d_full_)
    else:
        rows.update({"mode": [None] * m, "max_samples": [np.nan] * m,
                     "bootstrap_size": [None] * m, "bootstrap_seed": [None] * m})
    columns = {name: _column(kind, rows[name]) for name, kind in _KINDS.items()}
    return TreeTable(
        task="classification" if is_classifier(model) else "regression",
        estimator=type(model).__name__, n_trees=m, n_train=n_train, d_full=d_full,
        columns=_columns(columns),
    )


def tree_table(model):
    """Tabela drzew: parametry i zrealizowana struktura kazdego drzewa; opis kolumn w module.

    model - wytrenowany las z ``estimators_`` zlozonym z drzew DecisionTree* (HDRF,
            RandomForest, ExtraTrees) albo slownik {nazwa: model}. Jeden model -> TreeTable;
            slownik -> {nazwa: TreeTable} (zadania moga byc rozne, tabela nie zalezy od danych).

    Tabela jest kopia: ponowny fit modelu jej nie zmienia. Dluga tabela dla slownika:
    ``pd.concat({k: v.to_frame() for k, v in wynik.items()}, names=["model"])``.
    """
    if not isinstance(model, dict):
        return _table(model)
    if not model:
        raise ValueError("Slownik modeli jest pusty")
    results = {}
    for name, m in model.items():
        try:
            results[name] = _table(m)
        except (ValueError, TypeError) as err:
            raise type(err)(f"Model {name!r}: {err}") from err
    return results
