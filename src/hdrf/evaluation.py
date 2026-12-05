"""Ocena lasu w funkcji liczby drzew: krzywa zbieznosci z prefiksow drzew.

Drzewa lasu losowego sa niezalezne, wiec krzywa z pierwszych k drzew policzona po treningu
daje te same liczby co ewaluacja w trakcie uczenia (``eval_set`` z bibliotek boostingowych),
nie zwieksza kosztu fit i nie wymaga trzymania danych walidacyjnych w estymatorze.

Uwaga metodologiczna: krzywa prefiksow jednego lasu nie zastepuje osobnych treningow dla
kazdego B, a dobor liczby drzew na zbiorze testowym jest optymistyczny - do doboru B sluzy
OOB albo walidacja.
"""

from dataclasses import dataclass
from numbers import Integral
from types import MappingProxyType
from typing import Mapping, Tuple

import numpy as np

from ._outputs import TreeOutputs
from ._results import _Result, _columns, _frozen, _pandas
from .metrics import (
    DEFAULT_METRICS, METRICS, Metric, _check_labels, _check_targets, _expand_proba,
    score_predictions,
)

__all__ = ["ConvergenceCurve", "convergence_curve", "default_ks"]


@dataclass(frozen=True, eq=False)
class ConvergenceCurve(_Result):
    """Wynik ``convergence_curve``: metryki lasu z pierwszych k drzew dla k z ``ks``.

    values[metryka][i] to wartosc dla k = ks[i]; greater_is_better z rejestru metryk.
    n_trees - liczba drzew modelu (T); n_selected - liczba drzew w wyborze ``trees``.
    """

    task: str
    n_trees: int
    n_selected: int
    ks: np.ndarray
    metrics: Tuple[str, ...]
    greater_is_better: Mapping[str, bool]
    values: Mapping[str, np.ndarray]

    def to_dict(self):
        """Zwykle struktury Pythona: k i listy wartosci metryk."""
        return {
            "task": self.task, "n_trees": self.n_trees, "n_selected": self.n_selected,
            "ks": self.ks.tolist(), "metrics": list(self.metrics),
            "greater_is_better": dict(self.greater_is_better),
            "values": {name: self.values[name].tolist() for name in self.metrics},
        }

    def to_frame(self):
        """Tabela: kolumna k i po jednej kolumnie na metryke."""
        return _pandas().DataFrame({"k": self.ks, **{name: self.values[name]
                                                     for name in self.metrics}})


def default_ks(n_trees):
    """Siatka logarytmiczna 1-2-5 na dekade do n_trees, plus samo n_trees."""
    n_trees = int(n_trees)
    ks, decade = [], 1
    while decade <= n_trees:
        ks.extend(m * decade for m in (1, 2, 5) if m * decade <= n_trees)
        decade *= 10
    if ks[-1] != n_trees:
        ks.append(n_trees)
    return np.array(ks, dtype=np.intp)


def _check_ks(ks, n_selected):
    if ks is None:
        return default_ks(n_selected)
    if isinstance(ks, str):
        if ks != "all":
            raise ValueError(f"ks jako napis moze byc tylko 'all', podano {ks!r}")
        return np.arange(1, n_selected + 1, dtype=np.intp)
    if isinstance(ks, (bool, np.bool_)):
        raise ValueError("ks nie moze byc bool")
    if isinstance(ks, Integral):
        ks = [ks]
    array = np.asarray(ks)
    if (array.ndim != 1 or array.size == 0 or array.dtype == bool
            or not np.issubdtype(array.dtype, np.integer)):
        raise ValueError("ks musi byc None, 'all' albo niepusta sekwencja liczb calkowitych")
    array = np.unique(array).astype(np.intp)
    if array[0] < 1 or array[-1] > n_selected:
        raise ValueError(f"ks musza nalezec do [1, {n_selected}] (liczba wybranych drzew)")
    return array


def _resolve(metrics, task):
    if metrics is None:
        items = list(DEFAULT_METRICS[task])
    elif isinstance(metrics, (str, Metric)):
        items = [metrics]
    else:
        items = list(metrics)
    if not items:
        raise ValueError("Lista metryk jest pusta")
    resolved = []
    for item in items:
        if isinstance(item, Metric):
            resolved.append(item)
        elif isinstance(item, str) and item in METRICS:
            resolved.append(METRICS[item])
        else:
            raise ValueError(
                f"Nieznana metryka {item!r}; dostepne: {list(METRICS)} albo obiekt Metric. "
                "Scorery sklearn wymagaja modelu, wiec nie dzialaja dla prefiksow drzew")
    names = [metric.name for metric in resolved]
    if len(set(names)) != len(names):
        raise ValueError(f"Powtorzone nazwy metryk: {names}")
    for metric in resolved:
        if metric.task != task:
            raise ValueError(f"Metryka {metric.name!r} dotyczy zadania {metric.task}, "
                             f"a model: {task}")
    return resolved


def _curve_one(model, X, y, metrics, ks, labels, sample_weight, trees, n_jobs):
    outputs = TreeOutputs(model, X, n_jobs=n_jobs)
    task = outputs.task
    resolved = _resolve(metrics, task)
    y = _check_targets(y)
    if y.shape[0] != outputs.n_samples:
        raise ValueError(f"y ma {y.shape[0]} obserwacji, a X {outputs.n_samples}")
    n_selected = len(outputs.tree_indices(trees))
    ks = _check_ks(ks, n_selected)

    classes = outputs.classes_
    if task == "classification":
        if labels is not None:
            missing = np.setdiff1d(classes, np.asarray(labels))
            if missing.size:
                raise ValueError(f"labels nie zawiera klas modelu: {missing.tolist()}")
        _check_labels(classes if labels is None else labels, y)
    elif labels is not None:
        raise ValueError("labels dotyczy tylko klasyfikacji")

    names = [metric.name for metric in resolved]
    values = {name: np.empty(len(ks)) for name in names}
    for i, (_, mean) in enumerate(outputs.iter_prefix_means(ks, trees)):
        if task == "classification":
            proba, proba_labels = _expand_proba(mean, classes, labels)
            scores = score_predictions(y, y_proba=proba, metrics=resolved, labels=proba_labels,
                                       sample_weight=sample_weight)
        else:
            scores = score_predictions(y, y_pred=mean, metrics=resolved,
                                       sample_weight=sample_weight)
        for name in names:
            values[name][i] = scores[name]

    return ConvergenceCurve(
        task=task, n_trees=outputs.n_trees, n_selected=n_selected, ks=_frozen(ks),
        metrics=tuple(names),
        greater_is_better=MappingProxyType({m.name: m.greater_is_better for m in resolved}),
        values=_columns(values),
    )


def convergence_curve(model, X, y, metrics=None, *, ks=None, labels=None, sample_weight=None,
                      trees=None, n_jobs=None):
    """Metryki lasu z pierwszych k drzew dla k z siatki ``ks`` (jedno przejscie po drzewach).

    model   - las drzew (HDRF, RandomForest, ExtraTrees) albo slownik {nazwa: model}; dla
              slownika wynik to {nazwa: ConvergenceCurve} (te same X, y, ks, labels, wagi).
    metrics - nazwy z rejestru ``hdrf.metrics`` albo obiekty Metric (definicje jak w evaluate
              i E1); None -> domyslne metryki zadania.
    ks      - None: siatka 1-2-5 na dekade do T plus T (``default_ks``); "all": kazde k;
              sekwencja liczb (sortowana, bez powtorzen) z [1, liczba wybranych drzew].
    labels  - nadzbior classes_ modelu; klasy nieznane modelowi dostaja p = 0, jak w E1.
    trees   - wybor lub kolejnosc drzew jak w silniku (np. permutacja); domyslnie naturalna,
              wtedy punkt k to predykcja ``predict_proba(X, n_trees=k)`` / ``predict``.
    n_jobs  - watki liczenia drzew; wynik nie zalezy od n_jobs.

    W pamieci jest jeden akumulator (n, C) i jedna paczka wyjsc drzew.
    """
    if isinstance(model, dict):
        if not model:
            raise ValueError("Slownik modeli jest pusty")
        return {name: _curve_one(m, X, y, metrics, ks, labels, sample_weight, trees, n_jobs)
                for name, m in model.items()}
    return _curve_one(model, X, y, metrics, ks, labels, sample_weight, trees, n_jobs)
