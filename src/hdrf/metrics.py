"""Metryki jakosci: rejestr metryk, straty jednostkowe i ocena modeli.

Cienka warstwa nad ``sklearn.metrics`` w dwoch poziomach:

- ``score_predictions(y_true, y_pred=..., y_proba=...)`` - na tablicach predykcji; z niej
  korzystaja kalibracja, krzywe zbieznosci i diagnostyka (bez modelu);
- ``evaluate(model, X, y)`` - na wytrenowanym modelu (albo slowniku modeli): liczy predykcje
  raz i wola ``score_predictions``.

Definicje sa identyczne z E1 (repozytorium pracy, tag thesis-e1):

- ``log_loss`` = ``sklearn.metrics.log_loss(y, proba, labels=labels)``: prawdopodobienstwa
  przyciete do [eps, 1 - eps] (eps typu danych), bez normalizacji wierszy;
- ``brier`` = srednia po obserwacjach z sumy po klasach (p_c - [y = c])^2, zakres [0, 2];
  w klasyfikacji binarnej to dwukrotnosc ``sklearn.metrics.brier_score_loss``;
- ``accuracy`` z etykiet ``labels[argmax(proba)]`` (tak dziala ``predict`` lasow);
- ``rmse`` = pierwiastek z ``mean_squared_error``, ``r2`` = ``r2_score``.

Kolumny ``y_proba`` odpowiadaja posortowanym etykietom ``labels`` (jak ``classes_``).
"""

import warnings
from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Optional

import numpy as np
from sklearn.base import is_classifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, get_scorer, log_loss, mean_absolute_error,
    mean_squared_error, r2_score, roc_auc_score,
)
from sklearn.utils.validation import _check_sample_weight, check_is_fitted

from ._outputs import labels_from_proba
from .forest import HDRFClassifier

__all__ = [
    "Metric", "METRICS", "SAMPLE_LOSSES", "DEFAULT_METRICS",
    "get_metric", "list_metrics", "sample_losses", "score_predictions", "evaluate",
    "aligned_proba",
]

TASKS = ("classification", "regression")
INPUTS = ("proba", "labels", "values")

# Straty jednostkowe: nazwa -> rodzaj wejscia y_pred.
SAMPLE_LOSSES = MappingProxyType({
    "log_loss": "proba", "brier": "proba", "zero_one": "labels",
    "squared_error": "values", "absolute_error": "values",
})

# Lasy, dla ktorych predict == classes_[argmax(predict_proba)]: etykiety bierzemy z proba.
_ARGMAX_FORESTS = (HDRFClassifier, RandomForestClassifier, ExtraTreesClassifier)


@dataclass(frozen=True)
class Metric:
    """Metryka jakosci.

    func(y_true, pred, *, labels, sample_weight) -> float, gdzie pred to:
    - input="proba": prawdopodobienstwa (n, C) w kolumnach posortowanych ``labels``,
    - input="labels": przewidziane etykiety (n,),
    - input="values": predykcje regresji (n,); wtedy labels=None.

    sample_loss - nazwa straty jednostkowej (``sample_losses``), z ktorej agreguje sie metryka
    (log_loss, brier, mae: srednia; accuracy: 1 - srednia; rmse: pierwiastek ze sredniej);
    None, gdy metryka nie rozklada sie na obserwacje.
    """

    name: str
    task: str
    input: str
    greater_is_better: bool
    func: Callable
    sample_loss: Optional[str] = None
    description: str = ""

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Metric.name musi byc niepustym napisem")
        if self.task not in TASKS:
            raise ValueError(f"Metric.task musi byc jednym z {TASKS}, podano {self.task!r}")
        allowed = ("values",) if self.task == "regression" else ("proba", "labels")
        if self.input not in allowed:
            raise ValueError(
                f"Metric.input dla zadania {self.task!r} musi byc jednym z {allowed}, "
                f"podano {self.input!r}")
        if not isinstance(self.greater_is_better, bool):
            raise ValueError("Metric.greater_is_better musi byc typu bool")
        if not callable(self.func):
            raise ValueError("Metric.func musi byc funkcja f(y_true, pred, *, labels, sample_weight)")
        if self.sample_loss is not None and self.sample_loss not in SAMPLE_LOSSES:
            raise ValueError(
                f"Metric.sample_loss musi byc None albo jednym z {list(SAMPLE_LOSSES)}, "
                f"podano {self.sample_loss!r}")


# --- definicje metryk -------------------------------------------------------------------


def _log_loss(y_true, proba, *, labels, sample_weight):
    return log_loss(y_true, proba, labels=labels, sample_weight=sample_weight)


def _brier(y_true, proba, *, labels, sample_weight):
    losses = _brier_losses(_codes(labels, y_true), proba)
    if sample_weight is None:
        return np.mean(losses)  # dokladnie jak w E1
    return np.average(losses, weights=sample_weight)


def _accuracy(y_true, y_pred, *, labels, sample_weight):
    return accuracy_score(y_true, y_pred, sample_weight=sample_weight)


def _balanced_accuracy(y_true, y_pred, *, labels, sample_weight):
    return balanced_accuracy_score(y_true, y_pred, sample_weight=sample_weight)


def _roc_auc(y_true, proba, *, labels, sample_weight):
    if len(labels) == 2:
        positive = (_codes(labels, y_true) == 1).astype(np.intp)
        return roc_auc_score(positive, proba[:, 1], sample_weight=sample_weight)
    return roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=labels,
                         sample_weight=sample_weight)


def _rmse(y_true, y_pred, *, labels, sample_weight):
    return np.sqrt(mean_squared_error(y_true, y_pred, sample_weight=sample_weight))


def _mae(y_true, y_pred, *, labels, sample_weight):
    return mean_absolute_error(y_true, y_pred, sample_weight=sample_weight)


def _r2(y_true, y_pred, *, labels, sample_weight):
    return r2_score(y_true, y_pred, sample_weight=sample_weight)


_DEFINITIONS = [
    Metric("log_loss", "classification", "proba", False, _log_loss, "log_loss",
           "Log-loss (entropia krzyzowa): srednia -log p(y) z p przycietym do [eps, 1 - eps] "
           "jak w sklearn.metrics.log_loss."),
    Metric("brier", "classification", "proba", False, _brier, "brier",
           "Brier score: srednia z sumy po klasach (p_c - [y = c])^2, zakres [0, 2]; w "
           "klasyfikacji binarnej to 2 x sklearn.metrics.brier_score_loss."),
    Metric("accuracy", "classification", "labels", True, _accuracy, "zero_one",
           "Odsetek trafien; dla lasow etykieta to argmax prawdopodobienstw."),
    Metric("balanced_accuracy", "classification", "labels", True, _balanced_accuracy, None,
           "Srednia czulosc po klasach (sklearn.metrics.balanced_accuracy_score)."),
    Metric("roc_auc", "classification", "proba", True, _roc_auc, None,
           "Pole pod krzywa ROC; binarnie z p(drugiej klasy), wieloklasowo one-vs-rest, "
           "srednia makro."),
    Metric("rmse", "regression", "values", False, _rmse, "squared_error",
           "Pierwiastek bledu sredniokwadratowego."),
    Metric("mae", "regression", "values", False, _mae, "absolute_error",
           "Sredni blad bezwzgledny."),
    Metric("r2", "regression", "values", True, _r2, None,
           "Wspolczynnik determinacji R^2 (sklearn.metrics.r2_score)."),
]

METRICS = MappingProxyType({metric.name: metric for metric in _DEFINITIONS})

DEFAULT_METRICS = MappingProxyType({
    "classification": ("log_loss", "brier", "accuracy"),
    "regression": ("rmse", "r2"),
})


def get_metric(name):
    """Metryka z rejestru po nazwie (obiekt Metric zwraca bez zmian)."""
    if isinstance(name, Metric):
        return name
    try:
        return METRICS[name]
    except (KeyError, TypeError):
        raise ValueError(f"Nieznana metryka {name!r}; dostepne: {list(METRICS)}") from None


def list_metrics(task=None):
    """Nazwy metryk z rejestru, opcjonalnie tylko dla zadania ('classification', 'regression')."""
    if task is not None and task not in TASKS:
        raise ValueError(f"task musi byc None albo jednym z {TASKS}, podano {task!r}")
    return [name for name, metric in METRICS.items() if task is None or metric.task == task]


# --- przygotowanie wejsc ----------------------------------------------------------------


def _check_targets(y_true):
    y = np.asarray(y_true)
    if y.ndim != 1:
        raise ValueError(f"y_true musi byc wektorem (n,), ma ksztalt {y.shape}")
    if y.shape[0] == 0:
        raise ValueError("y_true jest pusty")
    return y


def _check_labels(labels, y):
    """Posortowane, unikalne etykiety; bez labels -> np.unique(y). Zwraca tez permutacje."""
    if labels is None:
        return np.unique(y), None
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.shape[0] == 0:
        raise ValueError("labels musi byc niepustym wektorem etykiet")
    order = np.argsort(labels, kind="stable")
    labels = labels[order]
    if np.any(labels[1:] == labels[:-1]):
        raise ValueError("labels zawiera powtorzone etykiety")
    unknown = np.setdiff1d(y, labels)
    if unknown.size:
        raise ValueError(f"y_true zawiera etykiety spoza labels: {unknown.tolist()}")
    return labels, order


def _codes(labels, y):
    """Kody kolumn etykiet y w posortowanych labels (etykiety sa juz sprawdzone)."""
    return np.searchsorted(labels, y).astype(np.intp)


def _check_proba(y, y_proba, labels):
    """(labels, proba): proba (n, C) w kolumnach posortowanych labels."""
    proba = np.asarray(y_proba)
    if proba.dtype not in (np.float32, np.float64):
        proba = proba.astype(np.float64)
    labels, order = _check_labels(labels, y)
    if proba.ndim == 1:
        if len(labels) != 2:
            raise ValueError(
                "Jednowymiarowe y_proba (p drugiej klasy) wymaga dokladnie 2 etykiet, "
                f"a jest ich {len(labels)}")
        proba = np.column_stack([1 - proba, proba])
    elif proba.ndim == 2:
        if proba.shape[1] != len(labels):
            hint = "" if order is not None else "; podaj labels (etykiety kolumn y_proba)"
            raise ValueError(
                f"y_proba ma {proba.shape[1]} kolumn, a etykiet jest {len(labels)}{hint}")
        if order is not None and np.any(order != np.arange(len(order))):
            proba = proba[:, order]
    else:
        raise ValueError(f"y_proba musi miec ksztalt (n, C) albo (n,), ma {proba.shape}")
    if proba.shape[0] != y.shape[0]:
        raise ValueError(f"y_proba ma {proba.shape[0]} wierszy, a y_true {y.shape[0]}")
    if np.isnan(proba).any():
        raise ValueError(
            "y_proba zawiera NaN (np. wiersze OOB bez zadnego drzewa); odfiltruj je przed ocena")
    return labels, proba


def _check_values(y, y_pred, name="y_pred"):
    pred = np.asarray(y_pred)
    if pred.ndim != 1 or pred.shape[0] != y.shape[0]:
        raise ValueError(f"{name} musi miec ksztalt ({y.shape[0]},), ma {pred.shape}")
    return pred


def _warn_unnormalized(proba, stacklevel=2):
    """Ostrzezenie (jak w sklearn.metrics.log_loss), gdy wiersze proba nie sumuja sie do 1.

    stacklevel liczony od funkcji wolajacej: 2 wskazuje kod, ktory ja wywolal.
    """
    if not np.allclose(proba.sum(axis=1), 1, rtol=np.sqrt(np.finfo(proba.dtype).eps)):
        warnings.warn("Wiersze y_proba nie sumuja sie do 1 (nie sa normalizowane, jak w sklearn)",
                      UserWarning, stacklevel=stacklevel + 1)


def _brier_losses(codes, proba):
    onehot = codes[:, None] == np.arange(proba.shape[1])
    return np.sum((proba - onehot) ** 2, axis=1)


# --- straty jednostkowe -----------------------------------------------------------------


def sample_losses(y_true, y_pred, loss="log_loss", *, labels=None, clip=True):
    """Strata dla kazdej obserwacji, wektor (n,).

    loss:
    - "log_loss": -log p(y); y_pred to prawdopodobienstwa (n, C) albo (n,) dla 2 klas.
      clip=True przycina p do [eps, 1 - eps] jak sklearn, wiec srednia = ``log_loss``;
      clip=False daje inf tam, gdzie p(y) = 0 (pozwala policzyc zera przed przycieciem).
    - "brier": suma po klasach (p_c - [y = c])^2; srednia = ``brier``.
    - "zero_one": 1 przy pomylce, 0 przy trafieniu; y_pred to etykiety (n,) albo
      prawdopodobienstwa (n, C) (wtedy etykieta = argmax). 1 - srednia = accuracy.
    - "squared_error", "absolute_error": (y - y_pred)^2 i |y - y_pred| dla regresji.

    labels - etykiety kolumn prawdopodobienstw (jak classes_); None -> np.unique(y_true).
    Bez wag: wagi uwzglednia sie przy agregacji (np. np.average(..., weights=w)).
    """
    if loss not in SAMPLE_LOSSES:
        raise ValueError(f"Nieznana strata {loss!r}; dostepne: {list(SAMPLE_LOSSES)}")
    y = _check_targets(y_true)
    kind = SAMPLE_LOSSES[loss]

    if kind == "values":
        if labels is not None:
            raise ValueError("labels dotyczy tylko strat klasyfikacji")
        pred = _check_values(y, y_pred)
        diff = y.astype(np.float64) - pred
        return diff ** 2 if loss == "squared_error" else np.abs(diff)

    if loss == "zero_one":
        pred = np.asarray(y_pred)
        if pred.ndim == 2:
            labels, proba = _check_proba(y, pred, labels)
            pred = labels_from_proba(labels, proba)
        else:
            if labels is not None:
                _check_labels(labels, y)
            pred = _check_values(y, pred)
        return (pred != y).astype(np.float64)

    labels, proba = _check_proba(y, y_pred, labels)
    codes = _codes(labels, y)
    if loss == "brier":
        return _brier_losses(codes, proba)

    if len(labels) < 2:
        raise ValueError(
            "log-loss wymaga co najmniej 2 etykiet; podaj labels ze wszystkimi klasami")
    _warn_unnormalized(proba, stacklevel=2)
    p = proba[np.arange(len(y)), codes]
    if clip:
        eps = np.finfo(proba.dtype).eps
        p = np.clip(p, eps, 1 - eps)
    # Logarytm w float64 rowniez dla float32, jak xlogy w sklearn.metrics.log_loss.
    with np.errstate(divide="ignore"):
        return -np.log(p.astype(np.float64))


# --- ocena predykcji --------------------------------------------------------------------


def _resolve_metrics(metrics, default_task):
    if metrics is None:
        metrics = DEFAULT_METRICS[default_task]
    elif isinstance(metrics, (str, Metric)):
        metrics = [metrics]
    resolved = [get_metric(metric) for metric in metrics]
    if not resolved:
        raise ValueError("Lista metryk jest pusta")
    names = [metric.name for metric in resolved]
    if len(set(names)) != len(names):
        raise ValueError(f"Powtorzone nazwy metryk: {names}")
    tasks = {metric.task for metric in resolved}
    if len(tasks) > 1:
        raise ValueError(f"Metryki z roznych zadan nie moga byc liczone razem: {names}")
    return resolved


def score_predictions(y_true, *, y_pred=None, y_proba=None, metrics=None, labels=None,
                      sample_weight=None):
    """Metryki z gotowych predykcji -> slownik {nazwa: wartosc}.

    y_proba - prawdopodobienstwa (n, C) w kolumnach posortowanych labels (albo (n,) dla 2 klas);
    y_pred  - etykiety (klasyfikacja) albo predykcje (regresja), (n,). W klasyfikacji etykiety
              brakujace dla metryk typu "labels" sa liczone jako labels[argmax(y_proba)].
    metrics - nazwy z rejestru (``list_metrics()``) albo obiekty Metric, jednego zadania;
              None -> domyslne: z y_proba metryki klasyfikacji (log_loss, brier, accuracy),
              bez y_proba metryki regresji (rmse, r2).
    labels  - etykiety klas (nadzbior etykiet y_true); None -> np.unique(y_true).
    """
    if y_pred is None and y_proba is None:
        raise ValueError("Podaj y_pred albo y_proba")
    y = _check_targets(y_true)
    default_task = "classification" if y_proba is not None else "regression"
    if metrics is None and default_task == "regression" and not np.issubdtype(y.dtype, np.number):
        raise ValueError(
            "Domyslne metryki bez y_proba to metryki regresji, a y_true nie jest liczbowe; "
            "podaj y_proba albo metrics")
    resolved = _resolve_metrics(metrics, default_task)
    task = resolved[0].task
    if sample_weight is not None:
        sample_weight = _check_sample_weight(sample_weight, y)

    if task == "regression":
        if y_proba is not None:
            raise ValueError("y_proba dotyczy tylko klasyfikacji")
        if labels is not None:
            raise ValueError("labels dotyczy tylko klasyfikacji")
        if y_pred is None:
            raise ValueError("Metryki regresji wymagaja y_pred")
        pred = _check_values(y, y_pred)
        return {m.name: float(m.func(y, pred, labels=None, sample_weight=sample_weight))
                for m in resolved}

    needs = {m.input for m in resolved}
    proba = None
    if y_proba is not None:
        labels, proba = _check_proba(y, y_proba, labels)
    elif "proba" in needs:
        missing = [m.name for m in resolved if m.input == "proba"]
        raise ValueError(f"Metryki {missing} wymagaja y_proba")
    else:
        labels, _ = _check_labels(labels, y)
    if "labels" in needs:
        if y_pred is None:
            y_pred = labels_from_proba(labels, proba)
        else:
            y_pred = _check_values(y, y_pred)

    results = {}
    for m in resolved:
        pred = proba if m.input == "proba" else y_pred
        results[m.name] = float(m.func(y, pred, labels=labels, sample_weight=sample_weight))
    return results


# --- ocena modeli -----------------------------------------------------------------------


def aligned_proba(model, X, labels=None):
    """(proba, labels): predict_proba modelu w kolumnach posortowanych labels.

    labels - nadzbior ``classes_`` modelu (np. wszystkie klasy zbioru danych); klasy nieznane
    modelowi dostaja p = 0, jak w E1, gdy klasa nie wystapila w foldzie treningowym.
    None -> labels = classes_ modelu (proba bez zmian).
    """
    check_is_fitted(model)
    if not is_classifier(model):
        raise ValueError("aligned_proba dotyczy tylko klasyfikatorow")
    return _expand_proba(model.predict_proba(X), model.classes_, labels)


def _expand_proba(proba, classes, labels):
    """Kolumny classes_ modelu -> kolumny labels; klasy nieznane modelowi dostaja p = 0."""
    if labels is None:
        return proba, np.asarray(classes)
    labels = np.unique(np.asarray(labels))
    missing = np.setdiff1d(classes, labels)
    if missing.size:
        raise ValueError(f"labels nie zawiera klas modelu: {missing.tolist()}")
    if len(labels) == len(classes):
        return proba, labels
    full = np.zeros((proba.shape[0], len(labels)), dtype=proba.dtype)
    full[:, np.searchsorted(labels, classes)] = proba
    return full, labels


def _evaluate_one(model, X, y, metrics, labels, sample_weight):
    check_is_fitted(model)
    task = "classification" if is_classifier(model) else "regression"
    if metrics is None:
        items = list(DEFAULT_METRICS[task])
    elif isinstance(metrics, (str, Metric)):
        items = [metrics]
    else:
        items = list(metrics)
    if not items:
        raise ValueError("Lista metryk jest pusta")
    keys = [item.name if isinstance(item, Metric) else item for item in items]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Powtorzone nazwy metryk: {keys}")

    registry, scorers = [], {}
    for item in items:
        if isinstance(item, Metric) or item in METRICS:
            registry.append(get_metric(item))
        elif isinstance(item, str):
            try:
                scorers[item] = get_scorer(item)
            except ValueError:
                raise ValueError(
                    f"Nieznana metryka {item!r}: nie ma jej w rejestrze hdrf.metrics "
                    f"({list(METRICS)}) ani wsrod scorerow sklearn (sklearn.metrics.get_scorer_names())"
                ) from None
        else:
            raise ValueError(f"Metryka musi byc nazwa albo obiektem Metric, podano {item!r}")
    for metric in registry:
        if metric.task != task:
            raise ValueError(f"Metryka {metric.name!r} dotyczy zadania {metric.task}, a model: {task}")

    results = {}
    if registry:
        if task == "regression":
            if labels is not None:
                raise ValueError("labels dotyczy tylko klasyfikacji")
            results.update(score_predictions(y, y_pred=model.predict(X), metrics=registry,
                                             sample_weight=sample_weight))
        else:
            needs = {m.input for m in registry}
            argmax = isinstance(model, _ARGMAX_FORESTS)
            proba = y_pred = None
            if "proba" in needs or argmax:
                proba, labels = aligned_proba(model, X, labels)
            if "labels" in needs and not argmax:
                y_pred = model.predict(X)
            results.update(score_predictions(y, y_pred=y_pred, y_proba=proba, metrics=registry,
                                             labels=labels, sample_weight=sample_weight))
    for name, scorer in scorers.items():
        if sample_weight is None:
            value = scorer(model, X, y)
        else:
            value = scorer(model, X, y, sample_weight=sample_weight)
        results[name] = float(value)
    return {key: results[key] for key in keys}


def evaluate(model, X, y, metrics=None, *, labels=None, sample_weight=None):
    """Ocena wytrenowanego modelu (albo slownika modeli) na danych X, y.

    model   - estymator scikit-learn albo slownik {nazwa: model}; dla slownika wynik to
              {nazwa: {metryka: wartosc}} (te same X, y, wagi i labels dla kazdego modelu;
              ``pandas.DataFrame(wynik).T`` daje tabele porownania).
    metrics - nazwy z rejestru, obiekty Metric albo nazwy scorerow sklearn (np. "f1_macro",
              liczone przez ``sklearn.metrics.get_scorer``; wartosc jak zwraca scorer, czyli
              straty ze znakiem minus). None -> domyslne metryki zadania modelu.
    labels  - nadzbior ``classes_`` modelu (np. wszystkie klasy zbioru danych); prawdopodobienstwa
              klas nieznanych modelowi to 0, jak w E1, gdy klasa nie wystapila w foldzie.

    predict_proba jest wolane raz. Etykiety: dla HDRFClassifier, RandomForestClassifier i
    ExtraTreesClassifier argmax z predict_proba (identyczne z predict), dla innych model.predict.
    """
    if isinstance(model, dict):
        if not model:
            raise ValueError("Slownik modeli jest pusty")
        return {name: _evaluate_one(m, X, y, metrics, labels, sample_weight)
                for name, m in model.items()}
    return _evaluate_one(model, X, y, metrics, labels, sample_weight)
