"""Jakosc prawdopodobienstw: kalibracja, rozklad Briera, ogon strat i porownanie parami.

Funkcje przyjmuja tablice (y_true, y_proba), a nie model, wiec dzialaja dla kazdego
klasyfikatora z predict_proba, a porownywane modele licza sie na tych samych obserwacjach.
Prawdopodobienstwa w kolumnach etykiet ``labels`` daje ``hdrf.metrics.aligned_proba``.
Jedyna funkcja na modelu to ``tree_zero_fraction`` (wymaga wyjsc pojedynczych drzew).

Konwencje:
- Brier jak w E1 i ``hdrf.metrics``: suma po klasach, zakres [0, 2];
- log-loss na obserwacje z ``hdrf.metrics.sample_losses`` (przyciecie jak w sklearn);
- przedzialy prawdopodobienstw dokladnie jak w ``sklearn.calibration.calibration_curve``
  (``uniform``: rowna szerokosc na [0, 1], ``quantile``: kwantyle prognoz; wartosc na granicy
  trafia do nizszego przedzialu);
- przedzialy ufnosci: bootstrap po obserwacjach; dla ECE przedzial bazowy (koryguje
  przesuniecie od obciazenia), dla sredniej roznicy strat percentylowy.

Wyniki sa zamrozonymi obiektami z ``to_dict()`` (skalary) i ``to_frame()`` (tabela, wymaga
pandas).
"""

import math
import warnings
from dataclasses import dataclass, fields
from numbers import Integral, Real
from types import MappingProxyType
from typing import Mapping, Optional, Tuple

import numpy as np

from ._outputs import TreeOutputs
from .metrics import (
    _brier_losses, _check_labels, _check_proba, _check_targets, _codes, _warn_unnormalized,
    sample_losses,
)

__all__ = [
    "ProbabilityReport", "CalibrationReport", "BrierDecomposition", "PairedLossDifference",
    "probability_report", "calibration_report", "brier_decomposition",
    "paired_loss_difference", "tree_zero_fraction",
]

STRATEGIES = ("uniform", "quantile")
KINDS = ("top_label", "classwise")


# --- wyniki -----------------------------------------------------------------------------


def _frozen(array):
    array = np.array(array, copy=True)
    array.setflags(write=False)
    return array


def _columns(mapping):
    return MappingProxyType({key: _frozen(value) for key, value in mapping.items()})


def _pandas():
    try:
        import pandas
    except ImportError:  # pragma: no cover - zalezy od srodowiska
        raise ImportError("to_frame() wymaga pandas: pip install pandas "
                          "(albo dodatek biblioteki .[analiza])") from None
    return pandas


class _Result:
    """Wspolne metody wynikow: to_dict() - pola skalarne (liczby, napisy, krotki)."""

    def to_dict(self):
        out = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, (np.ndarray, MappingProxyType)):
                continue
            out[field.name] = value
        return out


@dataclass(frozen=True, eq=False)
class ProbabilityReport(_Result):
    """Wynik ``probability_report``.

    p(y) to prawdopodobienstwo prawdziwej klasy przed przycieciem; straty to log-loss na
    obserwacje (przyciety jak w sklearn). Udzialy sa liczone wzgledem sumy strat.
    """

    n_samples: int
    log_loss: float
    n_zero: int
    frac_zero: float
    loss_share_zero: float
    small: Mapping[str, np.ndarray]          # threshold, count, fraction
    loss_quantiles: Mapping[str, np.ndarray]  # quantile, value
    loss_max: float
    top: Mapping[str, np.ndarray]            # fraction, loss_share
    confidence: Mapping[str, np.ndarray]     # threshold, coverage, accuracy, n_errors, error_loss_share
    tree_zero: Optional[Mapping[str, np.ndarray]]  # quantile, value (gdy podano tree_zero_fraction)
    tree_zero_mean: Optional[float]
    frac_all_trees_zero: Optional[float]
    frac_any_tree_zero: Optional[float]

    def to_frame(self):
        """Tabela progow pewnosci (jeden wiersz na prog)."""
        return _pandas().DataFrame(dict(self.confidence))


@dataclass(frozen=True, eq=False)
class CalibrationReport(_Result):
    """Wynik ``calibration_report``; ``bins`` to krzywa kalibracji (tabela przedzialow).

    Kolumny bins: class (etykieta; None dla top_label), lower, upper, count, mean_predicted,
    observed (czestosc trafien / klasy), gap = observed - mean_predicted. Puste przedzialy
    maja count = 0 i NaN.

    ece_ci: bootstrapowy przedzial bazowy ECE; ece_bias: srednia ECE z bootstrapu minus ECE
    (oszacowanie obciazenia; ece - ece_bias to ECE skorygowane o obciazenie).
    """

    kind: str
    strategy: str
    n_bins: int
    n_samples: int
    ece: float
    mce: float
    ece_ci: Optional[Tuple[float, float]]
    ece_bias: Optional[float]
    confidence: float
    n_bootstrap: int
    class_ece: Optional[Mapping[str, np.ndarray]]  # class, ece, mce (classwise)
    bins: Mapping[str, np.ndarray]

    def to_frame(self):
        """Tabela przedzialow (krzywa kalibracji)."""
        return _pandas().DataFrame(dict(self.bins))


@dataclass(frozen=True, eq=False)
class BrierDecomposition(_Result):
    """Wynik ``brier_decomposition``: brier = reliability - resolution + uncertainty + within_bin.

    Skladniki sa sumami po klasach (Brier w zakresie [0, 2]); per_class ma te same skladniki
    dla kazdej klasy (kolumny: class, brier, reliability, resolution, uncertainty, within_bin).
    """

    brier: float
    reliability: float
    resolution: float
    uncertainty: float
    within_bin: float
    n_bins: Optional[int]
    strategy: str
    n_samples: int
    per_class: Mapping[str, np.ndarray]

    def to_frame(self):
        """Skladniki dla kazdej klasy."""
        return _pandas().DataFrame(dict(self.per_class))


@dataclass(frozen=True, eq=False)
class PairedLossDifference(_Result):
    """Wynik ``paired_loss_difference``: delta = strata(a) - strata(b); dodatnia = lepszy b."""

    loss: str
    n_samples: int
    mean_loss_a: float
    mean_loss_b: float
    mean_delta: float
    mean_delta_ci: Optional[Tuple[float, float]]
    confidence: float
    n_bootstrap: int
    n_b_better: int
    n_a_better: int
    n_ties: int
    top: Mapping[str, np.ndarray]  # fraction, gain_share
    small: float
    n_zero_a: int
    n_zero_b: int
    gain_share_zero_a: float
    gain_share_small_a: float
    delta: np.ndarray
    loss_a: np.ndarray
    loss_b: np.ndarray
    p_true_a: np.ndarray
    p_true_b: np.ndarray

    def to_frame(self):
        """Tabela obserwacji: loss_a, loss_b, delta, p_true_a, p_true_b."""
        return _pandas().DataFrame({
            "loss_a": self.loss_a, "loss_b": self.loss_b, "delta": self.delta,
            "p_true_a": self.p_true_a, "p_true_b": self.p_true_b,
        })


# --- walidacja --------------------------------------------------------------------------


def _prepare(y_true, y_proba, labels, *, warn=True):
    y = _check_targets(y_true)
    labels, proba = _check_proba(y, y_proba, labels)
    if proba.min() < 0 or proba.max() > 1:
        raise ValueError("y_proba ma wartosci spoza [0, 1]")
    if warn:
        _warn_unnormalized(proba, stacklevel=3)
    return y, labels, proba, _codes(labels, y)


def _check_choice(value, name, allowed):
    if value not in allowed:
        raise ValueError(f"{name} musi byc jednym z {allowed}, podano {value!r}")


def _check_int(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} musi byc liczba calkowita >= {minimum}, podano {value!r}")
    return int(value)


def _check_levels(values, name, low, high, *, low_open=True, high_open=False):
    """Krotka liczb z przedzialu (low, high] (domyslnie); pusta niedozwolona."""
    if isinstance(values, Real):
        values = (values,)
    out = []
    for value in values:
        ok = isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
        ok = ok and (value > low if low_open else value >= low)
        ok = ok and (value < high if high_open else value <= high)
        if not ok:
            bracket = ("(" if low_open else "[") + f"{low}, {high}" + (")" if high_open else "]")
            raise ValueError(f"{name}: kazda wartosc musi nalezec do {bracket}, podano {value!r}")
        out.append(float(value))
    if not out:
        raise ValueError(f"{name} nie moze byc puste")
    return np.array(out)


def _check_bootstrap(n_bootstrap, confidence):
    n_bootstrap = _check_int(n_bootstrap, "n_bootstrap", 0)
    _check_levels(confidence, "confidence", 0, 1, high_open=True)
    return n_bootstrap, float(confidence)


def _basic_ci(estimate, values, confidence):
    """Bootstrapowy przedzial bazowy [2e - q_gorny, 2e - q_dolny], przyciety do >= 0.

    Odbija rozklad bootstrapowy wokol estymatora, wiec koryguje jego przesuniecie
    (obciazenie wzmacniane przez losowanie ze zwracaniem); dla miar nieujemnych jak ECE.
    """
    alpha = (1 - confidence) / 2
    low, high = np.quantile(values, [alpha, 1 - alpha])
    return float(max(0.0, 2 * estimate - high)), float(max(0.0, 2 * estimate - low))


def _percentile_ci(values, confidence):
    alpha = (1 - confidence) / 2
    low, high = np.quantile(values, [alpha, 1 - alpha])
    return float(low), float(high)


def _share(part, total):
    """part / total; NaN, gdy suma nie jest skonczona i dodatnia."""
    return float(part / total) if np.isfinite(total) and total > 0 else math.nan


def _losses(y, proba, loss, **options):
    """sample_losses bez powtornego ostrzezenia o sumach wierszy (zglasza je juz _prepare)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Wiersze y_proba nie sumuja sie do 1")
        return sample_losses(y, proba, loss, **options)


def _top_shares(values, fractions):
    """Udzial ceil(x * n) najwiekszych wartosci w ich sumie (NaN, gdy suma <= 0)."""
    ordered = np.sort(values)[::-1]
    cumulative = np.cumsum(ordered)
    total = cumulative[-1]
    counts = np.ceil(fractions * len(values) - 1e-9).astype(np.intp).clip(1, len(values))
    return np.array([_share(cumulative[k - 1], total) for k in counts])


# --- przedzialy ---------------------------------------------------------------------------


def _bin_ids(p, n_bins, strategy):
    """Granice i numery przedzialow jak w sklearn.calibration.calibration_curve."""
    if strategy == "quantile":
        edges = np.percentile(p, np.linspace(0, 1, n_bins + 1) * 100)
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    return edges, np.searchsorted(edges[1:-1], p)


def _bin_sums(ids, p, o, n_bins):
    count = np.bincount(ids, minlength=n_bins)
    sum_p = np.bincount(ids, weights=p, minlength=n_bins)
    sum_o = np.bincount(ids, weights=o, minlength=n_bins)
    return count, sum_p, sum_o


def _ece_mce(p, o, n_bins, strategy):
    _, ids = _bin_ids(p, n_bins, strategy)
    count, sum_p, sum_o = _bin_sums(ids, p, o, n_bins)
    used = count > 0
    gap = np.abs(sum_o[used] / count[used] - sum_p[used] / count[used])
    return float(np.sum(count[used] / len(p) * gap)), float(gap.max())


def _bin_table(p, o, n_bins, strategy, label):
    edges, ids = _bin_ids(p, n_bins, strategy)
    count, sum_p, sum_o = _bin_sums(ids, p, o, n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_p = np.where(count > 0, sum_p / count, np.nan)
        observed = np.where(count > 0, sum_o / count, np.nan)
    return {
        "class": np.full(n_bins, label, dtype=object),
        "lower": edges[:-1], "upper": edges[1:], "count": count,
        "mean_predicted": mean_p, "observed": observed, "gap": observed - mean_p,
    }


def _calibration_targets(labels, proba, codes, kind):
    """Lista (etykieta, p, o): top-label albo one-vs-rest dla klas wnoszacych cokolwiek."""
    if kind == "top_label":
        return [(None, proba.max(axis=1), np.argmax(proba, axis=1) == codes)]
    targets = []
    for column, label in enumerate(labels):
        observed = codes == column
        if not observed.any() and not proba[:, column].any():
            continue  # klasa nieobecna w y i z p = 0 wszedzie: wnosi dokladne 0
        targets.append((label, proba[:, column], observed))
    return targets


# --- funkcje publiczne --------------------------------------------------------------------


def probability_report(y_true, y_proba, *, labels=None, small=(1e-3,),
                       thresholds=(0.5, 0.9, 0.95, 0.99), top=(0.01, 0.05, 0.10),
                       quantiles=(0.5, 0.9, 0.99), tree_zero_fraction=None):
    """Zera prawdopodobienstw, ogon strat log-loss i bledy z wysoka pewnoscia.

    small      - progi p(y) < prog (liczba i odsetek obserwacji);
    thresholds - progi pewnosci t: odsetek obserwacji z max p >= t, accuracy wsrod nich,
                 liczba bledow z max p >= t i ich udzial w sumie strat;
    top        - udzial x najgorszych obserwacji (najwieksza strata) w sumie strat;
    quantiles  - kwantyle strat na obserwacje (i odsetka drzew z zerem);
    tree_zero_fraction - opcjonalnie wynik ``tree_zero_fraction(model, X, y)``.
    """
    y, labels, proba, codes = _prepare(y_true, y_proba, labels)
    small = _check_levels(small, "small", 0, 1, high_open=True)
    thresholds = _check_levels(thresholds, "thresholds", 0, 1, low_open=False)
    top = _check_levels(top, "top", 0, 1)
    quantiles = _check_levels(quantiles, "quantiles", 0, 1, low_open=False)
    n = len(y)

    losses = _losses(y, proba, "log_loss", labels=labels)
    total = losses.sum()
    p_true = proba[np.arange(n), codes]
    zero = p_true == 0

    confident = np.max(proba, axis=1)
    correct = np.argmax(proba, axis=1) == codes
    coverage, accuracy, n_errors, error_share = [], [], [], []
    for t in thresholds:
        mask = confident >= t
        errors = mask & ~correct
        coverage.append(mask.mean())
        accuracy.append(correct[mask].mean() if mask.any() else math.nan)
        n_errors.append(int(errors.sum()))
        error_share.append(_share(losses[errors].sum(), total))

    tree_zero = tree_mean = all_zero = any_zero = None
    if tree_zero_fraction is not None:
        fraction = np.asarray(tree_zero_fraction, dtype=np.float64)
        if fraction.shape != (n,):
            raise ValueError(f"tree_zero_fraction musi miec ksztalt ({n},), ma {fraction.shape}")
        if np.isnan(fraction).any() or fraction.min() < 0 or fraction.max() > 1:
            raise ValueError("tree_zero_fraction musi zawierac odsetki z [0, 1]")
        tree_zero = _columns({"quantile": quantiles, "value": np.quantile(fraction, quantiles)})
        tree_mean = float(fraction.mean())
        all_zero = float(np.mean(fraction == 1))
        any_zero = float(np.mean(fraction > 0))

    return ProbabilityReport(
        n_samples=n,
        log_loss=float(losses.mean()),
        n_zero=int(zero.sum()),
        frac_zero=float(zero.mean()),
        loss_share_zero=_share(losses[zero].sum(), total),
        small=_columns({"threshold": small,
                        "count": np.array([int(np.sum(p_true < s)) for s in small]),
                        "fraction": np.array([np.mean(p_true < s) for s in small])}),
        loss_quantiles=_columns({"quantile": quantiles,
                                 "value": np.quantile(losses, quantiles)}),
        loss_max=float(losses.max()),
        top=_columns({"fraction": top, "loss_share": _top_shares(losses, top)}),
        confidence=_columns({"threshold": thresholds, "coverage": np.array(coverage),
                             "accuracy": np.array(accuracy), "n_errors": np.array(n_errors),
                             "error_loss_share": np.array(error_share)}),
        tree_zero=tree_zero, tree_zero_mean=tree_mean,
        frac_all_trees_zero=all_zero, frac_any_tree_zero=any_zero,
    )


def calibration_report(y_true, y_proba, *, labels=None, kind="top_label", n_bins=15,
                       strategy="uniform", n_bootstrap=1000, confidence=0.95, random_state=None):
    """ECE, MCE i krzywa kalibracji (tabela przedzialow) z przedzialem ufnosci ECE.

    kind="top_label": pewnosc = max p, trafienie = argmax == y.
    kind="classwise": one-vs-rest dla kazdej klasy (p_c wobec [y = c]); ECE to srednia ECE
    klas, MCE - maksimum. Pomijane sa klasy nieobecne w y z p = 0 wszedzie (wnosza 0).
    ECE = suma_b (n_b / n) |czestosc_b - srednie p_b|; MCE = max po niepustych przedzialach.

    Bootstrap: n_bootstrap losowan obserwacji ze zwracaniem (przedzialy ``quantile`` liczone
    od nowa w kazdym); 0 wylacza. ECE jest dodatnio obciazone przy malym n, a losowanie ze
    zwracaniem to obciazenie wzmacnia (rozklad bootstrapowy lezy powyzej ECE). Dlatego:
    - ece_ci to przedzial bazowy [2 ECE - q_gorny, 2 ECE - q_dolny] (przyciety do 0), a nie
      percentylowy, ktory przy dobrej kalibracji potrafi nie zawierac samego ECE;
    - ece_bias = srednia z bootstrapu - ECE pokazuje wielkosc obciazenia.
    Korekta jest przyblizona: przy idealnej kalibracji przedzial nadal moze nie siegac 0.
    ECE zalezy tez od podzialu na przedzialy; porownuj modele przy tych samych ustawieniach.
    """
    y, labels, proba, codes = _prepare(y_true, y_proba, labels)
    _check_choice(kind, "kind", KINDS)
    _check_choice(strategy, "strategy", STRATEGIES)
    n_bins = _check_int(n_bins, "n_bins", 1)
    n_bootstrap, confidence = _check_bootstrap(n_bootstrap, confidence)

    targets = _calibration_targets(labels, proba, codes, kind)
    per_target = np.array([_ece_mce(p, o, n_bins, strategy) for _, p, o in targets])
    ece, mce = float(per_target[:, 0].mean()), float(per_target[:, 1].max())

    ece_ci = ece_bias = None
    if n_bootstrap:
        rng = np.random.default_rng(random_state)
        n = len(y)
        replicates = np.empty(n_bootstrap)
        for b in range(n_bootstrap):
            idx = rng.integers(0, n, n)
            replicates[b] = np.mean([_ece_mce(p[idx], o[idx], n_bins, strategy)[0]
                                     for _, p, o in targets])
        ece_ci = _basic_ci(ece, replicates, confidence)
        ece_bias = float(replicates.mean() - ece)

    tables = [_bin_table(p, o, n_bins, strategy, label) for label, p, o in targets]
    bins = {key: np.concatenate([table[key] for table in tables]) for key in tables[0]}
    class_ece = None
    if kind == "classwise":
        class_ece = _columns({"class": np.array([label for label, _, _ in targets], dtype=object),
                              "ece": per_target[:, 0], "mce": per_target[:, 1]})
    return CalibrationReport(kind=kind, strategy=strategy, n_bins=n_bins, n_samples=len(y),
                             ece=ece, mce=mce, ece_ci=ece_ci, ece_bias=ece_bias,
                             confidence=confidence,
                             n_bootstrap=n_bootstrap, class_ece=class_ece, bins=_columns(bins))


def brier_decomposition(y_true, y_proba, *, labels=None, n_bins=15, strategy="uniform"):
    """Rozklad Murphy'ego Briera (suma po klasach, zakres [0, 2], jak w E1).

    Dla kazdej klasy c (p_c wobec o_c = [y = c]), z przedzialami b prognoz p_c:
      REL_c = suma_b (n_b / n)(srednie p_b - srednie o_b)^2,
      RES_c = suma_b (n_b / n)(srednie o_b - srednie o)^2,
      UNC_c = srednie o (1 - srednie o).
    Przy ciaglych prognozach REL - RES + UNC tylko przybliza Briera (Stephenson i in., 2008);
    reszte zwraca within_bin, wiec brier = REL - RES + UNC + within_bin dokladnie.
    n_bins=None grupuje po unikalnych wartosciach p_c: within_bin = 0, ale REL jest zawyzone.
    """
    y, labels, proba, codes = _prepare(y_true, y_proba, labels)
    if n_bins is not None:
        n_bins = _check_int(n_bins, "n_bins", 1)
        _check_choice(strategy, "strategy", STRATEGIES)
    n = len(y)

    rows = {key: [] for key in ("brier", "reliability", "resolution", "uncertainty")}
    for column in range(len(labels)):
        p = proba[:, column].astype(np.float64)
        o = (codes == column).astype(np.float64)
        if n_bins is None:
            _, ids = np.unique(p, return_inverse=True)
            ids = ids.ravel()
            width = ids.max() + 1
        else:
            _, ids = _bin_ids(p, n_bins, strategy)
            width = n_bins
        count, sum_p, sum_o = _bin_sums(ids, p, o, width)
        used = count > 0
        weight = count[used] / n
        mean_p, mean_o = sum_p[used] / count[used], sum_o[used] / count[used]
        base = o.mean()
        rows["brier"].append(np.mean((p - o) ** 2))
        rows["reliability"].append(np.sum(weight * (mean_p - mean_o) ** 2))
        rows["resolution"].append(np.sum(weight * (mean_o - base) ** 2))
        rows["uncertainty"].append(base * (1 - base))
    per_class = {key: np.array(values) for key, values in rows.items()}
    per_class["within_bin"] = (per_class["brier"] - per_class["reliability"]
                               + per_class["resolution"] - per_class["uncertainty"])

    brier = float(np.mean(_brier_losses(codes, proba)))  # dokladnie metrics "brier"
    reliability = float(per_class["reliability"].sum())
    resolution = float(per_class["resolution"].sum())
    uncertainty = float(per_class["uncertainty"].sum())
    return BrierDecomposition(
        brier=brier, reliability=reliability, resolution=resolution, uncertainty=uncertainty,
        within_bin=brier - (reliability - resolution + uncertainty),
        n_bins=n_bins, strategy=strategy if n_bins is not None else "unique", n_samples=n,
        per_class=_columns({"class": np.array(labels, dtype=object), **per_class}),
    )


def paired_loss_difference(y_true, y_proba_a, y_proba_b, *, labels=None, loss="log_loss",
                           clip=True, top=(0.01, 0.05, 0.10), small=1e-3, n_bootstrap=1000,
                           confidence=0.95, random_state=None):
    """Roznica strat dwoch modeli na tych samych obserwacjach: delta_i = l_a,i - l_b,i.

    Dodatnia delta oznacza, ze lepszy jest b (np. a = RF, b = HDRF: delta to zysk HDRF).
    mean_delta = metryka(a) - metryka(b). top[x]: udzial ceil(x n) obserwacji o najwiekszej
    delcie w calym zysku (moze przekroczyc 1, gdy na pozostalych obserwacjach lepszy jest a);
    gain_share_zero_a / gain_share_small_a: czesc zysku z obserwacji,
    ktorym a dalo p(y) = 0 / p(y) < small. Udzialy to NaN, gdy suma delt <= 0.
    loss: "log_loss" albo "brier"; clip=False (tylko log_loss) daje inf / NaN w delcie tam,
    gdzie model dal p(y) = 0 - do identyfikacji obserwacji, nie do usredniania.
    mean_delta_ci: bootstrap parami po obserwacjach (percentylowy); n_bootstrap=0 wylacza.
    """
    _check_choice(loss, "loss", ("log_loss", "brier"))
    y = _check_targets(y_true)
    # Te same labels dla obu modeli; _prepare sortuje je i przestawia kolumny kazdej proba.
    _, labels_sorted, proba_a, codes = _prepare(y, y_proba_a, labels)
    _, _, proba_b, _ = _prepare(y, y_proba_b, labels)
    labels = labels_sorted
    top = _check_levels(top, "top", 0, 1)
    small = float(_check_levels(small, "small", 0, 1, high_open=True)[0])
    n_bootstrap, confidence = _check_bootstrap(n_bootstrap, confidence)
    n = len(y)

    options = {"labels": labels} if loss == "brier" else {"labels": labels, "clip": clip}
    loss_a = _losses(y, proba_a, loss, **options)
    loss_b = _losses(y, proba_b, loss, **options)
    with np.errstate(invalid="ignore"):
        delta = loss_a - loss_b
    total = delta.sum()
    rows = np.arange(n)
    p_true_a, p_true_b = proba_a[rows, codes], proba_b[rows, codes]

    mean_ci = None
    if n_bootstrap:
        rng = np.random.default_rng(random_state)
        replicates = np.array([delta[rng.integers(0, n, n)].mean() for _ in range(n_bootstrap)])
        mean_ci = _percentile_ci(replicates, confidence)

    return PairedLossDifference(
        loss=loss, n_samples=n,
        mean_loss_a=float(loss_a.mean()), mean_loss_b=float(loss_b.mean()),
        mean_delta=float(delta.mean()), mean_delta_ci=mean_ci, confidence=confidence,
        n_bootstrap=n_bootstrap,
        n_b_better=int(np.sum(delta > 0)), n_a_better=int(np.sum(delta < 0)),
        n_ties=int(np.sum(delta == 0)),
        top=_columns({"fraction": top, "gain_share": _top_shares(delta, top)}),
        small=small,
        n_zero_a=int(np.sum(p_true_a == 0)), n_zero_b=int(np.sum(p_true_b == 0)),
        gain_share_zero_a=_share(delta[p_true_a == 0].sum(), total),
        gain_share_small_a=_share(delta[p_true_a < small].sum(), total),
        delta=_frozen(delta), loss_a=_frozen(loss_a), loss_b=_frozen(loss_b),
        p_true_a=_frozen(p_true_a), p_true_b=_frozen(p_true_b),
    )


def tree_zero_fraction(model, X, y, *, labels=None, n_jobs=None):
    """Odsetek drzew lasu, ktore daly prawdziwej klasie p_t(y) = 0, wektor (n,).

    Dziala dla lasow drzew (HDRF, RandomForest, ExtraTrees). Drzewa sa liczone paczkami, a
    wynik to liczniki calkowite / T, wiec nie zalezy od n_jobs. labels - nadzbior classes_
    modelu: obserwacja z klasa nieznana modelowi dostaje 1 (kazde drzewo daje jej 0).
    Wartosc 1 wystepuje dokladnie wtedy, gdy las daje p(y) = 0.
    """
    outputs = TreeOutputs(model, X, n_jobs=n_jobs)
    if outputs.task != "classification":
        raise ValueError("tree_zero_fraction dotyczy tylko klasyfikatorow")
    y = _check_targets(y)
    if y.shape[0] != outputs.n_samples:
        raise ValueError(f"y ma {y.shape[0]} obserwacji, a X {outputs.n_samples}")
    classes = outputs.classes_
    if labels is not None:
        missing = np.setdiff1d(classes, np.asarray(labels))
        if missing.size:
            raise ValueError(f"labels nie zawiera klas modelu: {missing.tolist()}")
    _check_labels(classes if labels is None else labels, y)
    known = np.isin(y, classes)
    rows = np.flatnonzero(known)
    codes = np.searchsorted(classes, y[rows])

    counts = np.zeros(len(y), dtype=np.int64)
    counts[~known] = outputs.n_trees
    for _, output in outputs.iter_tree_outputs():
        counts[rows] += output[rows, codes] == 0
    return counts / outputs.n_trees
