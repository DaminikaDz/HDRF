"""Rozklady losowania hiperparametrow drzew HDRF (wariant A_p z pilotazy E0).

Losowane grupy (`randomize`), kazda z osobnego strumienia losowego:

- ``complexity``: tryb ograniczenia zlozonosci drzewa, losowany per drzewo.
  * tryb ``depth`` (prawd. ``depth_mode_prob``): max_depth na {d_min, ..., D_full},
    d_min = ceil(depth_low_coef * log2 n); d = D_full oznacza pelne drzewo (None).
    ``depth_distribution``: 'log_full' (log-jednostajnie z grubym ogonem przy D_full:
    D_full + 1 - d ~ log-jedn.) albo 'uniform'. min_samples_leaf = 1.
  * tryb ``leaf``: min_samples_leaf log-jednostajne na {1, ..., leaf_max};
    leaf = 1 oznacza pelne drzewo. max_depth = None.
  Warianty do eksperymentow E0 (domyslne wartosci daja A_p):
  * ``depth_distribution='narrow'`` / ``leaf_distribution='narrow'``: rozklad waski
    (promotora) - D = D_full, D_full - 1, D_full - 2 albo L = 1, 2, 3 z prawd. ``narrow_probs``
    (0,8 / 0,17 / 0,03); wartosci spoza zakresu przycinamy do d_min / leaf_max.
  * ``leaf_distribution='uniform'``: L jednostajnie na {1, ..., leaf_max}.
  * ``complexity_scheme='joint'``: zamiast wyboru trybu kazde drzewo dostaje naraz
    max_depth (rozklad trybu depth) i min_samples_leaf (rozklad trybu leaf).
  D_full to szacowana glebokosc pelnego drzewa (mediana z kilku drzew pilotazowych,
  liczona w forest.fit). min_samples_split jest stale rowne 2.
- ``criterion``: jednostajnie z listy kryteriow.
- ``splitter``: z prawd. ``splitter_random_prob`` 'random' (losowy prog dla kazdej
  z K cech, jak w Extra Trees), w przeciwnym razie 'best'.
- ``max_features`` (K, liczba cech w wezle), w obu zadaniach K in [p/a, p]:
  z prawd. w (``features_full_prob``) K = p, w przeciwnym razie K jednostajnie
  na {ceil(p/a), ..., p - 1} (a = ``features_down``). ``features_distribution='log'``
  przywraca wczesniejszy wariant: ln K ~ U[ln(p/a), ln p), K zaokraglone do [1, p].
  Warianty bez osobnej masy w p (do uzycia z w = 0), na {ceil(p/a), ..., p}:
  'uniform_full' (jednostajnie) i 'reverse_log' (p + 1 - K log-jednostajne, masa przy p).
- ``max_samples`` (BR, bootstrap ratio): jednostajne na ``bootstrap_bounds``;
  bootstrap ze zwracaniem o rozmiarze BR * n (BR moze byc > 1).
  ``bootstrap_distribution='triangular_high'``: rozklad trojkatny z moda w gornej granicy
  (gestosc rosnie liniowo do BR_high).

Eksperymentalnie (``signal_rule``): leaf_max (i ewentualnie depth_mode_prob) zalezne
od sygnalu w danych, mierzonego wynikiem OOB lasu pilotazowego (forest.estimate_signal).

Parametry nielosowane maja wartosci domyslne scikit-learn albo wartosci podane
jawnie w ``fixed`` (np. srodek z hdrf.center.empirical_center).
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np


HYPERPARAMETERS = ("complexity", "criterion", "max_features", "max_samples", "splitter")

# Klucze, ktore mozna ustawic jawnie dla parametrow nielosowanych.
FIXED_KEYS = ("max_depth", "min_samples_leaf", "max_leaf_nodes", "criterion", "max_features",
              "max_samples", "splitter")


# Stale zalezne od zadania (model koncowy, HDRF asymetryczny; decyzja po E1, 30.11.2026).
TASK_DEFAULTS = {
    "classification": {"depth_mode_prob": 0.5, "leaf_max": 5},
    "regression": {"depth_mode_prob": 0.7, "leaf_max": 3},
}

# Nazwane zestawy stalych. "final": model koncowy (pola zalezne od zadania rozwiazywane w fit).
# "classic": HDRF klasyczny z pracy - te same stale w obu zadaniach (dawne SamplingConfig()).
PRESETS = {
    "final": {},
    "classic": {"depth_mode_prob": 0.5, "leaf_max": 5},
}


@dataclass(frozen=True)
class SamplingConfig:
    """Stale rozkladow losowania hiperparametrow drzew.

    Pola ``depth_mode_prob`` i ``leaf_max`` maja domyslnie wartosc ``None``, czyli "wartosc
    modelu koncowego dla zadania": P(depth) = 0,5 i L_max = 5 w klasyfikacji, P(depth) = 0,7
    i L_max = 3 w regresji. Wartosci rozwiazuje ``resolve(task)`` (wywolywane w ``fit``), wiec
    czesciowa konfiguracja, np. ``SamplingConfig(features_down=3)``, zmienia tylko podane pola.

    ``SamplingConfig.preset("classic")`` daje HDRF klasyczny z pracy (P(depth) = 0,5, L_max = 5
    w obu zadaniach). Pozostale pola maja te same wartosci w obu zadaniach.
    """

    # complexity (None = wartosc zalezna od zadania, zob. TASK_DEFAULTS)
    depth_mode_prob: float | None = None
    depth_low_coef: float = 1.0
    depth_distribution: Literal["uniform", "log_full", "narrow"] = "log_full"
    leaf_max: int | None = None
    leaf_distribution: Literal["log", "uniform", "narrow"] = "log"
    # rozklad waski: prawd. D_full, D_full - 1, D_full - 2 (glebokosc) albo L = 1, 2, 3 (lisc)
    narrow_probs: tuple[float, ...] = (0.8, 0.17, 0.03)
    # 'mode': jedno ograniczenie na drzewo (tryb depth albo leaf); 'joint': oba naraz
    complexity_scheme: Literal["mode", "joint"] = "mode"
    n_pilot_trees: int = 5
    # criterion
    classification_criteria: tuple[str, ...] = ("gini", "entropy")
    regression_criteria: tuple[str, ...] = ("squared_error", "friedman_mse")
    # splitter
    splitter_random_prob: float = 0.5
    # max_features: K in [p/a, p], P(K = p) = w
    features_down: float = 2.0  # a
    features_full_prob: float = 0.65  # w
    # rozklad K < p: 'uniform' (jednostajny calkowity) albo 'log' (wariant sprzed 25.11.2026)
    features_distribution: Literal["uniform", "log", "uniform_full", "reverse_log",
                                   "around_default"] = "uniform"
    # 'around_default' (z features_full_prob = 0): K jednostajnie na [c1 * b, c2 * b], b = sqrt(p)
    # w klasyfikacji, p/3 w regresji. features_down = inf daje pelny zakres {1, ..., p}.
    features_around: tuple[float, float] = (0.5, 2.0)
    # max_samples
    # Domyslnie BR = 1 (E0, kroki 5-6: losowanie BR nie pomaga); dawniej (0.7, 1.0).
    bootstrap_bounds: tuple[float, float] = (1.0, 1.0)
    bootstrap_distribution: Literal["uniform", "triangular_high"] = "uniform"
    # Regula zalezna od sygnalu (eksperymentalna): s = OOB accuracy (klas.) / OOB R^2 (regr.)
    # lasu pilotazowego z domyslnymi hiperparametrami RF. s >= prog -> drzewa pelniejsze.
    # 'none': stale jak wyzej; 'leaf': tylko leaf_max; 'leaf_depth': leaf_max i depth_mode_prob.
    signal_rule: Literal["none", "leaf", "leaf_depth"] = "none"
    signal_threshold: float = 0.78
    signal_leaf_max: tuple[int, int] = (12, 2)  # (s < prog, s >= prog)
    signal_depth_prob: tuple[float, float] = (0.3, 0.7)  # (s < prog, s >= prog)
    n_signal_trees: int = 100

    def __post_init__(self):
        if self.signal_rule not in ("none", "leaf", "leaf_depth"):
            raise ValueError("signal_rule musi byc 'none', 'leaf' albo 'leaf_depth'")
        if not isinstance(self.n_signal_trees, int) or self.n_signal_trees < 1:
            raise ValueError("n_signal_trees musi byc calkowite >= 1")
        if any(not isinstance(v, int) or v < 1 for v in self.signal_leaf_max):
            raise ValueError("signal_leaf_max musi zawierac calkowite >= 1")
        if any(not 0 <= v <= 1 for v in self.signal_depth_prob):
            raise ValueError("signal_depth_prob musi byc w [0, 1]")
        for name in ("depth_mode_prob", "features_full_prob", "splitter_random_prob"):
            value = getattr(self, name)
            if value is None and name in _TASK_FIELDS:
                continue
            if not 0 <= value <= 1:
                raise ValueError(f"{name} musi byc w [0, 1]")
        if self.depth_low_coef < 0:
            raise ValueError("depth_low_coef musi byc >= 0 (0 daje d_min = 1)")
        if self.features_distribution not in ("uniform", "log", "uniform_full", "reverse_log",
                                              "around_default"):
            raise ValueError("features_distribution: 'uniform', 'log', 'uniform_full', 'reverse_log' "
                             "albo 'around_default'")
        if not 0 < self.features_around[0] <= self.features_around[1]:
            raise ValueError("features_around musi byc dodatnie i rosnace")
        if self.depth_distribution not in ("uniform", "log_full", "narrow"):
            raise ValueError("depth_distribution musi byc 'uniform', 'log_full' albo 'narrow'")
        if self.leaf_distribution not in ("log", "uniform", "narrow"):
            raise ValueError("leaf_distribution musi byc 'log', 'uniform' albo 'narrow'")
        if self.complexity_scheme not in ("mode", "joint"):
            raise ValueError("complexity_scheme musi byc 'mode' albo 'joint'")
        if self.bootstrap_distribution not in ("uniform", "triangular_high"):
            raise ValueError("bootstrap_distribution musi byc 'uniform' albo 'triangular_high'")
        if (not self.narrow_probs or any(v < 0 for v in self.narrow_probs)
                or not np.isclose(sum(self.narrow_probs), 1.0)):
            raise ValueError("narrow_probs musza byc nieujemne i sumowac sie do 1")
        if self.leaf_max is not None and (not isinstance(self.leaf_max, int) or self.leaf_max < 1):
            raise ValueError("leaf_max musi byc calkowite >= 1 albo None (wartosc zadania)")
        if not isinstance(self.n_pilot_trees, int) or self.n_pilot_trees < 1:
            raise ValueError("n_pilot_trees musi byc calkowite >= 1")
        if self.features_down < 1:
            raise ValueError("features_down musi byc >= 1")
        low, high = self.bootstrap_bounds
        if not 0 < low <= high:
            raise ValueError("bootstrap_bounds musi byc dodatnie i rosnace")
        if not self.classification_criteria or not self.regression_criteria:
            raise ValueError("Listy criterion nie moga byc puste")

    @classmethod
    def preset(cls, name: str, **changes) -> "SamplingConfig":
        """Nazwany zestaw stalych ("final" albo "classic") z opcjonalnymi zmianami pol."""
        if name not in PRESETS:
            raise ValueError(f"Nieznany preset {name!r}; dostepne: {sorted(PRESETS)}")
        return cls(**{**PRESETS[name], **changes})

    def resolve(self, task: str) -> "SamplingConfig":
        """Kopia z polami None zastapionymi wartosciami dla zadania (obiekt nie jest zmieniany)."""
        if task not in TASK_DEFAULTS:
            raise ValueError("task musi byc 'classification' albo 'regression'")
        missing = {k: v for k, v in TASK_DEFAULTS[task].items() if getattr(self, k) is None}
        return replace(self, **missing) if missing else self

    def is_resolved(self) -> bool:
        return all(getattr(self, k) is not None for k in _TASK_FIELDS)


_TASK_FIELDS = tuple(TASK_DEFAULTS["classification"])


def default_config(task: str) -> SamplingConfig:
    """Stale modelu koncowego dla zadania (HDRF asymetryczny, decyzja po E1, 30.11.2026).

    Klasyfikacja: jak HDRF klasyczny. Regresja: P(depth) = 0,7 i L_max = 3 (trendy z LHS, E0 krok 7).
    """
    return SamplingConfig().resolve(task)


def apply_signal_rule(config: SamplingConfig, signal: float) -> SamplingConfig:
    """Stale zlozonosci po regule sygnalu (dla signal_rule='none' bez zmian)."""
    if config.signal_rule == "none":
        return config
    high = int(signal >= config.signal_threshold)
    changes = {"leaf_max": config.signal_leaf_max[high]}
    if config.signal_rule == "leaf_depth":
        changes["depth_mode_prob"] = config.signal_depth_prob[high]
    return replace(config, **changes)


def _check_task(task, n_samples, n_features):
    if task not in ("classification", "regression"):
        raise ValueError("task musi byc 'classification' albo 'regression'")
    if n_samples < 2 or n_features < 1:
        raise ValueError("Niepoprawny rozmiar zbioru")


def sklearn_max_features(task: str, n_features: int) -> int:
    """K w domyslnym RF scikit-learn: floor(sqrt(p)) albo p."""
    if task == "classification":
        return max(1, int(np.sqrt(n_features)))
    return n_features


def default_params(task: str, n_samples: int, n_features: int) -> dict:
    """Domyslne hiperparametry RF ze scikit-learn (K jako liczba cech)."""
    _check_task(task, n_samples, n_features)
    return {
        "mode": None,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_leaf_nodes": None,
        "criterion": "gini" if task == "classification" else "squared_error",
        "splitter": "best",
        "max_features": sklearn_max_features(task, n_features),
        "max_samples": 1.0,
    }


def depth_bounds(n_samples: int, d_full: int, config: SamplingConfig) -> tuple[int, int]:
    """Zakres {d_min, ..., d_max} trybu depth; d_max = D_full oznacza pelne drzewo."""
    d_full = max(1, int(d_full))
    d_min = int(np.ceil(config.depth_low_coef * np.log2(n_samples)))
    d_min = min(max(1, d_min), d_full)
    return d_min, d_full


def log_uniform_int(rng: np.random.Generator, low: int, high: int) -> int:
    """Calkowita log-jednostajna na {low, ..., high}: P(k) ~ ln((k+1)/k)."""
    if low == high:
        return int(low)
    value = np.exp(rng.uniform(np.log(low), np.log(high + 1)))
    return int(min(high, np.floor(value)))


def narrow_offset(rng: np.random.Generator, probs) -> int:
    """Przesuniecie k = 0, 1, 2, ... z prawd. `probs` (rozklad waski)."""
    return int(rng.choice(len(probs), p=np.asarray(probs, dtype=float) / np.sum(probs)))


def sample_depth(rng: np.random.Generator, low: int, high: int, config: SamplingConfig) -> int:
    """max_depth na {low, ..., high}; high = pelne drzewo."""
    if config.depth_distribution == "uniform":
        return int(rng.integers(low, high + 1))
    if config.depth_distribution == "narrow":
        return max(low, high - narrow_offset(rng, config.narrow_probs))
    return high + 1 - log_uniform_int(rng, 1, high - low + 1)


def sample_leaf(rng: np.random.Generator, config: SamplingConfig) -> int:
    """min_samples_leaf na {1, ..., leaf_max}."""
    if config.leaf_distribution == "uniform":
        return int(rng.integers(1, config.leaf_max + 1))
    if config.leaf_distribution == "narrow":
        return min(config.leaf_max, 1 + narrow_offset(rng, config.narrow_probs))
    return log_uniform_int(rng, 1, config.leaf_max)


def sample_bootstrap(rng: np.random.Generator, config: SamplingConfig) -> float:
    low, high = config.bootstrap_bounds
    if config.bootstrap_distribution == "triangular_high" and high > low:
        return float(rng.triangular(low, high, high))
    return float(rng.uniform(low, high))


def sample_features(rng: np.random.Generator, n_features: int, config: SamplingConfig,
                    task: str = "classification") -> int:
    """K in [p/a, p]: z prawd. w K = p, w przeciwnym razie jednostajnie na {ceil(p/a), ..., p-1}."""
    if rng.random() < config.features_full_prob:
        return n_features
    if config.features_distribution == "around_default":
        base = np.sqrt(n_features) if task == "classification" else n_features / 3
        lo = int(np.clip(np.rint(config.features_around[0] * base), 1, n_features))
        hi = int(np.clip(np.rint(config.features_around[1] * base), lo, n_features))
        return int(rng.integers(lo, hi + 1))
    low = max(1, int(np.ceil(n_features / config.features_down)))
    if config.features_distribution == "uniform_full":
        return int(rng.integers(low, n_features + 1))
    if config.features_distribution == "reverse_log":
        return n_features + 1 - log_uniform_int(rng, 1, n_features - low + 1)
    if config.features_distribution == "log":
        value = np.exp(rng.uniform(np.log(n_features / config.features_down), np.log(n_features)))
        return int(np.clip(np.rint(value), 1, n_features))
    if low > n_features - 1:  # np. p = 1: nie ma wartosci ponizej p
        return n_features
    return int(rng.integers(low, n_features))


def sample_params(
    rng: np.random.Generator | Mapping[str, np.random.Generator],
    task: str,
    n_samples: int,
    n_features: int,
    randomize: tuple[str, ...],
    config: SamplingConfig | None = None,
    d_full: int | None = None,
    fixed: Mapping | None = None,
) -> dict:
    """Konfiguracja jednego drzewa. RNG per grupa (slownik) dla kontrolowanych ablacji."""
    params = default_params(task, n_samples, n_features)
    # Pola None -> wartosci zadania (bez zmian dla konfiguracji juz rozwiazanej w fit).
    config = (SamplingConfig() if config is None else config).resolve(task)
    if fixed:
        unknown = set(fixed).difference(FIXED_KEYS)
        if unknown:
            raise ValueError(f"Nieznane klucze fixed_params: {sorted(unknown)}")
        params.update(fixed)

    enabled = set(randomize)
    unknown = enabled.difference(HYPERPARAMETERS)
    if unknown:
        raise ValueError(f"Nieznane hiperparametry: {sorted(unknown)}")

    def source(name):
        return rng[name] if isinstance(rng, Mapping) else rng

    if "complexity" in enabled:
        if d_full is None:
            raise ValueError("Losowanie complexity wymaga d_full")
        r = source("complexity")
        low, high = depth_bounds(n_samples, d_full, config)
        if config.complexity_scheme == "joint":
            depth = sample_depth(r, low, high, config)
            params.update(mode="joint", max_depth=None if depth >= high else depth,
                          min_samples_leaf=sample_leaf(r, config))
        elif r.random() < config.depth_mode_prob:
            depth = sample_depth(r, low, high, config)
            params.update(mode="depth", min_samples_leaf=1,
                          max_depth=None if depth >= high else depth)
        else:
            params.update(mode="leaf", max_depth=None, min_samples_leaf=sample_leaf(r, config))
    if "criterion" in enabled:
        choices = (config.classification_criteria if task == "classification"
                   else config.regression_criteria)
        params["criterion"] = str(source("criterion").choice(choices))
    if "splitter" in enabled:
        random = source("splitter").random() < config.splitter_random_prob
        params["splitter"] = "random" if random else "best"
    if "max_features" in enabled:
        params["max_features"] = sample_features(source("max_features"), n_features, config, task)
    if "max_samples" in enabled:
        params["max_samples"] = sample_bootstrap(source("max_samples"), config)
    return params


def tree_kwargs(params: Mapping) -> dict:
    """Argumenty dla DecisionTree* (bez max_samples i trybu)."""
    return {k: v for k, v in params.items() if k not in ("max_samples", "mode")}
