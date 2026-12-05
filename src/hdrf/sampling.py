"""Rozklady losowania hiperparametrow drzew HDRF (rozklady A_p wybrane w kalibracji E0).

Losowane grupy (`randomize`), kazda z osobnego strumienia losowego:

- ``complexity``: tryb ograniczenia zlozonosci drzewa, losowany per drzewo.
  * tryb ``depth`` (prawd. ``depth_mode_prob``): max_depth na {d_min, ..., D_full},
    d_min = ceil(depth_low_coef * log2 n), log-jednostajnie z grubym ogonem przy D_full
    (D_full + 1 - d ~ log-jedn.); d = D_full oznacza pelne drzewo (None). min_samples_leaf = 1.
  * tryb ``leaf``: min_samples_leaf log-jednostajne na {1, ..., leaf_max};
    leaf = 1 oznacza pelne drzewo. max_depth = None.
  D_full to szacowana glebokosc pelnego drzewa (mediana z ``n_pilot_trees`` drzew
  pilotazowych, liczona w forest.fit). min_samples_split jest stale rowne 2.
- ``criterion``: jednostajnie z listy kryteriow.
- ``splitter``: z prawd. ``splitter_random_prob`` 'random' (losowy prog dla kazdej
  z K cech, jak w Extra Trees), w przeciwnym razie 'best'.
- ``max_features`` (K, liczba cech w wezle), w obu zadaniach K in [p/a, p]:
  z prawd. w (``features_full_prob``) K = p, w przeciwnym razie K jednostajnie
  na {ceil(p/a), ..., p - 1} (a = ``features_down``).
- ``max_samples`` (BR, bootstrap ratio): jednostajne na ``bootstrap_bounds``;
  bootstrap ze zwracaniem o rozmiarze BR * n (BR moze byc > 1).

Warianty rozkladow porownywane w E0 (np. rozklad waski, 'joint', inne rozklady K i BR,
regula sygnalu) sa tylko w zamrozonym pakiecie repozytorium pracy (tag thesis-e1).

Parametry nielosowane maja wartosci domyslne scikit-learn albo wartosci podane
jawnie w ``fixed`` (np. srodek z hdrf.center.empirical_center).
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace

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
    depth_mode_prob: float | None = None  # P(tryb depth)
    depth_low_coef: float = 1.0  # c: d_min = ceil(c * log2 n)
    leaf_max: int | None = None  # L_max trybu leaf
    n_pilot_trees: int = 5  # drzewa pilotazowe do D_full
    # criterion
    classification_criteria: tuple[str, ...] = ("gini", "entropy")
    regression_criteria: tuple[str, ...] = ("squared_error", "friedman_mse")
    # splitter
    splitter_random_prob: float = 0.5  # pi
    # max_features: K in [p/a, p], P(K = p) = w
    features_down: float = 2.0  # a
    features_full_prob: float = 0.65  # w
    # max_samples: BR jednostajne na przedziale. Domyslnie BR = 1 (E0, kroki 5-6: losowanie
    # BR nie pomaga); w HDRF klasycznym z pracy (0.7, 1.0).
    bootstrap_bounds: tuple[float, float] = (1.0, 1.0)

    def __post_init__(self):
        for name in ("depth_mode_prob", "features_full_prob", "splitter_random_prob"):
            value = getattr(self, name)
            if value is None and name in _TASK_FIELDS:
                continue
            if not 0 <= value <= 1:
                raise ValueError(f"{name} musi byc w [0, 1]")
        if self.depth_low_coef < 0:
            raise ValueError("depth_low_coef musi byc >= 0 (0 daje d_min = 1)")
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


def sample_depth(rng: np.random.Generator, low: int, high: int) -> int:
    """max_depth na {low, ..., high}, gruby ogon przy high (= pelne drzewo)."""
    return high + 1 - log_uniform_int(rng, 1, high - low + 1)


def sample_leaf(rng: np.random.Generator, config: SamplingConfig) -> int:
    """min_samples_leaf log-jednostajnie na {1, ..., leaf_max}."""
    return log_uniform_int(rng, 1, config.leaf_max)


def sample_bootstrap(rng: np.random.Generator, config: SamplingConfig) -> float:
    """BR jednostajnie na bootstrap_bounds."""
    low, high = config.bootstrap_bounds
    return float(rng.uniform(low, high))


def sample_features(rng: np.random.Generator, n_features: int, config: SamplingConfig) -> int:
    """K in [p/a, p]: z prawd. w K = p, w przeciwnym razie jednostajnie na {ceil(p/a), ..., p-1}."""
    if rng.random() < config.features_full_prob:
        return n_features
    low = max(1, int(np.ceil(n_features / config.features_down)))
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
        if r.random() < config.depth_mode_prob:
            depth = sample_depth(r, low, high)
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
        params["max_features"] = sample_features(source("max_features"), n_features, config)
    if "max_samples" in enabled:
        params["max_samples"] = sample_bootstrap(source("max_samples"), config)
    return params


def tree_kwargs(params: Mapping) -> dict:
    """Argumenty dla DecisionTree* (bez max_samples i trybu)."""
    return {k: v for k, v in params.items() if k not in ("max_samples", "mode")}
