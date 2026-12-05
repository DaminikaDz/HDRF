"""HDRF v2: kontrolowane losowanie, bootstrap o dowolnym dodatnim ratio.

Bootstrap jak w scikit-learn: wagi obserwacji = liczba wylosowan (bez kopiowania
wierszy). Drzewa uczone rownolegle (joblib, watki). sample_weight uzytkownika mnozy
wagi bootstrapu, jak w RandomForest scikit-learn. Ocena OOB przez oob_score=True.
Predykcje drzew liczone paczkami w stalej kolejnosci. Bez macierzy sparse.
"""

import warnings
from numbers import Integral

import numpy as np
from joblib import Parallel, delayed, effective_n_jobs
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.metrics import accuracy_score, r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import _check_sample_weight, check_is_fitted, validate_data

from .sampling import (
    HYPERPARAMETERS, SamplingConfig, apply_signal_rule, default_params, sample_params,
    tree_kwargs,
)


_STREAMS = {"complexity": 2, "criterion": 3, "max_features": 4, "max_samples": 5,
            "d_full": 6, "splitter": 7, "signal": 8}


def bootstrap_weights(seed, size, n_samples):
    """Wagi bootstrapu: ile razy wylosowano kazda obserwacje (jak w scikit-learn)."""
    indices = np.random.default_rng(seed).integers(0, n_samples, size=size)
    return np.bincount(indices, minlength=n_samples).astype(np.float64)


def _fit_tree(tree_cls, X, y, params, info, seed, sample_weight=None):
    weights = bootstrap_weights(info["seed"], info["size"], info["train_size"])
    if sample_weight is not None:
        # Jak w RandomForest scikit-learn: liczba wylosowan razy waga uzytkownika.
        weights *= sample_weight
        if not weights.sum() > 0:
            # Drzewo bez danych dalaby NaN (regresja) albo puste prawdopodobienstwa.
            raise ValueError(
                "Bootstrap drzewa zawiera tylko obserwacje z sample_weight = 0; "
                "za malo obserwacji z dodatnia waga albo za male max_samples"
            )
    tree = tree_cls(**tree_kwargs(params), random_state=seed)
    # Obserwacje z waga 0 (spoza bootstrapu) sa pomijane przez splitter CART.
    return tree.fit(X, y, sample_weight=weights)


def estimate_full_depth(tree_cls, X, y, task, n_trees, seed_seq, n_jobs=None, sample_weight=None):
    """Mediana glebokosci pelnych drzew (hiperparametry domyslne RF) na bootstrapach."""
    n_samples, n_features = X.shape
    params = default_params(task, n_samples, n_features)
    rng = np.random.default_rng(seed_seq)
    jobs = []
    for _ in range(n_trees):
        info = {"seed": int(rng.integers(0, 2**31 - 1)), "size": n_samples,
                "train_size": n_samples}
        jobs.append((info, int(rng.integers(0, 2**31 - 1))))
    trees = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_fit_tree)(tree_cls, X, y, params, info, seed, sample_weight)
        for info, seed in jobs
    )
    return int(np.median([tree.get_depth() for tree in trees]))


def estimate_signal(tree_cls, X, y, task, n_trees, seed_seq, n_jobs=None, sample_weight=None):
    """Sila sygnalu: wynik OOB lasu z domyslnymi hiperparametrami RF.

    Klasyfikacja: OOB accuracy (y zakodowane 0..C-1), regresja: OOB R^2. Liczone na
    obserwacjach, ktore byly poza bootstrapem co najmniej jednego drzewa; z sample_weight
    drzewa i wynik sa wazone.
    """
    n_samples, n_features = X.shape
    params = default_params(task, n_samples, n_features)
    rng = np.random.default_rng(seed_seq)
    jobs = []
    for _ in range(n_trees):
        info = {"seed": int(rng.integers(0, 2**31 - 1)), "size": n_samples,
                "train_size": n_samples}
        jobs.append((info, int(rng.integers(0, 2**31 - 1))))
    trees = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_fit_tree)(tree_cls, X, y, params, info, seed, sample_weight)
        for info, seed in jobs
    )
    classification = task == "classification"
    n_classes = int(y.max()) + 1 if classification else 1
    total = np.zeros((n_samples, n_classes))
    counts = np.zeros(n_samples)
    for tree, (info, _) in zip(trees, jobs):
        oob = bootstrap_weights(info["seed"], info["size"], n_samples) == 0
        if not oob.any():
            continue
        if classification:
            proba = tree.predict_proba(X[oob])
            total[np.ix_(oob, tree.classes_.astype(int))] += proba
        else:
            total[oob, 0] += tree.predict(X[oob])
        counts[oob] += 1
    seen = counts > 0
    if not seen.any():
        return float("nan")
    if sample_weight is not None:
        weights = sample_weight[seen]
        if weights.sum() <= 0:
            return float("nan")
        if classification:
            return float(np.average(total[seen].argmax(axis=1) == y[seen], weights=weights))
        pred = total[seen, 0] / counts[seen]
        resid = np.sum(weights * (y[seen] - pred) ** 2)
        spread = np.sum(weights * (y[seen] - np.average(y[seen], weights=weights)) ** 2)
        return float(1 - resid / spread) if spread > 0 else 0.0
    if classification:
        return float(np.mean(total[seen].argmax(axis=1) == y[seen]))
    pred = total[seen, 0] / counts[seen]
    resid = np.sum((y[seen] - pred) ** 2)
    spread = np.sum((y[seen] - y[seen].mean()) ** 2)
    return float(1 - resid / spread) if spread > 0 else 0.0


# Ile drzew na watek liczy predykcje naraz; pamiec wynikow: paczka x n x C liczb float64.
_TREES_PER_JOB = 2


def _ordered_batches(tasks, n_jobs):
    """Wyniki zadan (funkcja, argumenty) w kolejnosci listy, liczone paczkami.

    W pamieci jest naraz najwyzej jedna paczka wynikow (efektywne n_jobs x _TREES_PER_JOB
    zadan), a nie wyniki wszystkich drzew. Kolejnosc wynikow, a wiec i kolejnosc sumowania,
    nie zalezy od n_jobs ani rozmiaru paczki: suma jest identyczna co do bitu.
    """
    batch = max(1, effective_n_jobs(n_jobs)) * _TREES_PER_JOB
    with Parallel(n_jobs=n_jobs, prefer="threads") as parallel:
        for start in range(0, len(tasks), batch):
            yield from parallel(delayed(func)(*args) for func, args in tasks[start:start + batch])


def _tree_predictions(estimators, X, method, n_jobs):
    return _ordered_batches([(getattr(tree, method), (X,)) for tree in estimators], n_jobs)


def _oob_output(tree, X, info, method):
    """Maska obserwacji spoza bootstrapu drzewa i predykcja drzewa dla nich (albo None)."""
    mask = bootstrap_weights(info["seed"], info["size"], info["train_size"]) == 0
    if not mask.any():
        return mask, None
    return mask, getattr(tree, method)(X[mask])


class _HDRFBase(BaseEstimator):
    """Wspolne trenowanie drzew dla klasyfikacji i regresji."""

    _task = None
    _tree_cls = None

    def __init__(
        self,
        n_estimators=100,
        randomize=HYPERPARAMETERS,
        random_state=None,
        sampling_config=None,
        n_jobs=None,
        fixed_params=None,
        oob_score=False,
    ):
        self.n_estimators = n_estimators
        self.randomize = randomize
        self.random_state = random_state
        self.sampling_config = sampling_config
        self.n_jobs = n_jobs
        self.fixed_params = fixed_params
        self.oob_score = oob_score

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        # Braki danych (NaN) obsluguja drzewa CART scikit-learn; inf jest odrzucane.
        tags.input_tags.allow_nan = True
        return tags

    def fit(self, X, y, sample_weight=None):
        """Uczy las.

        sample_weight: nieujemne wagi obserwacji (domyslnie rowne). Waga obserwacji w
        drzewie to liczba jej wylosowan w bootstrapie razy sample_weight, jak w
        RandomForest scikit-learn. Bootstrap losuje obserwacje z rownym
        prawdopodobienstwem, wiec waga calkowita k nie jest rownowazna k kopiom wiersza.
        Wagi dzialaja tez w pilotazu D_full i regule sygnalu.

        Przy oob_score=True (albo funkcji metryki f(y_true, y_pred)) liczy predykcje OOB:
        dla kazdej obserwacji srednia drzew, ktorych bootstrap jej nie wylosowal. Wynik:
        oob_score_ (domyslnie accuracy / R^2, bez wag, jak w RandomForest) oraz
        oob_decision_function_ (klasyfikacja) albo oob_prediction_ (regresja).
        """
        if (isinstance(self.n_estimators, bool)
                or not isinstance(self.n_estimators, Integral)
                or self.n_estimators < 1):
            raise ValueError("n_estimators musi byc dodatnia liczba calkowita")
        if isinstance(self.randomize, str):
            raise ValueError("randomize musi byc krotka/lista nazw hiperparametrow")
        if not (isinstance(self.oob_score, (bool, np.bool_)) or callable(self.oob_score)):
            raise ValueError("oob_score musi byc bool albo funkcja metryki f(y_true, y_pred)")
        try:
            enabled = tuple(self.randomize)
        except TypeError as exc:
            raise ValueError("randomize musi byc iterowalne") from exc
        unknown = set(enabled).difference(HYPERPARAMETERS)
        if unknown:
            raise ValueError(f"Nieznane hiperparametry: {sorted(unknown)}")

        config = SamplingConfig() if self.sampling_config is None else self.sampling_config
        if not isinstance(config, SamplingConfig):
            raise ValueError("sampling_config musi byc obiektem SamplingConfig albo None")
        # Pola None -> stale modelu koncowego dla zadania; self.sampling_config pozostaje bez zmian.
        config = config.resolve(self._task)
        if (self.random_state is not None and
                (isinstance(self.random_state, bool) or
                 not isinstance(self.random_state, Integral) or
                 self.random_state < 0)):
            raise ValueError("random_state musi byc nieujemna liczba calkowita lub None")

        # validate_data ustawia n_features_in_ i (dla wejscia z nazwami kolumn) feature_names_in_.
        # Konwersja X i y jak wczesniej w check_X_y; min. 2 obserwacje (pilotaz D_full, bootstrap).
        X, y = validate_data(
            self, X, y, dtype=np.float32, ensure_all_finite="allow-nan", ensure_min_samples=2,
            y_numeric=(self._task == "regression"),
        )
        n_samples = X.shape[0]
        if sample_weight is not None:
            sample_weight = _check_sample_weight(
                sample_weight, X, dtype=np.float64, ensure_non_negative=True, copy=True,
            )
            if not sample_weight.sum() > 0:
                raise ValueError("Suma sample_weight musi byc dodatnia")
        if self._task == "classification":
            check_classification_targets(y)
            # Kodujemy etykiety raz (0..K-1); drzewa ucza sie na kodach, co omija
            # kosztowne kodowanie etykiet tekstowych w kazdym drzewie.
            self.classes_, y = np.unique(y, return_inverse=True)
            self.n_classes_ = len(self.classes_)
            y = y.astype(np.float64)

        # Stala kolejnosc strumieni, niezalezna od randomize / liczby drzew.
        root = np.random.SeedSequence(self.random_state)
        self.seed_entropy_ = root.entropy  # przy random_state=None pozwala odtworzyc trening
        # Indeksy strumieni sa stale: nowe grupy dopisujemy na koncu, zeby nie
        # zmieniac losowan wczesniejszych wersji (spawn(n)[i] nie zalezy od n).
        child_seeds = root.spawn(len(_STREAMS) + 2)
        bootstrap_rng = np.random.default_rng(child_seeds[0])
        tree_rng = np.random.default_rng(child_seeds[1])
        param_rngs = {
            name: np.random.default_rng(child_seeds[_STREAMS[name]])
            for name in HYPERPARAMETERS
        }

        # D_full: mediana glebokosci kilku pelnych drzew (domyslne RF) na bootstrapach.
        self.d_full_ = None
        if "complexity" in enabled:
            self.d_full_ = estimate_full_depth(
                self._tree_cls, X, y, self._task, config.n_pilot_trees,
                child_seeds[_STREAMS["d_full"]], self.n_jobs, sample_weight,
            )

        # Regula sygnalu (eksperymentalna): stale zlozonosci zalezne od wyniku OOB pilotazu.
        self.signal_ = None
        if "complexity" in enabled and config.signal_rule != "none":
            self.signal_ = estimate_signal(
                self._tree_cls, X, y, self._task, config.n_signal_trees,
                child_seeds[_STREAMS["signal"]], self.n_jobs, sample_weight,
            )
            config = apply_signal_rule(config, self.signal_)
        # Konfiguracja faktycznie uzyta w fit (rozwiazana dla zadania, po regule sygnalu).
        self.sampling_config_ = config

        # Najpierw (sekwencyjnie) losujemy konfiguracje i ziarna: wynik nie zalezy od n_jobs.
        self.tree_params_ = []
        self.bootstrap_info_ = []
        self.tree_seeds_ = []
        for _ in range(int(self.n_estimators)):
            params = sample_params(
                param_rngs, self._task, n_samples, self.n_features_in_,
                enabled, config=config, d_full=self.d_full_,
                fixed=self.fixed_params,
            )
            bootstrap_seed = int(bootstrap_rng.integers(0, 2**31 - 1))
            tree_seed = int(tree_rng.integers(0, 2**31 - 1))
            # Nie ograniczamy do n: max_samples jest ratio i moze byc > 1.
            bootstrap_size = max(1, int(round(params["max_samples"] * n_samples)))
            self.tree_params_.append(params)
            self.bootstrap_info_.append({
                "seed": bootstrap_seed,
                "size": bootstrap_size,
                "train_size": n_samples,
            })
            self.tree_seeds_.append(tree_seed)

        self.estimators_ = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(_fit_tree)(self._tree_cls, X, y, params, info, seed, sample_weight)
            for params, info, seed in zip(
                self.tree_params_, self.bootstrap_info_, self.tree_seeds_
            )
        )
        # Atrybuty OOB z poprzedniego fit nie moga przetrwac fit z oob_score=False.
        for name in ("oob_score_", "oob_decision_function_", "oob_prediction_"):
            self.__dict__.pop(name, None)
        if self.oob_score:
            self._set_oob(X, y)
        return self

    def _set_oob(self, X, y):
        """Predykcje i wynik OOB; y jak w fit (w klasyfikacji kody 0..C-1)."""
        classification = self._task == "classification"
        method = "predict_proba" if classification else "predict"
        total = np.zeros((X.shape[0], self.n_classes_ if classification else 1), dtype=np.float64)
        counts = np.zeros(X.shape[0], dtype=np.int64)
        tasks = [(_oob_output, (tree, X, info, method))
                 for tree, info in zip(self.estimators_, self.bootstrap_info_)]
        for tree, (mask, part) in zip(self.estimators_, _ordered_batches(tasks, self.n_jobs)):
            if part is None:
                continue
            if classification:
                total[np.ix_(mask, tree.classes_.astype(np.intp))] += part
            else:
                total[mask, 0] += part
            counts[mask] += 1

        covered = counts > 0
        oob = np.full_like(total, np.nan)
        oob[covered] = total[covered] / counts[covered, None]
        if not covered.all():
            warnings.warn(
                f"{int((~covered).sum())} z {covered.size} obserwacji nie bylo poza bootstrapem "
                "zadnego drzewa: ich predykcje OOB to NaN, a oob_score_ liczono bez nich. "
                "Zwieksz n_estimators.", UserWarning,
            )
        if classification:
            self.oob_decision_function_ = oob
            y_true = self.classes_[y[covered].astype(np.intp)]
            y_pred = self.classes_[oob[covered].argmax(axis=1)]
            metric = accuracy_score
        else:
            self.oob_prediction_ = oob[:, 0]
            y_true, y_pred = y[covered], oob[covered, 0]
            metric = r2_score
        if callable(self.oob_score):
            metric = self.oob_score
        self.oob_score_ = float(metric(y_true, y_pred)) if covered.any() else float("nan")

    @property
    def feature_importances_(self):
        """Waznosc cech MDI (sredni spadek nieczystosci), jak w RandomForest scikit-learn.

        Srednia znormalizowanych waznosci drzew z co najmniej jednym podzialem, znormalizowana
        do sumy 1 (same zera, gdy zadne drzewo nie ma podzialu). MDI liczone jest na danych
        treningowych i faworyzuje cechy o wielu unikalnych wartosciach; do interpretacji
        lepsza bywa sklearn.inspection.permutation_importance na danych testowych.
        """
        check_is_fitted(self, "estimators_")
        importances = [tree.feature_importances_ for tree in self.estimators_
                       if tree.tree_.node_count > 1]
        if not importances:
            return np.zeros(self.n_features_in_, dtype=np.float64)
        mean = np.mean(importances, axis=0, dtype=np.float64)
        return mean / mean.sum()

    def _validated_prediction_input(self, X, n_trees):
        check_is_fitted(self, "estimators_")
        # reset=False: kontrola liczby i nazw cech wzgledem fit (standardowe komunikaty sklearn).
        X = validate_data(self, X, dtype=np.float32, ensure_all_finite="allow-nan", reset=False)
        if n_trees is None:
            count = len(self.estimators_)
        else:
            if (isinstance(n_trees, bool) or not isinstance(n_trees, Integral)
                    or not 1 <= n_trees <= len(self.estimators_)):
                raise ValueError(f"n_trees musi nalezec do [1, {len(self.estimators_)}]")
            count = int(n_trees)
        return X, count


class HDRFClassifier(ClassifierMixin, _HDRFBase):
    """HDRF dla klasyfikacji: srednia prawdopodobienstw."""

    _task = "classification"
    _tree_cls = DecisionTreeClassifier

    def predict_proba(self, X, n_trees=None):
        X, count = self._validated_prediction_input(X, n_trees)
        trees = self.estimators_[:count]
        probabilities = np.zeros((X.shape[0], len(self.classes_)), dtype=np.float64)
        for tree, part in zip(trees, _tree_predictions(trees, X, "predict_proba", self.n_jobs)):
            positions = tree.classes_.astype(np.intp)
            probabilities[:, positions] += part
        return probabilities / count

    def predict(self, X, n_trees=None):
        probabilities = self.predict_proba(X, n_trees=n_trees)
        return self.classes_[np.argmax(probabilities, axis=1)]


class HDRFRegressor(RegressorMixin, _HDRFBase):
    """HDRF dla regresji: srednia predykcji drzew."""

    _task = "regression"
    _tree_cls = DecisionTreeRegressor

    def predict(self, X, n_trees=None):
        X, count = self._validated_prediction_input(X, n_trees)
        trees = self.estimators_[:count]
        predictions = np.zeros(X.shape[0], dtype=np.float64)
        for part in _tree_predictions(trees, X, "predict", self.n_jobs):
            predictions += part
        return predictions / count
