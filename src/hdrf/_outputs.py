"""Wspolny silnik wyjsc drzew (modul prywatny).

Daje wyjscia pojedynczych drzew lasu (HDRF, RandomForest, ExtraTrees) dla dowolnego
wyboru drzew: prawdopodobienstwa wyrownane do kolumn ``classes_`` albo predykcje regresji.
Na nim opieraja sie funkcje analityczne (metryki, kalibracja, krzywe zbieznosci,
diagnostyka) i w przyszlosci predykcja podzbiorow drzew.

Zasady:
- obliczenia ida paczkami drzew (``_ordered_batches``), a sumy w razie potrzeby takze
  blokami wierszy, wiec w pamieci nie ma naraz wyjsc wszystkich drzew;
- kolejnosc sumowania wyznacza wylacznie kolejnosc wybranych drzew, wiec wynik jest
  identyczny co do bitu przy kazdym n_jobs, rozmiarze paczki i bloku wierszy;
- dla HDRF ``mean(trees=k)`` jest identyczne co do bitu z ``predict_proba(X, n_trees=k)``.

Oznaczenia wymiarow: n - obserwacje, C - klasy, T - drzewa modelu, m - wybrane drzewa.
"""

from numbers import Integral

import numpy as np
from joblib import Parallel, delayed, effective_n_jobs
from scipy.sparse import issparse
from sklearn import get_config
from sklearn.base import is_classifier
from sklearn.tree import BaseDecisionTree
from sklearn.utils import get_tags
from sklearn.utils.validation import check_is_fitted, validate_data


# Ile drzew na watek liczy predykcje naraz; pamiec wynikow: paczka x n x C liczb float64.
_TREES_PER_JOB = 2


def _ordered_batches(tasks, n_jobs):
    """Wyniki zadan (funkcja, argumenty) w kolejnosci listy, liczone paczkami.

    W pamieci jest naraz najwyzej jedna paczka wynikow (efektywne n_jobs x _TREES_PER_JOB
    zadan), a nie wyniki wszystkich drzew. Kolejnosc wynikow, a wiec i kolejnosc sumowania,
    nie zalezy od n_jobs ani rozmiaru paczki: suma jest identyczna co do bitu.
    """
    batch = _batch_size(n_jobs)
    with Parallel(n_jobs=n_jobs, prefer="threads") as parallel:
        for start in range(0, len(tasks), batch):
            yield from parallel(delayed(func)(*args) for func, args in tasks[start:start + batch])


def _batch_size(n_jobs):
    return max(1, effective_n_jobs(n_jobs)) * _TREES_PER_JOB


# --- zadania dla watkow (funkcje modulu, zeby daly sie serializowac w innych backendach) ---

def _tree_output(tree, X, columns, n_classes, rows=slice(None)):
    """Wyjscie drzewa (float64): klasyfikacja (b, C) w kolumnach classes_, regresja (b,).

    columns: None dla regresji, "identity" gdy kolumny drzewa to 0..C-1, inaczej pozycje
    kolumn drzewa w classes_.
    """
    X = X[rows]
    # X jest juz walidowane przez silnik (float32, C-ciagle), wiec check_input=False, jak w
    # predict lasow scikit-learn i HDRF: te same liczby, bez kosztu walidacji przy kazdym drzewie.
    if columns is None:
        return np.asarray(tree.predict(X, check_input=False), dtype=np.float64)
    part = np.asarray(tree.predict_proba(X, check_input=False), dtype=np.float64)
    if isinstance(columns, str):
        return part
    out = np.zeros((X.shape[0], n_classes), dtype=np.float64)
    out[:, columns] = part
    return out


def _mapped_output(tree, X, columns, n_classes, func, rows=slice(None)):
    output = _tree_output(tree, X, columns, n_classes, rows)
    return output if func is None else func(output)


def _fill_output(tree, X, columns, n_classes, rows, out):
    """Wyjscie drzewa zapisane wprost do ``out`` (fragment bloku), bez zwracania kopii."""
    out[...] = _tree_output(tree, X, columns, n_classes, rows)


# --- etykiety -----------------------------------------------------------------------------

def encode_targets(classes, y):
    """Etykiety y -> kody kolumn 0..C-1 w ``classes`` (posortowanych, jak classes_ w sklearn).

    Etykieta spoza classes daje ValueError (zamiast cichego przypisania sasiedniego kodu).
    """
    classes = np.asarray(classes)
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError("y musi byc wektorem etykiet (n,)")
    codes = np.searchsorted(classes, y)
    clipped = np.minimum(codes, len(classes) - 1)
    unknown = classes[clipped] != y
    if np.any(unknown):
        raise ValueError(f"Etykiety spoza classes_ modelu: {np.unique(y[unknown]).tolist()}")
    return codes.astype(np.intp)


def labels_from_proba(classes, proba):
    """Etykiety z najwiekszym prawdopodobienstwem (remisy jak w predict: pierwsza klasa)."""
    return np.asarray(classes)[np.argmax(proba, axis=1)]


# --- silnik -------------------------------------------------------------------------------

class TreeOutputs:
    """Wyjscia drzew wytrenowanego lasu na ustalonym X.

    model: wytrenowany HDRFClassifier/HDRFRegressor, RandomForest*, ExtraTrees* albo inny las
    z ``estimators_`` zlozonym z drzew DecisionTree* i (klasyfikacja) ``classes_``, w ktorym
    drzewa ucza sie na kodach klas 0..C-1. Lista drzew jest zapamietywana przy tworzeniu.
    X: (n, p), walidowane jak w predict modelu (liczba i nazwy cech, float32, NaN tylko gdy
    model je obsluguje). Macierze rzadkie nie sa obslugiwane.
    n_jobs: liczba watkow; None oznacza n_jobs modelu.
    """

    def __init__(self, model, X, *, n_jobs=None):
        check_is_fitted(model, "estimators_")
        trees = list(model.estimators_)
        if not trees or not all(isinstance(tree, BaseDecisionTree) for tree in trees):
            raise TypeError("estimators_ modelu musi byc niepusta lista drzew DecisionTree* "
                            "(np. HDRF, RandomForest, ExtraTrees; nie GradientBoosting)")
        if getattr(model, "n_outputs_", 1) != 1:
            raise ValueError("Modele wielowyjsciowe (n_outputs_ > 1) nie sa obslugiwane")
        if issparse(X):
            raise ValueError("Macierze rzadkie nie sa obslugiwane; uzyj X.toarray()")
        allow_nan = get_tags(model).input_tags.allow_nan
        X = validate_data(model, X, reset=False, dtype=np.float32,
                          ensure_all_finite="allow-nan" if allow_nan else True)
        self._X = np.ascontiguousarray(X)
        self._trees = trees
        self.n_jobs = getattr(model, "n_jobs", None) if n_jobs is None else n_jobs

        if is_classifier(model):
            self.task = "classification"
            self.classes_ = np.array(model.classes_, copy=True)
            if self.classes_.ndim != 1:
                raise ValueError("classes_ musi byc wektorem (model jednowyjsciowy)")
            self._n_classes = len(self.classes_)
            self._columns = [self._tree_columns(tree) for tree in trees]
            self.output_shape = (self._X.shape[0], self._n_classes)
        else:
            self.task = "regression"
            self.classes_ = None
            self._n_classes = None
            self._columns = [None] * len(trees)
            self.output_shape = (self._X.shape[0],)

    def _tree_columns(self, tree):
        codes = np.asarray(tree.classes_)
        positions = codes.astype(np.intp)
        if (codes.ndim != 1 or not np.array_equal(positions, codes)
                or positions.min() < 0 or positions.max() >= self._n_classes
                or len(np.unique(positions)) != len(positions)):
            raise ValueError("Drzewa musza byc uczone na kodach klas 0..C-1 (jak w HDRF i "
                             "RandomForest); classes_ drzewa nie pasuje do classes_ modelu")
        if np.array_equal(positions, np.arange(self._n_classes)):
            return "identity"
        return positions

    @property
    def n_trees(self):
        """T: liczba drzew modelu."""
        return len(self._trees)

    @property
    def n_samples(self):
        return self._X.shape[0]

    # --- wybor drzew ---

    def tree_indices(self, trees=None):
        """Indeksy wybranych drzew, shape (m,), w kolejnosci agregacji.

        trees: None (wszystkie), int k (pierwsze k), slice, sekwencja indeksow 0..T-1
        (dowolna kolejnosc, powtorzenia dozwolone) albo maska bool o dlugosci T.
        """
        n_trees = self.n_trees
        if trees is None:
            return np.arange(n_trees, dtype=np.intp)
        if isinstance(trees, (bool, np.bool_)):
            raise TypeError("trees nie moze byc bool; maska musi byc tablica o dlugosci T")
        if isinstance(trees, Integral):
            if not 1 <= trees <= n_trees:
                raise ValueError(f"Liczba drzew musi nalezec do [1, {n_trees}]")
            return np.arange(int(trees), dtype=np.intp)
        if isinstance(trees, slice):
            indices = np.arange(n_trees, dtype=np.intp)[trees]
        else:
            array = np.asarray(trees)
            if array.ndim != 1:
                raise ValueError("trees musi byc jednowymiarowe")
            if array.dtype == bool:
                if array.shape[0] != n_trees:
                    raise ValueError(f"Maska drzew musi miec dlugosc {n_trees}")
                indices = np.flatnonzero(array).astype(np.intp)
            elif array.size and not np.issubdtype(array.dtype, np.integer):
                raise TypeError("Indeksy drzew musza byc liczbami calkowitymi")
            else:
                indices = array.astype(np.intp)
                if indices.size and (indices.min() < 0 or indices.max() >= n_trees):
                    raise ValueError(f"Indeksy drzew musza nalezec do [0, {n_trees - 1}]")
        if indices.size == 0:
            raise ValueError("Wybrano 0 drzew")
        return indices

    # --- wyjscia pojedynczych drzew ---

    def _tasks(self, indices, func=None, rows=slice(None)):
        return [(_mapped_output, (self._trees[i], self._X, self._columns[i], self._n_classes,
                                  func, rows)) for i in indices]

    def iter_tree_outputs(self, trees=None):
        """Pary (indeks drzewa, wyjscie) w kolejnosci wyboru, liczone paczkami.

        Wyjscie float64: klasyfikacja (n, C) w kolumnach classes_, regresja (n,).
        """
        indices = self.tree_indices(trees)
        return zip(indices.tolist(), _ordered_batches(self._tasks(indices), self.n_jobs))

    def map_trees(self, func, trees=None):
        """Lista func(wyjscie drzewa) w kolejnosci wyboru; func liczona w watku roboczym.

        Pozwala trzymac w pamieci tylko wyniki zredukowane (np. wektor bledow (n,) na drzewo).
        func musi byc bezpieczna watkowo; przy backendzie procesowym joblib musi dac sie
        serializowac.
        """
        if not callable(func):
            raise TypeError("func musi byc funkcja")
        indices = self.tree_indices(trees)
        return list(_ordered_batches(self._tasks(indices, func), self.n_jobs))

    def iter_row_blocks(self, rows_per_block, trees=None):
        """Pary (wiersze, blok): wyjscia wszystkich wybranych drzew na kolejnych blokach wierszy.

        blok: float64, C-ciagly, (m, b, C) w kolumnach classes_ albo (m, b) w regresji; drzewa
        w kolejnosci wyboru, b <= rows_per_block. Watki zapisuja wyjscia wprost do bloku, wiec
        poza nim w pamieci sa tylko wyjscia aktualnie liczonych drzew. Blok to jeden bufor
        nadpisywany w kolejnym kroku: nie wolno trzymac referencji do poprzedniego bloku.
        """
        if isinstance(rows_per_block, (bool, np.bool_)) or not isinstance(rows_per_block,
                                                                           Integral):
            raise TypeError("rows_per_block musi byc liczba calkowita")
        if rows_per_block < 1:
            raise ValueError("rows_per_block musi byc >= 1")
        indices = self.tree_indices(trees)
        n, m = self.n_samples, len(indices)
        rows_per_block = min(int(rows_per_block), n)
        tail = self.output_shape[1:]
        width = int(np.prod(tail, dtype=np.intp))
        buffer = np.empty(m * rows_per_block * width, dtype=np.float64)
        # Jedno wywolanie puli na blok: wyniki trafiaja wprost do bloku, wiec nie trzeba
        # paczek (_ordered_batches), a kazde wywolanie Parallel kosztuje ok. 10 ms czekania.
        with Parallel(n_jobs=self.n_jobs, prefer="threads") as parallel:
            for start in range(0, n, rows_per_block):
                rows = slice(start, min(start + rows_per_block, n))
                size = rows.stop - rows.start
                block = buffer[:m * size * width].reshape((m, size) + tail)
                parallel(delayed(_fill_output)(self._trees[i], self._X, self._columns[i],
                                               self._n_classes, rows, block[j])
                         for j, i in enumerate(indices.tolist()))
                yield rows, block

    # --- agregacja ---

    def _row_blocks(self, n_selected, width):
        """Bloki wierszy tak, by paczka wyjsc miescila sie w working_memory scikit-learn."""
        n = self.n_samples
        batch = min(_batch_size(self.n_jobs), n_selected)
        budget = get_config()["working_memory"] * 2**20
        rows = max(1, int(budget // (batch * width * 8)))
        if rows >= n:
            return [slice(0, n)]
        return [slice(start, min(start + rows, n)) for start in range(0, n, rows)]

    def tree_sum(self, trees=None, transform=None):
        """Suma po wybranych drzewach transform(wyjscie), w kolejnosci wyboru (float64).

        transform: None (suma wyjsc, ksztalt output_shape) albo funkcja wierszowa: dla
        wyjscia (b, C) / (b,) zwraca tablice o pierwszym wymiarze b (np. wskaznik
        p(y) = 0). Wiersze moga byc liczone blokami; kazdy element sumuje drzewa w tej
        samej kolejnosci, wiec wynik nie zalezy od podzialu.
        """
        indices = self.tree_indices(trees)
        width = self._n_classes or 1
        total = None
        for rows in self._row_blocks(len(indices), width):
            block = None
            for output in _ordered_batches(self._tasks(indices, transform, rows), self.n_jobs):
                output = np.asarray(output)
                if output.ndim == 0 or output.shape[0] != rows.stop - rows.start:
                    raise ValueError("transform musi zwracac tablice z pierwszym wymiarem "
                                     "rownym liczbie wierszy wejscia")
                if block is None:
                    block = np.zeros(output.shape, dtype=np.float64)
                block += output
            if total is None:
                total = np.empty((self.n_samples,) + block.shape[1:], dtype=np.float64)
            total[rows] = block
        return total

    def mean(self, trees=None):
        """Predykcja lasu z wybranych drzew: srednia wyjsc, ksztalt output_shape."""
        indices = self.tree_indices(trees)
        total = self.tree_sum(indices)
        total /= len(indices)  # w miejscu: te same liczby co sum / m, bez drugiej macierzy n x C
        return total

    def _check_ks(self, ks, n_selected):
        ks = np.asarray(ks)
        if ks.ndim == 0:
            ks = ks.reshape(1)
        if (ks.ndim != 1 or ks.size == 0 or ks.dtype == bool
                or not np.issubdtype(ks.dtype, np.integer)):
            raise ValueError("ks musi byc niepusta sekwencja liczb calkowitych")
        if ks[0] < 1 or ks[-1] > n_selected or np.any(np.diff(ks) <= 0):
            raise ValueError(f"ks musza byc sciscle rosnace i nalezec do [1, {n_selected}]")
        return ks.tolist()

    def iter_prefix_means(self, ks, trees=None):
        """Pary (k, srednia pierwszych k wybranych drzew) dla rosnacych ks.

        Jedno przejscie po drzewach; w pamieci akumulator output_shape i jedna paczka wyjsc.
        Dla HDRF i trees=None wynik dla k jest identyczny z predict_proba(X, n_trees=k).
        """
        indices = self.tree_indices(trees)
        ks = self._check_ks(ks, len(indices))
        return self._prefix_generator(indices[:ks[-1]], ks)

    def _prefix_generator(self, indices, ks):
        total = np.zeros(self.output_shape, dtype=np.float64)
        pending = iter(ks)
        target = next(pending)
        for count, output in enumerate(_ordered_batches(self._tasks(indices), self.n_jobs), 1):
            total += output
            if count == target:
                yield count, total / count
                target = next(pending, None)

    def prefix_means(self, ks, trees=None):
        """Srednie pierwszych k drzew dla kazdego k z ks: (K, n, C) albo (K, n).

        Pamiec K x n x C; krzywe zbieznosci powinny uzywac iter_prefix_means.
        """
        return np.stack([mean for _, mean in self.iter_prefix_means(ks, trees)])
