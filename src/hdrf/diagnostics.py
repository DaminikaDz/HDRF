"""Diagnostyka drzew lasu: sila drzew, korelacja ich bledow i ambiguity.

Trzy miary opisuja, skad bierze sie jakosc lasu (Breiman 2001; Krogh, Vedelsby 1995):

- sila drzewa (``tree_score``): jakosc pojedynczego drzewa na (X, y). Klasyfikacja:
  accuracy drzewa (wieksza = lepiej). Regresja: RMSE drzewa (mniejsza = lepiej). To nie jest
  sila marginesowa Breimana, tylko zwykla metryka pojedynczego drzewa, jak w E1.
- korelacja bledow (``correlation``): srednia, po parach roznych drzew, korelacji Pearsona
  ich wektorow bledow po obserwacjach. Mniejsza oznacza bardziej roznorodne bledy, wiec
  wiekszy zysk z usredniania przy tej samej sile drzew. Bledy: klasyfikacja ``"soft"``
  1 - p_t(y) (domyslnie, jak w E1) albo ``"hard"`` 1[argmax p_t != y]; regresja: reszty
  y - f_t(x).
- ambiguity: sredni rozrzut drzew wokol predykcji lasu, w skali straty kwadratowej
  (``component``). Dekompozycja Krogha-Vedelsby'ego jest dokladna:
      forest_loss = mean_tree_loss - ambiguity,
  a ``ambiguity_share = ambiguity / mean_tree_loss`` to czesc straty sredniego drzewa, ktora
  znika po usrednieniu. Wieksza ambiguity SAMA W SOBIE nie oznacza lepszego modelu: rozrzut
  moze pochodzic ze slabszych drzew (wiekszy mean_tree_loss). O jakosci lasu mowi
  forest_loss; ambiguity mowi, ile usrednianie poprawia wzgledem sredniego drzewa.

Pamiec i czas: obserwacje sa przetwarzane blokami, a ``working_memory`` scikit-learn
(domyslnie 1024 MiB) obejmuje blok wyjsc drzew, macierz bledow, bufory watkow liczacych
kawalki bloku i biezace wyjscia drzew. Poza budzetem sa: macierz Grama bledow m x m
(m - liczba wybranych drzew), kilka wektorow dlugosci m i dwa wektory dlugosci n. Korelacja
kosztuje O(m^2 n) mnozen (BLAS syrk, polowa macierzy) i przy duzym m nie jest pomijalna
wzgledem predykcji drzew. Maly working_memory oznacza wiecej blokow, czyli wiecej wywolan
predykcji drzew, i wolniejsze liczenie. Podprobkowanie obserwacji lub par drzew
(``max_samples``, ``max_pairs``) jest zaplanowane na pozniej.

Wymiary: wyniki per drzewo maja ksztalt (m,), podsumowanie to liczby, a macierz korelacji
(``return_matrix=True``) ma ksztalt (m, m).

Roznice wzgledem E1 (``diagnostics_from_outputs`` w tagu thesis-e1 repozytorium pracy):
- E1 = ``error="soft", component="true_class"`` z ``labels`` zbioru; domyslne
  ``component="brier"`` rozklada pelny wektor prawdopodobienstw. Dla 2 klas ambiguity i
  mean_tree_loss w skali Briera sa dokladnie 2 razy wieksze, a ambiguity_share bez zmian.
- Klucze E1: tree_score -> mean_tree_score, tree_corr -> correlation, ambiguity ->
  ambiguity, amb_share -> ambiguity_share.
- Przy mean_tree_loss = 0 ambiguity_share to NaN (E1: 0.0).
- Identyczne co do bitu z E1: accuracy drzew i ambiguity (ta sama kolejnosc sumowania po
  drzewach dla kazdej obserwacji), w regresji z jednym blokiem takze RMSE drzew. Korelacja i
  ambiguity_share roznia sie kolejnoscia sumowania (Gram blokami), wiec zgodne z
  tolerancja zaokraglen (rtol 1e-12).
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from joblib import Parallel, cpu_count, delayed
from scipy.linalg.blas import dsyr, dsyrk
from sklearn import get_config
from sklearn.base import is_classifier
from sklearn.utils.validation import check_is_fitted

from ._outputs import TreeOutputs
from ._results import _Result, _frozen, _pandas
from .metrics import _check_labels, _check_targets

__all__ = ["TreeDiagnostics", "tree_diagnostics"]

_ERRORS = {"classification": ("soft", "hard"), "regression": ("residual",)}
_COMPONENTS = {"classification": ("brier", "true_class"), "regression": ("squared_error",)}


@dataclass(frozen=True, eq=False)
class TreeDiagnostics(_Result):
    """Wynik ``tree_diagnostics``: sila, korelacja bledow i ambiguity wybranych drzew.

    Tablice sa kopiami tylko do odczytu; m = n_selected, n = n_samples.

    Per drzewo, w kolejnosci wyboru (``to_frame()``):
      tree_index (m,)       - indeks drzewa w estimators_,
      tree_score (m,)       - accuracy (klasyfikacja, wiecej = lepiej) albo RMSE (regresja,
                              mniej = lepiej) drzewa; nazwa w score_name,
      tree_loss (m,)        - srednia strata kwadratowa drzewa w skali component,
      tree_correlation (m,) - srednia korelacja bledow drzewa z pozostalymi drzewami
                              (NaN, gdy blad drzewa jest staly albo nie ma innych drzew).
    Podsumowanie (``to_dict()``):
      mean_tree_score  - srednia tree_score (dla RMSE: srednia RMSE drzew, nie RMSE z puli),
      correlation      - srednia korelacja po parach roznych drzew o niestalych bledach
                         (przekatna nie wchodzi); NaN, gdy n_valid_pairs = 0,
      n_pairs          - m (m - 1) / 2; n_valid_pairs - pary z okreslona korelacja,
      n_constant_trees - drzewa o stalym bledzie na wszystkich obserwacjach (np. bezbledne),
      mean_tree_loss   - srednia tree_loss,
      ambiguity        - sredni rozrzut drzew wokol lasu (ta sama skala),
      forest_loss      - strata lasu (srednia wyjsc drzew) = mean_tree_loss - ambiguity,
      ambiguity_share  - ambiguity / mean_tree_loss (NaN, gdy mean_tree_loss = 0).
    correlation_matrix (m, m) - tylko przy return_matrix=True, inaczej None; wiersze i
    kolumny drzew o stalym bledzie to NaN, przekatna pozostalych to 1.
    """

    task: str
    error: str
    component: str
    score_name: str
    classes: Optional[Tuple]
    n_trees: int
    n_selected: int
    n_samples: int
    tree_index: np.ndarray
    tree_score: np.ndarray
    tree_loss: np.ndarray
    tree_correlation: np.ndarray
    mean_tree_score: float
    correlation: float
    n_pairs: int
    n_valid_pairs: int
    n_constant_trees: int
    mean_tree_loss: float
    ambiguity: float
    forest_loss: float
    ambiguity_share: float
    correlation_matrix: Optional[np.ndarray] = None

    def to_dict(self):
        """Podsumowanie jako zwykle struktury Pythona (bez tablic per drzewo i macierzy)."""
        out = super().to_dict()
        out.pop("correlation_matrix", None)
        if out["classes"] is not None:
            out["classes"] = list(out["classes"])
        return out

    def to_frame(self):
        """Tabela per drzewo: tree_index, tree_score, tree_loss, tree_correlation."""
        return _pandas().DataFrame({
            "tree_index": self.tree_index, "tree_score": self.tree_score,
            "tree_loss": self.tree_loss, "tree_correlation": self.tree_correlation,
        })


# --- walidacja ----------------------------------------------------------------------------

def _resolve_options(task, error, component):
    if error is None:
        error = _ERRORS[task][0]
    if component is None:
        component = _COMPONENTS[task][0]
    if error not in _ERRORS[task]:
        raise ValueError(f"error dla zadania {task}: {list(_ERRORS[task])}, podano {error!r}")
    if component not in _COMPONENTS[task]:
        raise ValueError(f"component dla zadania {task}: {list(_COMPONENTS[task])}, "
                         f"podano {component!r}")
    return error, component


def _task_of(model):
    check_is_fitted(model, "estimators_")
    return "classification" if is_classifier(model) else "regression"


def _class_positions(classes, labels, y):
    """(etykiety wyniku, pozycja y w classes_ modelu, maska y znanych modelowi)."""
    if labels is None:
        unknown = np.setdiff1d(y, classes)
        if unknown.size:
            raise ValueError(f"y zawiera etykiety spoza classes_ modelu: {unknown.tolist()}; "
                             "podaj labels (nadzbior classes_), jak w E1")
        labels = classes
    else:
        missing = np.setdiff1d(classes, np.asarray(labels))
        if missing.size:
            raise ValueError(f"labels nie zawiera klas modelu: {missing.tolist()}")
    labels, _ = _check_labels(labels, y)
    positions = np.searchsorted(classes, y)
    clipped = np.minimum(positions, len(classes) - 1)
    known = classes[clipped] == y
    return labels, np.where(known, clipped, 0).astype(np.intp), known


def _block_sizes(m, n_classes):
    """(wiersze bloku, wiersze kawalka) tak, by pamiec robocza miescila sie w working_memory.

    Blok to wyjscia wszystkich m drzew na b obserwacjach (m x b x C liczb float64) plus
    macierz bledow m x b i biezace wyjscia watkow liczacych drzewa (do 2 x C na watek).
    Klasyfikacja: blok jest dzielony na kawalki wierszy liczone rownolegle; bufory jednego
    kawalka to ok. m x e x (C + 6) liczb, a na wszystkie watki maszyny przypada ok. 1/4
    budzetu (co najmniej 1 wiersz), blok dostaje reszte. Regresja: kilka macierzy m x b
    (reszty, kwadraty, tymczasowe var), bez kawalkow.
    Rozmiary zaleza tylko od m, C, working_memory i liczby rdzeni, nie od n_jobs.
    """
    budget = get_config()["working_memory"] * 2**20
    cores = cpu_count()
    threads = min(m, cores)
    if n_classes is None:
        floats = 6 * m + 2 * threads + 4
        return max(1, int(budget // (8 * floats))), None
    chunk_row = 8 * cores * m * (n_classes + 6)
    chunk = max(1, int(budget / 4 // chunk_row))
    floats = m * n_classes + m + 2 * threads * n_classes + 4 * n_classes
    return max(1, int((budget - chunk * chunk_row) // (8 * floats))), chunk


def _over_trees(values):
    """(srednia, wariancja) po drzewach (os 0) dla kazdej obserwacji, sumowane po kolei.

    Dla macierzy (m, b) z b >= 2 numpy sumuje po drzewach po kolei, jak E1 na (B, n). Dla
    b = 1 kolumna jest ciagla i numpy sumowalby ja parami, wiec wtedy accumulate.
    """
    if values.shape[1] != 1:
        return values.mean(axis=0), values.var(axis=0)
    column = values[:, 0]
    mean = np.add.accumulate(column)[-1:] / column.shape[0]
    deviation = column - mean
    return mean, np.add.accumulate(deviation * deviation)[-1:] / column.shape[0]


def _row_chunks(size, step):
    return [slice(start, min(start + step, size)) for start in range(0, size, step)]


# --- akumulator korelacji -------------------------------------------------------------------

class _ErrorGram:
    """Scentrowana macierz Grama bledow drzew (m x m), scalana blokami wzorem Chana.

    Dla blokow a i b: G = G_a + G_b + (n_a n_b / n) d d^T, d = srednia_b - srednia_a.
    Liczona jest tylko gorna polowa (BLAS syrk i syr), kopiowana na koncu.
    """

    def __init__(self, m):
        self.count = 0
        self.mean = np.zeros(m)
        self.gram = np.zeros((m, m), order="F")
        self.low = np.full(m, np.inf)
        self.high = np.full(m, -np.inf)

    def update(self, errors):
        """errors (m, b), C-ciagla; zostaje scentrowana w miejscu."""
        np.minimum(self.low, errors.min(axis=1), out=self.low)
        np.maximum(self.high, errors.max(axis=1), out=self.high)
        size = errors.shape[1]
        block_mean = errors.mean(axis=1)
        errors -= block_mean[:, None]
        # errors.T jest F-ciagla (b, m), wiec BLAS nie kopiuje: G += errors @ errors.T
        self.gram = dsyrk(1.0, errors.T, beta=1.0, c=self.gram, trans=1, overwrite_c=1)
        if self.count:
            total = self.count + size
            delta = block_mean - self.mean
            self.gram = dsyr(self.count * size / total, delta, a=self.gram, overwrite_a=1)
            self.mean += delta * (size / total)
            self.count = total
        else:
            self.mean[:] = block_mean
            self.count = size

    def correlations(self):
        """(macierz korelacji z NaN dla drzew o stalym bledzie, maska drzew niestalych)."""
        corr, self.gram = self.gram, None
        for j in range(corr.shape[0] - 1):  # gorna polowa -> dolna, w miejscu (bez kopii m x m)
            corr[j + 1:, j] = corr[j, j + 1:]
        valid = (self.low < self.high) & (np.diag(corr) > 0)
        scale = np.sqrt(np.where(valid, np.diag(corr), 1.0))
        corr /= scale[:, None]
        corr /= scale[None, :]
        np.clip(corr, -1.0, 1.0, out=corr)  # jak np.corrcoef
        corr[~valid, :] = 0.0
        corr[:, ~valid] = 0.0
        np.fill_diagonal(corr, np.where(valid, 1.0, 0.0))
        return corr, valid


# --- obliczenia -----------------------------------------------------------------------------

def _diagnose(model, X, y, labels, error, component, trees, return_matrix, n_jobs):
    outputs = TreeOutputs(model, X, n_jobs=n_jobs)
    task = outputs.task
    error, component = _resolve_options(task, error, component)
    y = _check_targets(y)
    n = outputs.n_samples
    if y.shape[0] != n:
        raise ValueError(f"y ma {y.shape[0]} obserwacji, a X {n}")
    indices = outputs.tree_indices(trees)
    m = len(indices)
    if np.unique(indices).size != m:
        raise ValueError("trees zawiera powtorzone drzewa; kopia drzewa dawalaby sztuczna "
                         "korelacje 1")

    if task == "classification":
        classes = outputs.classes_
        result_labels, positions, known = _class_positions(classes, labels, y)
        n_classes = len(classes)
        onehot = (positions[:, None] == np.arange(n_classes)) & known[:, None]
    else:
        if labels is not None:
            raise ValueError("labels dotyczy tylko klasyfikacji")
        y = np.asarray(y, dtype=np.float64)
        if not np.all(np.isfinite(y)):
            raise ValueError("y zawiera NaN albo inf")
        result_labels, n_classes = None, None

    score_sum = np.zeros(m)  # trafienia albo suma kwadratow reszt
    loss_sum = np.zeros(m)
    amb_obs = np.empty(n)
    forest_obs = np.empty(n)
    gram = _ErrorGram(m)
    rows_per_block, chunk_rows = _block_sizes(m, n_classes)
    rows_per_block = min(rows_per_block, n)

    if task == "regression":
        for rows, block in outputs.iter_row_blocks(rows_per_block, indices):
            errors = y[rows] - block  # reszty, jak w E1
            tree_losses = errors ** 2
            score_sum += tree_losses.sum(axis=1)
            loss_sum += tree_losses.sum(axis=1)
            del tree_losses
            mean, amb_obs[rows] = _over_trees(errors)
            forest_obs[rows] = mean ** 2
            gram.update(errors)
            del errors
    else:
        error_buffer = np.empty(m * rows_per_block)

        def chunk(block, errors, rows, part):
            """Kawalek wierszy bloku (w watku): trafienia i straty drzew, rozrzut, bledy."""
            sub = block[:, part]
            pos, kn = positions[rows][part], known[rows][part]
            size = pos.shape[0]
            # kolejnosc C: redukcje po drzewach (var, mean) sumuja w tej samej kolejnosci co E1
            p_true = np.ascontiguousarray(sub[:, np.arange(size), pos])
            p_true[:, ~kn] = 0.0
            hits = (sub.argmax(axis=2) == pos) & kn
            if component == "true_class":
                miss = 1.0 - p_true  # (1 - p_t(y)), jak w E1
                losses = (miss ** 2).sum(axis=1)
                mean, amb = _over_trees(miss)
                forest = mean ** 2
            else:
                hot = onehot[rows][part]
                diff = sub - hot
                losses = np.einsum("tbc,tbc->t", diff, diff) + np.count_nonzero(~kn)
                mean = sub.mean(axis=0)
                forest = np.sum((mean - hot) ** 2, axis=1) + ~kn  # nieznana klasa: (0 - 1)^2
                np.subtract(sub, mean, out=diff)
                amb = np.einsum("tbc,tbc->b", diff, diff) / m
                miss = None
            hit_count = hits.sum(axis=1)
            if error == "hard":
                errors[:, part] = ~hits
            elif miss is not None:
                errors[:, part] = miss
            else:
                np.subtract(1.0, p_true, out=errors[:, part])
            return hit_count, losses, amb, forest

        with Parallel(n_jobs=outputs.n_jobs, prefer="threads") as parallel:
            for rows, block in outputs.iter_row_blocks(rows_per_block, indices):
                size = rows.stop - rows.start
                errors = error_buffer[:m * size].reshape(m, size)
                parts = _row_chunks(size, chunk_rows)
                results = parallel(delayed(chunk)(block, errors, rows, part) for part in parts)
                # sumy po kawalkach w stalej kolejnosci: wynik nie zalezy od n_jobs
                for part, (hit_count, losses, amb, forest) in zip(parts, results):
                    score_sum += hit_count
                    loss_sum += losses
                    amb_obs[rows][part] = amb
                    forest_obs[rows][part] = forest
                del results
                gram.update(errors)

    tree_score = score_sum / n if task == "classification" else np.sqrt(score_sum / n)
    tree_loss = loss_sum / n
    corr, valid = gram.correlations()
    n_valid = int(valid.sum())
    row_sums = corr.sum(axis=1) - valid  # bez przekatnej
    tree_corr = np.full(m, np.nan)
    correlation = np.nan
    if n_valid >= 2:
        tree_corr[valid] = row_sums[valid] / (n_valid - 1)
        correlation = float(row_sums[valid].sum() / (n_valid * (n_valid - 1)))
    matrix = None
    if return_matrix:
        corr[~valid, :] = np.nan
        corr[:, ~valid] = np.nan
        corr.setflags(write=False)
        matrix = corr
    del corr

    mean_tree_loss = float(np.mean(tree_loss))
    ambiguity = float(np.mean(amb_obs))
    share = ambiguity / mean_tree_loss if mean_tree_loss > 0 else np.nan
    return TreeDiagnostics(
        task=task, error=error, component=component,
        score_name="accuracy" if task == "classification" else "rmse",
        classes=None if result_labels is None else tuple(result_labels.tolist()),
        n_trees=outputs.n_trees, n_selected=m, n_samples=n,
        tree_index=_frozen(indices), tree_score=_frozen(tree_score),
        tree_loss=_frozen(tree_loss), tree_correlation=_frozen(tree_corr),
        mean_tree_score=float(np.mean(tree_score)), correlation=correlation,
        n_pairs=m * (m - 1) // 2, n_valid_pairs=n_valid * (n_valid - 1) // 2,
        n_constant_trees=m - n_valid, mean_tree_loss=mean_tree_loss, ambiguity=ambiguity,
        forest_loss=float(np.mean(forest_obs)), ambiguity_share=float(share),
        correlation_matrix=matrix,
    )


def tree_diagnostics(model, X, y, *, labels=None, error=None, component=None, trees=None,
                     return_matrix=False, n_jobs=None):
    """Sila drzew, korelacja ich bledow i ambiguity lasu na (X, y); opis miar w module.

    model     - las drzew (HDRF, RandomForest, ExtraTrees) albo slownik {nazwa: model}.
                Jeden model -> TreeDiagnostics; slownik -> {nazwa: TreeDiagnostics}.
    labels    - klasyfikacja: nadzbior classes_ (klasy nieznane modelowi maja p = 0, jak w
                E1); potrzebne, gdy y zawiera klase nieznana modelowi. Dla slownika domyslnie
                suma classes_ wszystkich modeli, wiec wyniki maja wspolna przestrzen klas.
    error     - bledy do korelacji: klasyfikacja "soft" (1 - p_t(y), domyslnie) albo "hard"
                (0/1); regresja "residual" (domyslnie, jedyna opcja).
    component - skala tree_loss, ambiguity i forest_loss: klasyfikacja "brier" (suma po
                klasach, domyslnie, forest_loss = Brier z hdrf.metrics) albo "true_class"
                ((1 - p_t(y))^2, jak w E1); regresja "squared_error" (forest_loss = MSE).
                Sila drzewa (accuracy / RMSE) nie zalezy od error ani component.
    trees     - wybor drzew jak w silniku (None, k, slice, indeksy, maska), bez powtorzen.
                Dla slownika: jeden wybor dla kazdego modelu (np. k musi byc <= T kazdego
                modelu) albo slownik {nazwa: wybor} z kluczami wszystkich modeli.
    return_matrix - czy zwrocic macierz korelacji m x m.
    n_jobs    - watki liczenia drzew; wynik nie zalezy od n_jobs.

    Kolejnosc kwantyfikatorow: korelacja jest liczona po obserwacjach dla kazdej pary drzew
    i usredniana po parach; ambiguity to wariancja po drzewach usredniona po obserwacjach.
    """
    if not isinstance(return_matrix, (bool, np.bool_)):
        raise TypeError("return_matrix musi byc bool")
    if not isinstance(model, dict):
        if isinstance(trees, dict):
            raise TypeError("trees jako slownik wymaga slownika modeli")
        return _diagnose(model, X, y, labels, error, component, trees, return_matrix, n_jobs)

    if not model:
        raise ValueError("Slownik modeli jest pusty")
    tasks = {name: _task_of(m) for name, m in model.items()}
    if len(set(tasks.values())) > 1:
        raise ValueError(f"Slownik laczy klasyfikacje i regresje: {tasks}")
    if isinstance(trees, dict):
        if set(trees) != set(model):
            raise ValueError("Klucze trees musza byc takie jak klucze slownika modeli")
        selections = trees
    else:
        selections = {name: trees for name in model}
    if labels is None and next(iter(tasks.values())) == "classification":
        labels = np.unique(np.concatenate([np.asarray(m.classes_) for m in model.values()]))
    results = {}
    for name, m in model.items():
        try:
            results[name] = _diagnose(m, X, y, labels, error, component, selections[name],
                                      bool(return_matrix), n_jobs)
        except (ValueError, TypeError) as err:
            raise type(err)(f"Model {name!r}: {err}") from err
    return results
