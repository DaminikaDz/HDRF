# HDRF — biblioteka

HDRF (*Hyperparameter-Diverse Random Forest*) to las losowy, w którym każde drzewo CART ma własne, losowo wybrane hiperparametry. Estymatory są zgodne ze scikit-learn (`fit`, `predict`, `predict_proba`, `clone`, walidacja krzyżowa).

**Status: wersja 0.1.0.** Punktem wyjścia był pakiet `hdrf` z repozytorium pracy (`../HDRF`, tag `thesis-e1`, stan wyników E1 v2). Zmiany względem niego opisuje `CHANGELOG.md`, a wyniki z pracy pilnują migawki. Warianty rozkładów porównywane w E0 są tylko w pakiecie repozytorium pracy. Plan rozbudowy (P0/P1/P2) jest w dokumencie *Audyt propozycji funkcjonalności biblioteki HDRF*. Pakiet nie jest publikowany na PyPI; klasyfikator `Private :: Do Not Upload` w `pyproject.toml` blokuje przypadkowe wysłanie.

## Instalacja

Wymagany Python ≥ 3.10. Komendy z katalogu `HDRF-biblioteka`, w PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

Dodatki opcjonalne: `.[analiza]` (pandas), `.[wykresy]` (matplotlib). Z innego projektu: `pip install <ścieżka>\HDRF-biblioteka`.

**Nie instaluj biblioteki do środowiska `../HDRF/.venv`.** Oba pakiety importują się jako `hdrf`; skrypty eksperymentów muszą używać zamrożonego kodu z `../HDRF/hdrf`.

## Użycie

```python
from hdrf import HDRFClassifier, HDRFRegressor, SamplingConfig

model = HDRFClassifier(n_estimators=500, random_state=42, n_jobs=-1).fit(X_train, y_train)
proba = model.predict_proba(X_test)

# Ablacja: losujemy tylko K (liczbę cech w węźle); randomize=() daje las w rozkładzie równoważny RandomForest.
tylko_k = HDRFRegressor(500, randomize=("max_features",), random_state=42)
```

Bez `sampling_config` modele używają stałych modelu końcowego (HDRF asymetryczny): w klasyfikacji P(depth) = 0,5 i L_max = 5, w regresji P(depth) = 0,7 i L_max = 3; poza tym π = 0,5, w = 0,65, a = 2, c = 1, BR = 1.

Pola `depth_mode_prob` i `leaf_max` w `SamplingConfig` domyślnie mają wartość `None`. Dla nich `fit` przyjmuje stałe właściwe dla zadania. Dlatego częściowa konfiguracja, np. `SamplingConfig(features_down=3)`, zmienia tylko podane pola. Rozstrzygnięta konfiguracja jest po treningu w atrybucie `sampling_config_`. HDRF klasyczny z pracy (te same stałe w obu zadaniach) daje `SamplingConfig.preset("classic")`.

`fit(X, y, sample_weight=...)` przyjmuje nieujemne wagi obserwacji, tak jak `RandomForest` w scikit-learn. Waga obserwacji w drzewie to liczba jej wylosowań w bootstrapie pomnożona przez `sample_weight`. Waga całkowita k nie jest więc równoważna k kopiom wiersza. Obserwacje z wagą 0 nie wpływają na drzewa ani na pilotaż D_full.

`feature_importances_` to ważność cech MDI (średni spadek nieczystości), liczona jak w `RandomForest`. MDI powstaje na danych treningowych i zawyża ważność cech o wielu unikalnych wartościach. Do interpretacji lepiej użyć `sklearn.inspection.permutation_importance` na danych testowych.

`oob_score=True` liczy ocenę OOB (*out-of-bag*). Każda obserwacja dostaje średnią predykcję z tych drzew, których bootstrap jej nie wylosował. Wynik trafia do `oob_score_`: domyślnie accuracy albo R², bez wag, jak w `RandomForest`. Można też podać własną metrykę `f(y_true, y_pred)`. Same predykcje OOB są w `oob_decision_function_` (klasyfikacja, prawdopodobieństwa) albo `oob_prediction_` (regresja). Obserwacje, które trafiły do bootstrapu każdego drzewa, mają NaN i ostrzeżenie; `oob_score_` liczy się wtedy bez nich. `oob_counts_` mówi, dla ilu drzew obserwacja była poza bootstrapem; 0 oznacza predykcję OOB NaN.

`random_state` przyjmuje nieujemną liczbę całkowitą, `None` albo `np.random.RandomState`. Z obiektu `RandomState` `fit` losuje jedno ziarno, jak scikit-learn, więc kolejne `fit` z tym samym obiektem dają różne lasy. Użyte ziarno jest w `seed_entropy_`, a `random_state=model.seed_entropy_` odtwarza ten sam las; dotyczy to też `random_state=None`.

Predykcje drzew liczone są paczkami po `n_jobs × 2` drzew i sumowane w stałej kolejności. W pamięci jest naraz jedna paczka wyników, a nie wyniki wszystkich drzew. Wynik jest identyczny co do bitu przy każdym `n_jobs`.

## Metryki

`hdrf.metrics` to cienka warstwa nad `sklearn.metrics` z definicjami metryk z pracy (E1):

```python
from hdrf.metrics import evaluate, score_predictions, sample_losses

evaluate(model, X_test, y_test)                       # domyślnie: log_loss, brier, accuracy (regresja: rmse, r2)
evaluate({"hdrf": model, "rf": rf}, X_test, y_test, ["log_loss", "roc_auc", "f1_macro"])
score_predictions(y_test, y_proba=proba, labels=labels)   # na gotowych predykcjach, bez modelu
straty = sample_losses(y_test, proba, "log_loss")          # strata dla każdej obserwacji
```

- Rejestr `METRICS` (`list_metrics()`, `get_metric()`) zna 8 metryk. Każda ma zadanie, rodzaj wejścia (prawdopodobieństwa, etykiety, wartości) i kierunek (`greater_is_better`). Klasyfikacja: `log_loss`, `brier`, `accuracy`, `balanced_accuracy`, `roc_auc`. Regresja: `rmse`, `mae`, `r2`. Inne nazwy `evaluate` liczy scorerem scikit-learn (`get_scorer`); straty mają wtedy znak minus (np. `neg_log_loss`). Własną metrykę podaje się jako obiekt `Metric`.
- **Brier** to średnia z sumy po klasach (p_c − [y = c])², zakres [0, 2], jak w pracy. W klasyfikacji binarnej to dwa razy `sklearn.metrics.brier_score_loss`.
- **Log-loss** liczy `sklearn.metrics.log_loss`, który przycina p do [ε, 1 − ε]. `sample_losses(..., clip=False)` daje `inf` tam, gdzie model dał prawdziwej klasie p = 0.
- **ROC AUC** wieloklasowy to one-vs-rest ze średnią makro.
- `evaluate` woła `predict_proba` raz. Dla HDRF, `RandomForestClassifier` i `ExtraTreesClassifier` etykiety to argmax prawdopodobieństw, czyli to samo co `predict`. Dla innych estymatorów etykiety pochodzą z `predict`.
- `labels` może być nadzbiorem `classes_` modelu, np. wszystkimi klasami zbioru danych. Klasy nieznane modelowi dostają wtedy p = 0, jak w E1.
- Etykieta spoza `labels` i NaN w prawdopodobieństwach dają błąd. NaN pojawia się np. w wierszach OOB bez drzewa.

## Jakość prawdopodobieństw

`hdrf.calibration` przyjmuje tablice `(y, proba)`, a nie model. Działa więc dla każdego klasyfikatora, a porównywane modele liczą się na tych samych obserwacjach. `hdrf.metrics.aligned_proba(model, X, labels)` daje prawdopodobieństwa w kolumnach wszystkich klas zbioru, jak w E1.

```python
from hdrf.calibration import (brier_decomposition, calibration_report,
                              paired_loss_difference, probability_report, tree_zero_fraction)

calibration_report(y, proba, kind="classwise").ece       # ECE, MCE, krzywa (raport.to_frame())
brier_decomposition(y, proba).to_dict()                  # REL, RES, UNC, within_bin
probability_report(y, proba_rf, tree_zero_fraction=tree_zero_fraction(rf, X, y))
paired_loss_difference(y, proba_rf, proba_hdrf).gain_share_zero_a   # delta > 0: lepszy HDRF
```

- **`calibration_report`:** ECE i MCE, top-label albo classwise (one-vs-rest). Tabela przedziałów to krzywa kalibracji; dla klasy binarnej jest identyczna z `sklearn.calibration.calibration_curve`. Domyślnie 15 przedziałów równej szerokości, opcjonalnie kwantylowe. Do tego bootstrap (1000 losowań; ziarno w `random_state`):
  - `ece_bias` to średnia ECE z bootstrapu minus ECE, czyli oszacowanie obciążenia. ECE jest dodatnio obciążone przy małym n, a `ece - ece_bias` to ECE skorygowane o to obciążenie.
  - `ece_ci` to przedział bazowy [2·ECE − q_górny, 2·ECE − q_dolny], przycięty do 0. Przedział percentylowy przy dobrze skalibrowanym modelu leżał w całości nad ECE, a bazowy koryguje to przesunięcie. Korekta jest przybliżona: w wariancie classwise przedział nadal może nie sięgać 0.
  - Porównuj modele przy tych samych ustawieniach przedziałów.
- **`brier_decomposition`:** rozkład Murphy'ego, sumowany po klasach (Brier w zakresie [0, 2], jak w E1). Brier = REL − RES + UNC + `within_bin`. Ostatni składnik to błąd przybliżenia przy ciągłych prognozach; przy `n_bins=None` wynosi 0.
- **`probability_report`:** liczba i udział obserwacji z p(y) = 0 (przed przycięciem) i z p(y) < 10⁻³, ogon strat log-loss, błędy z wysoką pewnością. Opcjonalnie podsumowanie `tree_zero_fraction`, czyli odsetka drzew, które dały prawdziwej klasie p = 0 (HDRF, RF, ET).
- **`paired_loss_difference`:** Δ = strata(a) − strata(b) dla każdej obserwacji. Wynik zawiera liczbę wygranych każdego modelu, udział najlepszych x% obserwacji w zysku, część zysku z obserwacji, którym `a` dało p(y) = 0, i przedział bootstrapowy średniej Δ.
- Wyniki są zamrożonymi obiektami z `to_dict()` i `to_frame()`; `to_frame()` wymaga pandas.
- Kalibracji po treningu nie trzeba implementować: `sklearn.calibration.CalibratedClassifierCV` i `sklearn.model_selection.TunedThresholdClassifierCV` działają z HDRF.

## Krzywa zbieżności

`hdrf.evaluation.convergence_curve` liczy metryki lasu z pierwszych k drzew dla siatki k, w jednym przejściu po drzewach. Drzewa lasu są niezależne, więc krzywa policzona po treningu daje te same liczby co ewaluacja w trakcie uczenia. Dlatego biblioteka nie ma `eval_set` ani `evals_result_`.

```python
from hdrf.evaluation import convergence_curve

krzywa = convergence_curve(model, X_test, y_test, labels=labels)     # domyślnie metryki z E1
krzywa.to_frame()                                                     # kolumny: k, log_loss, brier, accuracy
convergence_curve({"hdrf": model, "rf": rf}, X_test, y_test, ["log_loss"], ks="all")
```

- `ks=None` daje siatkę 1–2–5 na dekadę do T plus samo T (`default_ks`). `ks="all"` daje każde k; można też podać własną listę, np. siatkę z E1.
- Działa dla HDRF, `RandomForest*` i `ExtraTrees*`; metryki pochodzą z rejestru `hdrf.metrics`.
- Punkt k to predykcja `predict_proba(X, n_trees=k)` albo `predict(X, n_trees=k)`, a wartości są identyczne co do bitu z krzywymi E1. `trees` pozwala wybrać inną kolejność drzew, np. permutację.
- Wynik nie zależy od `n_jobs`. W pamięci jest jeden akumulator n × C i jedna paczka wyjść drzew.
- **Uwaga:** krzywa prefiksów jednego lasu nie zastępuje osobnych treningów dla każdego B, a liczba drzew dobrana na zbiorze testowym daje zbyt optymistyczny wynik. Do doboru B służy OOB albo walidacja.

## Diagnostyka drzew

`hdrf.diagnostics.tree_diagnostics` mierzy, skąd bierze się jakość lasu: siłę pojedynczych drzew, korelację ich błędów i ambiguity (rozrzut drzew wokół lasu).

```python
from hdrf.diagnostics import tree_diagnostics

d = tree_diagnostics(model, X_test, y_test, labels=labels)   # domyślnie error="soft", component="brier"
d.to_dict()     # podsumowanie: mean_tree_score, correlation, ambiguity, forest_loss, ambiguity_share, ...
d.to_frame()    # per drzewo: tree_index, tree_score, tree_loss, tree_correlation
tree_diagnostics({"hdrf": model, "rf": rf}, X_test, y_test)  # {nazwa: TreeDiagnostics}
```

| Miara | Znaczenie | Kierunek |
| --- | --- | --- |
| `tree_score` (m,), `mean_tree_score` | Accuracy pojedynczego drzewa (klasyfikacja) albo jego RMSE (regresja); średnia po drzewach. | Accuracy: więcej = lepiej; RMSE: mniej = lepiej. |
| `correlation`, `tree_correlation` (m,) | Średnia korelacja Pearsona błędów par różnych drzew, liczona po obserwacjach. Bez przekątnej; drzewa o stałym błędzie (np. bezbłędne) są pomijane, a gdy nie ma żadnej pary, wynik to NaN. | Mniej = bardziej różnorodne błędy, więc większy zysk z uśredniania przy tej samej sile drzew. |
| `tree_loss` (m,), `mean_tree_loss` | Średnia strata kwadratowa pojedynczego drzewa w skali `component`. | Mniej = lepiej. |
| `ambiguity` | Średni rozrzut wyjść drzew wokół predykcji lasu, w tej samej skali. | Sama w sobie nie jest ani dobra, ani zła (niżej). |
| `forest_loss` | Strata lasu: `mean_tree_loss − ambiguity` (dekompozycja Krogha–Vedelsby'ego, dokładna dla strat kwadratowych). | Mniej = lepiej. |
| `ambiguity_share` | `ambiguity / mean_tree_loss`: część straty średniego drzewa, którą usuwa uśrednianie. NaN, gdy drzewa są bezbłędne. | Opisuje zysk z uśredniania, nie jakość lasu. |

- **Większa ambiguity nie oznacza lepszego modelu.** Rozrzut może pochodzić ze słabszych drzew, czyli z większego `mean_tree_loss`. O jakości lasu mówi `forest_loss`, a ambiguity mówi tylko, ile uśrednianie poprawia względem średniego drzewa.
- Wymiary: m to liczba wybranych drzew, n liczba obserwacji. Wyniki to tablice (m,) per drzewo, skalarne podsumowanie i opcjonalnie macierz korelacji m × m (`return_matrix=True`).
- `error` zmienia tylko korelację: `"soft"` (1 − p_t(y), domyślnie, jak w E1) albo `"hard"` (błąd 0/1). W regresji błędy to reszty y − f_t(x).
- `component` zmienia `tree_loss`, `ambiguity` i `forest_loss`:
  - `"brier"` (domyślnie): pełny wektor prawdopodobieństw, a `forest_loss` jest równe Brierowi lasu z `hdrf.metrics`;
  - `"true_class"`: tylko składnik prawdziwej klasy (1 − p_t(y))², jak w E1;
  - w regresji błąd kwadratowy, a `forest_loss` to MSE.
  Siła drzewa (accuracy albo RMSE) nie zależy od `error` ani `component`.
- `labels` to nadzbiór `classes_`, potrzebny, gdy y zawiera klasę nieznaną modelowi (jak w E1). Dla słownika modeli domyślnie jest to suma `classes_` wszystkich modeli, więc wyniki mają wspólną przestrzeń klas.
- `trees` wybiera drzewa bez powtórzeń, bo kopia drzewa dałaby sztuczną korelację 1. Dla słownika jeden wybór obowiązuje każdy model (np. k musi być ≤ T każdego modelu); można też podać słownik `{nazwa: wybór}`.
- Działa dla HDRF, `RandomForest*` i `ExtraTrees*`. Wynik nie zależy od `n_jobs`.
- Pamięć: obserwacje są liczone blokami, a `working_memory` scikit-learn (`sklearn.set_config`, domyślnie 1024 MiB) obejmuje blok wyjść drzew, macierz błędów i bufory wątków. Poza budżetem są macierz Grama m × m i dwa wektory długości n.
- Czas: korelacja kosztuje O(m² n) mnożeń. Przy dużym m nie jest pomijalna względem predykcji drzew (benchmark w CHANGELOG). Mały `working_memory` daje więcej bloków, więc i więcej wywołań predykcji drzew, a przez to wolniejsze liczenie.

Odtworzenie E1: `tree_diagnostics(model, X_test, y_test, labels=labels, component="true_class")`. Klucze E1 odpowiadają polom tak:

| E1 | Pole |
| --- | --- |
| `tree_score` | `mean_tree_score` |
| `tree_corr` | `correlation` |
| `ambiguity` | `ambiguity` |
| `amb_share` | `ambiguity_share` |

- Identyczne co do bitu z E1: accuracy drzew i ambiguity, a w regresji z jednym blokiem także RMSE.
- Korelacja i `ambiguity_share` różnią się kolejnością sumowania (macierz Grama blokami), więc zgadzają się z tolerancją `rtol=1e-12`.
- Domyślne `component="brier"` daje dla 2 klas dokładnie 2× ambiguity i `mean_tree_loss` z E1, przy tym samym udziale. Dla C > 2 klas wartości są inne.

## Tabela drzew

`hdrf.inspection.tree_table(model)` daje jeden wiersz na drzewo: parametry drzewa i jego zrealizowaną strukturę. Nie potrzebuje danych ani predykcji, liczy się w milisekundach.

```python
from hdrf.diagnostics import tree_diagnostics
from hdrf.inspection import tree_table

t = tree_table(model).to_frame()
t.groupby("mode")[["depth", "n_leaves"]].median()     # struktura według trybu złożoności
t[t.splitter == "random"].tree_index                   # wybór grupy drzew

d = tree_diagnostics(model, X_test, y_test).to_frame()
t.merge(d, on="tree_index").groupby("mode").tree_score.mean()   # siła drzewa a tryb
```

| Kolumna | Znaczenie | HDRF | RF / ET |
| --- | --- | --- | --- |
| `tree_index` | pozycja w `estimators_`; klucz łączenia z `tree_diagnostics` | ✓ | ✓ |
| `mode` | tryb złożoności: `depth` albo `leaf`; brak, gdy `complexity` nie jest losowane | ✓ | brak |
| `max_depth`, `max_leaf_nodes` | limity drzewa; brak = bez limitu | ✓ | ✓ |
| `min_samples_leaf` | minimalna liczba obserwacji w liściu (float tylko dla ułamka) | ✓ | ✓ |
| `criterion`, `splitter` | kryterium podziału i sposób wyboru progu | ✓ | ✓ |
| `max_features` | zrealizowane K, także gdy las podał `"sqrt"` | ✓ | ✓ |
| `max_samples` | BR (bootstrap ratio) wylosowane dla drzewa | ✓ | NaN |
| `bootstrap_size`, `bootstrap_seed` | liczba losowań i ziarno bootstrapu | ✓ | brak |
| `tree_seed` | `random_state` drzewa | ✓ | ✓ |
| `depth`, `n_leaves`, `n_nodes` | zrealizowana głębokość, liczba liści i węzłów | ✓ | ✓ |
| `n_inbag` | liczba różnych obserwacji z dodatnią wagą w drzewie | ✓ | ✓ |

- Parametry są czytane z dopasowanych drzew, więc kolumny konfiguracji są wypełnione także dla RF i ET. Z atrybutów HDRF pochodzą tylko `mode`, `max_samples`, bootstrap oraz pola `n_train` i `d_full` obiektu.
- `n_inbag` bez `sample_weight` to liczba różnych obserwacji wylosowanych do bootstrapu; w ET bez bootstrapu jest równe n. Obserwacje z `sample_weight` = 0 nie są liczone.
- Braki: w `to_frame()` kolumny całkowite z brakami mają typ pandas `Int64` z `<NA>`. W `columns` (bez pandas) mają typ object: int albo None.
- Kolumnę `mode` czytaj przez `t["mode"]`: `t.mode` to metoda `DataFrame`.
- Wiersz tabeli wystarcza do odtworzenia drzewa: `hdrf.forest.bootstrap_weights(bootstrap_seed, bootstrap_size, n_train)` to wagi bootstrapu, a pozostałe kolumny to argumenty `DecisionTree*` z `random_state=tree_seed`.
- Słownik modeli daje słownik tabel. Długa tabela: `pd.concat({k: v.to_frame() for k, v in wynik.items()}, names=["model"])`.
- Mediany `depth` i `n_leaves` są równe `median_depth` i `median_leaves` z E1.

## Zgodność z wynikami pracy

`tests/migawki/` zawiera migawki z tagu `thesis-e1`: dane, wylosowane konfiguracje drzew, bootstrapy, ziarna, D_full i predykcje dla 8 przypadków. `tests/test_migawki.py` uczy modele od nowa i wymaga identyczności (predykcje z tolerancją 1e-12). Zmiana, która świadomie zmienia wyniki, wymaga wpisu w `CHANGELOG.md` i nowych migawek. Migawki generuje się wyłącznie w repozytorium pracy: `HDRF/tests/snapshots/make_snapshots.py`.

## Struktura

| Ścieżka | Rola |
| --- | --- |
| `src/hdrf/forest.py` | Estymatory, bootstrap przez wagi, pilotaż D_full, równoległe uczenie. |
| `src/hdrf/_outputs.py` | Wewnętrzny silnik wyjść drzew (HDRF, RF, ET): wybór drzew, paczki, średnie i prefiksy. |
| `src/hdrf/calibration.py` | Kalibracja, rozkład Briera, ogon strat, porównanie strat parami. |
| `src/hdrf/evaluation.py` | Krzywa zbieżności z prefiksów drzew. |
| `src/hdrf/metrics.py` | Rejestr metryk, straty jednostkowe, `score_predictions` i `evaluate`. |
| `src/hdrf/sampling.py` | `SamplingConfig`, sampler hiperparametrów, `default_config`. |
| `src/hdrf/center.py` | RF ze środka rozkładów (narzędzie badawcze). |
| `src/hdrf/diagnostics.py` | Diagnostyka drzew: siła, korelacja błędów, ambiguity (`tree_diagnostics`). |
| `src/hdrf/inspection.py` | Tabela drzew: parametry i zrealizowana struktura (`tree_table`). |
| `tests/` | Testy jednostkowe, migawki, testy zgodności ze scikit-learn. |
