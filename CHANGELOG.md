# Historia zmian

Wersjonowanie semantyczne; w wersjach 0.x zmiany niezgodne wstecz są możliwe w wersji minor i zawsze opisane tutaj. Każda zmiana wyników (migawek) ma osobny wpis.

## 0.2.0 — w przygotowaniu

Wyniki bez zmian: migawki `thesis-e1` przechodzą bez modyfikacji.

- Wewnętrzny silnik wyjść drzew `hdrf._outputs.TreeOutputs`, podstawa modułów analitycznych v0.2. Nie dodaje publicznego API.
  - Wyjścia pojedynczych drzew lasu (HDRF, `RandomForest*`, `ExtraTrees*`): prawdopodobieństwa wyrównane do `classes_` albo predykcje regresji.
  - Dowolny wybór drzew: pierwsze k, wycinek, indeksy z powtórzeniami albo maska.
  - Operacje: suma z transformacją wierszową, średnia, średnie prefiksów (pierwsze k drzew) i `map_trees`. Do tego `encode_targets` (błąd dla etykiety spoza `classes_`) i `labels_from_proba`.
  - Pamięć: drzewa liczone paczkami, a suma dzielona na bloki wierszy według `working_memory` scikit-learn. Kolejność sumowania wyznacza tylko kolejność wyboru drzew, więc wynik nie zależy od `n_jobs`, rozmiaru paczki ani bloku.
  - Dla HDRF `mean(trees=k)` i średnie prefiksów są identyczne co do bitu z `predict_proba(n_trees=k)` i `predict(n_trees=k)`. Dla RF i ET są identyczne z `predict*` przy `n_jobs=1`; przy n_jobs > 1 sam RF sumuje w kolejności zakończenia wątków.
- `_ordered_batches` przeniesione bez zmian z `forest.py` do `_outputs.py`. `predict*` i OOB w HDRF działają jak wcześniej.
- Nowy moduł `hdrf.metrics`, cienka warstwa nad `sklearn.metrics`.
  - Rejestr `METRICS` z 8 metrykami: `log_loss`, `brier`, `accuracy`, `balanced_accuracy`, `roc_auc`, `rmse`, `mae`, `r2`. Każda ma zadanie, rodzaj wejścia i kierunek. Rejestr jest tylko do odczytu; do tego `get_metric`, `list_metrics` i klasa `Metric` dla własnych metryk.
  - `score_predictions(y_true, y_pred=..., y_proba=...)` liczy metryki na gotowych predykcjach. `evaluate(model | {nazwa: model}, X, y)` liczy je na modelu albo słowniku modeli, z jednym wywołaniem `predict_proba`. Nazwy spoza rejestru `evaluate` liczy scorerem scikit-learn.
  - `sample_losses` daje straty pojedynczych obserwacji: `log_loss` (z przycięciem jak w sklearn albo bez niego, `clip=False`), `brier`, `zero_one`, `squared_error`, `absolute_error`.
  - Definicje są identyczne co do bitu z E1. Brier to suma po klasach, zakres [0, 2]. Log-loss liczy `sklearn.metrics.log_loss` z `labels`. Accuracy z argmax. Domyślne metryki: log_loss, brier, accuracy oraz rmse, r2.
  - Etykieta w `y` spoza `labels` daje błąd. NaN w prawdopodobieństwach daje błąd, a nie wynik NaN. `diagnostics.score` zostaje bez zmian do etapu diagnostyki.
  - `aligned_proba(model, X, labels)` daje prawdopodobieństwa modelu w kolumnach `labels` (nadzbiór `classes_`, brakujące klasy z p = 0). Wcześniej był to wewnętrzny krok `evaluate`.
- Nowy moduł `hdrf.calibration`. Funkcje przyjmują tablice `(y, proba)`; wyniki to zamrożone obiekty z `to_dict()` i `to_frame()`.
  - `calibration_report`: ECE, MCE i krzywa kalibracji (top-label albo classwise), przedziały jak w `sklearn.calibration.calibration_curve`.
  - Przedział ufności ECE (`ece_ci`) to bootstrap bazowy przycięty do 0. Do tego `ece_bias`, czyli oszacowanie obciążenia ECE: średnia z bootstrapu minus ECE.
  - Bootstrap bazowy zamiast percentylowego, bo przy dobrze skalibrowanych danych (5 klas, n od 300 do 20 000) przedział percentylowy classwise w ogóle nie zawierał ECE.
  - `brier_decomposition`: rozkład Murphy'ego REL − RES + UNC, sumowany po klasach, z jawnym składnikiem `within_bin`, więc suma jest równa Brierowi z `hdrf.metrics`.
  - `probability_report`: zera p(y) przed przycięciem, ogon strat log-loss, błędy z wysoką pewnością.
  - `paired_loss_difference`: straty dwóch modeli na tych samych obserwacjach, koncentracja zysku, zysk z obserwacji z p(y) = 0, przedział bootstrapowy średniej różnicy.
  - `tree_zero_fraction(model, X, y)`: odsetek drzew lasu z p_t(y) = 0. Używa silnika `_outputs`; działa dla HDRF, RF i ET, a wynik nie zależy od `n_jobs`.
  - Bez `sample_weight` w tej wersji.
- Nowy moduł `hdrf.evaluation` z funkcją `convergence_curve(model | {nazwa: model}, X, y, metrics, ks=...)`. Liczy metryki z rejestru dla lasu z pierwszych k drzew, w jednym przejściu przez silnik `_outputs`, i zwraca obiekt `ConvergenceCurve` z `to_frame()` i `to_dict()`.
  - Domyślna siatka (`default_ks`) to 1–2–5 na dekadę do T plus T. Do tego `ks="all"`, własna lista oraz `trees` do wyboru kolejności drzew.
  - Wartości są identyczne co do bitu z krzywymi E1 (`e1.curve`, także z `labels` szerszymi niż klasy modelu) i z metrykami `predict*(n_trees=k)`. Nie zależą od `n_jobs`.
  - Pamięć: jeden akumulator n × C zamiast wyjść wszystkich drzew.
  - `trees_to_match` i krzywa OOB są zaplanowane na v0.3.
- Wspólne elementy obiektów wynikowych przeniesione do prywatnego `hdrf._results`; zachowanie `hdrf.calibration` bez zmian.
- **Niezgodne wstecz:** nowy moduł `hdrf.diagnostics` zastępuje kopię z pracy. Usunięte są `score`, `diagnostics_from_outputs` i dawna sygnatura `tree_diagnostics(model, X, y, classification)`.
  - Zamiast `score` służy `hdrf.metrics.evaluate`. `score` po cichu przypisywała etykiecie spoza `classes_` kod sąsiedniej klasy (`searchsorted`).
  - Metody `score()` estymatorów są bez zmian.
  - Kod badawczy pracy korzysta z zamrożonego pakietu w tagu `thesis-e1`, więc E0 i E1 nadal da się odtworzyć.
- `tree_diagnostics(model | {nazwa: model}, X, y, labels=..., error=..., component=..., trees=..., return_matrix=...)` zwraca zamrożony obiekt `TreeDiagnostics` z `to_dict()` (podsumowanie) i `to_frame()` (tabela per drzewo). Dla słownika modeli wynik to słownik obiektów.
  - Siła drzewa: accuracy albo RMSE pojedynczego drzewa, per drzewo i średnio.
  - Korelacja błędów: średnia po parach różnych drzew. Błędy `"soft"` 1 − p_t(y) (domyślnie, jak w E1), `"hard"` 0/1 albo reszty w regresji.
  - Ambiguity: dekompozycja Krogha–Vedelsby'ego, `forest_loss = mean_tree_loss − ambiguity`, oraz `ambiguity_share`. Domyślnie w skali Briera (`component="brier"`); `component="true_class"` to wariant z E1.
  - Przypadki brzegowe: korelacja jest NaN, gdy nie ma pary różnych drzew o niestałych błędach (jedno drzewo, jedna obserwacja, wszystkie drzewa bezbłędne). Wynik podaje `n_pairs`, `n_valid_pairs` i `n_constant_trees`. `ambiguity_share` przy zerowej stracie drzew to NaN (w E1 było 0,0).
  - Słownik modeli ma domyślnie wspólne `labels` (suma `classes_`). `trees` może być jednym wyborem dla wszystkich modeli albo słownikiem `{nazwa: wybór}`; powtórzone drzewa dają błąd.
  - Zgodność z E1 (`error="soft", component="true_class"`): accuracy drzew i ambiguity są identyczne co do bitu, a korelacja i `ambiguity_share` zgodne z `rtol=1e-12` (inna kolejność sumowania).
  - Pamięć: obserwacje liczone blokami w budżecie `working_memory` scikit-learn (blok wyjść drzew, macierz błędów, bufory wątków). Korelacja to macierz Grama m × m scalana między blokami wzorem Chana, liczona przez BLAS `syrk`, bez macierzy błędów B × n z E1.
  - Benchmark (16 wątków, 5 klas, `n_jobs=-1`, bez tracemalloc; czasy z jednego przebiegu, zmienność między przebiegami do ok. 30%):

    | m drzew × n obserwacji | predict_proba | tree_diagnostics: brier / true_class | sama macierz Grama (osobny pomiar) | szczyt pamięci (commit) |
    | --- | --- | --- | --- | --- |
    | 700 × 20 000 | 0,74 s | 0,97 s / 0,78 s (E1: 0,67 s) | 0,08 s | 813 MiB (E1: 807 MiB) |
    | 700 × 100 000 | 2,97 s | 4,56 s / 3,71 s | 0,37 s | 957 MiB (E1: ok. 3,4 GiB, nieuruchamiane) |
    | 700 × 100 000, `working_memory=64` | — | 11,5 s | — | 108 MiB |
    | 700 × 100 000, regresja | 1,8 s | 2,6 s | 0,55 s | 560 MiB |
    | 2000 × 50 000 | 5,3 s | 11,5 s / 8,2 s | 1,1–2,0 s | 991 MiB |
    | 2000 × 50 000, `working_memory=64` | — | 33,6 s | — | 135 MiB |

    - Szczyt pamięci przy domyślnym `working_memory` (1024 MiB) jest prawie równy budżetowi, bo bloki wykorzystują cały przydział.
    - Szczyt z tracemalloc jest tylko o 10–40 MiB mniejszy niż szczyt commit procesu (stosy wątków, bufory BLAS).
    - Macierz Grama to O(m² n) mnożeń: przy m = 2000 zajmuje 20–40% czasu predykcji, a przy m = 5000 i n = 100 000 byłaby rzędu 15–25 s.
    - Podpróbkowanie (`max_samples`, `max_pairs`) zostaje jako możliwa funkcjonalność P1.
- Silnik `_outputs`:
  - nowa metoda `iter_row_blocks`: wyjścia wszystkich wybranych drzew na kolejnych blokach wierszy, zapisywane przez wątki wprost do jednego bufora;
  - drzewa liczone z `check_input=False`, jak w `predict` lasów scikit-learn i HDRF, bo X jest już walidowane przez silnik. Wyniki są identyczne, bez kosztu walidacji przy każdym drzewie.
- Nowy moduł `hdrf.inspection` z funkcją `tree_table(model | {nazwa: model})`. Zwraca zamrożony obiekt `TreeTable`: jeden wiersz na drzewo, kolumny tylko do odczytu, `to_frame()` i `to_dict()` (JSON, None jako brak).
  - Kolumny: `tree_index`, `mode`, `max_depth`, `min_samples_leaf`, `max_leaf_nodes`, `criterion`, `splitter`, `max_features` (zrealizowane K), `max_samples` (BR), `bootstrap_size`, `bootstrap_seed`, `tree_seed`, `depth`, `n_leaves`, `n_nodes`, `n_inbag`. Pola obiektu: `task`, `estimator`, `n_trees`, `n_train`, `d_full`.
  - Zastępuje proponowane osobne gettery parametrów i struktury oraz `select_trees` (wybór grupy to filtr tabeli). `tree_index` łączy tabelę z `tree_diagnostics(...).to_frame()`.
  - Parametry czytane z dopasowanych drzew, więc konfiguracja jest wypełniona także dla `RandomForest*` i `ExtraTrees*`; kolumny tylko HDRF (`mode`, BR, bootstrap) mają tam braki.
  - Nie potrzebuje danych. Benchmark (`tree_table` / razem z `to_frame()`, jeden wątek, mediana z 5 powtórzeń): 700 drzew klasyfikacji (mediana 314 liści) 10 / 12 ms, 700 drzew regresji (mediana 1237 liści) 16 / 17 ms, 2000 drzew klasyfikacji (314 liści) 30 / 33 ms. Szczyt tracemalloc 0,3–1,0 MiB, przyrost commit procesu do 1,3 MiB.
  - Czasy uczenia drzew (`fit_time`) zostają na v0.3 (P1), bo wymagają pomiaru w `fit`.
- Estymatory: domknięte P0 z audytu.
  - `random_state` przyjmuje też `np.random.RandomState`. `fit` losuje z niego jedno ziarno z [0, 2³¹ − 1), jak scikit-learn; kolejne `fit` z tym samym obiektem dają różne lasy, a `seed_entropy_` zawiera wylosowane ziarno. Dla int i `None` zachowanie bez zmian (migawki `thesis-e1` przechodzą). Komunikat błędu dla niepoprawnego `random_state` wymienia teraz `RandomState`.
  - Nowy atrybut `oob_counts_` (przy `oob_score`): dla ilu drzew obserwacja była poza bootstrapem. To liczniki z tej samej pętli agregacji OOB, bez dodatkowych obliczeń; 0 oznacza predykcję OOB NaN.
  - Estymatory zostają w `forest.py`; podpakiet `hdrf.ensemble` z audytu nie jest tworzony, dopóki rozmiar modułu tego nie uzasadni.

## 0.1.0 — 2026-12-05

Wyniki bez zmian: migawki `thesis-e1` przechodzą bez modyfikacji.

- **Niezgodne wstecz:** z `SamplingConfig` usunięto warianty rozkładów porównywane w E0. Zostały w zamrożonym pakiecie repozytorium pracy (tag `thesis-e1`), więc eksperymenty E0 i E1 nadal da się odtworzyć.
  - Usunięte pola: `depth_distribution`, `leaf_distribution`, `narrow_probs`, `complexity_scheme`, `features_distribution`, `features_around`, `bootstrap_distribution`, `signal_rule`, `signal_threshold`, `signal_leaf_max`, `signal_depth_prob`, `n_signal_trees`. Podanie któregoś z nich daje `TypeError`.
  - Usunięte też `estimate_signal`, `apply_signal_rule`, `narrow_offset`, atrybut `signal_` i wartość `mode="joint"` w `tree_params_`. `sample_depth` i `sample_features` nie przyjmują już argumentów potrzebnych tylko wariantom.
  - Zostają wszystkie stałe rozkładów końcowych, osobno dla klasyfikacji i regresji: `depth_mode_prob`, `leaf_max`, `depth_low_coef`, `n_pilot_trees`, `splitter_random_prob`, `features_down`, `features_full_prob`, `bootstrap_bounds` i listy kryteriów. Zostają też `randomize` i `fixed_params`.
  - Losowania i wyniki domyślnego algorytmu są bez zmian, bo usunięte gałęzie działały tylko przy wartościach innych niż domyślne. Indeksy strumieni losowych są te same, a dawny indeks reguły sygnału (8) jest zarezerwowany.
  - Weryfikacja: migawki `thesis-e1` oraz porównanie z odniesieniem sprzed zmiany: 60 000 konfiguracji drzew dla losowych wartości zachowanych pól i 10 pełnych modeli (parametry drzew, ziarna, bootstrapy, D_full, predykcje, OOB, ważności). Wszystko jest identyczne co do bitu.

- Pełna zgodność z `check_estimator` scikit-learn (wcześniej 4 niezgodności).
  - Walidacja wejścia przez `validate_data`: nowy atrybut `feature_names_in_` (wejście z nazwami kolumn, np. pandas), kontrola liczby i nazw cech w `predict` ze standardowymi komunikatami scikit-learn.
  - `fit` wymaga co najmniej 2 obserwacji (wcześniej 1 obserwacja kończyła się mniej czytelnym błędem w pilotażu D_full).
  - Klasyfikator odrzuca ciągły `y` (`Unknown label type`); wcześniej traktował każdą wartość jako osobną klasę.
  - Tag `allow_nan`: deklaracja istniejącej obsługi braków danych; `inf` nadal jest odrzucane.
- Nowy atrybut `n_classes_` w `HDRFClassifier`.
- **Niezgodne wstecz:** stałe zależne od zadania w `SamplingConfig`.
  - `depth_mode_prob` i `leaf_max` mają domyślnie `None`, a `fit` uzupełnia je wartościami zadania: w klasyfikacji 0,5 i 5, w regresji 0,7 i 3. Naprawia błąd: częściowa konfiguracja w regresji, np. `SamplingConfig(features_down=3)`, po cichu przyjmowała stałe klasyfikacji (0,5 i 5).
  - `SamplingConfig()` oznacza teraz model końcowy (asymetryczny). Dawne znaczenie (HDRF klasyczny z pracy) daje `SamplingConfig.preset("classic")`. W klasyfikacji oba warianty są identyczne.
  - Nowe metody `SamplingConfig.preset`, `resolve(task)` i `is_resolved()`.
  - Atrybut `sampling_config_` (rozstrzygnięta konfiguracja) zastępuje `effective_config_`.
- `fit(X, y, sample_weight=None)`, z semantyką `RandomForest` scikit-learn: waga w drzewie = liczba wylosowań w bootstrapie × `sample_weight`.
  - Wagi działają też w pilotażu D_full i w regule sygnału.
  - Wagi ujemne, zła długość i zerowa suma dają `ValueError`. Bootstrap drzewa z samymi zerowymi wagami daje czytelny błąd zamiast NaN.
  - `check_sample_weight_equivalence_on_dense_data` jest oznaczone jako oczekiwana niezgodność, tak jak dla `RandomForest` w scikit-learn: waga k ≠ k kopii wiersza.
- Nowa właściwość `feature_importances_`: ważność MDI liczona jak w `RandomForest` (średnia z drzew z co najmniej jednym podziałem, suma 1).
- Nowy parametr `oob_score` (bool albo metryka `f(y_true, y_pred)`) i atrybuty `oob_score_`, `oob_decision_function_` (klasyfikacja), `oob_prediction_` (regresja).
  - Obserwacje bez żadnego drzewa OOB dostają NaN i ostrzeżenie (w `RandomForest` dostają zera), a `oob_score_` liczy się bez nich.
  - OOB nie zmienia losowań ani modelu.
- Predykcje drzew liczone paczkami (`n_jobs × 2` drzew) w stałej kolejności sumowania.
  - Szczyt pamięci `predict_proba` dla 300 drzew, 50 000 obserwacji i 5 klas spadł z 580 MiB do 12 MiB (n_jobs=1) albo 72 MiB (n_jobs=-1), przy podobnym czasie.
  - Wyniki są identyczne co do bitu jak wcześniej i niezależne od `n_jobs`.

## 0.0.1 — 2026-12-05

- Pakiet instalowalny (`pyproject.toml`, układ `src/`), kod `hdrf` skopiowany z tagu `thesis-e1` repozytorium pracy bez zmian w działaniu.
- Dodane `hdrf.__version__`.
- Testy: przeniesione testy jednostkowe, migawki zgodności z `thesis-e1`, testy `check_estimator` ze scikit-learn ze znanymi niezgodnościami oznaczonymi jako oczekiwane.
