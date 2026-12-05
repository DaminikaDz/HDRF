# Historia zmian

Wersjonowanie semantyczne; w wersjach 0.x zmiany niezgodne wstecz są możliwe w wersji minor i zawsze opisane tutaj. Każda zmiana wyników (migawek) ma osobny wpis.

## 0.1.0 — w przygotowaniu

Wyniki bez zmian: migawki `thesis-e1` przechodzą bez modyfikacji.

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
