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

## 0.0.1 — 2026-12-05

- Pakiet instalowalny (`pyproject.toml`, układ `src/`), kod `hdrf` skopiowany z tagu `thesis-e1` repozytorium pracy bez zmian w działaniu.
- Dodane `hdrf.__version__`.
- Testy: przeniesione testy jednostkowe, migawki zgodności z `thesis-e1`, testy `check_estimator` ze scikit-learn ze znanymi niezgodnościami oznaczonymi jako oczekiwane.
