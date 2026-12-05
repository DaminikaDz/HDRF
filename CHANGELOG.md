# Historia zmian

Wersjonowanie semantyczne; w wersjach 0.x zmiany niezgodne wstecz są możliwe w wersji minor i zawsze opisane tutaj. Każda zmiana wyników (migawek) ma osobny wpis.

## 0.0.1 — 2026-12-05

- Pakiet instalowalny (`pyproject.toml`, układ `src/`), kod `hdrf` skopiowany z tagu `thesis-e1` repozytorium pracy bez zmian w działaniu.
- Dodane `hdrf.__version__`.
- Testy: przeniesione testy jednostkowe, migawki zgodności z `thesis-e1`, testy `check_estimator` ze scikit-learn ze znanymi niezgodnościami oznaczonymi jako oczekiwane.
