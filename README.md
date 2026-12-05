# HDRF — biblioteka

HDRF (*Hyperparameter-Diverse Random Forest*) to las losowy, w którym każde drzewo CART ma własne, losowo wybrane hiperparametry. Estymatory są zgodne ze scikit-learn (`fit`, `predict`, `predict_proba`, `clone`, walidacja krzyżowa).

**Status: wersja 0.0.1.** To kopia pakietu `hdrf` z repozytorium pracy (`../HDRF`, tag `thesis-e1`, stan wyników E1 v2) bez zmian w działaniu, opakowana jako instalowalny pakiet. Plan rozbudowy (P0/P1/P2) jest w dokumencie *Audyt propozycji funkcjonalności biblioteki HDRF*. Pakiet nie jest publikowany na PyPI; klasyfikator `Private :: Do Not Upload` w `pyproject.toml` blokuje przypadkowe wysłanie.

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

## Zgodność z wynikami pracy

`tests/migawki/` zawiera migawki z tagu `thesis-e1`: dane, wylosowane konfiguracje drzew, bootstrapy, ziarna, D_full i predykcje dla 8 przypadków. `tests/test_migawki.py` uczy modele od nowa i wymaga identyczności (predykcje z tolerancją 1e-12). Zmiana, która świadomie zmienia wyniki, wymaga wpisu w `CHANGELOG.md` i nowych migawek. Migawki generuje się wyłącznie w repozytorium pracy: `HDRF/tests/snapshots/make_snapshots.py`.

## Struktura

| Ścieżka | Rola |
| --- | --- |
| `src/hdrf/forest.py` | Estymatory, bootstrap przez wagi, pilotaż D_full, równoległe uczenie. |
| `src/hdrf/sampling.py` | `SamplingConfig`, sampler hiperparametrów, `default_config`. |
| `src/hdrf/center.py` | RF ze środka rozkładów (narzędzie badawcze). |
| `src/hdrf/diagnostics.py` | Miary jakości i diagnostyka drzew. |
| `tests/` | Testy jednostkowe, migawki, testy zgodności ze scikit-learn. |
