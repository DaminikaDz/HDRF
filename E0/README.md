# E0: wybór rozkładów losowania HDRF

E0 uzasadnia każdy sposób losowania w A_p, czyli wariancie HDRF użytym w E1.

Tok rozumowania:
1. Każdą grupę hiperparametrów najpierw badamy **w izolacji**: losujemy tylko ją, a pozostałe parametry mają wartości domyślne RF.
2. Potem składamy pełny A_p (krok 6).
3. Na końcu LHS sprawdza, czy dokładnych stałych nie da się dobrać lepiej (krok 7).

Decyzja w izolacji może wypaść gorzej od RF. Liczy się porównanie kształtów rozkładów na tym samym zakresie, a zysk ma przyjść z połączenia grup.

## Protokół kroków 1–6

- **Dane:** 16 zbiorów deweloperskich (8 klasyfikacyjnych, 8 regresyjnych), rozłącznych z E1.
- **Foldy:** 10 oryginalnych foldów OpenML.
- **Liczba drzew:** B = 150. Krzywe w E1 stabilizują się wcześniej.
- **Ziarna:** 42 + fold, wspólne dla wszystkich wariantów. Te same bootstrapy umożliwiają porównania parami.
- **Wartości domyślne RF:**
  - K = √p w klasyfikacji i K = p w regresji;
  - splitter `best`;
  - kryterium gini / squared_error;
  - pełne drzewa;
  - BR = 1.
- **„RF domyślny”** to HDRF bez losowania. Jest równoważny `RandomForest` ze scikit-learn i ma te same bootstrapy co warianty.
- **Wybór wariantu:** średnia ranga na zbiorach według miary głównej (log-loss lub RMSE), obok mediana zysku względem RF. **Bez testów statystycznych.** Test Wilcoxona jest tylko dla pełnego A_p (E1).
- **Zakresy losowania** są robocze, jak w A_p. Ich granice i stałe uzasadnia LHS w kroku 7.

## Kroki

| krok | pytanie | warianty (losowane tylko to; reszta domyślna RF) | skrypt |
|---|---|---|---|
| 1a | kształt rozkładu głębokości | tylko tryb depth, liść = 1, D ∈ [⌈log₂ n⌉, D_full]: jednostajny; log z masą przy pełnym drzewie (A_p); wąski (D_full, D_full−1, D_full−2 z prawd. 0,8 / 0,17 / 0,03); kontrola z płytkimi drzewami: jednostajny na {1, …, D_full} | `krok1_zlozonosc.py` |
| 1b | kształt rozkładu liścia | tylko tryb leaf, głębokość bez limitu, L ∈ {1..5}: jednostajny; log-jednostajny (A_p); wąski (L = 1, 2, 3 z prawd. 0,8 / 0,17 / 0,03) | `krok1_zlozonosc.py` |
| 1c | kilka ograniczeń naraz czy jedno na drzewo | rozkłady wybrane w 1a i 1b: oba ograniczenia jednocześnie vs tryb (P(depth) = 0,5) | `krok1_zlozonosc.py --czesc c --glebokosc … --lisc …` |
| 2 | splitter, razem z K | π ∈ {0; 0,5; 1} × K ∈ {√p (klas.) / p/3 (regr.); p} | `krok2_splitter.py` |
| 3 | rozkład K przy π = 0,5 | K ∈ [p/2, p]: K = p z prawd. 0,65, reszta jednostajnie (A_p) lub log; jednostajny bez osobnej masy w p; odwrócony log (masa przy p); odniesienie: stałe K = p | `krok3_max_features.py` |
| 4 | kryterium | tylko kryterium losowane | `krok4_criterion.py` |
| 5 | rozmiar próby BR | BR ∈ [0,7; 1]: jednostajny (A_p); trójkątny z modą w 1; stałe BR = 0,85 | `krok5_max_samples.py` |
| 6 | pełny A_p | A_p vs RF domyślny, RF ze środka, ET ze środka | `krok6_ap.py` |
| 6b | alternatywne A_p | A_p z jedną zmianą wskazaną przez kroki 1–5: jednostajna głębokość (1a); ograniczenia naraz z D i L log (1c); kolejne dopisujemy w `warianty.K6` | `krok6_alternatywy.py` |
| 7 | dokładne stałe A_p | LHS: π, a, w, BR_low oraz P(depth), c, leaf_max | `krok7_lhs.py`, `krok7_lhs_zlozonosc.py` |

Oczekiwane wnioski (do potwierdzenia):
- **1a i 1b:** pełne i prawie pełne drzewa są lepsze od płytkich.
- **1c:** losowanie kilku ograniczeń naraz szkodzi. Pełnych drzew jest wtedy ok. 9%, a przy wyborze trybu ok. 31%.
- **2:** π = 0,5 jest najlepsze, a K = p kompensuje losowy próg.
- **4 i 5:** efekt bliski zeru.

Jeśli wynik będzie wbrew decyzji, w kroku 6 liczymy alternatywny A_p, wybieramy najlepszy zestaw, a potem LHS i ewentualnie ponowne E1.

## Uruchamianie i wyniki

Wszystkie komendy z katalogu `HDRF`:

```powershell
.\.venv\Scripts\python.exe E0\krok1_zlozonosc.py           # wznawia się po przerwaniu
.\.venv\Scripts\python.exe E0\krok1_zlozonosc.py --lista   # same warianty
.\.venv\Scripts\python.exe wyniki.py e0 --krok 1           # tabele: results\E0\B150_F10\raport\
```

- **Wyniki:** `results/E0/B150_F10/<wariant>/<task_id>.csv`, jeden wiersz na fold × k (k = 50, 100, 150).
- **Zawartość wiersza:** miary, czas, liczba liści, D_full oraz diagnostyka drzew.
- **Współdzielenie wariantów:** wariant użyty w kilku krokach (np. RF domyślny, π = 0,5 z K = p) liczy się raz.
- **Kod:** `wspolne.py` to protokół, `warianty.py` to rejestr wariantów, a opcje rozkładów są w `hdrf/sampling.py` (`SamplingConfig`).

## Wcześniejsze eksperymenty (`archiwum/`)

Pilotaże etapu 1 i analizy, z których powstał A_p. Opis i wyniki są w `notatki/E0_etap1`.

| skrypt | co wnosi do mapy decyzji |
|---|---|
| `pilotaze_etap1/` | grupy osobno na 2 zbiorach, szersze rozkłady, `log_full`, splitter, K₀ = p (wybór A_p); stare API, z obecnym kodem się nie uruchomią |
| `splitter_tylko.py` | sam splitter (π = 0,5, K = p, pełne drzewa) vs A_p: zysk nie pochodzi z samego splittera |
| `interakcja_2x2.py` | splitter × losowanie reszty |
| `srodek_A_p.py`, `srodek_5050.py` | RF ze środka: heterogeniczność a przesunięcie średnich |
| `regula_sygnalu.py` | reguła złożoności zależna od sygnału; odrzucona, poza pracą |

Pierwsze przebiegi LHS (z log-jednostajnym K) są w `results/kalibracja_przesiew` i `results/kalibracja_zlozonosc`. Ponowny przebieg na obecnym A_p zapisze się w `results/E0/krok7_*`.
