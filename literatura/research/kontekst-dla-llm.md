# Kontekst do pogłębionego researchu literatury: heterogeniczność hiperparametrów drzew w lesie losowym

> **Jak używać:** wklej cały ten plik jako kontekst (np. na początku rozmowy albo w polu „instrukcje”) w modelu z dostępem do wyszukiwania. Sekcja 8 zawiera gotowe polecenie do researchu. Plik opisuje pomysł na pracę, to, co już wiemy, i to, czego szukamy, żeby model nie powtarzał znanych pozycji.

---

## 1. O pracy w jednym akapicie

Piszemy zespołową pracę inżynierską (Wydział MiNI, Politechnika Warszawska, kierunek Inżynieria i Analiza Danych, rok 2026/2027) pt. **„Analiza heterogeniczności hiperparametrów drzew w lesie losowym”** (ang. *An analysis of tree hyperparameter heterogeneity in a random forest*). Proponujemy modyfikację klasycznego lasu losowego (Random Forest, Breiman 2001), w której **każde drzewo dostaje własne, losowo wylosowane wartości wybranych hiperparametrów**, zamiast jednej wspólnej konfiguracji dla całego lasu. Metodę porównujemy z klasycznym RF, z RF strojonym grid search i random search **przy porównywalnym budżecie obliczeniowym** oraz z metodami pokrewnymi, na benchmarkowych zbiorach klasyfikacyjnych i regresyjnych. Oceniamy jakość predykcji, czas uczenia, koszt strojenia i różnorodność drzew, a analiza ablacyjna ma pokazać, które źródło losowości pomaga, a które szkodzi.

## 2. Motywacja

- W klasycznym RF różnorodność drzew pochodzi tylko z dwóch źródeł: bootstrapu (losowanie próbki) i losowania podzbioru cech w węźle (`max_features` / `mtry`).
- Pozostałe hiperparametry (`max_depth`, `min_samples_split`, `min_samples_leaf`, `criterion`, rozmiar próbki) są **wspólne dla wszystkich drzew**, a ich dobór wymaga kosztownego globalnego strojenia (np. 5-krotna CV × *k* konfiguracji = 5·*k* lasów).
- Teoria: wariancja średniej *B* drzew o wariancji σ² i korelacji ρ wynosi ρσ² + (1−ρ)σ²/B, więc po pewnej liczbie drzew błąd zmniejsza już tylko **spadek korelacji ρ**. Ograniczenie Breimana PE* ≤ ρ̄(1−s²)/s² mówi to samo: las jest dobry, gdy drzewa są silne (*s*) i mało skorelowane (ρ̄).
- Hipoteza: losowanie hiperparametrów per drzewo obniży korelację drzew bardziej, niż obniży ich siłę, a przy okazji może częściowo zastąpić kosztowne strojenie (las „uśrednia” po wielu konfiguracjach zamiast wybierać jedną).

## 3. Proponowana metoda

- Dla każdego drzewa *b* = 1…B losujemy konfigurację θ_b z zadanych rozkładów, potem uczymy drzewo CART (scikit-learn) na próbce bootstrapowej z tą konfiguracją; predykcja to średnia (regresja) albo głosowanie (klasyfikacja).
- Losowane hiperparametry (każdy może być włączony lub wyłączony w ablacji):
  - `max_depth` (głębokość drzewa),
  - `min_samples_split`,
  - `min_samples_leaf`,
  - `criterion` (Gini / entropia / log-loss; w regresji squared error / absolute error / friedman_mse / poisson),
  - `max_features` (stały w obrębie drzewa, różny między drzewami),
  - rozmiar próbki bootstrapowej (`max_samples`).
- Implementacja w Pythonie, zgodna z API scikit-learn.
- Otwarte decyzje: zakresy i rozkłady losowania (np. jednostajny, log-jednostajny, względem *n* i *p*), definicja „równego budżetu” (liczba dopasowanych drzew czy czas), lista zbiorów (kandydaci: OpenML-CC18, OpenML-CTR23, benchmark Grinsztajna i in. 2022), miary różnorodności, testy statystyczne (Friedman + post hoc, Demšar 2006).

## 4. Pytania badawcze

1. Czy las z heterogenicznymi hiperparametrami osiąga jakość co najmniej taką jak RF domyślny i RF strojony przy tym samym budżecie?
2. Które losowane hiperparametry (osobno i w kombinacjach) najbardziej wpływają na jakość, różnorodność drzew i koszt obliczeniowy?
3. Jak heterogeniczność przesuwa kompromis siła–korelacja (średni błąd pojedynczego drzewa vs różnorodność)?
4. Od jakich cech zbioru (rozmiar, liczba cech, poziom szumu, klasyfikacja vs regresja) zależy, czy heterogeniczność pomaga?
5. Czy losowanie per drzewo może zastąpić strojenie, i ile kosztu obliczeniowego to oszczędza?

## 5. Co już wiemy (znana literatura, nie trzeba jej szukać ponownie)

**Najbliższe prace (różne hiperparametry w różnych drzewach):**
- Bernard, Heutte, Adam (2008), *Forest-RK*: K (`max_features`) losowane zamiast stałe; dokładność ≥ RF bez strojenia. Niejasne, czy losowane per węzeł czy per drzewo.
- Bader-El-Den (2014), *Self-adaptive heterogeneous random forest*: drzewa z różnymi M (`max_features`) dobieranymi algorytmem genetycznym; działa, ale kosztownie.
- Adnan, Islam (2015), ESANN: losowy rozmiar próbki bootstrapowej (~78–104% *n*); poprawa na 7 małych zbiorach UCI, bez testów statystycznych.
- Horn, Krabel, Tran, Groll, Jentsch (2026), *Computational Statistics* 41 (arXiv:2009.06078): losowa głębokość z {1…d_upper}; pomaga w boostingu, **w RF zwykle szkodzi** (płytkie drzewa wnoszą bias), ale skraca uczenie do 40%. 50 + 50 zbiorów OpenML. Najważniejszy wynik negatywny.
- Zhao i in. (2023), *BoostTree and BoostForest*, TPAMI: parametry każdego drzewa losowane z puli („parameter sampling”), ale dla drzew BoostTree, nie CART; wygrywa z RF, ExtraTrees, XGBoost, LightGBM na 35 zbiorach.

**Inne źródła różnorodności drzew:**
- Geurts, Ernst, Wehenkel (2006), Extremely Randomized Trees.
- Rodríguez, Kuncheva, Alonso (2006), Rotation Forest.
- Maudes i in. (2012), Random Feature Weights.
- Kim, Kim, Kim (2026), *Symmetry* 18(1): asymetryczne ważenie cech (Heterogeneous RF); traci przy wielu cechach szumowych.
- Ho (1998), Random Subspace Method.

**Teoria, hiperparametry, różnorodność, protokół:**
- Breiman (2001) Random Forests; Breiman (1996) Bagging; Breiman i in. (1984) CART; Hastie, Tibshirani, Friedman (2009) ESL.
- Biau, Scornet (2016) *A random forest guided tour*; Duroux, Scornet (2018) podpróbkowanie i głębokość; Mentch, Zhou (2020) losowość jako regularyzacja (JMLR).
- Probst, Wright, Boulesteix (2019) hiperparametry i strojenie RF; Probst, Boulesteix, Bischl (2019) *Tunability* (JMLR).
- Kuncheva, Whitaker (2003) miary różnorodności; Brown i in. (2005) taksonomia metod różnorodności; Wood i in. (2023) zunifikowana teoria różnorodności (JMLR).
- Bergstra, Bengio (2012) random search; Bischl i in. (2021) OpenML Benchmarking Suites; Grinsztajn, Oyallon, Varoquaux (2022) benchmark danych tabelarycznych; Demšar (2006) testy statystyczne.

## 6. Luka badawcza (to chcemy potwierdzić lub obalić)

1. Wcześniejsze prace losowały **jeden hiperparametr naraz** albo dotyczyły innego typu drzewa. Nie znamy pracy, która losuje **wiele hiperparametrów CART jednocześnie, per drzewo, w klasycznym RF**.
2. Wyniki są **niespójne**: losowanie K i rozmiaru próby pomagało, losowanie głębokości w RF szkodziło.
3. Brak **systematycznej ablacji** (jeden parametr, pary, wszystkie).
4. Rzadko porównuje się metodę z **RF strojonym przy równym budżecie** i na dużej liczbie zbiorów klasyfikacyjnych **i** regresyjnych.

## 7. Czego szukamy

Priorytet od najważniejszego:

1. **Prace, które już robią to samo lub prawie to samo** (to dla nas ryzyko i musimy je znać): losowanie wielu hiperparametrów per drzewo w RF lub innych zespołach drzew, „heterogeneous random forest”, „hyperparameter diversity”, lasy z drzewami o różnych konfiguracjach, w tym preprinty arXiv 2020–2026.
2. **Pokrewne idee z innych obszarów**, które dają uzasadnienie lub wzorzec:
   - zespoły modeli z różnymi hiperparametrami (*hyperparameter ensembles*, *hyper-deep ensembles*, Wenzel i in. 2020; *ensemble selection*, Caruana i in. 2004; zespoły z wyników strojenia, np. Auto-sklearn, AutoGluon),
   - *random search jako zespół*, uśrednianie modeli zamiast wyboru jednej konfiguracji,
   - heterogeniczne zespoły (*heterogeneous ensembles*) i dobór drzew do lasu (*forest pruning*, *tree selection*),
   - losowe rozmiary podprób, *subbagging*, *random depth*, *random rotation*, *oblique forests*, *Mondrian forests* jako inne źródła losowości.
3. **Teoria i empiria kompromisu siła–korelacja / różnorodność–dokładność** w lasach, nowsze niż Kuncheva i Whitaker (2003), np. rozwinięcia Wood i in. (2023), prace o korelacji drzew w RF, *degrees of freedom* RF.
4. **Wpływ poszczególnych hiperparametrów RF** (głębokość, rozmiar liścia, `mtry`, rozmiar próby, kryterium podziału) i ich wzajemnych zależności; wyniki o tym, że kryterium podziału mało zmienia; wyniki o regularyzującej roli rozmiaru liścia i podpróby.
5. **Protokół eksperymentalny**: jak uczciwie porównać metodę bez strojenia z metodą strojoną przy równym budżecie; benchmarki tabelaryczne (OpenML-CC18, OpenML-CTR23, TabArena / TabRepo, Grinsztajn 2022); testy statystyczne na wielu zbiorach (Friedman, Nemenyi, Wilcoxon-Holm, bayesowskie porównania Benavoli i in. 2017).
6. **Miary różnorodności dla regresji** (ambiguity decomposition, Krogh i Vedelsby 1995) i ich praktyczne użycie w lasach.

Przykładowe frazy wyszukiwania (EN): *random forest per-tree hyperparameter randomization*, *heterogeneous random forest hyperparameters*, *randomized hyperparameters decision tree ensemble*, *random forest tree diversity hyperparameters*, *forest with trees of different depths*, *random min_samples_leaf random forest*, *random mtry per tree*, *hyperparameter ensembles tabular*, *strength correlation trade-off random forest*, *tuning-free random forest*.

## 8. Gotowe polecenie do researchu

> Jesteś asystentem naukowym. Na podstawie powyższego kontekstu przeprowadź pogłębiony przegląd literatury dla tej pracy. Szukaj w Google Scholar, Semantic Scholar, arXiv, JMLR, Springer, IEEE, ACM, NeurIPS/ICML/ICLR i OpenReview. Pomiń pozycje z sekcji 5, chyba że znajdziesz ich nowsze wersje, korekty albo prace, które je bezpośrednio krytykują lub rozwijają.
>
> Dla każdej znalezionej pozycji podaj:
> 1. pełny opis bibliograficzny w stylu APA 7 z DOI albo linkiem (tylko takie, które faktycznie sprawdziłeś; nie zgaduj DOI),
> 2. 2–4 zdania: co robi metoda, na jakich danych, jaki wynik,
> 3. związek z naszą pracą: którego pytania badawczego lub kategorii z sekcji 7 dotyczy, czy wspiera naszą hipotezę, czy jej przeczy,
> 4. ocenę ważności: *kluczowa / przydatna / tło*.
>
> Na końcu napisz: (a) czy istnieje praca, która już robi dokładnie to, co proponujemy, i czym się od niej różnimy; (b) jak zaktualizowałbyś opis luki badawczej z sekcji 6; (c) jakie rozkłady i zakresy losowania hiperparametrów sugeruje literatura; (d) jakie metody referencyjne i benchmarki warto dodać. Odpowiedź po polsku, nazwy metod i tytuły w oryginale. Wyraźnie oznacz wszystko, czego nie udało się zweryfikować w źródle.
