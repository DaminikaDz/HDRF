# Wstęp teoretyczny: heterogeniczność hiperparametrów drzew w lesie losowym

Ten tekst wprowadza cały kontekst potrzebny do zrozumienia naszej pracy: od drzewa decyzyjnego, przez las losowy i jego hiperparametry, po wcześniejsze próby różnicowania drzew i to, co chcemy zbadać. Odnośniki w nawiasach kwadratowych, np. [19], wskazują pozycje w [zrodla.md](zrodla.md). W [poradnik-czytania.md](poradnik-czytania.md) jest kolejność, w jakiej warto te źródła czytać.

To materiał do nauki, nie gotowy rozdział pracy. Można z niego jednak korzystać przy pisaniu rozdziału teoretycznego, przeformułowując go własnymi słowami.

---

## 1. Problem: uczenie nadzorowane na danych tabelarycznych

Mamy zbiór uczący D = {(x₁, y₁), …, (xₙ, yₙ)}, gdzie xᵢ ∈ ℝᵖ to wektor *p* cech, a yᵢ to etykieta klasy (klasyfikacja) lub liczba (regresja). Szukamy funkcji f̂, która dobrze przewiduje y dla nowych, niewidzianych x.

Na danych tabelarycznych (wiersze to obiekty, kolumny to cechy) modele oparte na drzewach, czyli lasy losowe i boosting, wciąż zwykle wygrywają z sieciami neuronowymi [15]. To jeden z powodów, dla których warto je dalej ulepszać.

## 2. Drzewo decyzyjne

Drzewo decyzyjne (algorytm CART [23]) dzieli przestrzeń cech rekurencyjnie na prostokątne obszary. W każdym węźle wybiera cechę *j* i próg *t*, dzieląc dane na x⁽ʲ⁾ ≤ t oraz x⁽ʲ⁾ > t. Wybiera ten podział, który najbardziej zmniejsza „nieczystość” węzła:
- w klasyfikacji: indeks Giniego 1 − Σₖ pₖ² albo entropię −Σₖ pₖ log pₖ, gdzie pₖ to udział klasy *k* w węźle,
- w regresji: błąd średniokwadratowy (wariancję *y* w węźle).

Wybór tej miary to hiperparametr **`criterion`**. Liść przewiduje najczęstszą klasę albo średnią *y* w swoim obszarze.

Drzewo rośnie, dopóki nie zatrzyma go któryś z warunków, a każdy z nich to hiperparametr:
- **`max_depth`**: maksymalna głębokość,
- **`min_samples_split`**: minimalna liczba obserwacji, by w ogóle próbować dzielić węzeł,
- **`min_samples_leaf`**: minimalna liczba obserwacji w każdym liściu.

Głębokie, nieprzycięte drzewo ma **małe obciążenie** (potrafi dopasować bardzo złożone zależności), ale **dużą wariancję**: mała zmiana danych daje zupełnie inne drzewo. Płytkie drzewo jest stabilne, ale zbyt proste. To klasyczny kompromis bias–wariancja [24, rozdz. 7].

## 3. Kompromis bias–wariancja i uśrednianie modeli

Dla regresji z błędem kwadratowym oczekiwany błąd predykcji w punkcie x rozkłada się na:

> błąd = szum + bias² + wariancja

Uśrednianie wielu modeli **nie zmienia biasu** (średnia modeli obciążonych jest tak samo obciążona), ale **zmniejsza wariancję**. Jeśli uśredniamy *B* modeli o tej samej wariancji σ² i parami skorelowanych ze współczynnikiem ρ, to wariancja średniej wynosi [24, rozdz. 15.2]:

> Var = ρ·σ² + (1 − ρ)·σ² / B

Wniosek jest kluczowy dla całej pracy. Gdy *B* rośnie, drugi składnik znika, ale **pierwszy, ρ·σ², zostaje**. Dodawanie kolejnych drzew przestaje pomagać, a jedynym sposobem na dalsze zmniejszenie błędu jest **zmniejszenie korelacji ρ między drzewami**, bez zbytniego zwiększania biasu pojedynczych drzew.

## 4. Bagging i las losowy

**Bagging** (bootstrap aggregating) uczy każde drzewo na próbce bootstrapowej, czyli *n* obserwacjach wylosowanych ze zwracaniem z D, i uśrednia predykcje (regresja) albo głosuje (klasyfikacja). Próbka bootstrapowa zawiera średnio ok. 63,2% unikalnych obserwacji. Pozostałe ok. 36,8% to obserwacje *out-of-bag* (OOB), na których można bezpłatnie oszacować błąd lasu.

Drzewa z baggingu są jednak silnie skorelowane, bo każde wybiera te same, najsilniejsze cechy w górnych węzłach. **Las losowy** (Random Forest, RF) Breimana [1] dodaje drugie źródło losowości. W każdym węźle podział jest szukany tylko wśród losowego podzbioru *m* cech (hiperparametr **`max_features`**, w literaturze `mtry` lub K). Idea pochodzi z metody losowych podprzestrzeni Ho [2].

W klasycznym RF różnorodność drzew pochodzi więc z dwóch źródeł:
1. losowania próbki uczącej (bootstrap, rozmiar sterowany przez **`max_samples`**),
2. losowania podzbioru cech w każdym węźle (`max_features`).

Breiman [1] pokazał, że błąd uogólnienia lasu klasyfikacyjnego jest ograniczony przez:

> PE* ≤ ρ̄ · (1 − s²) / s²

gdzie *s* to „siła” drzew (jak pewnie poprawnie klasyfikują średnio), a ρ̄ to średnia korelacja między nimi. Las jest dobry, gdy drzewa są jednocześnie **silne** i **mało skorelowane**. Każda modyfikacja RF, także nasza, jest próbą przesunięcia tego kompromisu: obniżyć ρ̄ bardziej, niż spadnie *s*.

Przystępny przegląd teorii lasów losowych daje [3], a interpretację losowości jako formy regularyzacji [12]. Mentch i Zhou pokazują, że małe `max_features` działa jak regularyzacja i pomaga zwłaszcza na danych z dużym szumem. Duroux i Scornet [11] pokazują z kolei, że rozmiar podpróby i głębokość drzew pełnią podobną, regularyzującą rolę.

## 5. Hiperparametry lasu losowego

W scikit-learn (`RandomForestClassifier`, `RandomForestRegressor`) najważniejsze hiperparametry to:

| Hiperparametr | Co robi | Domyślnie w scikit-learn | Wpływ według literatury [9, 10] |
|---|---|---|---|
| `n_estimators` | liczba drzew | 100 | Więcej jest prawie zawsze nie gorzej, tylko wolniej; nie trzeba go stroić, wystarczy „dość dużo”. |
| `max_features` | liczba cech losowanych w węźle | `sqrt` (klasyfikacja), 1,0, czyli wszystkie (regresja) | Zwykle najważniejszy. Steruje kompromisem siła–korelacja. |
| `max_samples` / `bootstrap` | rozmiar próbki dla drzewa | pełne *n* z bootstrapem | Mniejsze próbki to mniej skorelowane, ale słabsze drzewa; umiarkowanie ważny. |
| `min_samples_leaf` | min. rozmiar liścia | 1 | Ważny przy szumie; większy daje gładsze, płytsze drzewa. |
| `min_samples_split` | min. rozmiar węzła do podziału | 2 | Działa podobnie do `min_samples_leaf`. |
| `max_depth` | maks. głębokość | brak limitu | RF zakłada głębokie drzewa; ograniczenie zmniejsza wariancję, ale zwiększa bias. |
| `criterion` | miara jakości podziału | `gini` / `squared_error` | Zwykle mały wpływ na wynik. |

Domyślne wartości działają przyzwoicie, dlatego RF jest uważany za model „prawie bez strojenia”. Probst i in. [9, 10] pokazują jednak, że strojenie, głównie `max_features` i rozmiaru próby, potrafi dać wyraźny zysk na części zbiorów.

**Ważna obserwacja:** w klasycznym RF te hiperparametry są **wspólne dla wszystkich drzew**. Każde drzewo ma ten sam `max_depth`, ten sam `min_samples_leaf`, to samo `criterion`. Różnią się tylko danymi i losowanymi cechami.

## 6. Strojenie hiperparametrów i jego koszt

Standardowo wspólną konfigurację wybiera się przez przeszukiwanie z walidacją krzyżową:
- **grid search**: sprawdza wszystkie kombinacje wartości z siatki; koszt rośnie wykładniczo z liczbą hiperparametrów,
- **random search**: losuje kombinacje z zadanych rozkładów. Przy tym samym budżecie jest zwykle lepszy od grid search, bo tylko kilka hiperparametrów naprawdę ma znaczenie, a random search sprawdza więcej różnych wartości każdego z nich [13].

Koszt jest duży. Przy *k* konfiguracjach i 5-krotnej walidacji krzyżowej trzeba wytrenować 5·*k* lasów, zamiast jednego. Dlatego w naszej pracy porównanie z RF strojonym ma się odbywać **przy porównywalnym budżecie obliczeniowym**. Protokół takich porównań na danych tabelarycznych opisują np. Grinsztajn i in. [15].

## 7. Różnorodność zespołu

Intuicja „różnorodne modele dają lepszy zespół” ma dla regresji ścisłą postać, tzw. **dekompozycję niejednoznaczności** (ambiguity decomposition, omówioną w [7, 8]). Dla średniej f̄ = (1/B) Σᵢ fᵢ:

> (f̄ − y)² = (1/B) Σᵢ (fᵢ − y)² − (1/B) Σᵢ (fᵢ − f̄)²

Błąd zespołu = średni błąd drzew − **różnorodność** (rozrzut predykcji drzew wokół średniej). Przy tym samym średnim błędzie drzew większa różnorodność oznacza mniejszy błąd lasu. Pułapka polega na tym, że zwiększanie różnorodności zwykle zwiększa też błąd pojedynczych drzew. Wood i in. [8] uogólniają ten rozkład do postaci bias–wariancja–różnorodność dla wielu funkcji straty, także w klasyfikacji.

Dla klasyfikacji stosuje się miary różnorodności oparte na zgodności drzew [6], m.in.:
- **disagreement**: odsetek obserwacji, na których dwa drzewa się nie zgadzają,
- **Q-statistic** i **korelacja błędów** dwóch drzew,
- **kappa** (diagramy kappa–błąd, jak w Rotation Forest [5]).

Uwaga, którą warto mieć z tyłu głowy: Kuncheva i Whitaker [6] pokazali, że związek tych miar z dokładnością zespołu jest słaby i niejednoznaczny. Różnorodność jest więc wielkością do raportowania i interpretacji, a nie celem samym w sobie. Brown i in. [7] porządkują metody tworzenia różnorodności według tego, co różnicujemy: dane, przestrzeń hipotez czy sposób przeszukiwania. Nasze podejście należy do grupy, w której różnicuje się sam algorytm uczenia pojedynczych modeli.

## 8. Dotychczasowe sposoby zwiększania różnorodności drzew

Poza klasycznym RF zaproponowano wiele innych źródeł losowości. Warto je podzielić na dwie grupy.

### 8.1. Losowość wewnątrz algorytmu budowy drzewa
- **Extremely Randomized Trees** [4]: progi podziału są losowane, a nie optymalizowane. Drzewa są słabsze, ale znacznie mniej skorelowane i szybsze w uczeniu.
- **Rotation Forest** [5]: każde drzewo uczy się na losowo obróconych cechach (PCA na podzbiorach cech).
- **Random Feature Weights** [21]: każde drzewo dostaje losowe wagi cech, które zmieniają ocenę podziałów, więc różne drzewa preferują różne cechy.
- **Asymetryczne ważenie cech (HRF)** [20]: cechy często używane przez wcześniejsze drzewa blisko korzenia są losowane rzadziej w kolejnych drzewach.

### 8.2. Różne hiperparametry w różnych drzewach (najbliższe naszej pracy)
- **Forest-RK** [18]: liczba cech K (`max_features`) przestaje być stałą i jest losowana. Daje co najmniej taką dokładność jak RF z domyślnym K, bez strojenia.
- **Self-adaptive heterogeneous RF** [17]: drzewa mają różne wartości M (`max_features`), dobrane algorytmem genetycznym. Działa, ale wymaga kosztownej optymalizacji.
- **Losowy rozmiar bootstrapu** [16]: każde drzewo dostaje próbkę o losowym rozmiarze (ok. 78–104% *n*). Poprawa na 7 małych zbiorach UCI.
- **Losowa głębokość** [19]: głębokość każdego drzewa losowana jednostajnie z {1, …, d_upper}. W boostingu pomaga, ale **w RF zwykle szkodzi**. Płytkie drzewa wnoszą bias, którego uśrednianie nie usuwa, choć czas uczenia spada nawet o 40%. Wynik pochodzi z 50 regresyjnych i 50 klasyfikacyjnych zbiorów z OpenML.
- **BoostForest** [22]: las drzew BoostTree, w którym parametry każdego drzewa są losowane z zadanej puli. Na 35 zbiorach wygrywał z RF, Extra Trees, XGBoost i LightGBM.

## 9. Luka w literaturze i cel naszej pracy

Z przeglądu wynika kilka rzeczy:
1. Pomysł różnicowania hiperparametrów między drzewami pojawiał się wielokrotnie, ale **zawsze dla jednego hiperparametru naraz** (K w [17, 18], rozmiar próby w [16], głębokość w [19]) albo w innym typie drzewa ([22]).
2. Wyniki są **niespójne**: losowanie K i rozmiaru próby pomagało [16, 18], losowanie głębokości w RF szkodziło [19]. Nie wiadomo, które źródła heterogeniczności pomagają, a które przeszkadzają.
3. Wcześniejsze prace często używały **małej liczby zbiorów** (np. 7 w [16]), tylko klasyfikacji albo nie porównywały się z **RF strojonym przy tym samym budżecie**.
4. Brakuje **analizy ablacyjnej**, czyli systematycznego sprawdzenia, ile wnosi losowanie każdego hiperparametru osobno i w kombinacjach.

Nasza praca ma tę lukę zapełnić. Proponujemy las, w którym **każde drzewo dostaje własne, losowo wylosowane wartości** wybranych hiperparametrów: `max_depth`, `min_samples_split`, `min_samples_leaf`, `criterion`, `max_features` oraz rozmiaru próbki bootstrapowej. Następnie badamy:
- **jakość predykcji** względem klasycznego RF, RF strojonego grid/random search przy porównywalnym budżecie i metod pokrewnych (np. Extra Trees [4], Forest-RK [18], Random Feature Weights [21]),
- **czas uczenia** i **koszt strojenia**, bo losowanie per drzewo może częściowo zastąpić strojenie,
- **różnorodność drzew** (miary z [6, 8]),
- **wkład każdego źródła losowości** (ablacja: losujemy jeden hiperparametr, potem kombinacje, i porównujemy z RF),

na benchmarkowych zbiorach klasyfikacyjnych i regresyjnych, np. OpenML-CC18 [14] oraz zbiorach z [15].

## 10. Wskazówki projektowe wynikające z literatury

To nie są ustalenia, tylko hipotezy i ryzyka, które warto mieć w głowie przy implementacji i ablacji:

- **Głębokość losować ostrożnie.** Według [19] płytkie drzewa szkodzą RF. Sensowniej losować głębokość z przedziału ograniczonego od dołu albo losować `min_samples_leaf` zamiast `max_depth`, bo ten parametr dostosowuje się do rozmiaru danych.
- **Parametry mogą się dublować.** `max_depth`, `min_samples_leaf`, `min_samples_split` i rozmiar próby regulują w praktyce tę samą rzecz, czyli „wielkość” drzewa [11]. W ablacji ich efekty mogą się nakładać, więc warto badać je także parami.
- **`max_features` jest najważniejszy** [9, 10], więc jego losowanie per drzewo [17, 18] ma największy potencjał, zarówno zysku, jak i straty.
- **`criterion` ma zwykle mały wpływ** [9], więc jego losowanie może niewiele zmienić. To też jest wartościowy wynik ablacji.
- **Szum w danych może decydować.** Według [12] losowość pomaga głównie przy niskim stosunku sygnału do szumu, a [20] traci przy wielu cechach szumowych. Warto przeanalizować wyniki w zależności od charakterystyki zbioru.
- **Ograniczenie Breimana jako język interpretacji.** Każdy wariant warto opisać tym, co robi z siłą drzew (np. średni błąd pojedynczego drzewa) i z ich korelacją albo różnorodnością [1, 8]. To pozwala wyjaśnić, *dlaczego* wariant pomaga lub szkodzi, a nie tylko *czy*.
- **Uczciwe porównanie kosztu.** Metoda bez strojenia powinna być porównana z RF strojonym przy podobnej liczbie trenowanych drzew albo podobnym czasie [13, 15].
- **Statystyka.** Przy wielu zbiorach do porównań stosuje się rangi i testy nieparametryczne (np. test Friedmana z testem post-hoc), a nie samą średnią dokładność.

## 11. Słowniczek

- **Bootstrap**: losowanie *n* obserwacji ze zwracaniem z *n*-elementowego zbioru.
- **OOB (out-of-bag)**: obserwacje, które nie trafiły do próbki danego drzewa; służą do oceny bez osobnego zbioru testowego.
- **Siła drzewa**: jak dobrze pojedyncze drzewo przewiduje; w praktyce mierzona jego dokładnością albo błędem.
- **Korelacja drzew**: jak bardzo podobne są błędy różnych drzew.
- **Heterogeniczność hiperparametrów**: sytuacja, w której drzewa w lesie mają różne wartości hiperparametrów.
- **Analiza ablacyjna**: wyłączanie po kolei elementów metody, by sprawdzić wkład każdego z nich.
- **Budżet obliczeniowy**: łączny koszt (czas lub liczba trenowanych modeli) przeznaczony na uczenie i strojenie.
