# BiOPIC-forest: analiza pracy i co z niej wziąć

Notatka do pozycji [42] w [zrodla.md](../przeglad-literatury/zrodla.md): Wang, Q., Wang, F., Lei, H., Chen, B., Lin, Z., & Nie, F. (2025). *Decision forest with fast-determined optimal parameter intervals of base learners* [Preprint]. SSRN. https://ssrn.com/abstract=5586611. Przeczytana w całości 19.10.2026. Fragmenty oznaczone „(wniosek)” to moja interpretacja, a nie coś, co autorzy piszą wprost.

---

## 1. O co chodzi w jednym akapicie

Autorzy chcą, żeby drzewa w lesie były jednocześnie różnorodne i dobre. Różnorodność uzyskują przez **algorithmic parameter perturbation**: różne drzewa dostają różne wartości hiperparametru. Problem polega na tym, że zła wartość daje słabe drzewa. Dlatego zamiast jednej najlepszej wartości (grid search) szukają **najlepszego przedziału** wartości, z którego potem biorą parametry dla drzew. Do szukania przedziału służy metoda **BiOPIC** (*Bisection-based Optimal Parameter Interval Capture*): bisekcja zakresu parametru połączona z testem t na zbiorze walidacyjnym.

## 2. Jakiego drzewa używają: BDTKS zamiast CART

To nie jest zwykły las losowy z drzewami CART. Las jest zbudowany z drzew **BDTKS** z wcześniejszej pracy tych samych autorów (Wang i in., 2020, *Pattern Recognition* 107, 107521: „A linear multivariate binary decision tree classifier based on k-means splitting”).

- **Drzewo wielowymiarowe (skośne).** W CART każdy węzeł dzieli dane progiem na jednej cesze (x_j ≤ t). W BDTKS węzeł dzieli dane **hiperpłaszczyzną**, czyli kombinacją liniową wielu cech. Granice decyzyjne są skośne, a nie „schodkowe”.
- **Podział przez k-means.** Z tytułu i opisu wynika, że w każdym węźle dane dzieli się na dwie grupy algorytmem k-means (k = 2), a następnie wyznacza liniową granicę między nimi (wniosek: pełnej pracy o BDTKS nie czytałem).
- **Hiperparametr λ.** To właśnie ten jedyny parametr, który różnicują. Zakres badany w eksperymentach to od 10⁻⁸ do 10⁸, więc λ jest najpewniej współczynnikiem regularyzacji przy wyznaczaniu hiperpłaszczyzny (wniosek, artykuł tego nie objaśnia).
- **Źródło losowości.** W każdym węźle losują podzbiór cech o rozmiarze d_s = log₂ d (odpowiednik `max_features`). **Bootstrapu nie używają**, bo według autorów zmienia rozkład danych i nasila niezbalansowanie klas.

Las zbudowany z takich drzew w wersji z BiOPIC nazywają **BiOPIC-BKTEC**.

## 3. Jak działa BiOPIC krok po kroku

Wszystko odbywa się na zbiorze treningowym, podzielonym na część uczącą (ok. 80%) i walidacyjną (ok. 20%). Zbiór testowy nie bierze w tym udziału.

### Etap 0. Przygotowanie zakresu
Wybiera się wartości P₁ < P₂ < … < P_{m+1}, które dzielą zakres parametru na **m podprzedziałów** S₁, …, S_m (m to potęga dwójki, co najmniej 4). W eksperymentach: zakres [10⁻⁸, 10⁸), m = 16 podprzedziałów o granicach 10ᵏ (skala logarytmiczna).

### Etap 1. Szukanie kandydatów (bisekcja)
1. W każdym podprzedziale uczy się **n drzew** (w eksperymentach n = 5), czyli łącznie m × n drzew. Las złożony z nich wszystkich, ocenione na walidacji, daje dokładność **ACC₁**. To punkt odniesienia: „losuj z całego zakresu”.
2. Cały przedział I₁ trafia na stos przedziałów do zbadania.
3. Zdejmuje się przedział ze stosu i dzieli na **lewą i prawą połowę** (po tyle samo podprzedziałów).
4. Dla każdej połowy składa się **n małych lasów**: każdy ma po jednym drzewie z każdego podprzedziału tej połowy. Daje to n dokładności dla lewej i n dla prawej połowy.
5. **Test t dla par** (poziom istotności α) porównuje oba zestawy:
   - **różnica istotna:** lepsza połowa trafia do zbioru kandydatów C i, jeśli ma więcej niż jeden podprzedział, z powrotem na stos;
   - **brak istotnej różnicy:** obie połowy wracają na stos (jeśli mają więcej niż jeden podprzedział), ale nie stają się kandydatami.
6. Powtarza się kroki 3–5, aż stos będzie pusty.

### Etap 2. Wybór końcowego przedziału
1. Dla każdego kandydata z C buduje się las z m × n drzew rozłożonych równo na jego podprzedziały i ocenia go na walidacji.
2. Wybiera się przedział o najwyższej dokładności, porównując go także z ACC₁, czyli całym zakresem. To jest **I\***.

### Etap 3. Końcowy las
W każdym podprzedziale I\* uczy się N/|I\*| drzew na całym zbiorze treningowym. N to łączna liczba drzew (w eksperymentach 80). Ważny szczegół: w eksperymentach **wszystkie drzewa z danego podprzedziału mają tę samą wartość parametru**, równą początkowi podprzedziału (np. 10⁻⁷). W praktyce to więc nie jest losowanie ciągłe, tylko kilka dyskretnych wartości, każda dla grupy drzew.

### Przykład z artykułu (rys. 1)
m = 8, n = 5. Pierwszy test (podprzedziały 1–4 vs 5–8) nie daje istotnej różnicy, więc obie połowy idą dalej. W dalszych podziałach wygrywają {3, 4}, {7, 8}, potem {3} i {7}. Do finału trafiają cztery kandydaty plus cały zakres. Każdy dostaje las 40 drzew, a wygrywa ten z najlepszą dokładnością na walidacji.

### Koszt
Według autorów trzeba ocenić najwyżej m/2 + 1 lasów zamiast m przy grid search. W pomiarach na 7 z 8 zbiorów zajęło to mniej więcej połowę czasu grid search.

## 4. Wyniki i jak je czytać

- **8 zbiorów klasyfikacyjnych** (caltech101, usps, connect-4, satimage, segment, letter, pendigits, shuttle), 80 drzew, 5 powtórzeń.
- **Względem grid search na tym samym parametrze:** dokładność porównywalna, czas mniej więcej o połowę krótszy.
- **Względem lasu losującego z całego zakresu („BKTEC without BiOPIC”):** gorszy od wersji z BiOPIC na wszystkich 8 zbiorach (na kilku minimalnie, wyraźnie np. na connect-4: 0,807 vs 0,726). **To dla nas najważniejsza obserwacja:** zróżnicowanie parametru w zbyt szerokim zakresie szkodzi, a pomaga zróżnicowanie w dobrym przedziale. To ta sama lekcja co u Horna i in. [19] (wniosek).
- **Względem RF i lasów skośnych bez strojenia:** najlepszy na 5 z 8 zbiorów, na pozostałych blisko najlepszego.
- **Zastosowanie:** rozpoznawanie chorób roślin (cechy z ResNet18, potem las): 97,8% i 99,9% dokładności.

### Słabości (ważne przy porównaniu z nami)
- Tylko **jeden** hiperparametr; sami piszą, że rozszerzenie na wiele parametrów („hypercube search”) to przyszła praca.
- Drzewa BDTKS, a nie CART; brak bootstrapu. Wyników nie da się przenieść 1:1 na zwykły RF.
- Tylko klasyfikacja i tylko 8 zbiorów, bez testów statystycznych na wielu zbiorach (Friedman itp.).
- Brak miar różnorodności. Nie wiadomo, czy zysk pochodzi z różnorodności, czy po prostu z trafienia w dobry zakres λ (wniosek).
- Test t na n = 5 lasach, wielokrotnie powtarzany bez korekty na wielokrotne porównania (wniosek).
- Wybór przedziału na walidacji to nadal **strojenie**, tylko tańsze. Nie odpowiada na pytanie, czy da się w ogóle obejść bez strojenia.
- Preprint bez recenzji.

## 5. Co możemy z tego wziąć

1. **Trzeci poziom porównania: strojenie przedziału.** Możemy porównać trzy podejścia: (a) strojenie jednej wartości (grid/random search), (b) strojenie przedziału, z którego losujemy (w stylu BiOPIC), (c) brak strojenia, czyli stałe rozkłady ustalone z góry (nasza główna metoda). To ładnie odpowiada na pytanie „czy losowanie zastępuje strojenie” i daje sensowną metodę referencyjną z literatury.
2. **Wyniki „całego zakresu” jako ostrzeżenie.** Ich BKTEC bez BiOPIC to odpowiednik naszego losowania z bardzo szerokich rozkładów, i przegrywa. Razem z [19] to mocny argument, żeby rozkłady były ograniczone do rozsądnego obszaru. Warto mieć w ablacji wariant „szeroki rozkład” vs „wąski rozkład”.
3. **Losowanie warstwowe zamiast niezależnego.** Oni dają **równą liczbę drzew do każdego podprzedziału** zamiast losować wartość niezależnie dla każdego drzewa. Przy małej liczbie drzew to zmniejsza przypadkowość składu lasu. Łatwo to dodać jako opcję w naszej implementacji (np. `sampling="stratified"` vs `"iid"`).
4. **Skala logarytmiczna** dla parametrów o szerokim zakresie (u nas np. `min_samples_leaf`, `min_samples_split`): podprzedziały 2ᵏ zamiast równych odstępów.
5. **Bisekcja na wiele parametrów jest droga.** Dla 6 parametrów pełna „hiperkostka” rośnie wykładniczo. Jeśli chcemy wariant (b), rozsądniej stroić przedział tylko dla 1–2 najważniejszych parametrów (np. `max_features`, `max_samples`) albo kolejno po jednym (wniosek).
6. **Pojęcie do przeglądu literatury.** „Algorithmic parameter perturbation” to nazwa naszego mechanizmu w taksonomii źródeł różnorodności. W książce Zhou (2012), *Ensemble Methods: Foundations and Algorithms*, występuje podobna kategoria (*learning parameter manipulation*) obok manipulacji danymi i cechami (podaję z pamięci, do sprawdzenia). Można się tym posłużyć, żeby umiejscowić naszą metodę, obok taksonomii Browna i in. [7].

## 6. Ich bibliografia: co warto sprawdzić

Większość z 36 pozycji to tło (lasy skośne, zastosowania, sieci). Poniżej te, które mogą się nam przydać. Opisy bibliograficzne skopiowane z artykułu, bez weryfikacji DOI.

**Warto dodać do naszych źródeł:**
| Ich nr | Pozycja | Po co nam |
|---|---|---|
| [22] | Wang, Q., Wang, F., Li, Z., Jiang, P., Ren, F., Nie, F. (2023). Efficient random subspace decision forests with a simple probability dimensionality setting scheme. *Information Sciences, 638*, 118993. | Dobór liczby losowanych cech (odpowiednik `max_features`) przez prosty schemat probabilistyczny; potencjalnie bliskie Forest-RK [18] i naszemu losowaniu `max_features`. Najważniejsza pozycja z ich listy. |
| [23] | Adnan, M. N., Ip, R. H. L., Bewong, M., Islam, M. Z. (2021). BDF: A new decision forest algorithm. *Information Sciences, 569*, 687–705. | Ten sam Adnan co [16]: równoważy dwa źródła różnorodności (bootstrap i podzbiory cech). Dalszy ciąg linii z losowym rozmiarem próbki. |
| [25] | Sun, Z., Wang, G., Li, P., Wang, H., Zhang, M., Liang, X. (2024). An improved random forest based on the classification accuracy and correlation measurement of decision trees. *Expert Systems with Applications, 237*, 121549. | Wybiera drzewa według siły i korelacji, czyli wprost według ograniczenia Breimana [1]. Przyda się przy interpretacji siła–korelacja. |
| [7] | Rokach, L. (2016). Decision forest: Twenty years of research. *Information Fusion, 27*, 111–125. | Przegląd lasów decyzyjnych do rozdziału teoretycznego i przeglądu literatury. |
| [32] | Caruana, R., Niculescu-Mizil, A., Crew, G., Ksikes, A. (2004). Ensemble selection from libraries of models. *ICML 2004*. | Klasyka: zespół z biblioteki modeli o różnych konfiguracjach; tło dla „zespołu po hiperparametrach” obok [27] i [28]. |
| [33] | Banfield, R. E., Hall, L. O., Bowyer, K. W., Kegelmeyer, W. P. (2005). Ensemble diversity measures and their application to thinning. *Information Fusion, 6*(1), 49–62. | Miary różnorodności zastosowane do przycinania baggingu i RF; uzupełnia [6] i [33]–[34] u nas. |

**Opcjonalnie (tło):** [31] Zhou, Wu, Tang (2002) GASEN, „Ensembling neural networks: Many could be better than all” (klasyka selekcji zespołu); [24] Ganaie i in. (2022) Oblique and rotation double random forest (inne źródło różnorodności); [29] Zhang, Wu, Zhang (2022) GA-SEL (różne ustawienia parametrów + selekcja GA, ale praca aplikacyjna); [30] Wang i in. (2020) BDTKS (tylko jeśli chcemy dokładnie opisać ich drzewo).

**Raczej pomijamy:** lasy skośne Zhanga i Suganthana [5], [6], prace aplikacyjne [10]–[18], głębokie zespoły [26]–[28], zbiory danych [34]–[35].

**Pomysł na ResearchRabbit:** dodaj pozycje [22], [23] i [25] z ich listy do kolekcji. Sam preprint z SSRN może nie być tam zindeksowany.
