# Rozdział 2. Podstawy teoretyczne

## 2.1 Drzewa decyzyjne

### Budowa drzewa: rekurencyjny, zachłanny podział
- **Treść:** drzewo dzieli przestrzeń cech na prostokątne obszary. W każdym węźle wybiera parę (cecha j, próg s), która najlepiej poprawia kryterium w tym węźle, bez patrzenia na dalsze podziały. Procedura powtarza się rekurencyjnie w powstałych obszarach.
- **Źródło:** [24] ESL, 9.2.1–9.2.2
- **Użycie:** definicja drzewa CART na początku 2.1.

### Kryterium podziału w regresji
- **Treść:** minimalizacja sumy kwadratów błędów w powstałych obszarach. Liść przewiduje średnią y swoich obserwacji.
- **Źródło:** [24] ESL, 9.2.2
- **Użycie:** opis kryterium `squared_error`, jednej z wartości losowanego hiperparametru `criterion` (regresja).

### Kryteria podziału w klasyfikacji
- **Treść:** trzy miary nieczystości węzła: błąd klasyfikacji, indeks Giniego Σₖ p̂ₖ(1 − p̂ₖ) i entropia −Σₖ p̂ₖ log p̂ₖ. Gini i entropia są różniczkowalne i bardziej czułe na zmiany udziałów klas, dlatego są preferowane przy budowie drzewa.
- **Źródło:** [24] ESL, 9.2.3, rys. 9.3
- **Użycie:** definicje wartości hiperparametru `criterion` (`gini`, `entropy`), który losujemy per drzewo. Wraca w 4.2 przy opisie losowanych hiperparametrów.

### Przycinanie a kryteria zatrzymania
- **Treść:** ESL proponuje budowę dużego drzewa i przycinanie go metodą cost-complexity pruning. Las losowy nie przycina drzew, a ich rozmiar reguluje minimalny rozmiar węzła.
- **Źródło:** [24] ESL, 9.2.2; 15.2 (algorytm 15.1)
- **Użycie:** jedno zdanie kontrastu: w RF złożoność drzewa kontrolują kryteria zatrzymania (`max_depth`, `min_samples_split`, `min_samples_leaf`), czyli właśnie hiperparametry, które losujemy.

### Niestabilność drzew
- **Treść:** drzewa mają dużą wariancję. Przez hierarchiczną budowę błąd w górnym podziale przenosi się na całe poddrzewo, więc mała zmiana danych może dać zupełnie inne drzewo.
- **Źródło:** [24] ESL, 9.2.4
- **Użycie:** zakończenie 2.1 i przejście do 2.2: niestabilność jest powodem, dla którego uśrednianie drzew działa.

## 2.2 Metody zespołowe

### Rozkład błędu na szum, obciążenie i wariancję
- **Treść:** dla regresji z błędem kwadratowym oczekiwany błąd w punkcie x₀ wynosi Err(x₀) = σ²_ε + Bias²(f̂(x₀)) + Var(f̂(x₀)). Pierwszy składnik jest nieusuwalny.
- **Źródło:** [24] ESL, 7.3, wzór 7.9
- **Użycie:** rama pojęciowa dla całej pracy. Na tym rozkładzie opiera się wyjaśnienie, czemu las pomaga (zmniejsza wariancję) i czym grozi nasza metoda (może zwiększyć obciążenie). Wraca w 4.3 i w rozdz. 7.

### Przy klasyfikacji obciążenie i wariancja się nie sumują
- **Treść:** przy stracie 0–1 liczy się tylko to, po której stronie granicy decyzyjnej wypada predykcja. Obciążenie i wariancja oddziałują wtedy nieaddytywnie, a rozkład 7.9 nie przenosi się wprost na klasyfikację.
- **Źródło:** [24] ESL, 7.3.1, rys. 7.3
- **Użycie:** w 2.2 zastrzeżenie, że argumenty o wariancji dla klasyfikacji są intuicyjne, a nie ścisłe. Przejście do 2.4, gdzie ścisły rozkład dla klasyfikacji daje Wood i in. [8].

### Złożoność modelu a błąd
- **Treść:** wraz ze wzrostem złożoności błąd treningowy stale maleje, a błąd testowy najpierw maleje, potem rośnie (kształt litery U). Mała złożoność oznacza duże obciążenie, duża złożoność oznacza dużą wariancję.
- **Źródło:** [24] ESL, 7.2, rys. 7.1
- **Użycie:** ewentualnie własny rysunek poglądowy w 2.2. Łączy się z głębokością drzewa jako miarą złożoności.

### Definicja baggingu
- **Treść:** f̂_bag(x) = (1/B) Σ_b f̂*ᵇ(x), gdzie f̂*ᵇ to model uczony na b-tej próbce bootstrapowej. Bagging zmienia wynik tylko dla metod nieliniowych lub adaptacyjnych; dla metod liniowych względem danych daje to samo co pojedynczy model.
- **Źródło:** [24] ESL, 8.7, wzór 8.51
- **Użycie:** formalna definicja baggingu w 2.2, punkt wyjścia do definicji RF w 2.3.

### Głosowanie a uśrednianie prawdopodobieństw
- **Treść:** w klasyfikacji modele można łączyć przez głosowanie większościowe albo przez uśrednienie oszacowań prawdopodobieństw klas. Uśrednianie prawdopodobieństw daje zwykle estymator o mniejszej wariancji.
- **Źródło:** [24] ESL, 8.7
- **Użycie:** w 2.2 przy opisie agregacji. W rozdz. 5 jako uzasadnienie, że nasza implementacja, tak jak `RandomForestClassifier` w scikit-learn, uśrednia prawdopodobieństwa (inaczej niż oryginalny RF Breimana [1], który głosuje).

### Agregacja nie zwiększa błędu kwadratowego
- **Treść:** dla agregatu idealnego f_ag(x) = E_P f̂*(x) (średnia po nowych zbiorach z populacji P) zachodzi E_P[Y − f̂*(x)]² ≥ E_P[Y − f_ag(x)]², a różnica równa się wariancji f̂*(x). Bagging przybliża f_ag, losując próbki z rozkładu empirycznego zamiast z P.
- **Źródło:** [24] ESL, 8.7.1, wzór 8.52
- **Użycie:** w 2.2 formalny argument, że uśrednianie redukuje błąd przez usunięcie wariancji (regresja).

### Bagging zmniejsza wariancję, nie obciążenie
- **Treść:** uśrednianie zmniejsza wariancję niestabilnych metod (np. drzew), a prawie nic nie daje metodom stabilnym. Wartość oczekiwana średniej jest taka sama jak pojedynczego modelu, więc obciążenie się nie zmienia.
- **Źródło:** [24] ESL, 8.7
- **Użycie:** uzasadnienie, dlaczego zespoły buduje się z głębokich drzew (małe obciążenie, duża wariancja).

### Bagging słabego klasyfikatora może zaszkodzić
- **Treść:** przy funkcji straty 0–1 bagging dobrego klasyfikatora go poprawia, ale bagging klasyfikatora gorszego od losowego zgadywania może go pogorszyć.
- **Źródło:** [24] ESL, 8.7.1
- **Użycie:** argument, że drzewa w lesie nie mogą być zbyt słabe. Wraca w 4.3 przy wyborze dolnych granic zakresów losowania.

### Drzewa z baggingu są skorelowane
- **Treść:** drzewa uczone na różnych próbkach bootstrapowych mają często podobną strukturę (np. ten sam podział w korzeniu), bo wybierają te same silne cechy. Korelacja ogranicza zysk z uśredniania. Przy omówieniu „wisdom of crowds” autorzy podkreślają, że zysk z głosowania wymaga niezależności członków zespołu, a drzewa z baggingu niezależne nie są.
- **Źródło:** [24] ESL, 8.7.1, rys. 8.9 i 8.11
- **Użycie:** przejście z 2.2 do 2.3: motywacja dla losowania cech w RF.

## 2.3 Las losowy

### Idea lasu losowego
- **Treść:** RF to modyfikacja baggingu, która buduje zbiór zdekorelowanych drzew i uśrednia je. Dekorelację osiąga przez losowanie podzbioru cech w każdym węźle. Autorzy podkreślają, że RF daje wyniki porównywalne z boostingiem przy bardzo małym strojeniu.
- **Źródło:** [24] ESL, 15.1
- **Użycie:** definicja RF na początku 2.3. Opinia o małej potrzebie strojenia przyda się w 1.1 i 2.5 jako punkt wyjścia do pytania, czy strojenie RF się opłaca (kontrast z zaleceniem strojenia m z 15.3).

### Algorytm lasu losowego
- **Treść:** dla b = 1, …, B: wylosuj próbkę bootstrapową, zbuduj na niej drzewo T_b, w każdym węźle losując m z p cech i wybierając najlepszy podział spośród nich, aż do osiągnięcia minimalnego rozmiaru węzła n_min. Predykcja: f̂_rf(x) = (1/B) Σ_b T_b(x) w regresji, głosowanie większościowe w klasyfikacji.
- **Źródło:** [24] ESL, 15.2, algorytm 15.1
- **Użycie:** pseudokod klasycznego RF w 2.3. W 4.1 nasz pseudokod pokażemy jako jego modyfikację (dodatkowy krok losowania hiperparametrów przed budową drzewa).

### Wariancja średniej skorelowanych drzew
- **Treść:** średnia B drzew o jednakowym rozkładzie, z wariancją σ² i parami skorelowanych współczynnikiem ρ, ma wariancję ρσ² + ((1 − ρ)/B)σ². Wraz ze wzrostem B drugi składnik znika, a pierwszy zostaje. Dalsze zmniejszanie wariancji wymaga obniżenia ρ.
- **Źródło:** [24] ESL, 15.2, wzór 15.1
- **Użycie:** najważniejszy argument teoretyczny pracy. W 2.3 jako wyjaśnienie działania RF, w 1.1 jako motywacja, w 4.1 jako uzasadnienie naszej metody (dodatkowa losowość ma obniżyć ρ).

### Typowa korelacja drzew w lesie
- **Treść:** dla drzew z lasu ρ jest zwykle małe, a σ² niewiele większe niż wariancja pojedynczego drzewa uczonego bez losowania. Najbardziej zyskują na tym silnie nieliniowe estymatory, takie jak drzewa. *(Wartość liczbową ρ podaną przez autorów potwierdzić przy lekturze, 15.2 i rys. 15.9.)*
- **Źródło:** [24] ESL, 15.2
- **Użycie:** w 2.3 rząd wielkości ρ. W rozdz. 7 punkt odniesienia dla zmierzonej korelacji drzew w klasycznym RF i w naszej metodzie.

### Domyślne wartości m i minimalnego rozmiaru węzła
- **Treść:** zalecenia autorów: klasyfikacja m = ⌊√p⌋ i n_min = 1, regresja m = ⌊p/3⌋ i n_min = 5. Najlepsze wartości zależą od problemu, więc należy je traktować jako parametry strojenia.
- **Źródło:** [24] ESL, 15.3
- **Użycie:** w 2.3 przy opisie hiperparametrów; w 2.5 jako argument, że RF wymaga strojenia. W 4.3 jako punkt odniesienia dla zakresów losowania. Uwaga: scikit-learn używa dla regresji innej wartości domyślnej (`max_features=1.0`), co trzeba odnotować w 6.2.

### Błąd out-of-bag
- **Treść:** dla każdej obserwacji można uśrednić predykcje tylko tych drzew, w których próbce bootstrapowej jej nie było. Tak liczony błąd OOB jest prawie identyczny z błędem z N-krotnej walidacji krzyżowej, a nie wymaga dodatkowego uczenia.
- **Źródło:** [24] ESL, 15.3.1
- **Użycie:** definicja OOB w 2.3. W rozdz. 6 możliwe użycie do szybkich prób w pilotażu (końcowe wyniki liczymy walidacją krzyżową, jednakowo dla wszystkich metod).

### Małe m przy wielu cechach szumowych
- **Treść:** gdy cech jest dużo, a istotnych mało, RF z małym m działa słabo, bo w wielu węzłach wśród wylosowanych cech nie ma żadnej istotnej.
- **Źródło:** [24] ESL, 15.3.4, rys. 15.7
- **Użycie:** w 2.3 przy roli `max_features`. W 4.2 jako argument za losowaniem m per drzewo (część drzew z dużym m zachowuje dostęp do istotnych cech). Hipoteza do sprawdzenia w rozdz. 7: zysk z losowania m zależy od udziału cech szumowych.

### Liczba drzew i wielkość drzew a przeuczenie
- **Treść:** zwiększanie B nie prowadzi do przeuczenia. Sam las złożony z w pełni rozrośniętych drzew może się jednak przeuczyć. Ograniczenie głębokości daje w regresji niewielki zysk, a pełne drzewa rzadko dużo kosztują, za to oszczędzają jeden parametr strojenia.
- **Źródło:** [24] ESL, 15.3.4, rys. 15.8
- **Użycie:** w 2.3 przy opisie `n_estimators` i `max_depth`. W 4.3 jako argument, żeby głębokość losować z ograniczeniem od dołu. W rozdz. 7 jako punkt odniesienia: losowanie głębokości może dać mały efekt.

### Rozkład wariancji pojedynczego drzewa
- **Treść:** Var_{Θ,Z} T(x; Θ(Z)) = Var_Z E_{Θ|Z} T(x; Θ(Z)) + E_Z Var_{Θ|Z} T(x; Θ(Z)). Pierwszy składnik wynika ze zmienności zbioru uczącego Z i uśrednianie go nie usuwa. Drugi wynika z losowości Θ przy ustalonym Z i znika przy uśrednianiu wielu drzew. Θ oznacza całą losowość drzewa (próbka bootstrapowa, losowane cechy).
- **Źródło:** [24] ESL, 15.4.1
- **Wniosek z rozkładu (nasze wyprowadzenie):** drzewa dzielą to samo Z, więc ich kowariancja równa się Var_Z E_{Θ|Z} T. Stąd ρ(x) = Var_Z E_{Θ|Z} T / Var T, czyli korelacja to udział wariancji pochodzącej z danych. Wariancja lasu przy B → ∞ wynosi ρσ² = Var_Z E_{Θ|Z} T.
- **Źródło:** [24] ESL, 15.4.1
- **Użycie:** w 2.3 teoretyczne wyjaśnienie, dlaczego dodatkowa losowość może pomagać. W 4.1 jako mechanizm naszej metody: losowanie hiperparametrów zwiększa drugi składnik. W rozdz. 7 zastrzeżenie przy interpretacji: spadek ρ sam w sobie nie oznacza poprawy, bo liczy się iloczyn ρσ² (wrażliwość uśrednionego lasu na dane) oraz obciążenie.

### Dodatkowa losowość: spadek korelacji, wzrost wariancji drzewa
- **Treść:** wariancja lasu przy dużej liczbie drzew to ρ(x)σ²(x). Każde dodatkowe źródło losowości obniża korelację ρ(x), ale jednocześnie podnosi wariancję pojedynczego drzewa σ²(x). Korelacji nie da się sprowadzić do zera, więc stopień losowości wymaga kompromisu między tymi efektami.
- **Źródło:** [19], 2.2 (za [24] 15.4.1)
- **Użycie:** w 2.3 jako zwięzłe sformułowanie kompromisu, na którym opiera się każda modyfikacja RF. W 4.1 jako ryzyko naszej metody.

### Korelacja drzew zależy od m
- **Treść:** ρ(x) to korelacja predykcji dwóch drzew lasu w punkcie x, liczona po rozkładzie zbiorów uczących Z i losowań Θ. Im mniejsze m, tym mniejsza korelacja i mniejsza wariancja lasu, ale większe obciążenie pojedynczych drzew.
- **Źródło:** [24] ESL, 15.4.1, rys. 15.9 i 15.10
- **Użycie:** w 2.3 jako ilustracja kompromisu korelacja–obciążenie. Definicja ρ(x) przyda się w 2.4 przy miarach różnorodności (odróżnienie korelacji teoretycznej od empirycznej korelacji predykcji drzew w jednym lesie).

### Obciążenie lasu równe obciążeniu drzewa
- **Treść:** obciążenie lasu jest równe obciążeniu pojedynczego losowego drzewa T(x; Θ(Z)). Zwykle jest większe niż obciążenie jednego nieprzyciętego drzewa uczonego bez losowania, bo losowanie ogranicza drzewo.
- **Źródło:** [24] ESL, 15.4.2
- **Użycie:** w 2.3 jako druga strona kompromisu. W 3 do wyjaśnienia wyniku Horna i in. [19] (płytkie drzewa zwiększają obciążenie). W 4.3 jako główne ryzyko naszej metody. W rozdz. 7 do interpretacji wyników ablacji.
