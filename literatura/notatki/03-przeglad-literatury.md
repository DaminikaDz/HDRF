# Rozdział 3. Przegląd literatury

Notatka każdej pracy: metryczka metody (te same pola co w tabeli porównawczej w 3.5), wpisy w formacie Treść / Źródło / Użycie i sekcja „Nasze wnioski”. „?” oznacza, że trzeba to sprawdzić w pełnym tekście.

## 3.1 Różnicowanie hiperparametrów drzew w lesie

### [19] Horn i in. 2026: Random Depth Forest

**Metryczka:** co losowane: `max_depth` | rozkład: jednostajny na {1, …, d_upper}, d_upper strojony | poziom: drzewo | zadania: klasyfikacja i regresja | zbiory: 4 + 50 syntetycznych (generator Friedmana), 50 regresyjnych i 50 klasyfikacyjnych z OpenML | wynik względem RF: istotnie gorszy we wszystkich eksperymentach (mediana: MSE ok. 17–20% wyższe, błąd klasyfikacji ok. 1 p.p. wyższy); strojenie krótsze o ok. 3–12% (mediany odczytane z rys. 6–8)

Przeczytane: całość.

#### Losowa głębokość jako zamiennik `max_depth`
- **Treść:** głębokość każdego drzewa jest losowana jednostajnie z {1, …, d_upper}. Parametr d_upper zastępuje d_max i, tak jak d_max, jest strojony, więc liczba strojonych parametrów się nie zmienia. Metodę zastosowano do lasu (Random Depth Forest, RDF) i do boostingu MART (Random Depth Boosting, RDB).
- **Źródło:** [19], sekcja 1; sekcja 3 (rozkład)
- **Użycie:** w 3.1 opis metody. W 4.2 kontrast: my losujemy wiele hiperparametrów naraz, z dolną granicą głębokości, i nie stroimy parametrów rozkładu na zbiorach testowych.

#### Motywacja autorów
- **Treść:** dwa argumenty za losową głębokością: krótszy czas uczenia (drzewa są średnio płytsze) i mniejsza korelacja drzew o różnej wielkości. Dla RF autorzy wskazują dodatkowo, że losowa głębokość ma odpowiadać na problem opisany przez Segala [54]: przeuczenie RF względem rozmiaru drzew przy wielu cechach szumowych.
- **Źródło:** [19], sekcja 1; 2.3; 3
- **Użycie:** w 3.1. Argument o dekorelacji to ten sam, na którym opiera się nasza metoda, więc wynik [19] jest bezpośrednim testem naszej hipotezy dla jednego hiperparametru.

#### Projekt porównania: jakość i czas jednocześnie
- **Treść:** metody oceniane są według dwóch kryteriów naraz. Eksperyment 1: fronty Pareto (MSE vs czas uczenia) z wielokryterialnego strojenia. Eksperyment 2: realistyczne strojenie random search, porównanie czasu całego strojenia i błędu końcowego modelu. W obu eksperymentach strojona jest zarówno metoda z losową głębokością, jak i bazowa.
- **Źródło:** [19], sekcja 1 (szczegóły w 4.1–4.2)
- **Użycie:** w 6.3 jako uzasadnienie oceny jakości i kosztu jednocześnie (u nas w postaci krzywej jakość–budżet, zob. „Nasze wnioski”). W 3.1 jako różnica względem nas: [19] porównuje strojone z strojonym, my porównujemy metodę bez strojenia z RF strojonym przy równym budżecie.

#### Wynik ogólny
- **Treść:** RDF przegrywa z RF w jakości predykcji; strojenie RDF jest średnio ok. 15% szybsze. RDB jest średnio ok. 40% szybszy od MART i często nieco lepszy.
- **Źródło:** [19], sekcja 1 (szczegóły w sekcji 4)
- **Użycie:** w 3.1 i w tabeli w 3.5. W 1.1 jako przykład, że naiwne różnicowanie hiperparametru drzew w RF może szkodzić.

#### Przeuczenie RF przy cechach szumowych (za Segalem)
- **Treść:** RF przeucza się względem rozmiaru drzew, czego nie ujawniały popularne zbiory benchmarkowe. Przy wielu cechach szumowych w pełni rozrośnięte drzewo bez regularyzacji złożoności wybiera cechy szumowe do podziałów, zwłaszcza gdy wybiera tylko spośród losowego podzbioru cech.
- **Źródło:** [19], 2.3, za Segal 2004 [54]
- **Użycie:** w 2.3 razem z [24] 15.3.4 (rola małego m przy cechach szumowych). W 6.1 jako argument, żeby w zbiorach były dane z wieloma nieistotnymi cechami. W rozdz. 7 do interpretacji wyników dla `max_features` i `max_depth`.

#### Najważniejsze hiperparametry RF według autorów
- **Treść:** RF ma dwa główne hiperparametry: liczbę drzew M (ustawia się możliwie dużą) i mtry. Wynik jest bardziej wrażliwy na mtry niż na M, więc mtry warto stroić. Domyślnie mtry = p/3 w regresji i √p w klasyfikacji. Według autorów d_max ma w RF stosunkowo mały wpływ.
- **Źródło:** [19], 2.3
- **Użycie:** w 2.5 jako drugie źródło (obok [24] 15.3) zalecenia, by stroić mtry.

#### Bagging a boosting: wariancja kontra obciążenie
- **Treść:** bagging (i RF) uśrednia wiele głębokich drzew o dużej wariancji i zmniejsza tę wariancję; proces nasyca się wraz z liczbą drzew. Boosting w każdej iteracji zmniejsza obciążenie, ucząc się na błędach poprzednich drzew; przy zbyt wielu iteracjach zaczyna się przeuczać. Dlatego w boostingu głębokość drzew jest kluczowym parametrem, a w RF wystarczają głębokie drzewa.
- **Źródło:** [19], 2.3
- **Użycie:** w 3.1 jako podstawa do wyjaśnienia, dlaczego losowa głębokość pomaga w boostingu, a szkodzi w RF. Ewentualnie jedno zdanie w 2.2 przy rozróżnieniu zespołów równoległych i sekwencyjnych.

#### Eksperyment ilustracyjny: zachowanie MART i RF
- **Treść:** dane jednowymiarowe, 500 obserwacji, sygnał z dwoma „garbami” plus szum. MART przeucza się wraz ze wzrostem liczby drzew, d_max i learning rate; błąd testowy ma kształt litery U. W RF błąd treningowy i testowy nasycają się wraz z liczbą drzew; płytkie drzewa (d_max = 2, 6) dają widoczny bias, a lekkie przeuczenie pojawia się dopiero przy d_max 12 i 16, niezależnie od liczby drzew.
- **Źródło:** [19], 2.3, rys. 1–3 (panele a, c)
- **Użycie:** w 3.1 jako ilustracja różnicy między boostingiem a RF.

#### Bias i wariancja RF w zależności od głębokości (rys. 4)
- **Treść:** bias i wariancję oszacowano na 100 niezależnie wygenerowanych zbiorach (100 modeli, średnia predykcji jako E f̂(x)). Wartości dla RF przy 50 / 100 drzewach:

  | d_max | bias² RF | wariancja RF | bias² RDF (d_upper = d_max) | wariancja RDF |
  |---|---|---|---|---|
  | 2 | 54,35 / 55,1 | 15,01 / 12,63 | 144,2 / 144,93 | 20,94 / 17,5 |
  | 6 | 4,34 / 4,58 | 4,14 / 3,91 | 27,24 / 27,96 | 6,09 / 5,57 |
  | 12 | 0,1 / 0,08 | 7,79 / 7,77 | 7,88 / 7,74 | 5,2 / 4,39 |
  | 16 | 0,09 / 0,08 | 8,64 / 8,46 | 3,92 / 4,2 | 5,27 / 4,68 |

  Autorzy: w RF bias jest duży przy płytkich drzewach i maleje z głębokością; wariancja najpierw maleje, potem rośnie; liczba drzew ma mały wpływ na wariancję. Losowa głębokość stale obniża wariancję, ale znacznie podnosi bias (omówienie w 3.3).
- **Źródło:** [19], 2.3 i 3.3, rys. 4
- **Użycie:** w 3.1 jako główny dowód mechanizmu porażki RDF. Metodę pomiaru (wiele zbiorów syntetycznych, osobno bias i wariancja) przejmujemy do ablacji w 6 i 7.

#### RF potrzebuje głębokich drzew
- **Treść:** RF wymaga, by pojedyncze drzewa były głębokie, a nawet w pewnym stopniu przeuczone, bo inaczej nie uchwycą struktury sygnału. Boosting nie wymaga tego od pojedynczych drzew i ograniczenie ich złożoności może mu pomagać.
- **Źródło:** [19], 2.3 (ostatni akapit)
- **Użycie:** w 3.1 jako zapowiedź wyniku RDF. W 4.3 jako uzasadnienie dolnej granicy głębokości.

#### Szacowana oszczędność czasu
- **Treść:** przy założeniu pełnych drzew binarnych (ok. 2^d − 1 podziałów) oczekiwany stosunek liczby podziałów RDF do RF wynosi ok. (2/d_upper)·(1 − (1/2)^d_upper), czyli 75%, 58% i 47% dla d_upper = 2, 3, 4. Autorzy zaznaczają, że prognoza jest zbyt optymistyczna, bo drzewa często nie osiągają maksymalnej głębokości z braku obserwacji w węzłach, co bardziej skraca drzewa deterministyczne.
- **Źródło:** [19], 3.1, wzór (1)
- **Użycie:** w 3.1 krótko. W 6.3 jako argument, że koszt trzeba mierzyć (czas, liczba podziałów), a nie szacować ze wzoru.

#### Dekorelacja jako uzasadnienie
- **Treść:** losowa głębokość dodaje kolejne źródło losowości, które powinno dekorelować drzewa i zmniejszać wariancję zespołu; to ten sam argument, który motywował Extra Trees.
- **Źródło:** [19], 3.2
- **Użycie:** w 3.1. To ten sam argument co nasz, więc w 3.5 podkreślamy, że [19] go nie weryfikuje (zob. niżej).

#### Brak pomiaru korelacji drzew
- **Treść:** autorzy przyznają, że nie znają ram teoretycznych do analizy wpływu losowej głębokości na parę (ρ(x), σ²(x)), i opierają się na eksperymentach i heurystykach. Korelacji drzew nie mierzą.
- **Źródło:** [19], 3.3 (pierwszy akapit)
- **Użycie:** w 3.5 jako luka: my mierzymy korelację i różnorodność drzew wprost.

#### Heurystyczne wyjaśnienie: boosting kontra RF
- **Treść:** w boostingu każde drzewo dopasowuje się do reszt poprzednich, więc drzewa płytkie (struktura globalna) i głębokie (interakcje) uzupełniają się i kompensują błędy. W RF drzewa się uśrednia; zbyt płytkie drzewa mają duży bias, którego agregacja nie usuwa, a już kilka takich drzew może pogorszyć średnią.
- **Źródło:** [19], 3.3 (s. 15–16); powtórzone w sekcji 5
- **Użycie:** w 3.1 jako wyjaśnienie wyniku. W 4.3 jako ogólna zasada przy ustalaniu granic rozkładów.

#### Inne modyfikacje RF wymienione przez autorów
- **Treść:** subagging (podpróbki bez zwracania zamiast bootstrapu) jest tańszy od baggingu przy zbliżonej dokładności (Bühlmann i Yu [58]). Mingers [56] pokazał w symulacjach, że drzewa budowane bez miary nieczystości działają podobnie jak CART; ten wątek rozwinęli Geurts i in. w Extra Trees [4], traktowanych jako skrajny przypadek RF.
- **Źródło:** [19], 2.2
- **Użycie:** subagging w 4.3 przy decyzji, czy `max_samples` losujemy z bootstrapem, czy bez zwracania ([58]). Mingers w 3.2 i przy losowaniu `criterion`.

#### Dane syntetyczne
- **Treść:** generator Friedmana (2001): p cech niezależnych N(0, 1), cel to suma 10 funkcji gaussowskich zależnych od podzbiorów cech, z losowymi współczynnikami, plus szum. Część cech (p_noise) nie wpływa na cel. Liczba cech szumowych nie jest podana ani zmieniana.
- **Źródło:** [19], sekcja 4 (początek)
- **Użycie:** w 6.1 jako kandydat na generator danych syntetycznych; u nas ze sterowaną liczbą cech szumowych i poziomem szumu w y.

#### Eksperyment 1: fronty Pareto
- **Treść:** 4 zbiory syntetyczne (n = 10 000, 10 cech, test na 5000 obserwacji). Strojenie wielokryterialne (MSE i czas uczenia) algorytmem NSGA-II (10 pokoleń po 80 konfiguracji). Dla RF i Extra Trees strojone: liczba drzew 1–500, ułamek próbki i ułamek cech w [0, 1], d_max lub d_upper w {0, …, 20}. Na wszystkich 4 zbiorach front RDF leży na prawo od frontu RF: RDF nie osiąga najlepszego MSE RF przy żadnym czasie. Tak samo dla Extra Trees. Dla boostingu fronty są porównywalne.
- **Źródło:** [19], 4.1, rys. 5
- **Użycie:** w 3.1 jako wynik. Ważne: strojenie d_upper do 20 nie ratuje RDF, bo rozkład nadal zawiera płytkie drzewa.

#### Eksperyment 2: realistyczne strojenie
- **Treść:** 50 zbiorów syntetycznych (n = 10 000). Random search: 50 konfiguracji (te same przestrzenie co w 4.1), każda oceniana 5-krotnym podpróbkowaniem w proporcji 2:1; najlepsza uczona na całych danych treningowych i oceniana na zewnętrznym zbiorze testowym (5000 obserwacji). Mierzony czas całego strojenia (50 × 5 + 1 = 251 dopasowanych lasów). Wynik dla RF: na żadnym zbiorze RDF nie jest lepszy; mediana MSE gorsza o ok. 17%, czas krótszy o ok. 12% (Extra Trees: ok. 21% i 8%). Różnice istotne w teście Wilcoxona dla par z poprawką Holma.
- **Źródło:** [19], 4.2, rys. 6, tab. 1 (mediany odczytane z wykresu)
- **Użycie:** w 3.1 jako wynik. W 6.2 protokół strojenia jako wzór dla naszego RF strojonego, a liczba dopasowań jako punkt wyjścia do definicji równego budżetu.

#### Eksperymenty na danych rzeczywistych
- **Treść:** 50 zbiorów regresyjnych i 50 klasyfikacyjnych z OpenML, wybranych „arbitralnie”: tylko cechy liczbowe, 1000–1 000 000 obserwacji. Podział 2:1 na trening i test, protokół jak w 4.2. Regresja: RDF ma MSE gorsze (mediana ok. 20%, na kilku zbiorach ponad 100%), strojenie krótsze o ok. 10%. Klasyfikacja (różnica bezwzględna błędu): RDF gorszy o ok. 1 p.p. (mediana, najgorzej ok. 13 p.p.), strojenie krótsze tylko o ok. 3%. Dodatkowo AUC na 10 zbiorach binarnych w materiałach dodatkowych, z tym samym wnioskiem.
- **Źródło:** [19], 4.3–4.4, rys. 7–8, tab. 2–5 (mediany odczytane z wykresów)
- **Użycie:** w 3.1 jako wynik i w tabeli 3.5.

#### Wnioski i kierunki autorów
- **Treść:** w boostingu losowa głębokość zmniejsza wariancję i poprawia wyniki; w RF spadek wariancji przesłania wzrost biasu, metoda nie jest konkurencyjna, a sens samej oszczędności czasu jest wątpliwy. Kierunki dalszych badań: elastyczna dolna granica głębokości i rozkłady z większą masą na wiarygodnych głębokościach (np. według przypuszczeń o rzędzie interakcji w danych).
- **Źródło:** [19], sekcja 5
- **Użycie:** w 3.1 i 3.5: nasza praca sprawdza kierunek wskazany przez autorów jako otwarty (dolna granica, inne rozkłady) i rozszerza go na wiele hiperparametrów.

#### Słabości metodyczne (nasza ocena)
- **Treść:** (1) w tabeli 2 te same dane występują kilkukrotnie (california housing w trzech wersjach: ID 537, 44025, 44977; wine quality obok red wine i white wine; rodziny bank, puma, house), co narusza założenie niezależności zbiorów w teście Wilcoxona; (2) tabela 5 (klasyfikacja) jest liczba w liczbę identyczna z tabelą 3 (regresja), więc istotności dla klasyfikacji nie da się zweryfikować; podpis rys. 8 jest skopiowany z rys. 7; (3) korelacja drzew nie jest mierzona; (4) liczba cech szumowych nie jest kontrolowana, choć to była motywacja RDF; (5) nie ma wariantu bez strojenia.
- **Źródło:** [19], tab. 2, 3, 5, rys. 7–8; sekcje 3.3 i 4
- **Użycie:** w 3.5 przy opisie luki (ostrożnie: „autorzy raportują” przy wynikach klasyfikacji). W 6.1 jako argument za kuratorowanymi zestawami OpenML-CC18 i CTR23.

#### Nasze wnioski
- **Dolna granica głębokości.** Losowanie od 1 daje drzewa o głębokości 1–2, które dla większości zbiorów są zbyt obciążone. My ustalamy dolną granicę (albo losujemy z rozkładu z małą masą na płytkich drzewach). Jednostajne {1, …, d} zostaje tylko jako wariant kontrolny w ablacji, który odtwarza [19].
- **Rozkład skrojony pod boosting.** Schemat „dolna granica 1, strojona górna” pasuje do boostingu, gdzie płytkie drzewa są w porządku, a złożoność ogranicza się od góry. RF potrzebuje odwrotnie: odciąć płytkie drzewa, a górę zostawić swobodną. Autorzy sami proponują w zakończeniu elastyczną dolną granicę i inne rozkłady ([19], sekcja 5).
- **Liczba drzew nie kompensuje biasu.** Na rys. 4 bias przy żadnej głębokości nie zależy od liczby drzew (różnice 50 vs 100 drzew to szum), zgodnie z [24] 15.4.2. Zdanie autorów ze strony 7, że duża liczba drzew kompensuje wpływ d_max, jest prawdziwe tylko wtedy, gdy drzewa są już wystarczająco głębokie.
- **„Wystarczająca głębokość” zależy od danych.** Na tych danych bias staje się pomijalny dopiero przy d = 12, ale to zbiór z 500 obserwacjami (log₂500 ≈ 9), więc d = 12 to prawie pełne drzewo. Dolnej granicy nie ustalamy jako stałej liczby: uzależniamy ją od n (np. ułamek log₂n) albo sterujemy wielkością drzewa przez `min_samples_leaf`.
- **Dlaczego kilka płytkich drzew wystarcza, żeby zaszkodzić.** Przy d_upper = 16 ok. 30% drzew ma głębokość 1–5. Ich błędy mają ten sam kierunek (spłaszczają garby), więc się sumują, zamiast znosić. Szacunek: średnia biasów drzew po 16 głębokościach daje bias² rzędu 4, zgodnie z rys. 4 (3,92 / 4,2).
- **Las heterogeniczny może potrzebować więcej drzew.** Wariancja RDF spada przy przejściu z 50 do 100 drzew o 10–16%, a RF prawie wcale. Zgodnie z ρσ² + (1−ρ)σ²/B przy niższym ρ i wyższym σ² składnik zależny od B jest większy. W eksperymentach sprawdzić krzywą błędu od liczby drzew, żeby nie porównywać nienasyconego lasu heterogenicznego z nasyconym RF.
- **Hipoteza: z dolną granicą losowanie głębokości może pomóc.** Przy d = 16 (100 drzew) bias² + wariancja wynosi 8,54 dla RF i 8,88 dla RDF: RDF ma wariancję mniejszą o ok. 45% i przegrywa tylko przez bias płytkich drzew. Zastrzeżenie: część spadku wariancji może wynikać z tego, że płytkie drzewa mają małą wariancję same z siebie, a nie z dekorelacji. Dlatego w ablacji las heterogeniczny porównujemy też z jednorodnym RF o podobnej średniej złożoności drzew.
- **Inne pytanie o koszt.** [19] porównuje RDF strojony z RF strojonym, a losowa głębokość ma tylko przyspieszyć każde dopasowanie. U nas losowanie ma *zastąpić* strojenie, więc porównujemy jeden las bez strojenia z RF strojonym przy porównywalnym budżecie. Sposób wizualizacji opisuje punkt „Główna wizualizacja kosztu” niżej.
- **Dwa rodzaje „szumu”.** Trzeba rozróżnić nieistotne cechy (problem Segala [54] i [24] 15.3.4: małe m szkodzi) i szum w zmiennej celu, czyli niski stosunek sygnału do szumu (Mentch i Zhou [12]: małe m pomaga jako regularyzacja). W eksperymentach warto mieć oba typy danych, najlepiej syntetyczne ze sterowanym poziomem każdego z nich.
- **Hipoteza dla `max_features`.** Las z różnymi m może być odporniejszy na cechy szumowe niż RF z jednym, małym m, bo część drzew ma duże m i dostęp do istotnych cech.
- **Pomysł na rozszerzenie:** heurystyka zakresu losowania `max_features` na podstawie diagnostyki udziału cech szumowych. Musi być ustalona z góry (na zbiorach deweloperskich), inaczej staje się ukrytym strojeniem.
- **Główna wizualizacja kosztu: krzywa jakość–budżet.** Od [19] przejmujemy ideę oceny jakości i kosztu jednocześnie, ale nie ich front Pareto (ten zakłada idealny dobór parametrów i liczy czas jednego treningu). Oś X: łączny koszt (strojenie + trening końcowy; czas albo liczba wytrenowanych drzew). Oś Y: błąd testowy. RF strojony to krzywa dla random search z rosnącą liczbą konfiguracji (np. 1, 5, 10, 20, 50); nasz las to punkt (albo krótka krzywa po liczbie drzew), bez kosztu strojenia; RF domyślny to punkt. Z wykresu odczytujemy, od jakiego budżetu (i czy w ogóle) strojony RF wygrywa z naszą metodą. Front Pareto w sensie [19] (całe rodziny wariantów) najwyżej opcjonalnie w ablacji.
- **Oszczędność czasu ma sens tylko przy porównywalnej jakości.** Wzór z 3.1 tego nie uwzględnia; dopiero fronty Pareto i strojenie w sekcji 4 patrzą na oba kryteria naraz. U nas też: koszt raportujemy zawsze razem z jakością. Dolna granica głębokości zmniejszy oszczędność czasu, którą RDF ma za darmo.
- **Korelacja nie wynika ze spadku wariancji.** Wariancja lasu to ρσ²; jej spadek w RDF może wynikać ze spadku σ² (płytkie drzewa mają małą wariancję), a nie ρ. Płytkie drzewa mogą być nawet bardziej skorelowane, bo stabilnie wybierają te same górne podziały. Mierzenie ρ i σ² osobno rozstrzyga to, czego [19] nie rozstrzyga.
- **Zasada słabych drzew dotyczy wszystkich hiperparametrów.** Ryzykowny jest koniec przedziału, który osłabia drzewo: mała głębokość, duże `min_samples_leaf` i `min_samples_split`, małe `max_features` (podnosi bias, [24] 15.4.2), mała `max_samples`. `criterion` jest neutralny. Granice rozkładów ustalamy ostrożnie właśnie po tej stronie.
- **Propozycja punktów odniesienia dla metody bez strojenia (do decyzji z promotorem):** (1) RF domyślny z scikit-learn: praktyczny punkt odniesienia; (2) RF z wartościami ze środka naszych rozkładów: kontrola w ablacji, oddziela efekt heterogeniczności od przesunięcia średniej złożoności; (3) RF strojony przy równym budżecie: główny rywal. RF z d_max = górna granica (jak w [19]) jest mniej przydatny.
- **Rozkłady zależne od danych tylko przez stałą regułę.** Jeśli dobieramy rozkłady ręcznie pod każdy zbiór, jest to ukryte strojenie. Reguły (np. dolna granica głębokości jako ułamek log₂n, `max_features` wokół √p) ustalamy raz na zbiorach deweloperskich i stosujemy wszędzie tak samo; RF ze środka rozkładu używa tej samej reguły.
- **Inne rozkłady niż jednostajny:** np. log-jednostajny dla `min_samples_leaf`, rozkład przesunięty ku głębokim drzewom dla głębokości, beta dla ułamka `max_features`. Zgodne z propozycją autorów z sekcji 5. Wybór rozkładu też sprawdzamy w ablacji (szeroki vs wąski).
- **Pomysł na wizualizację: mapa heksów drzew.** Jedno drzewo to jeden heks. Położenie z mapy samoorganizującej się (SOM) uczonej na wektorach predykcji drzew (np. OOB), więc sąsiednie heksy to drzewa podobne. Kolory: wartość hiperparametru, błąd drzewa, średnia reszta ze znakiem (czy błędy kilku drzew mają ten sam kierunek), korelacja z resztą lasu. Zastosowanie diagnostyczne: np. czy wysoki bias lasu pochodzi od kilku płytkich drzew, co sugeruje podniesienie dolnej granicy. Bias pojedynczego drzewa da się policzyć tylko na danych syntetycznych. W pracy obok mapy prostsze wykresy (np. błąd drzewa od głębokości) i diagramy kappa–błąd z [5].
- **Cechy szumowe nie zostały przetestowane.** Autorzy motywują RDF problemem Segala, ale w generatorze nie podają ani nie zmieniają liczby cech szumowych. U nas: generator ze sterowaną liczbą cech szumowych (i osobno poziomem szumu w y).
- **Strojenie górnej granicy nie naprawia dolnej.** W 4.1 strojono d_upper aż do 20, a RDF i tak nie osiągał najlepszego MSE RF. To najmocniejszy argument za dolną granicą w naszych rozkładach.
- **Zysk czasu zależy od zadania.** W klasyfikacji strojenie było krótsze tylko o ok. 3%, w regresji o ok. 10%. Prawdopodobnie drzewa klasyfikacyjne szybciej osiągają czyste liście i rzadko dochodzą do maksymalnej głębokości. Koszt mierzymy osobno dla klasyfikacji i regresji.
- **Statystyka.** [19] używa testu Wilcoxona dla par (dwie metody naraz) z poprawką Holma. U nas jest kilka metod na wielu zbiorach, więc potrzebny jest test Friedmana z testem post hoc ([38]); Wilcoxona można użyć do pojedynczych porównań par w ablacji.
- **Zbiory danych.** Duplikaty w zbiorach [19] pokazują wartość kuratorowanych zestawów (CC18, CTR23). W pracy warto to wprost napisać jako przewagę naszego protokołu.

### [18] Bernard, Heutte, Adam 2008: Forest-RK

**Metryczka:** co losowane: K (`max_features`) | rozkład: w artykule K z [1, M] (rozkład niepodany); w rozprawie N(√M, ⌈M/50⌉), a gdy ≥ 80% cech ma zysk informacyjny < 0,1, jednostajny na {1, …, M} | poziom: węzeł | zadania: klasyfikacja | zbiory: artykuł 10 (8 UCI + Twonorm, Ringnorm), rozprawa 20 | wynik względem RF: w artykule przeważnie brak istotnej różnicy względem domyślnych K, a gdy różnica jest istotna, częściej wygrywa RF; w rozprawie błąd bliski najlepszemu K na wszystkich 20 zbiorach, wyraźnie lepszy od √M na zbiorach z dominacją słabych cech

Teksty: artykuł z HAL (hal-00436367), całość; rozprawa doktorska Bernarda (2009, HAL tel-00598441), fragmenty rozdz. 2 i 3.4–3.5 (zrzuty). Rozprawa to pozycja [57] w [zrodla.md](../zrodla.md).

#### Arbitralność wyboru K
- **Treść:** w literaturze używa się trzech wartości K: 1, √M i log₂(M) + 1, bez uzasadnienia teoretycznego. Żadna nie jest najlepsza zawsze: w eksperymentach najlepsze było K = 1 dla 3 zbiorów, √M dla 4 i log₂(M) + 1 dla 3. Najlepsze K zależy od właściwości zbioru.
- **Źródło:** [18], sekcja 2; 3.3
- **Użycie:** w 1.1 i 2.5 jako argument, że wspólne wartości hiperparametrów RF są w dużej mierze arbitralne i zależą od danych.

#### Zapis lasu przez wektory losowe
- **Treść:** las to zbiór drzew h(x, Θ_k), gdzie Θ_k to niezależne wektory losowe o jednakowym rozkładzie; każde drzewo powstaje z własnego wektora losowych parametrów.
- **Źródło:** [18], sekcja 1 (za Breimanem [1])
- **Użycie:** w 4.1 obok [24] 15.2 przy zapisie naszej metody (Θ_b obejmuje wylosowane hiperparametry).

#### Metoda Forest-RK (artykuł)
- **Treść:** jak klasyczny RF (Forest-RI): próbka bootstrapowa, drzewa rozrastane do końca bez przycinania. Różnica: K nie jest stałe, tylko losowane z [1, M] w każdym węźle i używane wyłącznie do tego podziału. Rozkładu losowania artykuł nie podaje. Cel: zwiększyć różnorodność drzew i uniknąć wyboru K.
- **Źródło:** [18], sekcja 3 (początek)
- **Użycie:** w 3.1 opis metody. Kontrast z nami: Forest-RK losuje K per węzeł, my `max_features` per drzewo.

#### Protokół i test McNemara (artykuł)
- **Treść:** 10 zbiorów klasyfikacyjnych (tylko cechy liczbowe, bez braków danych), 10 losowych podziałów 2:1. Na każdym podziale 3 lasy Forest-RI (K = 1, √M, log₂(M) + 1) i 50 lasów Forest-RK, po 100 drzew. Każdą parę porównano testem McNemara na zbiorze testowym, co daje 500 wyników w każdej komórce tabeli. Test McNemara bierze pod uwagę tylko obserwacje, na których klasyfikatory się różnią: (|n01 − n10| − 1)² / (n01 + n10) porównywane z χ²(1) = 3,84.
- **Źródło:** [18], 3–3.2, alg. 1, wzór (1)
- **Użycie:** w 3.1. W 6.4 jako przykład testu dla pary klasyfikatorów, z zastrzeżeniem o niezależności (zob. wnioski).

#### Wyniki (artykuł)
- **Treść:** w większości porównań brak istotnej różnicy. Sumy (RK lepszy / brak różnicy / RI lepszy): względem K = 1: 627/3034/839, względem √M: 20/4074/406, względem log₂(M) + 1: 74/4134/292. Wyjątki: Letter z K = 1 (RK lepszy w 425 z 500) i Ringnorm z K = 1 (RI lepszy w 497 z 500). Gdy różnica jest istotna, częściej wygrywa Forest-RI: w 19 z 30 par zbiór–K, Forest-RK w 9. Autorzy wnioskują, że Forest-RK jest co najmniej tak dokładny jak RF z domyślnym K, bez potrzeby jego wyboru.
- **Źródło:** [18], 3.3, tab. 2; sekcja 4
- **Użycie:** w 3.1 i w tabeli 3.5.

#### Forest-RK kierowany jakością cech (rozprawa)
- **Treść:** dla każdego drzewa liczony jest zysk informacyjny każdej cechy na próbce bootstrapowej. Jeśli więcej niż α·M cech (α = 0,8) ma zysk < 0,1, K w każdym węźle losowane jest jednostajnie z {1, …, M}; w przeciwnym razie z rozkładu normalnego o średniej √M i odchyleniu ⌈M/50⌉ (wartości < 1 zamieniane na 1). Próg α: wyniki identyczne dla α z przedziału 0,70–1. Odchylenie wybrane empirycznie spośród ⌈M/2⌉, ⌈M/4⌉, ⌈M/10⌉, ⌈M/20⌉, ⌈M/50⌉: szersze rozkłady zbyt często dawały K bliskie 1 lub M, co szkodziło.
- **Źródło:** [57], 3.4, alg. 6–7
- **Użycie:** w 3.1. W 4.3 jako precedens reguły zależnej od danych dla `max_features` i jako kolejny dowód, że zbyt szerokie rozkłady szkodzą.

#### Kiedy √M zawodzi: słabe cechy (rozprawa)
- **Treść:** √M jest bliskie optimum na większości zbiorów, ale na niektórych daje wyniki istotnie gorsze od najlepszego K. Są to zbiory z dużym udziałem słabo dyskryminujących cech: udział cech z zyskiem informacyjnym < 0,1 wynosi 100% dla Madelon i Musk i ok. 99% dla DigReject, a dla pozostałych zbiorów poniżej 70%.
- **Źródło:** [57], 3.4–3.5 (rys. 3.8 w rozprawie)
- **Użycie:** w 2.3 obok [24] 15.3.4 i Segala [54] (małe K przy wielu słabych cechach). W 6.1 jako argument za zbiorami z wieloma nieistotnymi cechami (sprawdzić, czy Madelon jest w CC18).

#### Wyniki (rozprawa)
- **Treść:** 20 zbiorów, 50 podziałów 2:1. Porównanie z Forest-RI z √M i z K*, czyli najlepszym K znalezionym we wcześniejszych eksperymentach na tych samych zbiorach. Błąd Forest-RK jest bliski błędowi Forest-RI/K* na wszystkich zbiorach, np. Madelon: K* (261) 17,73%, √M (22) 30,50%, Forest-RK 18,34%; DigReject: 7,12% / 7,58% / 7,16%. Test McNemara względem K*: przeważnie brak różnicy, czasem lepszy K* (MNIST w 10 z 50, Spambase w 9 z 50), Forest-RK prawie nigdy. Względem √M: Forest-RK istotnie lepszy na Madelon (50 z 50) i DigReject (26 z 50).
- **Źródło:** [57], 3.4.2, tab. 3.7–3.8
- **Użycie:** w 3.1 i w tabeli 3.5.

#### Kierunki dalszych badań autora (rozprawa)
- **Treść:** (1) zbadać na wszystkich zbiorach, jak K wpływa na siłę i korelację drzew; Breiman zrobił to na jednym zbiorze i tylko przypuszczał, że większe K zwiększa głównie korelację, a siłę mniej; (2) wariant Forest-RK, w którym K losowane jest raz na drzewo (stałe w obrębie drzewa, różne między drzewami), żeby zbadać wpływ losowości na błąd lasu.
- **Źródło:** [57], koniec rozdz. 3 (perspektywy)
- **Użycie:** w 3.5 i 1.1: nasza praca realizuje oba kierunki (losowanie `max_features` per drzewo oraz pomiar siły i korelacji). To drugi, po [19], autor wskazujący nasz kierunek jako otwarty.

#### Nasze wnioski
- **Per węzeł jest bezpieczniejsze niż per drzewo.** Przy losowaniu w węźle każde drzewo ma mieszankę słabych i silnych podziałów, więc siła drzew wyrównuje się; przy losowaniu per drzewo jedno złe losowanie daje całe słabe drzewo, którego biasu las nie naprawi (lekcja z [19]). W zamian per drzewo daje większą różnorodność między drzewami (las jest mieszanką lasów z różnymi K), czyli to, na czym opiera się nasz argument o „ubezpieczeniu”. Autor sam proponuje sprawdzenie wariantu per drzewo.
- **Granice `max_features` są groźne w różny sposób.** Małe K daje słabe drzewa przy wielu cechach szumowych: to szkoda typu [19], nienaprawialna przez uśrednianie. Duże K daje drzewa silne, ale skorelowane, więc traci się tylko różnorodność, a to szkoda łagodniejsza. Dolny koniec jest więc groźniejszy, a stopień zagrożenia zależy od udziału słabych cech. Dlatego reguła zależna od danych ma sens właśnie dla `max_features`.
- **Wersja z rozprawy to w praktyce RF z K ≈ √M.** Dla M < 50 odchylenie wynosi 1, więc na 17 z 20 zbiorów K waha się tylko o kilka wartości wokół √M, a zgodność z RF jest oczekiwana (autor sam to zauważa). Cały zysk pochodzi z reguły przełączającej na 3 zbiorach z dominacją słabych cech. To bardziej reguła doboru K zależna od danych niż heterogeniczność. U nas trzeba te efekty rozdzielić: porównanie z RF ze środka rozkładu (tej samej reguły) już to robi.
- **Trzecia praca z lekcją „szeroki rozkład szkodzi”.** Szersze odchylenia (M/2 … M/20) dawały gorsze wyniki, tak jak losowanie głębokości od 1 w [19] i losowanie z całego zakresu w BiOPIC [42].
- **Ukryte strojenie.** Próg 0,1, α i odchylenie dobrano na tych samych 20 zbiorach, na których metodę oceniano. K* to wyrocznia wybrana na tych samych danych, co faworyzuje RF, ale reguły Forest-RK też są dopasowane do zbiorów testowych. U nas reguły ustalamy na zbiorach deweloperskich.
- **„Brak istotnej różnicy” to nie „równie dobry”.** Test McNemara na jednym zbiorze testowym ma małą moc. 500 testów w komórce opiera się tylko na 10 zbiorach testowych (50 lasów Forest-RK na tym samym podziale), więc nie są to niezależne dowody. Przykład z rozprawy: Isolet, gdzie Forest-RK ma błąd 6,87%, a RF z √M 5,85%, a mimo to 49 z 50 testów nie wykazuje różnicy. W pracy używamy porównań na wielu zbiorach ([38]) i raportujemy wielkość efektu, nie tylko istotność.
- **Pomysł: rozkład `max_features` zależny od udziału cech szumowych.** Rozprawa to bezpośredni precedens. Możliwe ulepszenia: (1) jednowymiarowy zysk informacyjny nie widzi cech istotnych tylko w interakcjach (np. Madelon), więc lepsza może być informacja wzajemna albo ważność permutacyjna z szybkiego, pilotażowego RF; (2) próg 0,1 jest bezwzględny, a maksymalna entropia zależy od liczby klas (log₂ c), więc lepszy jest próg względny; (3) dla regresji potrzebny odpowiednik (np. informacja wzajemna); (4) zamiast przełącznika ciągłe przesuwanie rozkładu (np. środek rośnie z udziałem słabych cech). Regułę ustalamy z góry, na zbiorach deweloperskich.
- **Implementacja.** Publicznego kodu Forest-RK nie znaleźliśmy. Losowanie per drzewo w scikit-learn jest proste: osobne `DecisionTreeClassifier` z własnym `max_features` na własnej próbce, tak jak planujemy. Losowanie per węzeł wymaga własnego splittera (Cython) albo drzewa od zera, więc wariant per węzeł w ablacji tylko, jeśli starczy czasu.

### [16] Adnan i Islam 2015: losowy rozmiar próbki bootstrapowej

**Metryczka:** co losowane: udział unikalnych obserwacji w próbce (i przez to jej rozmiar) | rozkład: udział unikalnych z przedziału 60–80% + 30% duplikatów, łącznie 0,78n–1,04n | poziom: drzewo | zadania: klasyfikacja | zbiory: 7 małych zbiorów UCI (≤ 9 cech, 24–768 obserwacji) | wynik względem RF: średnia dokładność 79,97% wobec 77,33%, ale jeden przebieg 10-krotnej walidacji, bez testu statystycznego, różnice często mniejsze niż jedna obserwacja

Tekst: ESANN 2015 (strona wydawcy). Przeczytane: całość.

#### Motywacja: mało cech, mało różnorodności
- **Treść:** przy małej liczbie cech losowanie podzbioru cech słabo różnicuje drzewa; np. przy p = 8 i K = int(log₂ p) + 1 = 4 istnieją tylko dwa całkowicie rozłączne podzbiory. Rozmiar próbki równy n w baggingu jest arbitralny; według [31] próbki z 60% albo 80% unikalnych obserwacji mogą dawać lepszy las, a optymalny rozmiar zależy od zbioru.
- **Źródło:** [16], sekcja 1
- **Użycie:** w 3.1. Hipoteza do rozdz. 7: zysk z losowania rozmiaru próbki może zależeć od p (większy przy małym p).

#### Metoda: losowy udział unikalnych obserwacji
- **Treść:** dla każdego drzewa losowany jest udział unikalnych obserwacji u z przedziału 60–80% (rozkład niepodany wprost). Wybiera się u·n różnych obserwacji, a następnie ponownie losuje 30% z nich jako duplikaty. Łączny rozmiar próbki wynosi 0,78n–1,04n (tab. 1 dla n = 1000: 780, 910, 1040). Przedział 60–80% uzasadniony odwołaniem do [31]; liczba 30% bez uzasadnienia.
- **Źródło:** [16], sekcja 2, tab. 1
- **Użycie:** w 3.1 opis metody. W 4.3 jako kontrast dla naszej parametryzacji (zob. wnioski).

#### Protokół
- **Treść:** 7 zbiorów UCI z co najwyżej 9 cechami: Balance Scale (625 obs.), Liver Disorders (345), Glass (214), Hayes-Roth (160), Iris (150), Lenses (24), PIMA (768). 100 nieprzycinanych drzew, głosowanie większościowe, K = int(log₂ p) + 1. Jeden przebieg 10-krotnej walidacji krzyżowej, bez testów statystycznych. Porównanie z RF o udziale unikalnych 63,2% (klasyczny), 60% i 80%.
- **Źródło:** [16], sekcja 3, tab. 2
- **Użycie:** w 3.1 i w tabeli 3.5.

#### Wyniki
- **Treść:** średnia dokładność lasu: 63,2% RF 77,33%, 60% RF 77,81%, 80% RF 76,88%, proponowana metoda 79,97%; proponowana najlepsza na wszystkich zbiorach (Iris: remis 96,0%). Średnia dokładność pojedynczych drzew (AIA): 67,01 / 66,73 / 68,01 / 67,58. Średnia zgodność drzew, kappa (AIK, wyższa = mniej różnorodne): 0,4745 / 0,4720 / 0,5093 / 0,4934. Autorzy: metoda poprawia wynik dzięki lepszej równowadze między dokładnością a różnorodnością drzew.
- **Źródło:** [16], sekcja 3, tab. 3–5
- **Użycie:** w 3.1 i w tabeli 3.5. AIA i AIK jako przykład pomiaru siły i różnorodności drzew (obok [6]).

#### Nasze wnioski
- **Metoda zmniejsza różnorodność, zamiast ją zwiększać.** Średni udział unikalnych obserwacji wynosi 70%, więcej niż 63,2% w klasycznym RF. Dwa drzewa dzielą średnio ok. u² obserwacji: 40% w klasycznym RF i ok. 49% w tej metodzie. Własne tabele autorów to potwierdzają: wyższe AIK (mniej różnorodne drzewa) i wyższe AIA (silniejsze drzewa). Jeśli poprawa jest prawdziwa, pochodzi z silniejszych drzew, a nie z deklarowanej różnorodności.
- **Wynik jest niepewny.** Liver Disorders: różnica 0,07 p.p. przy 345 obserwacjach, czyli mniej niż ¼ obserwacji, mimo słabszych i mniej różnorodnych drzew. Lenses ma 24 obserwacje (jedna to ok. 4,2 p.p.), a sam podnosi średnią różnicę o ok. 0,7 p.p. Jeden przebieg walidacji, brak powtórzeń i testów. Średnie AIA i AIK nie przekładają się wprost na dokładność lasu (zgodnie z [6]).
- **Brak kontroli ze środka rozkładu.** Nie ma RF ze stałym udziałem 70%, więc nie da się oddzielić efektu losowania od przesunięcia średniej (ten sam problem co w [19]).
- **Arbitralny schemat.** Przedział 60–80% to w praktyce losowanie między dwiema wartościami dobrymi według [31], a 30% duplikatów nie ma uzasadnienia. To bardziej nowa procedura próbkowania niż różnicowanie istniejącego hiperparametru.
- **Nasza parametryzacja: udział unikalnych obserwacji u, próbka bez zwracania.** W bootstrapie o rozmiarze s·n udział unikalnych wynosi u = 1 − e⁻ˢ, więc jeden parametr ustala i rozmiar, i liczbę powtórzeń. Dla CART duplikaty działają jak wagi, a o pokryciu między drzewami (≈ u²) i sile drzew decyduje u. Losujemy więc u i bierzemy podpróbkę bez zwracania (subagging, zbliżona dokładność wg [58]). Osobny parametr liczby duplikatów nie jest potrzebny; najwyżej ablacja „ze zwracaniem vs bez”.
- **Kierunek: u ≤ 0,632.** Większą różnorodność daje mniejsze u (mniejsze pokrycie), kosztem siły drzew; dolną granicę wyznacza zasada słabych drzew. Mniejsze u skraca też uczenie.
- **Hipoteza: losowanie u pomaga głównie przy małym p**, gdy losowanie cech mało różnicuje drzewa. Do sprawdzenia w analizie zależnej od cech zbioru.

### [31] Martínez-Muñoz i Suárez 2010: optymalny rozmiar próbki w baggingu

**Metryczka:** co różnicowane: rozmiar próbki m/n (ze zwracaniem i bez), jedna wartość dla całego zespołu, dobierana błędem OOB | poziom: zespół | model: bagging drzew CART (bez losowania cech) | zadania: klasyfikacja | zbiory: 30 (25 UCI + 5 syntetycznych) | wynik względem baggingu: ? (do omówienia po lekturze)

Tekst: wersja autorska z repozytorium UAM (hdl 10486/664127). Przeczytane: —

#### Nasze wnioski
- 

## 3.2 Inne źródła losowości drzew

## 3.3 Ważenie, selekcja i mieszanie drzew

## 3.4 Zespoły z wielu konfiguracji poza RF

## 3.5 Zestawienie i luka badawcza

### Tabela porównawcza

| Praca | Co jest losowane / różnicowane | Rozkład / dobór | Poziom | Zadania | Zbiory | Strojenie metody | Korelacja drzew mierzona | Wynik względem RF |
|---|---|---|---|---|---|---|---|---|
| Horn i in. 2026 [19] | `max_depth` | jednostajny {1, …, d_upper} | drzewo | klasyfikacja, regresja | 54 syntetyczne + 100 OpenML | tak (d_upper i reszta parametrów) | nie | istotnie gorszy; strojenie szybsze o ok. 3–12% |
| Bernard i in. 2008, Forest-RK [18] | K (`max_features`) | artykuł: z [1, M], rozkład niepodany; rozprawa: N(√M, ⌈M/50⌉) albo jednostajny przy dominacji słabych cech | węzeł | klasyfikacja | 10 (artykuł), 20 (rozprawa) | nie (ale reguły dobrane na zbiorach testowych) | nie | artykuł: zwykle bez istotnej różnicy, przy różnicy częściej wygrywa RF; rozprawa: bliski najlepszemu K, lepszy od √M przy słabych cechach |
| Adnan i Islam 2015 [16] | udział unikalnych obserwacji w próbce (60–80%) + 30% duplikatów | przedział z [31], rozkład niepodany | drzewo | klasyfikacja | 7 małych UCI | nie | nie (AIA i AIK jako przybliżenia siły i różnorodności) | średnio lepszy, ale bez testów, jeden przebieg walidacji |
| **Nasza praca** | `max_depth`, `min_samples_split`, `min_samples_leaf`, `criterion`, `max_features`, `max_samples` | reguły zależne od n i p, z dolnymi granicami | drzewo | klasyfikacja, regresja | CC18 + CTR23 + syntetyczne | nie (porównanie z RF strojonym) | tak | do zbadania |
