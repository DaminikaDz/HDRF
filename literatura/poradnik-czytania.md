# Poradnik: co przeczytać do inżynierki

Plik dla Mateusza. Numery w nawiasach kwadratowych, np. [19], odpowiadają pozycjom w [zrodla.md](zrodla.md), gdzie są pełne odnośniki. Teorię, która wiąże te prace w całość, opisuje [wstep-teoretyczny.md](wstep-teoretyczny.md). Najlepiej przeczytać go **przed** artykułami, bo wtedy wiadomo, czego w nich szukać.

## Jak czytać

Nie trzeba czytać wszystkiego od deski do deski. Przy każdym artykule podałem:
- **priorytet**: ★★★ obowiązkowo, ★★ warto, ★ tylko wybrane fragmenty lub w razie potrzeby,
- **co przeczytać**: które części wystarczą,
- **czego szukać**: pytania, na które po lekturze powinieneś umieć odpowiedzieć.

Dobra metoda na artykuł: najpierw abstrakt, wstęp i wnioski, potem rysunki i tabele wyników, a sekcję z metodą dopiero wtedy, gdy wiesz, po co ją czytasz. Po każdym artykule zapisz 3–5 zdań: co zrobili, na jakich danych, jaki wynik, co z tego wynika dla nas. Te notatki później zamienią się w rozdział z przeglądem literatury.

Twój zakres w pracy (implementacja metody i analiza ablacyjna) jest zaznaczony ikoną 🔧 przy pracach, które są dla niego szczególnie ważne.

## Etap 1. Fundamenty (najpierw, ok. 1 tydzień)

| # | Praca | Priorytet | Co przeczytać | Czego szukać |
|---|---|---|---|---|
| [24] | Hastie i in., *ESL* | ★★★ | rozdz. 15 (lasy losowe), 8.7 (bagging), 7.3 (bias–wariancja) | Dlaczego uśrednianie zmniejsza wariancję? Wzór ρσ² + (1−ρ)σ²/B i co z niego wynika. |
| [1] | Breiman 2001, *Random forests* 🔧 | ★★★ | sekcje 1–4 i 5 (Forest-RI), pomiń dowody | Ograniczenie błędu przez siłę *s* i korelację ρ̄. To uzasadnienie całej naszej pracy. |
| [50] | Breiman 1996, *Bagging predictors* | ★★ | sekcje 1–4 | Jak działa bagging i dlaczego pomaga niestabilnym modelom, takim jak drzewa. Poprzednik RF. |
| [51] | Friedman 2001, gradient boosting | ★ | wstęp i opis algorytmu, pomiń dowody | Czym boosting różni się od RF. Potrzebne, żeby zrozumieć, czemu losowa głębokość pomaga w boostingu, a szkodzi w RF [19]. |
| [23] | Breiman i in. 1984, *CART* | ★ | tylko to, czego nie zrozumiesz z ESL rozdz. 9.2 | Jak drzewo wybiera podział, co to Gini/MSE. |
| [3] | Biau i Scornet 2016 | ★★ | sekcje 1–2 i 4 (parametry), resztę przejrzyj | Jaką rolę pełnią `mtry`, rozmiar podpróby, rozmiar liścia. |
| [47] | Rokach 2016, przegląd lasów decyzyjnych | ★★ | całość, przeglądowo | Mapa metod budowy lasów; dobra rama dla rozdziału z przeglądem literatury. |

Po tym etapie powinieneś umieć wyjaśnić koledze, czym RF różni się od baggingu i dlaczego mniejsza korelacja drzew pomaga.

## Etap 2. Hiperparametry lasu (ok. 1 tydzień)

| # | Praca | Priorytet | Co przeczytać | Czego szukać |
|---|---|---|---|---|
| [9] | Probst, Wright, Boulesteix 2019 🔧 | ★★★ | całość (to przegląd, czyta się szybko) | Który hiperparametr na co wpływa, jakie są wartości domyślne, kiedy strojenie się opłaca. Tu jest gotowy materiał do przestrzeni losowania. |
| [10] | Probst, Boulesteix, Bischl 2019, *Tunability* | ★★ | wstęp, definicja tunability, wyniki dla RF | Które hiperparametry RF mają duży wpływ, a które prawie żaden. Przyda się do wyboru, co losować w ablacji. |
| [11] | Duroux i Scornet 2018 🔧 | ★★ | wstęp, wnioski, sekcja z eksperymentami | Głębokość i rozmiar podpróby działają podobnie (regularyzacja). Ważne przy interpretacji ablacji: efekty losowania obu mogą się dublować. |
| [12] | Mentch i Zhou 2020 | ★★ | wstęp, sekcje z intuicją i eksperymentami, pomiń dowody | Losowość działa jak regularyzacja i pomaga głównie przy dużym szumie. Hipoteza dla nas: zysk z heterogeniczności zależy od szumu w danych. |
| [13] | Bergstra i Bengio 2012 | ★★ | wstęp i rys. 1, wnioski | Dlaczego random search jest lepszy od grid search przy tym samym budżecie. Potrzebne przy metodach referencyjnych. |
| [2] | Ho 1998 | ★ | wstęp i opis metody | Skąd się wziął pomysł losowych podzbiorów cech (`max_features`). |
| [30] | Liu i Mazumder 2025 | ★★ | wstęp, wnioski, eksperymenty, pomiń dowody | Kiedy losowość zmniejsza też bias? Wniosek dla nas: w ablacji raportować osobno bias, wariancję i korelację. |
| [32] | Liewlom i in. 2026 🔧 | ★★ | wstęp, metoda wyznaczania zakresu głębokości, wyniki | Od jakiej głębokości drzewa są „wystarczająco silne”? Do ustalenia dolnej granicy losowania `max_depth`. |
| [53] | Zhou i Mentch 2023, przycinanie drzew w RF 🔧 | ★★★ | wstęp, symulacje z różnym poziomem szumu, wnioski | Kiedy płytsze drzewa pomagają lasowi, a kiedy szkodzą? Jak to pogodzić z wynikiem negatywnym [19]? Hipoteza dla nas: zysk z losowania `max_depth` zależy od szumu. |
| [54] | Segal 2004 | ★ | abstrakt, tabele wyników | Na jakich zbiorach ograniczenie rozmiaru drzew pomaga RF w regresji? |
| [55] | Lin i Jeon 2006 | ★ | wstęp i wnioski, pomiń dowody | Jak rozmiar liścia steruje kompromisem bias–wariancja? Tło dla losowania `min_samples_leaf`. |
| [56] | Mingers 1989 | ★ | wstęp, wnioski | Czy kryterium podziału zmienia dokładność, czy tylko strukturę drzewa? Argument za (albo przeciw) losowaniu `criterion`. |

## Etap 3. Prace podobne do naszej (najważniejsze dla przeglądu literatury)

To jest serce rozdziału „Stan wiedzy”. Zestawienie obejmuje wszystkie prace podobne do naszej: modyfikacje lasu (różnicowanie hiperparametrów, inne źródła losowości, ważenie i selekcja drzew) oraz zespoły po hiperparametrach spoza RF, zarówno z wcześniejszej listy, jak i z pogłębionego researchu ([deep-research-report.md](../research/deep-research-report.md)) i z bibliografii BiOPIC-forest [42]. Każda robi kawałek tego, co my, i musimy umieć powiedzieć, czym się od niej różnimy. **Kolejność: według priorytetu (★★★, potem ★★, potem ★), a w obrębie tego samego priorytetu od najbardziej podobnej do naszej.**

| # | Praca | Priorytet | Co przeczytać | Czego szukać |
|---|---|---|---|---|
| [42] | Wang i in. 2025, BiOPIC-forest (preprint) 🔧 | ★★★ | całość (krótka, ok. 20 stron), zwłaszcza sekcje 1, 3 i 4 | Najbliższa nam praca: drzewa z różnymi wartościami jednego hiperparametru w lesie. Czym się różnimy (wiele parametrów, CART, brak strojenia zakresu, regresja, ablacja)? |
| [19] | Horn i in. 2026, losowa głębokość 🔧 | ★★★ | całość, zwłaszcza sekcje 2.3, 3.3, 4 i 5 | **Wynik negatywny:** w RF losowa głębokość zwykle pogarsza błąd, bo płytkie drzewa dodają obciążenie. Jak zaprojektować nasze losowanie głębokości, żeby nie powtórzyć tego błędu? Jaki rozkład głębokości użyli? |
| [18] | Bernard i in. 2008, Forest-RK 🔧 | ★★★ | całość (krótka, 8 stron) | Jak losują K (`max_features`): per węzeł czy per drzewo? Na jakich danych i z jakim wynikiem? |
| [22] | Zhao i in. 2023, BoostForest | ★★★ | wstęp, sekcja o BoostForest i „parameter sampling”, wyniki | Jak definiują pulę parametrów i jak z niej losują. To najbliższy odpowiednik naszego pomysłu. |
| [16] | Adnan i Islam 2015, losowy rozmiar bootstrapu 🔧 | ★★★ | całość (6 stron) | Dokładny schemat losowania próbki (60–80% unikalnych + 30% duplikatów). Słabości: małe zbiory, brak testów statystycznych. |
| [26] | Gorishniy i in. 2026, TabPack 🔧 | ★★★ | wstęp, opis metody, główne wyniki | Jak definiują przestrzeń losowania hiperparametrów i jak liczą koszt względem strojenia. To prawie nasza idea, tylko dla MLP; musimy umieć powiedzieć, czym się różnimy. |
| [17] | Bader-El-Den 2014, heterogeneous RF | ★★ | wstęp, opis metody, wyniki | Las z drzewami o różnych M, dobieranych algorytmem genetycznym. Czym różni się losowanie od optymalizacji? |
| [43] | Wang i in. 2023, wymiar podprzestrzeni 🔧 | ★★ | wstęp, opis schematu doboru wymiaru, wyniki | Jak ustalają liczbę losowanych cech bez strojenia? Czy losują ją per drzewo, per węzeł, czy raz? Porównać z Forest-RK [18]. |
| [31] | Martínez-Muñoz i Suárez 2010 🔧 | ★★ | wstęp, wyniki, wnioski | Jaki rozmiar próbki jest optymalny i jak bardzo zależy od zbioru? Pomoże dobrać zakres losowania `max_samples` (jako ułamka *n*). |
| [20] | Kim i in. 2026, HRF | ★★ | wstęp, opis metody, wyniki, sekcja o szumie | Jak mierzą różnorodność strukturalną drzew? Dlaczego tracą przy wielu cechach szumowych? |
| [21] | Maudes i in. 2012, Random Feature Weights | ★★ | wstęp, opis metody, wyniki | Różnicowanie drzew na poziomie całego drzewa (wagi cech). Kandydat na metodę porównawczą. |
| [4] | Geurts i in. 2006, Extra Trees | ★★ | sekcje 1–2 i 4 (analiza bias–wariancja) | Inny rodzaj losowości (progi podziału). Na pewno metoda porównawcza, bo jest w scikit-learn. |
| [27] | Wenzel i in. 2020 | ★★ | wstęp i sekcja z ideą hyperparameter ensembles | Dlaczego zespół z różnymi hiperparametrami bywa lepszy niż zespół z jedną konfiguracją? |
| [41] | fCWRFO 2026, ważenie drzew per klasa | ★★ | wstęp, opis metody, wyniki | Inne podejście do różnicowania lasu: wagi głosów drzew zamiast różnych drzew. Czy ważenie mogłoby uzupełnić naszą metodę, gdy losowanie da słabsze drzewa? |
| [45] | Sun i in. 2024, wybór drzew wg siły i korelacji | ★★ | wstęp, opis miar, wyniki | Jak mierzą siłę i korelację pojedynczych drzew? Można przejąć te miary do naszej analizy. |
| [44] | Adnan i in. 2021, BDF | ★ | wstęp, opis metody | Jak równoważą bootstrap i podzbiory cech? Przyda się przy interakcji `max_samples` i `max_features`. |
| [25] | Adnan 2014 ⚠️ | ★ | najpierw sprawdzić, czy istnieje (patrz uwagi w [zrodla.md](zrodla.md)) | Czy to wcześniejsza wersja [16] i czym się od niej różni. |
| [29] | Gashler i in. 2008 | ★ | wstęp i wyniki | Czy łączenie drzew z różnymi kryteriami podziału pomaga? Kontekst dla losowania `criterion`. |
| [49] | Cheng i in. 2017, heterogeniczny zespół lasów | ★ | wstęp, opis metody, tabela rang | Mieszanie drzew z różnych algorytmów (RF, Rotation Forest, Extra Trees) i ważenie ich błędem OOB. Inny poziom heterogeniczności niż nasz. |
| [52] | Gaïffas i in. 2021, WildWood | ★ | wstęp, sekcja z ideą agregacji poddrzew, wyniki | Uśrednianie po wszystkich głębokościach drzewa z wagami z OOB zamiast losowania głębokości. Alternatywa dla [19] przy `max_depth`. |
| [5] | Rodríguez i in. 2006, Rotation Forest | ★ | wstęp, opis metody, diagramy kappa-error | Jak wizualizować kompromis różnorodność–dokładność. |
| [28] | Lévesque i in. 2016 | ★ | wstęp i wyniki | Dlaczego najlepsze pojedyncze konfiguracje nie muszą dawać najlepszego zespołu. |
| [48] | Caruana i in. 2004, ensemble selection | ★ | wstęp i opis algorytmu | Najstarsza wersja idei „zespół z wielu konfiguracji zamiast jednej najlepszej”. |
| [33] | Khan i in. 2020 | ★ | opis selekcji drzew i wyniki | Pomysł na rozszerzenie: odsiew słabych drzew po OOB. |
| [34] | Hassen i in. 2023, D2TS | ★ | opis metody | Jak sprawdzić, czy drzewa z różnymi hiperparametrami są funkcjonalnie różne. |

Przy czytaniu tego etapu wypełniaj tabelę porównawczą (przyda się wprost do pracy). Wpisałem to, co wiemy z opisów w [zrodla.md](zrodla.md); „?” oznacza, że trzeba to sprawdzić w pełnym tekście.

| Praca | Co jest losowane / różnicowane | Na jakim poziomie (węzeł / drzewo / model) | Klasyfikacja / regresja | Liczba zbiorów | Wynik względem RF |
|---|---|---|---|---|---|
| Horn i in. 2026 [19] | maksymalna głębokość | drzewo | oba | 100 | gorszy (ale do 40% szybszy) |
| Bernard i in. 2008, Forest-RK [18] | liczba cech K (`max_features`) | prawdopodobnie węzeł (?) | klasyfikacja | ? | co najmniej taki sam, bez strojenia |
| Adnan i Islam 2015 [16] | rozmiar próbki bootstrapowej | drzewo | klasyfikacja | 7 | lepszy |
| Adnan 2014 [25] ⚠️ | rozmiar próbki bootstrapowej | drzewo | klasyfikacja | ? | lepszy (wg raportu, niepotwierdzone) |
| Wang i in. 2025, BiOPIC [42] | jeden hiperparametr (λ drzew BDTKS), zakres dobierany bisekcją na walidacji | drzewo (grupy drzew w podprzedziałach) | klasyfikacja | 8 | lepszy od RF; jak grid search przy ok. połowie czasu |
| Bader-El-Den 2014 [17] | liczba cech M, dobierana algorytmem genetycznym | drzewo | klasyfikacja | ? | lepszy, kosztem optymalizacji |
| Wang i in. 2023 [43] | liczba cech w podprzestrzeni (schemat probabilistyczny) | ? | klasyfikacja | ? | ? |
| Adnan i in. 2021, BDF [44] | proporcja bootstrapu i podzbioru cech | ? | klasyfikacja | ? | lepszy (wg [42]) |
| Zhao i in. 2023, BoostForest [22] | parametry drzew BoostTree z puli | drzewo | oba | 35 | lepszy (także od XGBoost, LightGBM) |
| Martínez-Muñoz i Suárez 2010 [31] | rozmiar próbki *m/n*, dobierany przez OOB | cały zespół (jedna wartość) | klasyfikacja | ? | optimum zależy od zbioru, często < *n* |
| Sun i in. 2024 [45] | wybór drzew wg dokładności i korelacji | las (selekcja po zbudowaniu) | klasyfikacja | ? | lepszy (wg [42]) |
| Khan i in. 2020 [33] | wybór drzew wg OOB i różnorodności | las (selekcja po zbudowaniu) | klasyfikacja | dziesiątki | mniejszy las, podobna jakość |
| Hassen i in. 2023, D2TS [34] | wybór reprezentatywnych drzew | las (selekcja po zbudowaniu) | klasyfikacja | 19 | do 99% mniej drzew, podobna jakość |
| Kim i in. 2026, HRF [20] | wagi cech zależne od wcześniejszych drzew | drzewo | klasyfikacja | 52 | lepszy na 43 z 52; traci przy szumie |
| Maudes i in. 2012, RFW [21] | losowe wagi cech | drzewo | klasyfikacja | ? | ? |
| Gashler i in. 2008 [29] | algorytm budowy drzewa / kryterium podziału | drzewo | klasyfikacja | ? | mały zespół dorównuje dużemu RF |
| Cheng i in. 2017 [49] | algorytm budowy drzewa (RF / Rotation Forest / Extra Trees) + wagi OOB | drzewo | klasyfikacja | kilka (UCI) | najlepsza średnia ranga |
| Gaïffas i in. 2021, WildWood [52] | brak losowania; wagi poddrzew (różnych głębokości) z OOB | drzewo (agregacja poddrzew) | oba | ? | konkurencyjny z RF i XGBoost |
| Geurts i in. 2006, Extra Trees [4] | progi podziału | węzeł | oba | ? | porównywalny, szybszy |
| Rodríguez i in. 2006, Rotation Forest [5] | rotacja cech (PCA) | drzewo | klasyfikacja | ? | ? |
| fCWRFO 2026 [41] | wagi głosów drzew dla każdej klasy (optymalizowane) | agregacja (po zbudowaniu drzew) | klasyfikacja | 40 | lepszy |
| Gorishniy i in. 2026, TabPack [26] | wiele hiperparametrów MLP | model | oba | ? | brak porównania z RF; dorównuje strojonym metodom |
| Wenzel i in. 2020 [27] | hiperparametry sieci | model | klasyfikacja (obrazy) | ? | brak porównania z RF |
| Lévesque i in. 2016 [28] | hiperparametry członków zespołu (optymalizowane) | model | klasyfikacja | ? | brak porównania z RF |
| **Nasza praca** | `max_depth`, `min_samples_split`, `min_samples_leaf`, `criterion`, `max_features`, `max_samples` jednocześnie | drzewo | oba | CC18 + CTR23 | do zbadania |

## Etap 4. Różnorodność i jej pomiar (przed eksperymentami)

| # | Praca | Priorytet | Co przeczytać | Czego szukać |
|---|---|---|---|---|
| [6] | Kuncheva i Whitaker 2003 🔧 | ★★★ | sekcje z definicjami miar (pairwise i non-pairwise) | Jakie miary różnorodności wybierzemy (proponuję: disagreement, Q-statistic i korelację błędów dla klasyfikacji). Uwaga: autorzy pokazują, że związek miar z dokładnością jest słaby, co warto uczciwie zaznaczyć w pracy. |
| [8] | Wood i in. 2023 🔧 | ★★ | wstęp, sekcje 2–3 (dekompozycja), przykłady z RF | Rozkład błędu na bias, wariancję i różnorodność. Daje definicję różnorodności także dla regresji (tam to po prostu wariancja predykcji drzew wokół średniej). |
| [7] | Brown i in. 2005 | ★ | wstęp i taksonomia (sekcja 4) | Gdzie umieścić nasze podejście w klasyfikacji metod tworzenia różnorodności. |
| [46] | Banfield i in. 2005 | ★ | definicja miary i wyniki dla RF | Miara różnorodności zastosowana do lasów; alternatywa lub uzupełnienie miar z [6]. |
| [35] | Krogh i Vedelsby 1995 | ★ | tylko wyprowadzenie dekompozycji niejednoznaczności | Skąd się bierze wzór z sekcji 7 wstępu teoretycznego; cytować go stąd. |

## Etap 5. Benchmarki i protokół eksperymentów

| # | Praca | Priorytet | Co przeczytać | Czego szukać |
|---|---|---|---|---|
| [15] | Grinsztajn i in. 2022 🔧 | ★★ | sekcje 3 (kryteria wyboru zbiorów) i 4 (protokół) | Gotowe zbiory regresyjne i klasyfikacyjne oraz sposób porównywania modeli przy równym budżecie strojenia. |
| [14] | Bischl i in. 2021, OpenML suites 🔧 | ★★ | opis OpenML-CC18 | Zestaw zbiorów klasyfikacyjnych do pobrania jedną funkcją (`openml.study.get_suite(99)`). |
| [36] | Fischer i in. 2023, OpenML-CTR23 🔧 | ★★ | opis kryteriów doboru i lista zadań | Zbiory regresyjne do pobrania (`openml.study.get_suite(353)`), para dla CC18 [14]. |
| [38] | Demšar 2006 🔧 | ★★ | sekcje o teście Friedmana, Nemenyim i wykresach różnic krytycznych | Jak poprawnie porównać kilka metod na wielu zbiorach. Potrzebne przed analizą wyników. |
| [39] | Benavoli i in. 2017 | ★ | wstęp i przykład z ROPE | Alternatywa dla testów Friedmana, jeśli różnice wyjdą małe. |
| [40] | Sivaprasad i in. 2020 | ★ | wstęp i rys. z rankingami przed i po doliczeniu kosztu | Argument za doliczaniem pełnego kosztu strojenia do RF strojonego. |
| [37] | Erickson i in. 2025, TabArena | ★ | wstęp i protokół | Tylko jeśli zechcemy dodatkowy benchmark. |

## Wskazówki z pogłębionego researchu

Warto mieć je w głowie przy czytaniu (szczegóły w [deep-research-report.md](../research/deep-research-report.md)):
- Nie losować `max_depth` od 1; jednostajne {1…d} zostawić tylko jako kontrolną powtórkę [19].
- Rozdzielić efekt „mieszanki konfiguracji” od efektu „przesunięcia średniej regularyzacji”: heterogeniczny las porównać także z jednorodnym RF o podobnej średniej złożoności drzew.
- Koszt raportować na dwa sposoby: czas oraz liczba (lub łączna praca) trenowanych drzew, najlepiej jako krzywe jakość–budżet.
- Rozkłady losowania ustalić na osobnych zbiorach „deweloperskich” i nie zmieniać ich na CC18/CTR23, inaczej argument „zastępujemy strojenie” staje się kolisty.

## Minimalna ścieżka, jeśli brakuje czasu

Jeśli masz czas na 6–7 tekstów, przeczytaj w tej kolejności:
1. [wstep-teoretyczny.md](wstep-teoretyczny.md)
2. ESL rozdz. 15 [24]
3. Breiman 2001 [1]
4. Probst, Wright, Boulesteix 2019 [9]
5. Horn i in. 2026 [19]
6. Forest-RK [18] i Adnan i Islam [16] (krótkie)
7. TabPack [26], jeśli zostanie czas na siódmy

## Pytania kontrolne

Po lekturze powinieneś umieć odpowiedzieć na:
1. Dlaczego las losowy działa lepiej niż pojedyncze drzewo i co tu znaczą „siła” i „korelacja” drzew?
2. Jakie są dwa źródła losowości w klasycznym RF i który hiperparametr steruje każdym z nich?
3. Za co odpowiadają `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `criterion` i `max_samples`, i jakie mają wartości domyślne w scikit-learn?
4. Dlaczego losowa głębokość pomaga w boostingu, a szkodzi w RF (według [19])?
5. Czym różni się losowanie hiperparametru per drzewo od strojenia go dla całego lasu?
6. Jak zmierzyć różnorodność drzew w klasyfikacji, a jak w regresji?
7. Co nowego wnosi nasza praca względem [16], [18], [19], [22], [26] i [42]?
8. Dlaczego sama większa różnorodność nie gwarantuje lepszego lasu (według [8], [19] i [30])?
