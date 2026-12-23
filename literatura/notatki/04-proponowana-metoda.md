# Rozdział 4. Proponowana metoda

## 4.1 Idea i formalny opis algorytmu

### Zapis lasu przez wektor losowości Θ
- **Treść:** las zapisuje się jako f̂_rf(x) = (1/B) Σ_b T(x; Θ_b), gdzie Θ_b opisuje całą losowość b-tego drzewa (próbka bootstrapowa, losowane podzbiory cech), a Θ_b są niezależne i mają jednakowy rozkład.
- **Źródło:** [24] ESL, 15.2
- **Użycie:** formalny zapis naszej metody: Θ_b rozszerzamy o wektor hiperparametrów λ_b losowany niezależnie z rozkładu P_λ, czyli Θ_b = (próbka, cechy, λ_b). Dzięki temu nasza metoda mieści się w tym samym schemacie co RF.

### Założenie jednakowego rozkładu drzew
- **Treść:** wzór ρσ² + ((1 − ρ)/B)σ² dotyczy drzew o jednakowym rozkładzie (te same σ² i ρ dla każdej pary).
- **Źródło:** [24] ESL, 15.2, wzór 15.1
- **Użycie:** w 4.1 trzeba zaznaczyć, że założenie nadal zachodzi: λ_b są losowane z tego samego rozkładu dla każdego drzewa, więc drzewa mają jednakowy rozkład brzegowy. Zmieniają się tylko wartości σ² i ρ, które obejmują teraz także losowość hiperparametrów.

## 4.3 Przestrzenie i rozkłady losowania

Ta sekcja to synteza projektowa, a nie notatki z jednego źródła: zbiera w jednym miejscu to, co literatura mówi o każdym losowanym hiperparametrze, możliwe rozkłady i naszą roboczą rekomendację. Uzupełniamy ją po każdej przeczytanej pozycji. Oznaczenia: n to liczba obserwacji treningowych, p to liczba cech, K to `max_features` jako liczba cech.

### Zasady wspólne dla wszystkich hiperparametrów

- **Reguły zależne od danych, ustalone z góry.** Rozkład może zależeć od n, p i prostej diagnostyki zbioru, ale tylko przez stałą regułę, ustaloną raz na zbiorach deweloperskich (rozłącznych z CC18 i CTR23) i stosowaną wszędzie tak samo. Ręczny dobór pod zbiór to ukryte strojenie (lekcja z [57]: progi dobrane na zbiorach testowych).
- **Wąsko zamiast szeroko.** Trzy prace pokazują, że rozkład na całym dopuszczalnym zakresie szkodzi: losowanie głębokości od 1 [19], szerokie odchylenia K [57], losowanie z całego zakresu w BiOPIC [42].
- **Pilnujemy końca, który osłabia drzewo.** Słabe drzewa wnoszą bias, którego uśrednianie nie usuwa ([24] 15.4.2, [19] 3.3), a ich błędy często mają ten sam kierunek i się sumują. Ryzykowne końce: mała głębokość, duże `min_samples_leaf` i `min_samples_split`, małe K, mała `max_samples`.
- **Kontrole w ablacji.** Dla każdego hiperparametru: (1) RF z wartością domyślną, (2) RF z wartością ze środka naszego rozkładu (oddziela heterogeniczność od przesunięcia średniej), (3) wariant „naiwny” z szerokim rozkładem, odtwarzający literaturę.
- **Hiperparametry rozmiaru drzewa się dublują.** `max_depth`, `min_samples_leaf`, `min_samples_split` i `max_samples` sterują w praktyce tym samym, czyli wielkością drzewa ([11]). Losowane niezależnie mogą dać drzewo osłabione kilka razy naraz (płytkie i z dużymi liśćmi). Do rozważenia: jedna wspólna, losowana „złożoność” albo pilnowanie, żeby dolne końce nie spotykały się w jednym drzewie.

### `max_depth`

**Co wiemy:**
- Bias lasu to bias pojedynczego drzewa, a płytkie drzewa mają duży bias ([24] 15.4.2; [19] rys. 4: na danych z n = 500 bias² ok. 55 przy d = 2, ok. 4,5 przy d = 6, ok. 0,1 przy d = 12).
- Pełne drzewa rzadko dużo kosztują; ograniczenie głębokości daje najwyżej niewielki zysk w regresji ([24] 15.3.4). Płytsze drzewa mogą pomagać przy niskim stosunku sygnału do szumu ([53], do potwierdzenia po lekturze).
- Wszystkie głębokości ≥ D_full (głębokość pełnego drzewa na danej próbce) dają to samo drzewo co `max_depth=None`.
- Pełne drzewo na n obserwacjach ma głębokość co najmniej log₂(n / `min_samples_leaf`) (drzewo zrównoważone); drzewa CART są niezrównoważone, więc w praktyce zwykle głębsze.
- Ograniczenie głębokości tnie drzewo równo na wszystkich gałęziach, więc najbardziej skraca gałęzie w obszarach ze złożonym sygnałem i dużą liczbą danych. `min_samples_leaf` zatrzymuje wzrost lokalnie, według ilości danych (zob. [11], [55]).

**Opcje rozkładu:**

| Opcja | Opis | Uwagi |
|---|---|---|
| G1 | jednostajny na {d_min, …, d_max}, d_min = ⌈c_low · log₂ n⌉, d_max = ⌈c_high · log₂ n⌉ albo brak górnej granicy | najprostsza; stałe c_low, c_high do kalibracji |
| G2 | mieszanka: z prawdopodobieństwem π pełne drzewo (`None`), w przeciwnym razie jednostajny na {d_min, …, D̂_full − 1} | π to wprost udział „klasycznych” drzew RF; łatwa interpretacja |
| G3 | względna głębokość r ~ Beta(a, 1) na [r_min, 1], głębokość = ⌈r · D̂_full⌉ | porównywalna między zbiorami; D̂_full z jednego pilotażowego pełnego drzewa |
| G4 | „cienki ogon w dół”: głębokość = D̂_full − G, G ~ geometryczny, obcięta od dołu na d_min | większość drzew głęboka, płytkie coraz rzadsze |
| G5 | kontrola: jednostajny na {1, …, d_upper}, jak w [19] | tylko w ablacji |

Uwaga do wariantu „brak górnej granicy i rozkład o cienkim ogonie”: ogon w górę od d_min kładzie większość masy przy d_min, czyli na najpłytszych dopuszczalnych drzewach, a pełnych drzew jest mało (P(d ≥ D_full) jest małe). Dla RF masa powinna leżeć przy pełnych drzewach, więc ogon ma iść w dół (G4) albo pełne drzewa dostają osobną masę (G2).

**Robocza rekomendacja:** G2 jako wariant główny (π i c_low z kalibracji), G1 jako wariant prosty, G5 jako kontrola. Do rozważenia: rozmiar drzewa sterowany głównie przez `min_samples_leaf`, a `max_depth` tylko w ablacji.

**Do ustalenia na zbiorach deweloperskich:** c_low, czyli od jakiej głębokości (jako ułamka log₂ n) RF z ustaloną głębokością osiąga błąd bliski RF z pełnymi drzewami (bierzemy ostrożny kwantyl po zbiorach); π; czy D̂_full szacować pilotażowym drzewem, czy wzorem.

### `max_features`

**Co wiemy:**
- Domyślnie K₀ = √p w klasyfikacji; w regresji scikit-learn używa wszystkich cech (1,0), a ESL zaleca p/3 ([24] 15.3).
- `max_features` to zwykle najważniejszy hiperparametr RF ([9], [10]; [19] 2.3).
- Żadna z wartości 1, √p, log₂(p) + 1 nie jest zawsze najlepsza [18]; √p jest bliskie optimum na większości zbiorów, ale zawodzi przy dużym udziale słabo dyskryminujących cech, np. Madelon: K* = 261 z 500, błąd 17,7% wobec 30,5% przy √p [57].
- Małe K przy wielu cechach szumowych daje słabe drzewa ([24] 15.3.4; Segal za [19]). Przy szumie w zmiennej celu małe K działa jak regularyzacja i pomaga ([12], do potwierdzenia po lekturze).
- Szerokie rozkłady K (odchylenie M/2 … M/20) były gorsze niż wąskie wokół √p [57].
- Losujemy K per drzewo, więc jedno małe K psuje całe drzewo; przy losowaniu per węzeł [18] słabe węzły rozkładają się po wszystkich drzewach. Dolna granica jest u nas ważniejsza niż w Forest-RK.

**Formalizacja dolnej granicy (reguła pokrycia):** jeśli r z p cech jest informacyjnych, a w węźle losujemy K cech bez zwracania, to prawdopodobieństwo, że nie wylosujemy żadnej informacyjnej, wynosi C(p − r, K) / C(p, K) ≈ (1 − r/p)^K. Żądając, by było ≤ δ:

  K_min(r, δ) = ⌈ln δ / ln(1 − r/p)⌉ ≈ (p / r) · ln(1/δ).

Przykład (Madelon, p = 500, ok. 20 cech istotnych): przy K = √p ≈ 22 węzeł bez żadnej istotnej cechy zdarza się w ok. 41% przypadków (0,96²²); dla δ = 0,1 reguła daje K_min ≈ 57. Dla typowego zbioru z dużym udziałem cech istotnych (np. p = 20, r = 10) K_min ≈ 4, czyli mniej niż √p, więc reguła niczego nie zmienia. Ograniczenie: to przybliżenie dla górnych węzłów (istotność cech w głębszych węzłach jest warunkowa).

**Szacowanie liczby cech informacyjnych r̂:**

| Opcja | Metoda | Zalety / wady |
|---|---|---|
| E1 | jednowymiarowa informacja wzajemna (`mutual_info_classif` / `mutual_info_regression`) z progiem | tania, działa dla klasyfikacji i regresji; nie widzi cech istotnych tylko w interakcjach |
| E2 | E1, ale próg z „cech-cieni” (losowo permutowane kopie cech, jak w Boruta): cecha jest informacyjna, jeśli bije np. 95. percentyl wyników cieni | bez arbitralnego progu, porównywalne między zbiorami; nadal jednowymiarowe |
| E3 | ważność cech z małego pilotażowego RF (np. 50 drzew, wartości domyślne) porównana z cechami-cieniami | widzi interakcje; kosztuje jeden mały las (wliczamy do budżetu) |

Diagnostykę liczymy tylko na części treningowej (w każdej iteracji walidacji osobno), żeby nie było przecieku informacji.

**Opcje rozkładu K (per drzewo):**

| Opcja | Opis | Uwagi |
|---|---|---|
| F1 | bez diagnostyki: log K ~ U[log(K₀/a), log(K₀·b)], obcięte do [1, p] (np. a = 2, b = 4) | najprostsza; skala logarytmiczna, bo wartości domyślne (√p, log₂ p) leżą na tej skali; asymetria w górę, bo górny koniec jest bezpieczniejszy |
| F2 | przełącznik jak w [57]: jeśli udział słabych cech s > α, rozkład szeroki (np. log-jednostajny na [K₀, p]), w przeciwnym razie wąski wokół K₀ | prosta, ale dwa progi (α i definicja słabej cechy) |
| F3 | reguła pokrycia: dolna granica K_low = max(K₀/a, K_min(r̂, δ)), górna p, rozkład log-jednostajny albo skupiony przy max(K₀, K_min) | jeden zrozumiały parametr δ; płynna zamiast przełącznika |
| F4 | mieszanka: z prawdopodobieństwem π K = K₀, w przeciwnym razie F1 albo F3 | większość drzew „klasycznych”, reszta jako ubezpieczenie |
| F5 | kontrola: jednostajny na {1, …, p} per drzewo (odpowiednik Forest-RK z artykułu, ale per drzewo) | tylko w ablacji |

Napięcie do zachowania: reguła pokrycia przesuwa K w górę (cechy szumowe), a szum w zmiennej celu przemawia za mniejszym K [12]. Dlatego rozkład nie powinien się zawężać do samej wartości K_min: część masy zostaje przy mniejszych K (do K₀/a), o ile nie spada poniżej K_min.

**Robocza rekomendacja:** F3 z estymatorem E2 (tani) jako wariant główny, z porównaniem E2 vs E3 w ablacji; F1 jako wariant bez diagnostyki; F5 jako kontrola. Środek rozkładu: K₀ = √p dla klasyfikacji; dla regresji do decyzji (p/3 jak w ESL czy 1,0 jak w scikit-learn).

**Do ustalenia na zbiorach deweloperskich:** δ, a, b, próg dla cech-cieni, K₀ dla regresji.

### `max_samples` (rozmiar próbki drzewa)

**Co wiemy:**
- W klasycznym RF próbka bootstrapowa ma rozmiar n i zawiera średnio 63,2% unikalnych obserwacji ([24] 15.3.1; [16]).
- Optymalny rozmiar próbki zależy od zbioru i często jest mniejszy niż n ([31] według [16], do potwierdzenia po lekturze). Rozmiar podpróby działa regularyzująco, podobnie jak głębokość ([11], do potwierdzenia).
- Subagging (podpróbka bez zwracania) daje dokładność zbliżoną do baggingu przy mniejszym koszcie ([58], za [19]).
- Losowanie udziału unikalnych z 60–80% [16] zwiększyło pokrycie między drzewami i zmniejszyło ich różnorodność (wyższe AIK); poprawa, jeśli jest, wynika z silniejszych drzew. Dowody słabe (7 małych zbiorów, jeden przebieg walidacji).
- Przy małym p losowanie cech mało różnicuje drzewa, więc różnorodność z próbki może być wtedy ważniejsza [16].

**Parametryzacja:** losujemy udział unikalnych obserwacji u ∈ (0, 1] i bierzemy podpróbkę u·n obserwacji bez zwracania. Dwa drzewa dzielą średnio ok. u² obserwacji (klasyczny RF: ok. 0,40). Odpowiednik bootstrapu o rozmiarze s·n: u = 1 − e⁻ˢ. Dla kosztu: uczenie drzewa jest w przybliżeniu proporcjonalne do u·n·log(u·n), więc mniejsze u przyspiesza. W implementacji losujemy indeksy sami; `RandomForestClassifier` w scikit-learn nie obsługuje `max_samples` bez zwracania. Błąd OOB nadal jest dostępny (obserwacje spoza podpróbki).

**Opcje rozkładu:**

| Opcja | Opis | Uwagi |
|---|---|---|
| S1 | u jednostajny na [u_min, u_max], np. [0,4; 0,8] | najprostsza; zakres do ustalenia po [31] |
| S2 | mieszanka: z prawdopodobieństwem π u = 0,632 (jak klasyczny RF), w przeciwnym razie S1 | większość drzew „klasycznych” |
| S3 | zakres zależny od p: przy małym p szerszy i niżej położony (więcej różnorodności z próbki) | hipoteza z [16]; reguła ustalona z góry |
| S4 | kontrola: schemat [16] (u z 60–80% + 30% duplikatów) | tylko w ablacji |
| S5 | kontrola: bootstrap z losowym rozmiarem s·n zamiast podpróbki | ablacja „ze zwracaniem vs bez” |

**Powiązanie z głębokością:** pełne drzewo na u·n obserwacjach jest płytsze, więc dolną granicę głębokości (c · log₂) liczymy od u·n, a nie od n.

**Robocza rekomendacja:** S1 albo S2 jako wariant główny, z u ≤ 0,632 w większości rozkładu; S4 i S5 jako kontrole. Zakres po lekturze [31] i [11] oraz kalibracji na zbiorach deweloperskich.

**Do ustalenia na zbiorach deweloperskich:** u_min (od jakiego u las wyraźnie słabnie), u_max, π.

### Decyzje do podjęcia (z zespołem i promotorem)

1. Czy wielkością drzewa sterujemy w wariancie głównym przez `max_depth` (G2), przez `min_samples_leaf`, czy przez oba, z pilnowaniem dolnych końców?
2. Estymator liczby cech informacyjnych: E2 (tani, jednowymiarowy) czy E3 (pilotażowy las, widzi interakcje, kosztuje)?
3. K₀ dla regresji: p/3 czy 1,0?
4. Które zbiory są „deweloperskie” do kalibracji stałych (rozłączne z CC18 i CTR23)?
5. Próbka drzewa: podpróbka bez zwracania z losowym u (proponowane) czy bootstrap z losowym rozmiarem?
