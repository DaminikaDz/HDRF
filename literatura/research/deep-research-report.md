# Przegląd literatury: heterogeniczność hiperparametrów drzew w lesie losowym

## Executive summary

Przedmiotem pracy jest modyfikacja klasycznego Random Forest, w której **każde drzewo otrzymuje własną konfigurację hiperparametrów** \(\theta_b\), losowaną z zadanych rozkładów. Rozważane są przede wszystkim `max_depth`, `min_samples_split`, `min_samples_leaf`, `criterion`, `max_features` oraz `max_samples`; metoda ma być porównana z RF domyślnym i RF strojonym przy porównywalnym budżecie obliczeniowym, dla klasyfikacji i regresji, z analizą ablacyjną jakości, kosztu i różnorodności. fileciteturn0file0

**Najważniejszy wynik przeglądu:** w przeszukanym przeze mnie korpusie literatury, obejmującym publikacje dostępne do **18 października 2026 r.**, **nie znalazłem recenzowanej pracy, która wykonywałaby dokładnie proponowany eksperyment: jednoczesne losowanie wielu standardowych hiperparametrów CART osobno dla każdego drzewa klasycznego Random Forest, z pełną ablacją parametrów oraz porównaniem z RF strojonym przy wyrównanym budżecie obliczeniowym na szerokiej puli zadań klasyfikacyjnych i regresyjnych**. To oznacza, że pierwotnie sformułowana luka badawcza zasadniczo się broni, ale trzeba ją zawęzić: **samo „różnicowanie hiperparametrów między drzewami” nie jest nowe**. Istnieją bowiem bardzo bliskie precedensy dla pojedynczych parametrów: losowa głębokość drzewa, losowy rozmiar próbki bootstrapowej i różne wartości `mtry`/`max_features`. citeturn17search0turn21search2turn21search0turn21search11

Najbliższą metodologicznie publikacją jest praca Horna i in. z 2026 r. o **Random Depth Forest**: dla każdego drzewa RF losowana jest głębokość \(d\sim U\{1,\ldots,d_{\text{upper}}\}\). Jest to niezwykle ważny dla pracy wynik **negatywny**: dodatkowa losowość rzeczywiście zmniejsza wariancję i korelację, ale płytkie drzewa wprowadzają na tyle duży bias, że klasyczny RF wygrywa predykcyjnie; pozostaje głównie oszczędność czasu. Oznacza to, że hipoteza pracy nie może brzmieć „więcej losowości powinno pomóc”, lecz raczej: **dobrze dobrana heterogeniczność może poprawić kompromis między siłą, korelacją i kosztem, natomiast rozkład zawierający zbyt wiele słabych drzew może pogorszyć las**. citeturn17search0

Drugą bardzo ważną linią są prace Adnana. Oprócz znanej z pliku publikacji ESANN 2015 znalazłem **wcześniejszą wersję IEEE IRI z 2014 r.**, *Improving the random forest algorithm by randomly varying the size of the bootstrap samples*, DOI **10.1109/IRI.2014.7051904**. Jest to istotne dla rozdziału „Related Work”: losowanie rozmiaru próbki między drzewami było proponowane co najmniej w 2014 r., a późniejsza praca ESANN z Islamem rozwija tę samą linię. citeturn21search4turn21search0

Trzecim bezpośrednim precedensem jest *Self-adaptive heterogeneous random forest* Bader-El-Dena: heterogeniczność oznacza tam drzewa z różnymi wartościami \(M\), czyli liczbą cech rozważanych przy podziale, a konfiguracja lasu jest adaptowana algorytmem genetycznym. Metoda jest więc bliska ideowo, lecz różni się od Waszej zarówno zakresem heterogeniczności — jeden parametr zamiast wielu — jak i kosztem, ponieważ heterogeniczność jest **optymalizowana**, a nie uzyskiwana przez prostą próbkę z rozkładu. citeturn21search2

*Forest-RK* Bernarda, Heutte i Adama to kolejny ważny precedens: standardowe \(K\)/`mtry` przestaje być stałą i samo podlega randomizacji. Dostępne opisy algorytmu wskazują jednak, że \(K\) wiąże się z losowaniem liczby zmiennych rozważanych **przy podziale**, a więc poziom randomizacji nie jest identyczny z Waszym „wylosuj jeden `max_features` dla drzewa i trzymaj go przez całe drzewo”. citeturn21search11turn2search5

Bardzo mocnym konceptualnym potwierdzeniem idei „**zamiast znaleźć jedną najlepszą konfigurację hiperparametrów, uśredniaj modele z wielu konfiguracji**” są prace spoza RF. *Hyperparameter Ensembles* Wenzela i in. pokazuje korzyść łączenia różnorodności parametrów modelu i hiperparametrów, a najnowszy *TabPack* z ICML 2026 losuje różne hiperparametry dla członków zespołu modeli tabelarycznych i uzyskuje wyniki porównywalne z intensywnie strojonymi metodami przy znacznie mniejszym obciążeniu związanym ze strojeniem. TabPack jest szczególnie istotny jako **niezależne, bardzo aktualne uzasadnienie dokładnie tej filozofii**, choć jego modele bazowe są MLP, a nie CART. citeturn19search3turn19search0

Jednocześnie współczesna teoria każe odejść od uproszczonego postulatu „maksymalizuj diversity”. Wood i in. wykazują, że diversity jest elementem kompromisu bias–variance–diversity, Mentch i Zhou interpretują randomizację RF jako formę regularyzacji, a Liu i Mazumder pokazują, że randomizacja w RF może zmniejszać **zarówno wariancję, jak i bias** — zależnie od struktury sygnału i `mtry`. W związku z tym analiza pracy powinna obejmować osobno jakość pojedynczych drzew, korelację/disagreement, błąd całego zespołu oraz własności danych, a nie tylko „średnią różnorodność”. citeturn18search0turn18search5turn18search1

Najważniejsza rekomendacja eksperymentalna wynika z pracy Horna: **nie losować `max_depth` jednostajnie od 1**, przynajmniej nie jako głównej konfiguracji. Taki rozkład systematycznie produkuje słabe, wysokobiasowe drzewa. Bezpieczniejszy projekt to rozkłady ograniczone do obszaru rozsądnych konfiguracji, silnie asymetryczne lub hierarchiczne, oraz osobna ablacja pokazująca, co dzieje się po dopuszczeniu bardzo płytkich drzew. citeturn17search0

W wyszukiwaniu polskojęzycznym nie znalazłem publikacji metodologicznej proponującej tę samą konstrukcję. Wyniki w polskich indeksach dotyczyły przede wszystkim **zastosowań** Random Forest, a nie heterogeniczności hiperparametrów między drzewami; nie zostały więc włączone do korpusu głównego. citeturn16search1turn16search4

## Zakres projektu, założenia i metodyka wyszukiwania

Punktem wyjścia był dostarczony opis projektu. Interpretuję proponowany algorytm jako las

\[
\hat f(x)=\operatorname{Aggregate}_{b=1}^{B}
T\!\left(x;D_b,\theta_b,\xi_b\right),
\]

gdzie \(D_b\) jest próbką bootstrapową, \(\xi_b\) obejmuje standardową losowość RF przy doborze cech, a

\[
\theta_b \sim P_\Theta
\]

jest **konfiguracją hiperparametrów wylosowaną osobno dla drzewa**. W klasyfikacji agregacją jest głosowanie/średnia prawdopodobieństw, a w regresji średnia. Tę interpretację opieram na opisie metody w pliku projektu. fileciteturn0file0

Przyjąłem cztery założenia, ponieważ nie wszystkie decyzje są jeszcze zamknięte. Po pierwsze, wartości hiperparametrów są domyślnie losowane niezależnie dla drzew, choć sam rozkład może uwzględniać zależności między parametrami. Po drugie, wartość np. `max_depth` czy `min_samples_leaf` jest ustalana **raz na drzewo**, a nie losowana ponownie w każdym węźle. Po trzecie, `max_features` oznacza wartość parametru stałą dla drzewa, natomiast faktyczny podzbiór cech nadal jest losowany w poszczególnych węzłach tak jak w RF. Po czwarte, celem nie jest po prostu wykonanie random search i późniejsze wybranie najlepszego modelu; próbki z przestrzeni hiperparametrów **same stają się członkami jednego lasu**.

**Zakres czasowy:** bez dolnej granicy roku; wyszukiwanie aktualizacyjne do 18.10.2026. Priorytet otrzymały publikacje recenzowane oraz źródła pierwotne. Wyszukiwanie objęło lub zostało skierowane domenowo na IEEE Xplore, SpringerLink, JMLR, PMLR/ICML/UAI, NeurIPS, PubMed, arXiv, Wiley, MDPI, ESANN, OpenML oraz repozytoria instytucjonalne potrzebne do zweryfikowania metadanych i DOI. Przeprowadziłem również osobne zapytania do polskich domen akademickich/BazTech. Oficjalne strony OpenML potwierdzają, że benchmark suites przechowują standaryzowane zadania i podziały train/test, co czyni je szczególnie odpowiednimi do tego projektu. citeturn14search4

Włączałem publikacje należące do co najmniej jednej z następujących kategorii: bezpośrednia randomizacja hiperparametru pomiędzy drzewami RF; heterogeniczne drzewa w lesie; zespoły wielu konfiguracji hiperparametrów; teoria randomizacji/diversity RF; badania wpływu hiperparametrów; optymalizacja rozmiaru bootstrapu; selekcja/pruning drzew wykorzystujący diversity; oraz prace definiujące uczciwy protokół benchmarkowy i statystyczny.

Wyłączałem zwykłe prace aplikacyjne typu „dostroiliśmy Random Forest do problemu X”, prace używające słowa *heterogeneous* wyłącznie w odniesieniu do danych, sprzętu lub multimodalności oraz artykuły, w których RF występował tylko jako baseline. Przy wyszukiwaniu „heterogeneous random forest” jest to ważne, ponieważ zdecydowana większość wyników wykorzystuje „heterogeneous” w całkowicie innym znaczeniu.

Nie nazywam tego formalnym przeglądem systematycznym PRISMA: interfejs wyszukiwania web nie daje pełnego eksportu wszystkich rekordów z Web of Science/Scopus ani stabilnych liczników wyników, dlatego nie można uczciwie podać liczby wszystkich rekordów przed deduplikacją. „Wszystkie” oznacza tu **możliwie pełny korpus bezpośrednio i funkcjonalnie bliskich prac znalezionych za pomocą szerokiego zestawu zapytań, source chaining i wyszukiwania domenowego**; absolutnej kompletności bibliograficznej nie da się zagwarantować bez pełnych eksportów indeksów cytowań.

Istotnym elementem metodyki było wyszukiwanie nie tylko nazwy Waszej koncepcji, lecz jej **składowych operacyjnych**: `random depth`, `random bootstrap sample size`, `random mtry`, `different M values`, `parameter sampling`, `hyperparameter ensemble`, `heterogeneous decision tree ensemble`, `tree diversity`, `strength correlation`, `sample ratio`, `tuning-free`, `equal computational budget`. To pozwoliło znaleźć prace, które nie używają frazy „hyperparameter heterogeneity”, mimo że robią coś bardzo bliskiego.

Mapa najbliższych linii literatury wygląda następująco:

```mermaid
flowchart LR
    RF["Klasyczny Random Forest"] --> RK["Forest-RK<br/>losowe K / mtry"]
    RF --> HG["HGARF<br/>różne M między drzewami"]
    RF --> BS["Adnan 2014/2015<br/>losowy rozmiar bootstrapu"]
    RF --> RD["Random Depth Forest 2026<br/>losowy max_depth"]
    RF --> HRF["HRF 2026<br/>adaptacyjne ważenie cech"]

    HE["Hyperparameter Ensembles<br/>Wenzel 2020"] --> P
    TP["TabPack 2026<br/>wiele HP per model"] --> P
    BF["BoostForest 2023<br/>parameter-pool sampling"] --> P

    RK --> P["Wasz projekt<br/>wiele hiperparametrów CART<br/>losowanych per drzewo"]
    HG --> P
    BS --> P
    RD --> P

    P --> A["ablacja parametrów"]
    P --> B["strength / correlation / diversity"]
    P --> C["RF tuned vs untuned<br/>equal budget"]
    P --> D["classification + regression"]
```

Relacje przedstawione na diagramie wynikają odpowiednio z prac Bernard i in., Bader-El-Dena, Adnana, Horna i in., Zhao i in., Wenzela i in., TabPack oraz najnowszego HRF. citeturn21search11turn21search2turn21search0turn17search0turn19search1turn19search3turn19search0turn20search0

## Najbliższe prace i linie badawcze

Poniższa kolejność jest rankingiem **podobieństwa do Waszej idei**, a nie jakości czasopisma czy liczby cytowań. Ocena 5 oznaczałaby praktycznie tę samą metodę; żadnej zweryfikowanej pozycji nie przyznaję pełnych 5/5.

**1. Horn, D., Krabel, T. M., Tran, T. N. T., Groll, A., & Jentsch, C. — *The impact of random tree depth—a novel randomization process for ensemble methods* — 2026. Podobieństwo: 4,7/5. Kluczowa.**  
Publikacja w *Computational Statistics* wprowadza Random Depth Forest: głębokość każdego drzewa jest niezależnie losowana z \(\{1,\ldots,d_{\text{upper}}\}\), a więc dokładnie realizuje Wasz mechanizm dla jednego z planowanych hiperparametrów. Eksperymenty obejmują dane sztuczne oraz rzeczywiste problemy klasyfikacji i regresji i pokazują, że w RF dodatkowa randomizacja obniża wariancję, lecz wzrost biasu spowodowany płytkimi drzewami dominuje nad korzyścią z diversity. Autorzy konkludują, że RDF jest wyraźnie mniej konkurencyjny predykcyjnie niż RF, choć ma przewagę czasową dzięki częstszemu budowaniu krótszych drzew. To najważniejsza praca do zaprojektowania rozkładu `max_depth`, ponieważ **bezpośrednio falsyfikuje naiwną wersję Waszej hipotezy**. citeturn17search0  
**DOI:** [10.1007/s00180-025-01697-0](https://doi.org/10.1007/s00180-025-01697-0)

**2. Adnan, M. N. — *Improving the random forest algorithm by randomly varying the size of the bootstrap samples* — 2014. Podobieństwo: 4,6/5. Kluczowa.**  
Ta publikacja IEEE IRI jest wcześniejszym bezpośrednim precedensem dla randomizacji `max_samples`: zamiast używać zawsze bootstrapu o jednym rozmiarze, wielkość próbki dla kolejnych drzew jest losowo zmieniana w zadanym zakresie w celu zwiększenia diversity. Artykuł argumentuje, że problem jest szczególnie istotny przy danych niskowymiarowych, gdzie standardowa randomizacja podprzestrzeni cech daje mniej możliwości tworzenia różnych drzew. To odkrycie aktualizuje projektowy related work, ponieważ plik wymieniał późniejszy artykuł ESANN 2015, podczas gdy wersja IEEE istnieje już rok wcześniej. Metoda nadal heterogenizuje tylko jeden parametr i nie bada równego budżetu względem HPO. citeturn21search4  
**DOI:** [10.1109/IRI.2014.7051904](https://doi.org/10.1109/IRI.2014.7051904)

**3. Adnan, M. N., & Islam, M. Z. — *Improving the Random Forest Algorithm by Randomly Varying the Size of the Bootstrap Samples for Low Dimensional Data Sets* — 2015. Podobieństwo: 4,6/5. Kluczowa.**  
Wersja ESANN rozwija linię losowego rozmiaru bootstrapu i testuje ją na kilku niskowymiarowych zbiorach UCI. Standardowy RF utrzymuje rozmiar próbki stały, natomiast proponowany RF losuje go z wcześniej określonego przedziału, próbując poprawić diversity pomiędzy drzewami; autorzy raportują poprawę wyników eksperymentalnych. W pełnym eksperymencie wykorzystywano 100 w pełni rozwiniętych drzew oraz 10-fold CV, a dostępne tabele wskazują przewagę średniej accuracy proponowanej wersji w analizowanym małym korpusie. Z punktu widzenia Waszej pracy jej słabością jest mała skala benchmarku i brak nowoczesnej analizy statystycznej na wielu zbiorach. citeturn21search0turn21search3turn21search6  
**Oficjalne materiały ESANN:** [esann.org/proceedings/2015](https://www.esann.org/proceedings/2015)

**4. Bader-El-Den, M. — *Self-adaptive heterogeneous random forest* — 2014. Podobieństwo: 4,4/5. Kluczowa.**  
Autor explicite definiuje „heterogeneous decision trees” jako drzewa mające **różne wartości \(M\)**, czyli parametru liczby losowo rozważanych cech. Algorytm opiera się jednak na procedurze genetycznej: z początkowego RF tworzone są mniejsze podlasy, a populacja jest ewoluowana w celu poprawy wyniku, więc heterogeniczność jest częścią procesu optymalizacyjnego. Eksperymenty autora wskazują, że takie podejście może poprawić RF, lecz ceną jest dodatkowa warstwa optymalizacji. Dla Was jest to mocny precedens pojęciowy oraz naturalny kontrast: **heterogeniczność uzyskana prostym samplingiem vs. heterogeniczność zoptymalizowana GA**. citeturn21search2  
**DOI:** [10.1109/AICCSA.2014.7073259](https://doi.org/10.1109/AICCSA.2014.7073259)

**5. Bernard, S., Heutte, L., & Adam, S. — *Forest-RK: A New Random Forest Induction Method* — 2008. Podobieństwo: 4,2/5. Kluczowa.**  
Forest-RK usuwa założenie, że \(K\), liczba atrybutów rozważanych przy poszukiwaniu podziału, jest jedną deterministyczną wartością. Zamiast tego \(K\) staje się zmienną losową, co ma ograniczyć potrzebę znalezienia jednej optymalnej wartości tego parametru i zwiększać zróżnicowanie drzew. Ważna subtelność: opisy algorytmu/implementacji wiążą losowe \(K\) z kolejnymi podziałami, dlatego nie należy przedstawiać Forest-RK jako identycznego z Waszym „jedno `max_features` losowane raz dla drzewa”. Jest to jednak jeden z najstarszych i najbardziej bezpośrednich dowodów, że **sam hiperparametr mechanizmu RF może być traktowany jako zmienna losowa, a nie globalna stała**. citeturn21search11turn2search5  
**DOI:** [10.1007/978-3-540-85984-0_52](https://doi.org/10.1007/978-3-540-85984-0_52)

**6. Zhao, C., Wu, D., Huang, J., Yuan, Y., Zhang, H.-T., Peng, R., & Shi, Z. — *BoostTree and BoostForest for Ensemble Learning* — 2023. Podobieństwo: 4,1/5. Kluczowa.**  
BoostForest agreguje bootstrapowane modele BoostTree, a BoostTree sam zawiera dodatkową randomizację punktów podziału; autorzy dodatkowo dobierają parametry przez **losowe próbkowanie z puli parametrów** zamiast klasycznego kosztownego strojenia. Metoda działa dla klasyfikacji i regresji i w eksperymentach na 35 zbiorach generalnie przewyższała RF, Extra-Trees, XGBoost oraz LightGBM. Różnica fundamentalna polega na tym, że bazowym uczniem nie jest zwykłe CART z Random Forest, lecz BoostTree budowany mechanizmem gradient boosting. To jednak najbliższy zweryfikowany przykład łączący **parameter sampling + bootstrapping + ensemble + ograniczenie klasycznego model selection**. citeturn19search1  
**DOI:** [10.1109/TPAMI.2022.3227370](https://doi.org/10.1109/TPAMI.2022.3227370)

**7. Gorishniy, Y., Kotelnikov, A., Rubachev, I., & Babenko, A. — *TabPack: Efficient Hyperparameter Ensembles for Tabular Deep Learning* — ICML 2026. Podobieństwo: 3,9/5. Kluczowa konceptualnie.**  
TabPack jest wyjątkowo bliski Waszej **filozofii**: w jednym uruchomieniu losuje i trenuje wiele modeli z różnymi hiperparametrami, a następnie konstruuje z nich ensemble, dzięki czemu użytkownik musi zdefiniować sensowne **zakresy**, a nie znaleźć jedną precyzyjnie dostrojoną konfigurację. Na średnich i dużych publicznych danych tabelarycznych konfiguracja domyślna osiągała wyniki porównywalne z szeroko strojonymi wcześniejszymi metodami, przy zdecydowanie mniejszym nakładzie na tuning. Publikacja dotyczy MLP, więc nie jest konkurencyjnym algorytmem RF, lecz stanowi w 2026 r. bardzo mocny precedens dla tezy „ensemble over hyperparameters może ograniczyć potrzebę HPO”. W rozdziale motywacyjnym warto zestawić ją bezpośrednio z Waszą metodą. citeturn19search0  
**PMLR:** [proceedings.mlr.press/v306/gorishniy26a.html](https://proceedings.mlr.press/v306/gorishniy26a.html)

**8. Kim, Y. E., Kim, S. Y., & Kim, H. — *Asymmetric Feature Weighting for Diversity-Enhanced Random Forests* — 2026. Podobieństwo: 3,7/5. Kluczowa dla diversity.**  
Autorzy nazywają metodę **Heterogeneous Random Forest (HRF)**, ale heterogeniczność nie dotyczy hiperparametrów. Po każdym drzewie metoda zapamiętuje, które cechy pojawiały się wysoko w poprzednich drzewach, po czym zmniejsza prawdopodobieństwo ich ponownego wyboru, wymuszając bardziej zróżnicowane struktury kolejnych drzew. W eksperymentach na 52 benchmarkach klasyfikacyjnych HRF osiąga najwyższą ogólną rangę/dominance rank i zwiększa mierzoną strukturalną różnorodność, ale przewaga maleje przy dużym udziale cech szumowych; autorzy raportują istotną przewagę nad RF na 43 z 52 zbiorów. Jest to bardzo ważne jako najnowszy dowód, że **celowa dodatkowa heterogeniczność RF może pomagać, ale jej skuteczność zależy od charakterystyki danych**. citeturn20search0  
**DOI:** [10.3390/sym18010073](https://doi.org/10.3390/sym18010073)

**9. Wenzel, F., Snoek, J., Tran, D., & Jenatton, R. — *Hyperparameter Ensembles for Robustness and Uncertainty Quantification* — NeurIPS 2020. Podobieństwo: 3,6/5. Kluczowa konceptualnie.**  
Autorzy konstruują zespoły różniące się nie tylko losową inicjalizacją wag, lecz także hiperparametrami, wykorzystując random search w przestrzeni hiperparametrów i selekcję modeli do zespołu. Wyniki na zadaniach klasyfikacji obrazów wskazują, że jednoczesna różnorodność parametrów i hiperparametrów poprawia accuracy i jakość uncertainty względem standardowych deep ensembles/batch ensembles. Praca nie dotyczy danych tabelarycznych ani drzew, ale formalizuje dokładnie centralną intuicję Waszej pracy: **wyniki wyszukiwania hiperparametrów mogą być zasobem ensemble, a nie tylko kandydatami do odrzucenia po wyborze zwycięzcy**. citeturn19search3  
**NeurIPS:** [proceedings.neurips.cc/paper/2020/hash/481fbfa59da2581098e841b7afc122f1-Abstract.html](https://proceedings.neurips.cc/paper/2020/hash/481fbfa59da2581098e841b7afc122f1-Abstract.html)

**10. Levesque, J.-C., Gagné, C., & Sabourin, R. — *Bayesian Hyperparameter Optimization for Ensemble Learning* — UAI 2016. Podobieństwo: 3,4/5. Przydatna.**  
Praca bezpośrednio łączy HPO i ensemble learning: zamiast optymalizować izolowany model, algorytm optymalizuje konfigurację jednego członka zespołu, uwzględniając jego interakcję z istniejącymi modelami. Autorzy rozważają również ponowne zbudowanie ensemble przez greedy selection z puli modeli wygenerowanej podczas HPO. W trzech badanych przestrzeniach hiperparametrów zaproponowana procedura wygrywała zarówno z najlepszym pojedynczym modelem, jak i prostym ensemble z modeli standardowej optymalizacji bayesowskiej. To dobry punkt odniesienia do dyskusji, **dlaczego „najlepsze lokalnie” konfiguracje nie muszą tworzyć najlepszego zespołu**. citeturn19search2  
**PMLR:** [proceedings.mlr.press/r14/levesque16a.html](https://proceedings.mlr.press/r14/levesque16a.html)

**11. Gashler, M., Giraud-Carrier, C. G., & Martinez, T. R. — *Decision Tree Ensemble: Small Heterogeneous Is Better Than Large Homogeneous* — ICMLA 2008. Podobieństwo: 3,2/5. Przydatna.**  
Ta praca używa „heterogeneous” w jeszcze innym, lecz relevantnym sensie: łączy **różne algorytmy budowania drzew**, zamiast tworzyć bardzo duży jednorodny RF. Autorzy raportują, że mały heterogeniczny ensemble może na badanych benchmarkach konkurować z dużym homogenicznym lasem, a szczególnie dobrze radzi sobie z nieistotnymi cechami. Nie jest to heterogeniczność hiperparametrów jednego CART, ale wspiera szerszą tezę, że strukturalna różnorodność base learnerów może być efektywniejsza niż samo zwiększanie \(B\). citeturn15search2turn15search3  
**DOI:** [10.1109/ICMLA.2008.154](https://doi.org/10.1109/ICMLA.2008.154)

**12. Martínez-Muñoz, G., & Suárez, A. — *Out-of-bag estimation of the optimal sample size in bagging* — 2010. Podobieństwo: 3,2/5. Kluczowa dla `max_samples`.**  
Autorzy badają \(m\)-out-of-\(n\) bagging z losowaniem ze zwracaniem i bez zwracania i wskazują, że standardowe ustawienia wielkości próbek są arbitralne i nie muszą być optymalne. Proponują dobór stosunku \(m/n\) na podstawie OOB; w ich badaniach optymalne wartości były często mniejsze od konwencjonalnych i różniły się między problemami. Dla Was oznacza to, że istnieje silne uzasadnienie dla zróżnicowania `max_samples`, ale zarazem sugeruje ono **zależność rozkładu od datasetu**. To dobra podstawa do porównania randomizacji próbki z adaptacyjnym/OOB doborem jednego rozmiaru. citeturn21search5  
**DOI:** [10.1016/j.patcog.2009.05.010](https://doi.org/10.1016/j.patcog.2009.05.010)

**13. Probst, P., Wright, M. N., & Boulesteix, A.-L. — *Hyperparameters and tuning strategies for random forest* — 2019. Podobieństwo: 3,1/5. Kluczowa.**  
To najbardziej użyteczny przegląd parametrów RF dla konstrukcji Waszej przestrzeni losowania. Autorzy obejmują m.in. liczbę/udział losowanych obserwacji, sampling ze zwracaniem, `mtry`, regułę podziału, minimalny rozmiar węzła i liczbę drzew; podkreślają, że RF często działa rozsądnie na ustawieniach domyślnych, ale tuning może przynosić dodatkowe korzyści. Praca porównuje też strategie HPO oraz runtime, co jest bezpośrednio przydatne przy definiowaniu baseline'u „tuned RF”. W Waszej pracy powinna być głównym źródłem uzasadniającym **które parametry w ogóle poddać heterogeniczności i z jakimi baseline'ami HPO się porównywać**. citeturn20search1  
**DOI:** [10.1002/widm.1301](https://doi.org/10.1002/widm.1301)

**14. Probst, P., Boulesteix, A.-L., & Bischl, B. — *Tunability: Importance of Hyperparameters of Machine Learning Algorithms* — JMLR 2019. Podobieństwo: 3,0/5. Kluczowa dla ablacji.**  
Autorzy formalizują pojęcie *tunability* i badają 38 zbiorów OpenML oraz sześć algorytmów, pytając nie tylko, jaka konfiguracja jest najlepsza, lecz **ile można zyskać przez strojenie konkretnych hiperparametrów**. Zaproponowane miary pomagają decydować, które parametry są warte kosztu HPO i jak konstruować przestrzenie wyszukiwania. Dla Was naturalnym rozszerzeniem jest pytanie: czy parametr o dużej tunability jest również dobrym kandydatem do heterogeniczności, czy przeciwnie — wymaga precyzyjnej wspólnej wartości? To może stać się jedną z najbardziej interesujących analiz dodatkowych pracy. citeturn18search3  
**JMLR:** [jmlr.org/papers/v20/18-444.html](https://www.jmlr.org/papers/v20/18-444.html)

**15. Mentch, L., & Zhou, S. — *Randomization as Regularization: A Degrees of Freedom Explanation for Random Forest Success* — JMLR 2020. Podobieństwo: 2,9/5. Kluczowa teoretycznie.**  
Autorzy interpretują dodatkową randomizację w RF jako rodzaj implicit regularization i pokazują, że parametr `mtry` odgrywa rolę podobną do siły regularyzacji w modelach jawnie regularyzowanych. Szczególnie korzystne działanie randomizacji jest widoczne w ustawieniach o niskim stosunku sygnału do szumu. Dla Was jest to teoretyczna podstawa hipotezy, że \(\theta_b\) może pełnić rolę **randomized regularization schedule** rozłożonego pomiędzy drzewa. Jednocześnie sugeruje analizę efektów względem SNR/noise, a nie tylko \(n\) i \(p\). citeturn18search5  
**JMLR:** [jmlr.org/papers/v21/19-905.html](https://jmlr.org/papers/v21/19-905.html)

**16. Liu, B., & Mazumder, R. — *Randomization Can Reduce Both Bias and Variance: A Case Study in Random Forests* — JMLR 2025. Podobieństwo: 2,9/5. Kluczowa teoretycznie.**  
Ta nowsza praca komplikuje klasyczną narrację, według której randomizacja służy wyłącznie redukcji korelacji/wariancji. Autorzy pokazują przykłady, w których RF może mieć niższy bias niż bagging i że korzyść randomizacji może rosnąć w pewnych problemach o wysokim SNR; badanie wskazuje również praktyczną wagę doboru `mtry`. Dla Was oznacza to, że analiza powinna oddzielać **bias, variance i dependence**, ponieważ heterogeniczność może zmienić więcej niż samą korelację drzew. To bardzo dobre współczesne źródło teoretyczne do uzupełnienia klasycznej granicy Breimana. citeturn18search1  
**JMLR:** [jmlr.org/beta/papers/v26/24-0255.html](https://www.jmlr.org/beta/papers/v26/24-0255.html)

**17. Wood, D., Mu, T., Webb, A. M., Reeve, H. W. J., Luján, M., & Brown, G. — *A Unified Theory of Diversity in Ensemble Learning* — JMLR 2023. Podobieństwo: 2,8/5. Kluczowa dla miar diversity.**  
Autorzy wyprowadzają dokładne rozkłady bias–variance–diversity dla szerokiej klasy strat, w tym squared error, cross-entropy i Poisson, oraz pokazują, jak analizować diversity także tam, gdzie klasyczny addytywny rozkład nie jest dostępny. Centralny wniosek brzmi, że diversity nie jest samodzielnym celem, który należy maksymalizować, lecz częścią kompromisu z biasem i wariancją. Jest to idealne teoretyczne uzasadnienie, dlaczego w Waszej pracy potrzebne są równocześnie wyniki predykcyjne i pomiary diversity/siły. Pozwala też stworzyć wspólną narrację dla regresji i klasyfikacji. citeturn18search0  
**JMLR:** [jmlr.org/beta/papers/v24/23-0041.html](https://www.jmlr.org/beta/papers/v24/23-0041.html)

**18. Liewlom, P., Liewlom, S., & Seekuka, J. — *Boundary of the Maximum Depth Hyperparameters of the Random Forest Leading to the Highest Accuracy Discovered by Single-Tree Techniques* — 2026. Podobieństwo: 2,8/5. Przydatna.**  
Ta bardzo świeża praca koncentruje się na zachowaniu `max_depth` i frakcji baggingu oraz próbuje wyznaczać obszar głębokości prowadzący do wysokiej accuracy na podstawie informacji z pojedynczego drzewa. Badanie obejmuje dziesięć zbiorów z zastosowań medycznych. Nie randomizuje ono głębokości między drzewami, ale jest istotne dla Was, ponieważ sugeruje, że **zakres losowania głębokości powinien być ograniczany informacją o sensownym obszarze**, zamiast obejmować wszystkie wartości od 1. citeturn1search1  
**DOI:** [10.1007/s44196-026-01501-x](https://doi.org/10.1007/s44196-026-01501-x)

**19. Khan, Z. i in. — *Ensemble of optimal trees, random forest and random projection ensemble classification* — 2020. Podobieństwo: 2,6/5. Przydatna.**  
Autorzy badają konstruowanie zespołu nie ze wszystkich dostępnych drzew, lecz z drzew korzystnych pod względem jakości OOB oraz kryteriów związanych z diversity/Brier score. Eksperymenty obejmują kilkadziesiąt benchmarków i pokazują, że selekcja członków lasu może zmniejszać obciążenie obliczeniowe bez konieczności utrzymywania pełnego ensemble. Dla Was jest to naturalna praca do dyskusji po eksperymencie podstawowym: jeśli losowanie hiperparametrów tworzy jednocześnie drzewa bardzo dobre i bardzo złe, można sprawdzić, czy **lekka selekcja OOB** poprawia heterogeniczny las bez pełnego HPO. citeturn11search13  
**DOI:** [10.1007/s11634-019-00364-9](https://doi.org/10.1007/s11634-019-00364-9)

**20. Hassen, H. R., Zain Alabdeen, Y., Sharma, M., & Gaber, M. M. — *D2TS: a dual diversity tree selection approach to pruning of random forests* — 2023. Podobieństwo: 2,4/5. Przydatna.**  
D2TS klastruje drzewa według ich zachowania predykcyjnego i zachowuje reprezentatywnych członków oraz istotne outliery. Na 19 publicznych zbiorach autorzy raportują bardzo silne redukcje liczby drzew, w skrajnych przypadkach do około 99%, przy podobnej lub lepszej jakości. Nie dotyczy generowania różnych hiperparametrów, ale oferuje metodę badania **czy heterogeniczność rzeczywiście tworzy funkcjonalnie nowe drzewa**, czy tylko parametrycznie różne, ale predykcyjnie redundantne modele. citeturn7search20  
**DOI:** [10.1007/s13042-022-01644-1](https://doi.org/10.1007/s13042-022-01644-1)

**21. Krogh, A., & Vedelsby, J. — *Neural Network Ensembles, Cross Validation, and Active Learning* — NeurIPS/NIPS 1994. Podobieństwo: 2,2/5. Kluczowa dla regresji.**  
To klasyczne źródło *ambiguity decomposition*, pokazujące formalny związek między błędem członków zespołu, niezgodnością ich predykcji i błędem średniej zespołu w problemach ciągłych. Chociaż praca dotyczy sieci neuronowych, matematyka średniej predykcji przenosi się bezpośrednio na regresyjne ensemble i daje czytelną miarę diversity bez konieczności korzystania z klasyfikacyjnych disagreement/Q-statistic. W Waszej regresyjnej części benchmarku ambiguity warto raportować obok korelacji predykcji poszczególnych drzew. citeturn11search3  
**NeurIPS:** [proceedings.neurips.cc/paper/1994](https://proceedings.neurips.cc/paper/1994)

**22. Grinsztajn, L., Oyallon, E., & Varoquaux, G. — *Why do tree-based models still outperform deep learning on typical tabular data?* — NeurIPS 2022. Podobieństwo: 2,1/5. Kluczowa dla benchmarku.**  
Praca tworzy rozbudowany benchmark metod tabelarycznych na 45 zbiorach i przykłada dużą wagę do kontrolowania procedury HPO i kosztów porównania modeli. Z punktu widzenia Waszej pracy jej największa wartość nie polega na nowym RF, lecz na dostarczeniu sprawdzonego zestawu danych, przestrzeni strojenia i sposobu porównania metod drzewiastych z innymi rodzinami. Nadaje się więc do odtworzenia części benchmarku i do kalibracji przestrzeni random search dla baseline'ów. citeturn9search2  
**DOI:** [10.52202/068431-0037](https://doi.org/10.52202/068431-0037)

**23. Fischer, S., Harutyunyan, L., Feurer, M., & Bischl, B. — *OpenML-CTR23: A Curated Tabular Regression Benchmarking Suite* — 2023. Podobieństwo: 2,1/5. Kluczowa dla regresji.**  
OpenML-CTR23 zawiera 35 starannie wybranych zadań regresyjnych i został zaprojektowany właśnie po to, aby poprawić rzetelność porównań algorytmów na danych tabelarycznych. Autorzy opisują kryteria selekcji i porównują projekt suite'u z wcześniejszymi benchmarkami. W połączeniu z CC18 jest to bardzo naturalna para klasyfikacja–regresja dla Waszego eksperymentu, szczególnie że OpenML udostępnia zdefiniowane zadania i podziały danych. citeturn14search0turn14search4  
**Strona publikacji:** [mcml.ai/publications/fhf%2B23/](https://mcml.ai/publications/fhf%2B23/)

**24. Erickson, N. i in. — *TabArena: A Living Benchmark for Machine Learning on Tabular Data* — 2025. Podobieństwo: 2,0/5. Przydatna jako nowocześniejszy benchmark.**  
TabArena jest „żywym” benchmarkiem metod tabelarycznych, zaprojektowanym tak, aby ułatwiać odtwarzalne porównania nowo pojawiających się algorytmów. Szczególnie istotne dla Was jest to, że metodologia współczesnych benchmarków tabelarycznych coraz częściej jawnie uwzględnia wpływ walidacji, HPO i ensemble na końcowe wyniki, zamiast porównywać arbitralne pojedyncze konfiguracje. Można go wykorzystać jako dodatkową walidację po podstawowym CC18/CTR23 albo jako źródło współczesnych baseline'ów. citeturn9academia38  
**arXiv:** [arXiv:2506.16791](https://arxiv.org/abs/2506.16791)

## Teoria, hiperparametry i protokół eksperymentalny

Najważniejsza zmiana w teoretycznej narracji pracy powinna polegać na zastąpieniu hasła **„dodatkowa losowość → mniejsza korelacja → lepszy las”** hipotezą warunkową. Horn i in. pokazują konkretny przypadek, w którym pierwsza część mechanizmu działa — randomizacja depth obniża wariancję — lecz wynik końcowy się pogarsza przez wzrost biasu. Wood i in. formalnie pokazują, że diversity jest tylko jedną stroną kompromisu, zaś Mentch–Zhou oraz Liu–Mazumder wskazują, że efekt randomizacji zmienia się z SNR i strukturą problemu. citeturn17search0turn18search0turn18search5turn18search1

Dlatego zamiast samej korelacji proponuję raportować co najmniej cztery poziomy wyniku: jakość całego lasu; średnią jakość pojedynczego drzewa; miary dependence/diversity pomiędzy drzewami; oraz rozkład złożoności drzew, np. rzeczywistą głębokość, liczbę liści i czas budowy. W regresji szczególnie naturalne są korelacja predykcji i ambiguity Krogha–Vedelsby'ego; w klasyfikacji można uzupełnić je disagreement, double-fault, Q-statistic oraz korelacją błędów. Te miary powinny być traktowane jako zmienne objaśniające zmianę jakości, nie jako cele same w sobie. citeturn11search3turn18search0

Dla `max_depth` literatura daje już zdecydowane ostrzeżenie: rozkład \(U\{1,\ldots,d_{\text{upper}}\}\) jest dla RF ryzykowny, ponieważ przypisuje zbyt dużą masę drzewom ewidentnie płytkim. Horn i in. pokazują mechanizm wzrostu biasu, a świeża praca Liewlom i in. dodatkowo wspiera podejście polegające na zawężaniu regionu sensownych głębokości. W podstawowym wariancie eksperymentu rekomenduję zatem **nie zaczynać od głębokości 1**, a uniform \(1\dots d\) zachować jako kontrolną replikację RDF. citeturn17search0turn1search1

Dla `max_samples` sytuacja jest bardziej obiecująca. Zarówno Adnan, jak i Martínez-Muñoz wskazują, że stały standardowy rozmiar próbki nie jest uniwersalnie optymalny i że zmiana udziału obserwacji zmienia trade-off między siłą a różnorodnością. W głównym eksperymencie sensowne jest więc losowanie **frakcji**, a nie bezwzględnej liczby rekordów — dzięki temu ten sam rozkład można przenieść między datasetami o różnych \(n\). citeturn21search0turn21search5

`max_features`/`mtry` ma najsilniejsze zaplecze literaturowe spośród Waszych parametrów: Forest-RK bezpośrednio randomizuje \(K\), Bader-El-Den buduje heterogeniczny las z różnymi \(M\), Mentch–Zhou nadają `mtry` interpretację regularyzacyjną, a Liu–Mazumder pokazują jego znaczenie dla biasu i wariancji. Oznacza to, że **ablacja samego `max_features` jest obowiązkowa**, a prawdopodobnie będzie też najmocniejszym pozytywnym baseline'em dla hipotezy o heterogeniczności. citeturn21search11turn21search2turn18search5turn18search1

Dla `min_samples_leaf` i `min_samples_split` literatura RF omawia ich rolę jako parametrów kontroli wielkości drzewa, ale w przeprowadzonym wyszukiwaniu nie znalazłem pracy, która systematycznie **losowałaby te parametry między drzewami klasycznego RF**. To z punktu widzenia nowości jest bardzo interesujące: oba parametry mogą wprowadzać łagodniejszą heterogeniczność złożoności niż brutalne losowanie `max_depth`, ponieważ duży minimalny liść ogranicza drzewo w sposób zależny od lokalnej dostępności obserwacji. Probst, Wright i Boulesteix uwzględniają minimalny rozmiar węzła wśród ważnych parametrów RF i pokazują szerszy kontekst ich strojenia. citeturn20search1

Dla `criterion` znalazłem najmniej bezpośrednich precedensów dotyczących heterogeniczności. To czyni go ciekawym z punktu widzenia kompletności ablacji, ale **nie dawałbym mu pierwszeństwa** względem `max_features`, `max_samples`, `min_samples_leaf` i `max_depth`. Warto sprawdzić go jako oddzielną dyskretną randomizację, szczególnie dlatego, że ma stosunkowo mały koszt implementacyjny, lecz nie budowałbym na nim głównego argumentu pracy.

Dobrym punktem startowym dla rozkładów jest więc nie jeden wspólny „uniform”, lecz przestrzeń dostosowana do semantyki parametru. To jest rekomendacja projektowa wynikająca z syntezy literatury, nie gotowy przepis z jednej publikacji:

| Hiperparametr | Rekomendowany pierwszy wariant | Dlaczego |
|---|---|---|
| `max_features` | dyskretne/fractional wartości obejmujące okolice standardowego `mtry` i wartości mniejsze/większe | najsilniejsza literatura o diversity i tunability; Forest-RK/HGARF pokazują sens zmienności citeturn21search11turn21search2 |
| `max_samples` | frakcja \(n\), np. kilka poziomów od umiarkowanego subsamplingu do pełnego bootstrapu | optymalny sampling ratio zależy od problemu; wcześniejsze randomizowanie próbki dawało obiecujące wyniki citeturn21search0turn21search5 |
| `max_depth` | rozkład obcięty od dołu; osobno kontrola \(U\{1,\ldots,d\}\) | bardzo płytkie drzewa powodują bias w RDF citeturn17search0 |
| `min_samples_leaf` | skala geometryczna/logarytmiczna, najlepiej z wartościami względnymi do \(n\) w dodatkowej ablacji | parametr regularności; brak bezpośredniego badania per-tree daje potencjalną nowość citeturn20search1 |
| `min_samples_split` | losowanie hierarchiczne/skorelowane z `min_samples_leaf` | oba parametry kontrolują złożoność i niezależne szerokie losowanie może tworzyć wiele redundantnych konfiguracji citeturn20search1 |
| `criterion` | prosty rozkład kategorialny | mały koszt wdrożenia, ale słabsze bezpośrednie podstawy niż dla `mtry` czy próbkowania |

**Budżet obliczeniowy powinien być raportowany na dwa sposoby.** Sama liczba wytrenowanych „lasów” jest nieuczciwa, ponieważ GridSearchCV z pięcioma foldami i \(k\) konfiguracjami indukuje zupełnie inną liczbę drzew niż jeden heterogeniczny las. Jednocześnie sama liczba drzew nie jest idealna, ponieważ drzewo głębokości 3 kosztuje mniej niż drzewo w pełni rozwinięte — efekt pokazany bezpośrednio przez Random Depth Forest. Najbardziej rygorystyczne rozwiązanie to raportowanie jednocześnie **wall-clock/CPU time** oraz **liczby wyindukowanych drzew lub całkowitej pracy drzew**, z krzywymi quality-versus-budget. citeturn17search0

To podejście ma szersze poparcie metodologiczne. Sivaprasad i in. pokazują, że rankingi metod mogą się zmieniać po uwzględnieniu kosztu strojenia hiperparametrów; benchmark nie powinien traktować procesu HPO jako „darmowego” dodatku do modelu. W Waszym przypadku koszt `RandomizedSearchCV` lub grid search powinien więc zostać doliczony **w całości** do wyniku tuned RF. citeturn10search18

Najuczciwszy główny eksperyment miałby zatem kilka krzywych budżetowych: default RF; klasyczny RF + random search; klasyczny RF + grid/model-based tuning; Wasz heterogeneous RF bez dataset-specific tuning; oraz bezpośrednie precedensy, które są wykonalne, przede wszystkim Random Depth Forest i losowy `max_samples`. Jeśli dodatkowe parametry rozkładów Waszej metody są strojone osobno dla każdego datasetu, koszt tego strojenia również musi zostać doliczony — inaczej argument „zastępujemy tuning” staje się kolisty.

Bardzo mocnym wariantem byłoby **zamrożenie rozkładów przed benchmarkiem**. Można ustalić je na osobnym zbiorze „development datasets”, a następnie nie zmieniać dla CC18/CTR23. Wtedy pytanie badawcze rzeczywiście brzmi „czy jeden ogólny rozkład konfiguracji może zastąpić per-dataset HPO?”, a nie „czy tuning rozkładu jest lepszy od tuningu RF”.

OpenML jest dobrym środowiskiem do takiego protokołu, ponieważ benchmark suites standaryzują zadania, dane i podziały train/test. CTR23 daje 35 problemów regresyjnych, a CC18 stanowi popularny analog dla klasyfikacji; dzięki temu ogranicza się swobodę arbitralnego wybierania datasetów i splitów po zobaczeniu wyników. citeturn14search0turn14search4

Dla porównań wielu metod na wielu datasetach klasyczny Demšar rekomenduje test rang Friedmana z odpowiednim post hoc dla wielu algorytmów, a dla prostych porównań parowych — procedury oparte na różnicach wyników między datasetami. Benavoli i in. proponują jako uzupełnienie analizę bayesowską, która pozwala mówić o prawdopodobieństwie praktycznej równoważności zamiast wyłącznie o odrzuceniu \(H_0\). W tej pracy szczególnie wartościowy byłby **ROPE** odpowiadający zmianie accuracy/AUC/RMSE tak małej, że nie ma znaczenia praktycznego. citeturn10search2turn10search0

## Tabela porównawcza

Skala podobieństwa: **5 = praktycznie identyczny pomysł**, 4 = ten sam mechanizm dla części hiperparametrów lub bardzo bliski ensemble, 3 = silnie związana idea/metodologia, 2 = tło bezpośrednio potrzebne do eksperymentu, 1 = ogólne tło.

| Tytuł | Rok | Metoda | Dane | Główne wyniki | Podobieństwo do projektu |
|---|---:|---|---|---|---:|
| *The impact of random tree depth…* citeturn17search0 | 2026 | `max_depth` losowany per drzewo w RF/MART | symulacje + klasyfikacja i regresja | **RDF gorszy od RF predykcyjnie**, szybszy; bias płytkich drzew dominuje | **4,7** |
| *Improving the random forest algorithm by randomly varying the size of the bootstrap samples* citeturn21search4 | 2014 | losowy rozmiar bootstrapu per drzewo | niskowymiarowe dane klasyfikacyjne | dodatkowe diversity; poprawa względem stałego sampling size | **4,6** |
| *Improving the RF Algorithm… for Low Dimensional Data Sets* citeturn21search0turn21search3 | 2015 | losowy rozmiar bootstrapu | UCI, low-dimensional | proponowany RF osiąga lepszą średnią accuracy w małym benchmarku | **4,6** |
| *Self-adaptive heterogeneous random forest* citeturn21search2 | 2014 | różne `M/mtry` między drzewami + GA | benchmarki klasyfikacyjne | heterogeniczność `M` + ewolucja może poprawić RF | **4,4** |
| *Forest-RK* citeturn21search11turn2search5 | 2008 | randomizacja \(K\)/`mtry` | benchmarki klasyfikacyjne | alternatywa dla jednego dostrojonego \(K\) | **4,2** |
| *BoostTree and BoostForest* citeturn19search1 | 2023 | BoostTree + bootstrap + parameter-pool sampling | 35 zadań klasyfikacji/regresji | zwykle lepiej od RF, Extra-Trees, XGBoost, LightGBM | **4,1** |
| *TabPack* citeturn19search0 | 2026 | wiele MLP z różnymi HP w jednym ensemble | publiczne dane tabelaryczne | default ≈ intensywnie tuned baselines przy niższym koszcie HPO | **3,9** |
| *Asymmetric Feature Weighting… / HRF* citeturn20search0 | 2026 | adaptacyjne różnicowanie wykorzystania cech | 52 benchmarki + symulacje | wyższa strukturalna diversity; przewaga HRF maleje przy dużym szumie | **3,7** |
| *Hyperparameter Ensembles…* citeturn19search3 | 2020 | ensemble po konfiguracjach hiperparametrów | klasyfikacja obrazów, wiele architektur | HP diversity + weight diversity poprawia ensemble | **3,6** |
| *Bayesian Hyperparameter Optimization for Ensemble Learning* citeturn19search2 | 2016 | HPO konfiguracji uwzględniające interakcję w ensemble | trzy przestrzenie HP | lepiej niż najlepszy pojedynczy model i prosty ensemble z BO | **3,4** |
| *Decision Tree Ensemble: Small Heterogeneous…* citeturn15search2turn15search3 | 2008 | różne algorytmy drzew w jednym ensemble | typowe benchmarki | mały heterogeneous ensemble może konkurować z dużym RF | **3,2** |
| *Out-of-bag estimation of the optimal sample size in bagging* citeturn21search5 | 2010 | OOB dobór \(m/n\) | klasyfikacja, wiele zbiorów | optymalny sampling ratio zależy od problemu; często < standard | **3,2** |
| *Hyperparameters and tuning strategies for random forest* citeturn20search1 | 2019 | przegląd + MBO/tuneRanger | benchmark RF | tuning może poprawić dobre już defaults; katalog ważnych HP | **3,1** |
| *Tunability…* citeturn18search3 | 2019 | formalne miary tunability | 38 OpenML, 6 algorytmów | pokazuje, które HP warto stroić i jak budować przestrzenie | **3,0** |
| *Randomization as Regularization* citeturn18search5 | 2020 | teoria degrees of freedom | real + synthetic | `mtry` działa jak implicit regularization, szczególnie low-SNR | **2,9** |
| *Randomization Can Reduce Both Bias and Variance* citeturn18search1 | 2025 | analiza RF vs bagging | synthetic + empirical | randomizacja może redukować także bias; `mtry` ma duże znaczenie | **2,9** |
| *A Unified Theory of Diversity in Ensemble Learning* citeturn18search0 | 2023 | bias–variance–diversity decomposition | teoria + przykłady | nie maksymalizować diversity; zarządzać trade-offem | **2,8** |
| *Boundary of the Maximum Depth…* citeturn1search1 | 2026 | analiza zakresu `max_depth`/bagging fraction | 10 zbiorów medycznych | dane mogą wyznaczać sensowny zakres głębokości | **2,8** |
| *Ensemble of optimal trees…* citeturn11search13 | 2020 | selekcja drzew OOB + diversity | dziesiątki benchmarków | można tworzyć mniejszy skuteczny ensemble | **2,6** |
| *D2TS* citeturn7search20 | 2023 | diversity-based RF pruning | 19 publicznych zbiorów | bardzo silny pruning przy zachowaniu/poprawie jakości | **2,4** |
| *Neural Network Ensembles, Cross Validation, and Active Learning* citeturn11search3 | 1994/95 | ambiguity decomposition | regresja/ensembles | formalna relacja error–ambiguity, użyteczna dla RF regression | **2,2** |
| *Why do tree-based models still outperform deep learning…* citeturn9search2 | 2022 | duży benchmark tabelaryczny + HPO | 45 datasetów | rygorystyczny benchmark drzew vs deep learning | **2,1** |
| *OpenML-CTR23* citeturn14search0 | 2023 | curated regression suite | 35 problemów | standaryzowany benchmark regresji | **2,1** |
| *TabArena* citeturn9academia38 | 2025 | living tabular benchmark | klasyfikacja + regresja | nowoczesny, reprodukowalny kontekst dla HPO/ensembling | **2,0** |

Istotne jest, że w pierwszych sześciu wierszach **każda publikacja różni się od Waszego projektu w co najmniej jednym fundamentalnym punkcie**: obejmuje jeden hiperparametr, randomizuje parametr na innym poziomie niż per-tree, stosuje kosztowną optymalizację albo używa innego typu base learnera. citeturn17search0turn21search2turn21search11turn19search1

## Synteza, luka badawcza i rekomendacje

**Najważniejsze prace do bezwzględnego cytowania.** Rdzeń related work powinien moim zdaniem obejmować: Horn et al. 2026, Adnan 2014 i Adnan–Islam 2015, Bader-El-Den 2014, Forest-RK 2008, Zhao et al. 2023, Probst–Wright–Boulesteix 2019, Mentch–Zhou 2020, Liu–Mazumder 2025 oraz Wood et al. 2023. Pierwsze pięć ustanawia granicę nowości, BoostForest stanowi najbardziej zbliżony wieloparametrowy precedens poza klasycznym CART-RF, a cztery ostatnie tworzą współczesną podstawę teoretyczną i hiperparametryczną. citeturn17search0turn21search4turn21search0turn21search2turn21search11turn19search1turn20search1turn18search5turn18search1turn18search0

Do rozdziału motywacyjnego dodałbym **TabPack 2026 i Wenzel et al. 2020**. Pozwalają pokazać, że pomysł nie jest tylko ad hoc modyfikacją RF, lecz reprezentuje szerszy trend: niepewność co do hiperparametrów można wykorzystać jako **źródło ensemble diversity**, zamiast zawsze redukować ją do jednej konfiguracji za pomocą HPO. TabPack jest szczególnie atrakcyjny, bo dotyczy danych tabelarycznych i bezpośrednio pozycjonuje hyperparameter ensemble jako sposób ograniczania kosztu tuningu. citeturn19search0turn19search3

Do części o miarach i interpretacji wyników powinny wejść Wood et al. oraz Krogh–Vedelsby, a jeśli stosujecie klasyczne classifier-diversity metrics, można zachować znane już w projekcie Kunchevę–Whitaker. Kluczowe jest jednak, aby po 2023 r. nie przedstawiać diversity jako wielkości monotonicznie pozytywnej: **las z losową głębokością jest kontrprzykładem empirycznym**, a unified diversity theory — kontrargumentem teoretycznym. citeturn18search0turn11search3turn17search0

**Zaktualizowana luka badawcza powinna być sformułowana ostrożniej niż w pliku projektu.** Zamiast:

> „Nie istnieją Random Foresty z różnymi hiperparametrami drzew”

należy pisać w rodzaju:

> **Dotychczasowe modyfikacje klasycznego Random Forest badały heterogeniczność wybranych pojedynczych mechanizmów — m.in. liczby cech rozważanych przy podziale, rozmiaru próbki bootstrapowej lub maksymalnej głębokości — a pokrewne ensemble spoza klasycznego RF wykorzystywały sampling wielu parametrów. W przeszukanym korpusie nie znaleziono jednak systematycznej analizy klasycznego CART-RF, w której wiele standardowych hiperparametrów konstrukcji drzewa jest jednocześnie losowanych per-tree, z factorial/ablation study ich wkładu oraz porównaniem z RF strojonym przy równym budżecie na dużych benchmarkach klasyfikacyjnych i regresyjnych.** citeturn21search11turn21search2turn21search0turn17search0turn19search1

Takie sformułowanie jest znacznie trudniejsze do obalenia podczas recenzji, ponieważ nie rości sobie prawa do „wynalezienia heterogenicznego lasu”, lecz lokalizuje nowość w **wielowymiarowej heterogeniczności, ablacji i rygorystycznym equal-budget benchmarking**.

Najważniejszą luką empiryczną jest **interakcja parametrów**. Dotychczasowe bezpośrednie prace zmieniają głównie jeden mechanizm; nie wiadomo, czy np. korzystny losowy `max_samples` i korzystne zróżnicowanie `max_features` sumują się, czy też dodatkowe osłabienie drzew powoduje efekt podobny do Random Depth Forest. Właśnie dlatego pełny model „all parameters heterogeneous” nie wystarczy — niezbędne są przynajmniej ablations pojedynczych parametrów i wybranych par. citeturn17search0turn21search0turn21search11

Druga luka to **kształt rozkładu**. Dotychczasowa praca o random depth używa prostego uniformu i uzyskuje negatywny wynik, podczas gdy literatura HPO wskazuje, że nie wszystkie obszary przestrzeni hiperparametrów są równie użyteczne. Wasza praca może więc dostarczyć nowego wyniku nie tylko „czy losowanie pomaga?”, ale „**jakie rozkłady konfiguracji tworzą użyteczną diversity bez produkowania zbyt wielu słabych drzew?**”. citeturn17search0turn18search3turn20search1

Trzecia luka to **zależność od charakterystyki danych**. HRF z 2026 r. pokazuje, że korzyść z wymuszania diversity zmienia się z udziałem cech szumowych; Mentch–Zhou i Liu–Mazumder wskazują zależność działania randomizacji od SNR. Warto więc dla każdego datasetu zapisać \(n\), \(p\), \(p/n\), udział cech kategorycznych, imbalance, szacunkowy noise/SNR, ewentualnie miary redundancy/correlation, a następnie modelować **różnicę wyniku heterogeneous RF – standard RF jako funkcję meta-features**. citeturn20search0turn18search5turn18search1

Czwarta luka dotyczy **kosztu całej procedury**, nie samego fitu końcowego. Hyperparameter ensemble jest atrakcyjny właśnie wtedy, gdy wynik uzyskuje się w jednym treningu, podczas gdy tuned RF wymaga wielu pełnych fitów. TabPack pokazuje współczesny przykład traktowania ograniczenia tuning cost jako pierwszorzędnego celu, a literatura benchmarkowa ostrzega, że nieuwzględnienie kosztu HPO prowadzi do nieuczciwych rankingów. citeturn19search0turn10search18

Piąta luka to **klasyfikacja kontra regresja**. Znaczna część starszych modyfikacji RF jest demonstrowana głównie na klasyfikacji, natomiast Wasz plan obejmuje oba typy problemów. CTR23 daje do tego gotowy, kuratorowany benchmark 35 zadań regresyjnych; diversity w regresji można dodatkowo interpretować przez ambiguity decomposition. citeturn14search0turn11search3

Szósta potencjalna nowość to **heterogeniczność `criterion`, `min_samples_leaf` i `min_samples_split`**. W wykonanych wyszukiwaniach nie znalazłem bezpośredniej publikacji klasycznego RF losującej te parametry osobno dla każdego drzewa. Tę obserwację należy jednak przedstawiać jako „nie znaleziono w przeszukanym korpusie”, a nie jako absolutne twierdzenie o nieistnieniu pracy.

W praktyce proponuję następującą hierarchię eksperymentów. Najpierw default RF i pojedyncze heterogeniczności: `max_features`, `max_samples`, `max_depth`, `min_samples_leaf`, `min_samples_split`, `criterion`. Następnie pary najbardziej obiecujących parametrów i model pełny. Dopiero na końcu warianty adaptacyjne lub selection/pruning, ponieważ inaczej trudno będzie ustalić, **skąd pochodzi efekt**.

Najważniejsza ablacja powinna rozdzielić dwa mechanizmy: **heterogeniczność wartości** od **średniej siły regularizacji**. Przykładowo, jeśli heterogeniczny las ma połowę drzew `min_samples_leaf=1` i połowę `=9`, należy porównać go nie tylko ze standardowym `=1`, lecz również z homogeniczną konfiguracją o zbliżonej przeciętnej złożoności. To pozwoli ustalić, czy korzyść pochodzi rzeczywiście z mieszaniny modeli, czy tylko z przesunięcia średniej regularizacji.

Jeszcze mocniejsza kontrola to **matched-marginal experiment**: w heterogenicznym lesie drzewa mają rozkład \(P(\theta)\), a baseline tworzy wiele zwykłych homogenicznych RF dla tych samych wartości \(\theta\), po czym porównujecie koszt i wynik. Wtedy można oddzielić efekt „konfiguracje są dobre” od efektu „**mieszanie tych konfiguracji wewnątrz jednego lasu** jest dobre”.

Wyniki dobrze byłoby raportować jako krzywe:

\[
\text{quality}(t),\qquad
\text{quality}(\#\text{trained trees}),\qquad
\text{diversity}(B),\qquad
\text{single-tree strength}(B),
\]

a nie jedynie jedną accuracy/RMSE po ustalonym \(B\). Random Depth Forest pokazuje bowiem, że modele o różnej złożoności mają zasadniczo różny koszt budowy. citeturn17search0

Dla głównego benchmarku rekomenduję **OpenML-CC18 + OpenML-CTR23**, a Grinsztajn/TabArena jako dodatkową walidację lub źródło procedur. OpenML zapewnia standaryzowane taski i splity, CTR23 35 problemów regresyjnych, a literatura tabular benchmarking dostarcza mocnego precedensu dla szerokiego porównywania metod przy kontrolowanym HPO. citeturn14search0turn14search4turn9search2turn9academia38

Baseline'y, które mają największą wartość naukową, to: klasyczny RF default; RF z random search; RF z mocniejszym tunerem przy tym samym czasie; Extra-Trees jako alternatywne źródło randomizacji; Random Depth Forest; wariant losujący tylko `max_samples`; wariant losujący tylko `max_features`; oraz ewentualnie HRF Kim et al., jeśli implementacja jest dostępna. BoostForest warto raportować bardziej jako metodę pokrewną niż bezpośredni baseline, ponieważ zmienia sam rodzaj base learnera. citeturn17search0turn21search0turn21search11turn20search0turn19search1

Najważniejszym możliwym wynikiem pracy nie musi być „heterogeneous RF wygrywa zawsze”. Z punktu widzenia literatury bardzo wartościowy byłby również rezultat w rodzaju:

> randomizacja `max_features` i `max_samples` zwiększa użyteczną diversity, randomizacja `max_depth` i zbyt agresywna randomizacja parametrów liści obniża siłę drzew; wieloparametrowa heterogeniczność działa tylko wtedy, gdy rozkład jest ograniczony do regionu modeli wystarczająco silnych.

Taki wynik bezpośrednio scala pozytywne obserwacje Forest-RK/Adnana z negatywnym RDF i byłby bardziej informacyjny niż sama tabela „nasza metoda vs RF”. citeturn21search11turn21search0turn17search0

## Zapytania wyszukiwania i słownik synonimów

Rdzeń wyszukiwania stanowiły następujące grupy zapytań. W praktyce wykonywałem również ich warianty z ograniczeniami `site:` do Springer, IEEE, JMLR, PMLR, NeurIPS, arXiv, OpenML, Wiley, MDPI oraz polskich domen akademickich.

| Cel | Przykładowe zapytania |
|---|---|
| Dokładnie Wasz pomysł | `"random forest" "per-tree hyperparameter"`, `"random forest" heterogeneous hyperparameters trees`, `"randomized hyperparameters" "random forest"`, `"random forest per-tree hyperparameter randomization"` |
| Wiele HP | `"multiple hyperparameters" random forest ensemble trees`, `"hyperparameter diversity" tree ensemble`, `"hyperparameter heterogeneity" random forest`, `"decision forest" heterogeneous hyperparameters` |
| Głębokość | `"random depth forest"`, `"forest with trees of different depths"`, `"random forest" random tree depth`, `"max_depth" random per tree forest` |
| Liście / split | `"random forest" "min_samples_leaf" random per tree`, `"random min_samples_leaf" random forest`, `"random min_samples_split" decision forest` |
| `mtry` / cechy | `"random mtry per tree"`, `"random forest" heterogeneous M values`, `"Forest-RK" random K`, `"dynamic subspace size" random forest` |
| Bootstrap | `"random forest" random bootstrap sample size`, `"varying bootstrap sample size random forest"`, `"random max_samples random forest"`, `"m-out-of-n bagging sample size"` |
| Criterion | `"random criterion" random forest decision trees`, `"different splitting criteria" tree ensemble`, `"heterogeneous split criterion" forest` |
| Ensemble po HP | `"hyperparameter ensembles"`, `"ensemble over hyperparameters"`, `"random search as ensemble"`, `"ensemble models different hyperparameters"`, `"hyperparameter configurations ensemble"` |
| Tuning-free | `"tuning-free random forest"`, `"random forest without hyperparameter tuning"`, `"hyperparameter ensemble tuning-free"`, `"out-of-the-box ensemble tabular"` |
| Diversity | `"random forest tree diversity hyperparameters"`, `"strength correlation trade-off random forest"`, `"random forest correlation trees"`, `"bias variance diversity ensemble"` |
| Selekcja drzew | `"random forest tree selection diversity"`, `"forest pruning diversity"`, `"ensemble of optimal trees random forest"`, `"diversity tree selection random forest"` |
| Koszt HPO | `"hyperparameter tuning computational budget benchmark"`, `"equal budget hyperparameter tuning machine learning"`, `"optimizer benchmarking hyperparameter tuning cost"` |
| Benchmarki | `"OpenML-CTR23 regression benchmark"`, `"OpenML-CC18 benchmark suite"`, `"tabular benchmark random forest hyperparameter tuning"`, `"TabArena hyperparameter ensembling"` |
| Polski | `"heterogeniczny las losowy" hiperparametry`, `"heterogeniczny random forest"`, `"las losowy" hiperparametry różnorodność drzew`, `"random forest" hiperparametry site:edu.pl` |

Synonimy i frazy rozszerzające, które są szczególnie ważne przy dalszym citation chasingu, to:

| Pojęcie | Synonimy / terminy spotykane w literaturze |
|---|---|
| heterogeniczność hiperparametrów | *hyperparameter diversity*, *hyperparameter heterogeneity*, *different configurations*, *parameter sampling*, *parameter pool*, *variable hyperparameters* |
| heterogeniczne drzewa | *heterogeneous trees*, *heterogeneous forest*, *diverse base learners*, *non-homogeneous ensemble* |
| losowanie per drzewo | *per-tree randomization*, *tree-wise sampling*, *tree-specific parameters*, *random parameter for each tree* |
| `max_features` | `mtry`, \(M\), \(K\), *random subspace size*, *number of candidate features* |
| `max_samples` | *bootstrap sample size*, *sampling ratio*, *bagging fraction*, \(m/n\), *subsample size*, *subagging* |
| `max_depth` | *tree depth*, *maximum depth*, *random depth*, *tree complexity* |
| `min_samples_leaf` | *node size*, *minimum leaf size*, *terminal node size* |
| diversity | *decorrelation*, *disagreement*, *ambiguity*, *double fault*, *Q statistic*, *prediction diversity*, *structural dissimilarity* |
| siła drzewa | *individual accuracy*, *base learner strength*, *single-tree error*, *individual predictive performance* |
| brak strojenia | *tuning-free*, *out-of-the-box*, *default configuration*, *reduced tuning reliance* |
| equal budget | *cost-aware comparison*, *compute budget*, *wall-clock budget*, *resource-constrained HPO*, *time-constrained tuning* |
| uśrednianie HP | *hyperparameter ensemble*, *ensembling configurations*, *model averaging over hyperparameters* |

W wyszukiwaniu pojawiły się także dwa potencjalnie interesujące tropy — *On Dynamic Selection of Subspace for Random Forest* oraz *ComboSplit: Combining Various Splitting Criteria for Building a Single Decision Tree* — ale nie udało mi się w dostępnych wynikach zweryfikować pełnych metadanych i źródła pierwotnego na poziomie wymaganym dla głównego korpusu. Wynik wyszukiwania dla pierwszej pracy opisuje dynamiczne losowanie wielkości podprzestrzeni atrybutów podczas podziałów RF, co czyni ją potencjalnie bliską Forest-RK; z tego względu warto traktować ją jako **trop bibliograficzny, a nie obecnie zweryfikowaną podstawę wniosku o stanie sztuki**. citeturn21search10

Całościowy stan dowodów na 18 października 2026 r. można więc streścić następująco: **pojedyncze wymiary heterogeniczności RF były już badane, a idea ensemble po hiperparametrach ma silne precedensy w innych rodzinach modeli; nadal jednak pozostaje dobrze uzasadniona przestrzeń na systematyczne zbadanie wspólnego, per-tree losowania wielu standardowych hiperparametrów CART, jego interakcji, kosztu, zależności od charakterystyki danych oraz relacji strength–bias–variance–diversity pod rygorystycznym equal-budget protocol.** citeturn17search0turn21search2turn21search0turn21search11turn19search1turn19search0turn18search0