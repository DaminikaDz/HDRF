# Źródła do przeglądu literatury

**Temat pracy:** Analiza heterogeniczności hiperparametrów drzew w lesie losowym (PW MiNI, 2026/2027).

Lista obejmuje 61 źródeł (pozycje 57–58 dopisane 26.10.2026, sekcja H7; pozycje 59–61 dopisane 27.10.2026, sekcja H8): 17 nowych (sekcje A–E, w tym uzupełnienia sekcji A o numerach 50–51), 7 prac z „Literatury pomocniczej” konspektu (sekcja F, numery 16–22), 2 podręczniki pomocnicze (sekcja G) oraz 30 pozycji z pogłębionego researchu i własnych poszukiwań (sekcja H, numery 25–49 i 52–56; raport: [../research/deep-research-report.md](../research/deep-research-report.md)). Na końcu sekcji H są też 2 tropy do sprawdzenia. Opisy wskazują, do której części pracy dane źródło się przydaje. Bibliografia w stylu APA 7, tak jak w konspekcie.

Powiązane pliki: [poradnik-czytania.md](poradnik-czytania.md) (co i w jakiej kolejności czytać) oraz [wstep-teoretyczny.md](wstep-teoretyczny.md) (wstęp teoretyczny z odnośnikami do tych numerów).

## A. Podstawy lasu losowego

### 1. Breiman (2001) – Random forests
Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324

Artykuł definiujący Random Forest. Zawiera ograniczenie błędu uogólnienia przez „siłę” pojedynczych drzew i korelację między nimi, co jest teoretycznym uzasadnieniem całej pracy: losowanie hiperparametrów per drzewo ma obniżyć korelację drzew bez dużej utraty ich siły. Obowiązkowy punkt wyjścia rozdziału teoretycznego.

### 2. Ho (1998) – Metoda losowych podprzestrzeni
Ho, T. K. (1998). The random subspace method for constructing decision forests. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 20*(8), 832–844. https://doi.org/10.1109/34.709601

Źródło idei losowania podzbiorów cech, z której wywodzi się parametr `max_features`. Przydatne przy opisie wariantu, w którym `max_features` jest losowany osobno dla każdego drzewa.

### 3. Biau i Scornet (2016) – Przegląd teorii lasów losowych
Biau, G., & Scornet, E. (2016). A random forest guided tour. *TEST, 25*(2), 197–227. https://doi.org/10.1007/s11749-016-0481-7

Przystępny przegląd wyników teoretycznych (zgodność, rola podpróbkowania, głębokości i `mtry`). Dobra pozycja do zbiorczego opisu stanu wiedzy i do zacytowania przy omawianiu wpływu poszczególnych hiperparametrów.

### 50. Breiman (1996) – Bagging
Breiman, L. (1996). Bagging predictors. *Machine Learning, 24*(2), 123–140. https://doi.org/10.1007/BF00058655

Artykuł wprowadzający bagging: drzewa uczone na próbkach bootstrapowych i uśredniane. Bezpośredni poprzednik RF i źródło jednego z dwóch mechanizmów losowości w lesie (rozmiar próbki, czyli nasz `max_samples`). Obowiązkowy w rozdziale teoretycznym. Dopisany 19.10.2026: był wymieniony w planie pracy, ale brakowało go na liście.

### 51. Friedman (2001) – Gradient boosting
Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics, 29*(5), 1189–1232. https://doi.org/10.1214/aos/1013203451

Podstawowa praca o gradient boostingu (MART). Dla nas tło: boosting to druga główna rodzina zespołów drzew, a Horn i in. [19] pokazali, że losowa głębokość pomaga w boostingu, a szkodzi w RF. Przyda się, żeby to zestawienie wyjaśnić w rozdziale teoretycznym.

## B. Metody pokrewne zwiększające różnorodność drzew (kandydaci na metody referencyjne)

### 4. Geurts, Ernst i Wehenkel (2006) – Extremely Randomized Trees
Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. *Machine Learning, 63*(1), 3–42. https://doi.org/10.1007/s10994-006-6226-1

Dodaje losowość na poziomie progów podziału, zamiast w hiperparametrach. Naturalny punkt odniesienia w eksperymentach (gotowa implementacja `ExtraTrees` w scikit-learn) i kontrast dla proponowanego mechanizmu: inne źródło losowości, podobny cel.

### 5. Rodríguez, Kuncheva i Alonso (2006) – Rotation Forest
Rodríguez, J. J., Kuncheva, L. I., & Alonso, C. J. (2006). Rotation forest: A new classifier ensemble method. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 28*(10), 1619–1630. https://doi.org/10.1109/TPAMI.2006.211

Zwiększa różnorodność przez losowe rotacje (PCA na podzbiorach cech) przy zachowaniu dokładności drzew. Praca zawiera też analizę różnorodność–dokładność (diagramy kappa-error), którą warto powtórzyć dla własnej metody.

## C. Różnorodność zespołu i jej pomiar

### 6. Kuncheva i Whitaker (2003) – Miary różnorodności
Kuncheva, L. I., & Whitaker, C. J. (2003). Measures of diversity in classifier ensembles and their relationship with the ensemble accuracy. *Machine Learning, 51*(2), 181–207. https://doi.org/10.1023/A:1022859003006

Standardowe zestawienie miar różnorodności (Q-statistic, korelacja, disagreement, double-fault, kappa, entropia itd.). Bezpośrednio do wyboru „miar różnorodności drzew” zapowiedzianych w celu pracy.

### 7. Brown, Wyatt, Harris i Yao (2005) – Metody tworzenia różnorodności
Brown, G., Wyatt, J., Harris, R., & Yao, X. (2005). Diversity creation methods: A survey and categorisation. *Information Fusion, 6*(1), 5–20. https://doi.org/10.1016/j.inffus.2004.04.004

Taksonomia sposobów wprowadzania różnorodności (dane, przestrzeń hipotez, sposób uczenia). Pozwala umiejscowić losowanie hiperparametrów per drzewo w uznanej klasyfikacji metod.

### 8. Wood i in. (2023) – Zunifikowana teoria różnorodności
Wood, D., Mu, T., Webb, A. M., Reeve, H. W. J., Luján, M., & Brown, G. (2023). A unified theory of diversity in ensemble learning. *Journal of Machine Learning Research, 24*(359), 1–49. https://jmlr.org/papers/v24/23-0041.html

Rozkład błędu zespołu na bias, wariancję i różnorodność dla wielu funkcji straty (także dla klasyfikacji). Daje nowoczesną, dobrze ugruntowaną definicję różnorodności, przydatną zarówno dla regresji, jak i klasyfikacji w części eksperymentalnej.

## D. Hiperparametry lasu losowego i ich strojenie

### 9. Probst, Wright i Boulesteix (2019) – Hiperparametry i strategie strojenia RF
Probst, P., Wright, M. N., & Boulesteix, A.-L. (2019). Hyperparameters and tuning strategies for random forest. *WIREs Data Mining and Knowledge Discovery, 9*(3), e1301. https://doi.org/10.1002/widm.1301

Najważniejszy przegląd dotyczący wpływu `mtry`, rozmiaru próby, `min.node.size`, kryterium podziału i liczby drzew, z przeglądem metod strojenia. Bezpośrednie oparcie dla doboru przestrzeni losowania hiperparametrów.

### 10. Probst, Boulesteix i Bischl (2019) – Tunability
Probst, P., Boulesteix, A.-L., & Bischl, B. (2019). Tunability: Importance of hyperparameters of machine learning algorithms. *Journal of Machine Learning Research, 20*(53), 1–32. https://jmlr.org/papers/v20/18-444.html

Empiryczna ocena (na zbiorach OpenML), ile zyskuje się na strojeniu poszczególnych hiperparametrów, w tym RF. Pomaga uzasadnić, które hiperparametry warto losować, i stanowi tło dla analizy ablacyjnej.

### 11. Duroux i Scornet (2018) – Podpróbkowanie i głębokość drzew
Duroux, R., & Scornet, E. (2018). Impact of subsampling and tree depth on random forests. *ESAIM: Probability and Statistics, 22*, 96–128. https://doi.org/10.1051/ps/2018008

Pokazuje teoretycznie i empirycznie, że rozmiar podpróby i głębokość drzew pełnią podobną, regularyzującą rolę. Ważne przy interpretacji wyników ablacji dla losowania `max_depth` i rozmiaru próbki bootstrapowej.

### 12. Mentch i Zhou (2020) – Losowość jako regularyzacja
Mentch, L., & Zhou, S. (2020). Randomization as regularization: A degrees of freedom explanation for random forest success. *Journal of Machine Learning Research, 21*(171), 1–36. https://jmlr.org/papers/v21/19-905.html

Wyjaśnia skuteczność RF tym, że losowość (np. małe `mtry`) działa jak regularyzacja zależna od poziomu szumu. Daje hipotezę do sprawdzenia: korzyść z heterogeniczności hiperparametrów może zależeć od stosunku sygnału do szumu w zbiorze.

### 13. Bergstra i Bengio (2012) – Random search
Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*, 281–305. https://jmlr.org/papers/v13/bergstra12a.html

Klasyczne uzasadnienie random search jako lepszego od grid search przy tym samym budżecie. Potrzebne przy opisie metod referencyjnych (RF strojony grid/random search przy porównywalnym budżecie).

## E. Benchmarki i protokół eksperymentalny

### 14. Bischl i in. (2021) – OpenML Benchmarking Suites
Bischl, B., Casalicchio, G., Feurer, M., Gijsbers, P., Hutter, F., Lang, M., Mantovani, R. G., van Rijn, J. N., & Vanschoren, J. (2021). OpenML benchmarking suites. In *Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks 1 (NeurIPS 2021)*. https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/c7e1249ffc03eb9ded908c236bd1996d-Abstract-round2.html

Opisuje m.in. zestaw OpenML-CC18, czyli gotowy, kuratorowany zbiór benchmarków klasyfikacyjnych. Uzasadnia wybór zbiorów danych w części eksperymentalnej.

### 15. Grinsztajn, Oyallon i Varoquaux (2022) – Benchmark danych tabelarycznych
Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? In *Advances in Neural Information Processing Systems 35 (NeurIPS 2022), Datasets and Benchmarks Track*. https://papers.nips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract-Datasets_and_Benchmarks.html

Proponuje benchmark zbiorów tabelarycznych dla klasyfikacji i regresji oraz protokół porównywania modeli przy losowym przeszukiwaniu hiperparametrów o ustalonym budżecie. Przydatne zarówno jako źródło zbiorów regresyjnych, jak i jako wzór porównania „przy równym koszcie strojenia”.

## F. Prace z konspektu (bezpośrednio o heterogenicznych lasach)

To najbliższe pokrewne prace: każda wprowadza do lasu jakieś dodatkowe źródło losowości lub zróżnicowania między drzewami. Sekcja „Uwagi o weryfikacji” na końcu dotyczy też tych pozycji.

### 16. Adnan i Islam (2015) – Losowy rozmiar próbki bootstrapowej
Adnan, M. N., & Islam, M. Z. (2015). Improving the random forest algorithm by randomly varying the size of the bootstrap samples for low dimensional data sets. In *ESANN 2015 Proceedings: European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning* (pp. 391–396). i6doc.com publication. https://www.esann.org/sites/default/files/proceedings/legacy/es2015-21.pdf

Dla każdego drzewa losowany jest odsetek unikalnych rekordów (60–80%), do którego dolosowuje się 30% duplikatów, więc próbka ma ok. 78–104% rozmiaru zbioru. Na 7 małych zbiorach UCI średnia dokładność wzrosła z 77,3% (zwykły RF) do 80,0%. Bezpośredni prekursor komponentu „różnicowanie rozmiaru próbki bootstrapowej” w naszej pracy. Słabość: tylko małe, niskowymiarowe zbiory i brak testów statystycznych, co warto podkreślić jako lukę.

### 17. Bader-El-Den (2014) – Self-adaptive heterogeneous random forest
Bader-El-Den, M. (2014). Self-adaptive heterogeneous random forest. In *2014 IEEE/ACS 11th International Conference on Computer Systems and Applications (AICCSA)* (pp. 640–646). IEEE. https://doi.org/10.1109/AICCSA.2014.7073259

Las złożony z drzew o różnych wartościach M (liczby cech rozważanych przy podziale, czyli `max_features`), dobieranych i selekcjonowanych algorytmem genetycznym na populacji mniejszych lasów. Pokazuje, że heterogeniczność `max_features` może pomóc, ale kosztem dodatkowej optymalizacji; nasza metoda losuje wartości bez strojenia, więc to dobry punkt kontrastu.

### 18. Bernard, Heutte i Adam (2008) – Forest-RK
Bernard, S., Heutte, L., & Adam, S. (2008). Forest-RK: A new random forest induction method. In D.-S. Huang, D. C. Wunsch II, D. S. Levine, & K.-H. Jo (Eds.), *Advanced intelligent computing theories and applications: With aspects of artificial intelligence* (Lecture Notes in Computer Science, Vol. 5227, pp. 430–437). Springer. https://doi.org/10.1007/978-3-540-85984-0_52

Pokazuje, że żadna z typowych wartości domyślnych K (`max_features`) nie jest zawsze najlepsza, i proponuje las, w którym K nie jest hiperparametrem, lecz jest losowane w trakcie budowy drzew. Wynik: co najmniej tak dobra dokładność jak RF z domyślnym K, bez strojenia. Najbliższy odpowiednik naszego wariantu z losowym `max_features`. Według pełnego tekstu K jest losowane **w każdym węźle** z przedziału [1, M] (rozkładu artykuł nie podaje), a nie per drzewo jak u nas. Rozszerzona wersja z regułą zależną od jakości cech jest w rozprawie autora [57].

### 19. Horn, Krabel, Tran, Groll i Jentsch (2026) – Losowa głębokość drzew
Horn, D., Krabel, T. M., Tran, T. N. T., Groll, A., & Jentsch, C. (2026). The impact of random tree depth–A novel randomization process for ensemble methods. *Computational Statistics, 41*, Article 25. https://doi.org/10.1007/s00180-025-01697-0 (wcześniejsza wersja: arXiv:2009.06078)

Głębokość każdego drzewa losowana jednostajnie z {1, …, d_upper}; warianty Random Depth Boosting (MART) i Random Depth Forest. Kluczowy wynik dla nas: w boostingu losowa głębokość pomaga, ale **w lesie losowym jest zwykle istotnie gorsza od zwykłego RF** (50 zbiorów regresyjnych i 50 klasyfikacyjnych z OpenML), choć skraca czas uczenia nawet o 40%. Wyjaśnienie autorów: płytkie drzewa wnoszą obciążenie (bias), którego uśrednianie nie usuwa. To najważniejszy wynik negatywny, z którym musimy się zmierzyć (np. losować głębokość z ograniczeniem od dołu albo łączyć z innymi źródłami losowości).

### 20. Kim, Kim i Kim (2026) – Asymetryczne ważenie cech (HRF)
Kim, Y. E., Kim, S. Y., & Kim, H. (2026). Asymmetric feature weighting for diversity-enhanced random forests. *Symmetry, 18*(1), Article 73. https://doi.org/10.3390/sym18010073

Heterogeneous Random Forest: prawdopodobieństwo wylosowania cechy maleje, jeśli wcześniejsze drzewa często używały jej blisko korzenia (pamięć między drzewami sterowana parametrami α i β). Daje bardziej zróżnicowane strukturalnie drzewa i lepsze wyniki na 52 zbiorach, ale traci przy dużym udziale cech szumowych. Świeża, bardzo pokrewna praca i kandydat na metodę porównawczą; dobry przykład raportowania różnorodności strukturalnej.

### 21. Maudes, Rodríguez, García-Osorio i García-Pedrajas (2012) – Random Feature Weights
Maudes, J., Rodríguez, J. J., García-Osorio, C., & García-Pedrajas, N. (2012). Random feature weights for decision tree ensemble construction. *Information Fusion, 13*(1), 20–30. https://doi.org/10.1016/j.inffus.2010.11.004

Każde drzewo dostaje losowy wektor wag cech, które modyfikują ocenę jakości podziału, więc drzewa „preferują” różne cechy. To inny sposób na różnicowanie drzew na poziomie całego drzewa (nie węzła), czyli koncepcyjnie bliski naszemu podejściu. Kandydat na metodę pokrewną w eksperymentach.

### 22. Zhao i in. (2023) – BoostTree i BoostForest
Zhao, C., Wu, D., Huang, J., Yuan, Y., Zhang, H.-T., Peng, R., & Shi, Z. (2023). BoostTree and BoostForest for ensemble learning. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 45*(7), 8110–8126. https://doi.org/10.1109/TPAMI.2022.3227370

BoostForest to las drzew BoostTree, w którym każde drzewo uczy się na próbce bootstrapowej, a jego parametry są **losowane z puli zadanej przez użytkownika** („parameter sampling”). To najbliższy znany nam odpowiednik losowania hiperparametrów per drzewo, choć dla innego typu drzewa. Na 35 zbiorach przewyższał RF, Extra-Trees, XGBoost i LightGBM. Warto zacytować jako dowód, że idea działa, i podkreślić, że nikt nie zbadał jej systematycznie (z ablacją) dla klasycznego RF.

## G. Podręczniki pomocnicze

### 23. Breiman, Friedman, Olshen i Stone (1984) – CART
Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). *Classification and regression trees*. Wadsworth.

Źródło algorytmu CART, na którym opierają się drzewa w scikit-learn. Cytować przy definicji drzewa decyzyjnego, kryteriów podziału (Gini, MSE) i parametrów zatrzymania. Czytać tylko wybrane fragmenty.

### 24. Hastie, Tibshirani i Friedman (2009) – The Elements of Statistical Learning
Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The elements of statistical learning: Data mining, inference, and prediction* (2nd ed.). Springer. https://doi.org/10.1007/978-0-387-84858-7

Rozdziały 7 (bias–wariancja, walidacja), 8.7 (bagging), 9.2 (drzewa) i 15 (lasy losowe) to najlepsze, darmowe (PDF na stronie autorów) wprowadzenie do teorii potrzebnej w pracy, w tym wzór na wariancję średniej skorelowanych drzew.

## H. Pozycje z pogłębionego researchu (18.10.2026)

Pozycje znalezione przez drugi model językowy w raporcie [deep-research-report.md](../research/deep-research-report.md), których nie było na liście. Przy każdej podano, czy udało się potwierdzić ją w sieci; status weryfikacji jest też zebrany w „Uwagach o weryfikacji” na końcu.

### H1. Bezpośrednie precedensy i wzmocnienie motywacji

#### 25. Adnan (2014) – Losowy rozmiar bootstrapu, wcześniejsza wersja ⚠️
Adnan, M. N. (2014). Improving the random forest algorithm by randomly varying the size of the bootstrap samples. In *2014 IEEE 15th International Conference on Information Reuse and Integration (IRI)*. IEEE. DOI podany w raporcie: 10.1109/IRI.2014.7051904 (**niepotwierdzony, patrz uwagi**).

Według raportu wcześniejsza wersja pomysłu z [16]: rozmiar próbki bootstrapowej losowany per drzewo, z naciskiem na dane niskowymiarowe. Jeśli istnieje, przesuwa datę pierwszeństwa tego pomysłu na 2014 r. i warto ją cytować obok [16]. **Nie udało się potwierdzić tej publikacji**, a wyszukiwanie DOI wskazało na przedmowę do materiałów konferencji IRI 2014, więc DOI może być błędny. Sprawdzić w IEEE Xplore przed cytowaniem.

#### 26. Gorishniy i in. (2026) – TabPack
Gorishniy, Y., Kotelnikov, A., Rubachev, I., & Babenko, A. (2026). TabPack: Efficient hyperparameter ensembles for tabular deep learning. In *Proceedings of the 43rd International Conference on Machine Learning (ICML 2026)*, Proceedings of Machine Learning Research, Vol. 306. https://proceedings.mlr.press/v306/gorishniy26a.html (arXiv:2607.05380)

W jednym uruchomieniu trenuje wiele sieci MLP z różnymi, losowanymi hiperparametrami i składa z nich zespół; użytkownik podaje zakresy zamiast jednej dostrojonej konfiguracji. Na danych tabelarycznych domyślny TabPack dorównuje intensywnie strojonym metodom przy dużo mniejszym koszcie strojenia. To najświeższe i najmocniejsze potwierdzenie naszej filozofii („zespół po hiperparametrach zamiast strojenia”), choć dla MLP, nie dla drzew. Do wstępu i motywacji.

#### 27. Wenzel, Snoek, Tran i Jenatton (2020) – Hyperparameter ensembles
Wenzel, F., Snoek, J., Tran, D., & Jenatton, R. (2020). Hyperparameter ensembles for robustness and uncertainty quantification. In *Advances in Neural Information Processing Systems 33 (NeurIPS 2020)* (pp. 6514–6527). https://proceedings.neurips.cc/paper/2020/hash/481fbfa59da2581098e841b7afc122f1-Abstract.html

Zespoły sieci różniące się nie tylko inicjalizacją, ale też hiperparametrami (random search + wybór członków zespołu). Różnorodność hiperparametrów dodatkowo poprawia dokładność i kalibrację. Klasyczne źródło idei, że wyniki strojenia można złożyć w zespół, zamiast wybierać zwycięzcę. Do motywacji.

#### 28. Lévesque, Gagné i Sabourin (2016) – Bayesowska optymalizacja dla zespołów
Lévesque, J.-C., Gagné, C., & Sabourin, R. (2016). Bayesian hyperparameter optimization for ensemble learning. In *Proceedings of the 32nd Conference on Uncertainty in Artificial Intelligence (UAI 2016)* (pp. 437–446). AUAI Press. https://proceedings.mlr.press/r14/levesque16a.html (arXiv:1605.06394)

Stroi hiperparametry kolejnego członka zespołu z uwzględnieniem modeli już w nim obecnych. Wygrywa z najlepszym pojedynczym modelem i z prostym zespołem z wyników optymalizacji. Argument, że konfiguracje najlepsze w pojedynkę nie muszą tworzyć najlepszego zespołu. Do dyskusji.

#### 29. Gashler, Giraud-Carrier i Martinez (2008) – Mały heterogeniczny zespół drzew
Gashler, M., Giraud-Carrier, C., & Martinez, T. (2008). Decision tree ensemble: Small heterogeneous is better than large homogeneous. In *2008 Seventh International Conference on Machine Learning and Applications (ICMLA)* (pp. 900–905). IEEE. https://doi.org/10.1109/ICMLA.2008.154

Łączy drzewa budowane różnymi algorytmami (różne kryteria podziału) zamiast jednego dużego, jednorodnego lasu. Mały heterogeniczny zespół dorównuje dużemu RF i lepiej znosi nieistotne cechy. Bliskie naszemu losowaniu `criterion`, więc warto ją zacytować przy tym wariancie.

#### 49. Cheng, Katuwal, Suganthan i Qiu (2017) – Heterogeniczny zespół lasów
Cheng, W. X., Katuwal, R., Suganthan, P. N., & Qiu, X. (2017). A heterogeneous ensemble of trees. In *2017 IEEE Symposium Series on Computational Intelligence (SSCI)*. IEEE. https://doi.org/10.1109/SSCI.2017.8285445

Porównuje drzewa i ich zespoły (bagging, RF, Extra Trees, Rotation Forest, boosting) na zbiorach UCI i proponuje *Heterogeneous Ensemble of Trees*: las złożony w równych proporcjach z drzew RF, Rotation Forest i Extra Trees, z głosami ważonymi błędem OOB. Uzyskuje najlepszą średnią rangę. Heterogeniczność dotyczy tu **algorytmu budowy drzewa**, a nie hiperparametrów, podobnie jak w [29]. Dla nas: przykład innego poziomu różnicowania drzew i źródło pomysłu na ważenie drzew błędem OOB (por. [41]). Dodana przez Mateusza 19.10.2026; opis na podstawie abstraktu.

#### 52. Gaïffas, Merad i Yu (2021) – WildWood
Gaïffas, S., Merad, I., & Yu, Y. (2021). *WildWood: A new random forest algorithm* (arXiv:2109.08010). arXiv. https://arxiv.org/abs/2109.08010

Las typu RF, w którym próbki OOB służą nie tylko do oceny, ale do lepszej predykcji: każde drzewo przewiduje średnią ze **wszystkich swoich poddrzew** (wersji przyciętych na różnych głębokościach), ważoną wykładniczo według błędu na OOB. Średnią liczy się dokładnie i szybko algorytmem *context tree weighting*; histogramy przyspieszają szukanie podziałów. Wyniki konkurencyjne wobec RF i XGBoost. Dla nas: alternatywa dla losowania `max_depth` [19] – zamiast losować złożoność drzewa, uśrednia po wszystkich złożonościach z wagami dopasowanymi do danych. Do przeglądu literatury przy głębokości i do dyskusji. Implementacja w Pythonie: pakiet `wildwood` (https://wildwood.readthedocs.io/). Dodana 19.10.2026.

#### 42. Wang, Wang, Lei, Chen, Lin i Nie (2025) – BiOPIC-forest ⚠️ preprint
Wang, Q., Wang, F., Lei, H., Chen, B., Lin, Z., & Nie, F. (2025). *Decision forest with fast-determined optimal parameter intervals of base learners* [Preprint, not peer reviewed]. SSRN. https://ssrn.com/abstract=5586611

Najbliższa nam praca, jaką znamy. Autorzy nazywają nasz mechanizm *algorithmic parameter perturbation*: drzewa w lesie mają różne wartości hiperparametru, żeby zwiększyć różnorodność. Metoda BiOPIC dzieli zakres parametru na podprzedziały (np. 16 przedziałów logarytmicznych), bisekcją i testem t na zbiorze walidacyjnym wybiera najlepsze podprzedziały, a potem buduje po N/|I*| drzew w każdym z nich. Wyniki: dokładność jak przy grid search przy ok. połowie czasu, lepiej niż RF i kilka lasów skośnych na 8 zbiorach klasyfikacyjnych (80 drzew). **Różnice wobec nas:** (1) losują tylko **jeden** hiperparametr (λ w drzewach BDTKS, czyli wielowymiarowych drzewach z podziałem k-means, nie CART); (2) zakres jest **strojony** na walidacji, a nie ustalony z góry; (3) tylko klasyfikacja, 8 zbiorów, bez bootstrapu, bez miar różnorodności, bez ablacji i testów statystycznych na wielu zbiorach. W „future work” zapowiadają rozszerzenie na wiele hiperparametrów naraz, więc trzeba śledzić kolejne wersje. Do przeglądu literatury i do sformułowania luki badawczej. Przeczytane w całości 19.10.2026 (PDF od Mateusza).

### H2. Teoria randomizacji i rozmiar próbki

#### 30. Liu i Mazumder (2025) – Randomizacja zmniejsza bias i wariancję
Liu, B., & Mazumder, R. (2025). Randomization can reduce both bias and variance: A case study in random forests. *Journal of Machine Learning Research, 26*. https://jmlr.org/papers/v26/24-0255.html (arXiv:2402.12668)

Pokazuje, że losowość w RF (zwłaszcza `mtry`) może zmniejszać nie tylko wariancję, ale też bias względem baggingu, a korzyść zależy od stosunku sygnału do szumu. Uzupełnia [1] i [12]: w ablacji warto rozdzielać bias, wariancję i korelację, a nie patrzeć tylko na różnorodność.

#### 31. Martínez-Muñoz i Suárez (2010) – Optymalny rozmiar próbki w baggingu
Martínez-Muñoz, G., & Suárez, A. (2010). Out-of-bag estimation of the optimal sample size in bagging. *Pattern Recognition, 43*(1), 143–152. https://doi.org/10.1016/j.patcog.2009.05.010

Bada bagging z próbkami *m* z *n* (ze zwracaniem i bez) i dobiera *m/n* na podstawie błędu OOB. Optymalny rozmiar próbki zależy od zbioru i często jest mniejszy od standardowego. Uzasadnienie losowania `max_samples` jako ułamka *n* i dobry punkt kontrastu (jeden dobrany rozmiar vs losowy per drzewo).

#### 32. Liewlom, Liewlom i Seekuka (2026) – Zakres sensownej głębokości RF
Liewlom, P., Liewlom, S., & Seekuka, J. (2026). Boundary of the maximum depth hyperparameters of the random forest leading to the highest accuracy discovered by single-tree techniques. *International Journal of Computational Intelligence Systems*. https://doi.org/10.1007/s44196-026-01501-x

Wyznacza zakres `max_depth` (i udziału baggingu), w którym RF osiąga najlepszą dokładność, na podstawie pojedynczego drzewa; 10 zbiorów medycznych. Nie losuje głębokości, ale wspiera wniosek z [19]: zakres losowania `max_depth` trzeba ograniczyć od dołu. Wolumin i numer artykułu do uzupełnienia ze strony wydawcy.

### H3. Selekcja i ważenie drzew, miary różnorodności

#### 33. Khan i in. (2020) – Zespół optymalnych drzew
Khan, Z., Gul, A., Perperoglou, A., Miftahuddin, M., Mahmoud, O., Adler, W., & Lausen, B. (2020). Ensemble of optimal trees, random forest and random projection ensemble classification. *Advances in Data Analysis and Classification, 14*(1), 97–116. https://doi.org/10.1007/s11634-019-00364-9

Wybiera do zespołu tylko drzewa dobre według OOB i wnoszące różnorodność (Brier score). Mniejszy las przy podobnej jakości. Pomysł na rozszerzenie: jeśli losowanie hiperparametrów daje też słabe drzewa, prosta selekcja OOB może poprawić las bez strojenia. Lista autorów wg repozytorium Uniwersytetu Essex; potwierdzić przed cytowaniem.

#### 34. Hassen i in. (2023) – D2TS, przycinanie lasu przez różnorodność
Hassen, H. R., Zain Alabdeen, Y., Sharma, M., & Gaber, M. M. (2023). D2TS: A dual diversity tree selection approach to pruning of random forests. *International Journal of Machine Learning and Cybernetics, 14*, 467–481. https://doi.org/10.1007/s13042-022-01644-1

Grupuje drzewa według zachowania predykcyjnego i zostawia reprezentantów; na 19 zbiorach usuwa do ok. 99% drzew bez utraty jakości. Narzędzie do sprawdzenia, czy drzewa z różnymi hiperparametrami są różne funkcjonalnie, a nie tylko z nazwy. Strony i wolumin do potwierdzenia.

#### 41. Autorzy do uzupełnienia (2026) – fCWRFO, ważenie drzew per klasa
[Autorzy do uzupełnienia]. (2026). Fractional class-specific weighted random forest optimization. *Information Fusion*, Article 104689. https://doi.org/10.1016/j.inffus.2026.104689

Zamiast równych głosów każde drzewo dostaje osobną wagę zaufania dla każdej klasy, a wagi są optymalizowane spadkiem gradientu ułamkowego rzędu (α = 1 to zwykły gradient). Na 40 zbiorach UCI poprawia dokładność i stabilność względem RF i klasycznych schematów ważenia. Inne podejście do zróżnicowania lasu: różnicuje wpływ gotowych drzew na wynik, a nie sposób ich budowy. Do przeglądu literatury jako metoda pokrewna i do dyskusji jako możliwe rozszerzenie (ważenie drzew po losowaniu hiperparametrów, gdy część drzew wychodzi słabsza). Dodana przez Mateusza 19.10.2026; abstrakt przeczytany, autorów i woluminu nie udało się odczytać (ScienceDirect blokuje automatyczny dostęp).

#### 35. Krogh i Vedelsby (1995) – Dekompozycja niejednoznaczności
Krogh, A., & Vedelsby, J. (1995). Neural network ensembles, cross validation, and active learning. In G. Tesauro, D. Touretzky, & T. Leen (Eds.), *Advances in Neural Information Processing Systems 7* (pp. 231–238). MIT Press.

Pierwotne źródło *ambiguity decomposition*: błąd zespołu = średni błąd członków − rozrzut ich predykcji. Wzór z sekcji 7 [wstep-teoretyczny.md](wstep-teoretyczny.md) warto cytować właśnie z tej pracy. Główna miara różnorodności w części regresyjnej.

### H4. Benchmarki i protokół porównań

#### 36. Fischer, Harutyunyan, Feurer i Bischl (2023) – OpenML-CTR23
Fischer, S. F., Harutyunyan, L., Feurer, M., & Bischl, B. (2023). OpenML-CTR23 – A curated tabular regression benchmarking suite. In *AutoML Conference 2023 (Workshop Track)*. https://openml.org/search?type=study&id=353 (opis: https://mcml.ai/publications/fhf+23/)

35 kuratorowanych zadań regresyjnych z kryteriami doboru; regresyjny odpowiednik OpenML-CC18 [14]. Razem z CC18 daje gotową parę benchmarków klasyfikacja–regresja do naszych eksperymentów.

#### 37. Erickson i in. (2025) – TabArena
Erickson, N., Purucker, L., Tschalzev, A., Holzmüller, D., Desai, P. M., Salinas, D., & Hutter, F. (2025). *TabArena: A living benchmark for machine learning on tabular data* (arXiv:2506.16791). arXiv. https://arxiv.org/abs/2506.16791

„Żywy” benchmark danych tabelarycznych z jawnym uwzględnieniem walidacji, strojenia i zespołów. Opcjonalna dodatkowa walidacja albo źródło nowoczesnych metod referencyjnych. Lista autorów podana z pamięci; sprawdzić na arXiv.

#### 38. Demšar (2006) – Testy statystyczne na wielu zbiorach
Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research, 7*, 1–30. https://jmlr.org/papers/v7/demsar06a.html

Standard porównań wielu metod na wielu zbiorach: test Friedmana z testem post hoc (Nemenyi), wykres różnic krytycznych, test Wilcoxona dla par. Była w planie pracy, a brakowało jej na liście. Do metodyki eksperymentów.

#### 39. Benavoli, Corani, Demšar i Zaffalon (2017) – Bayesowskie porównania
Benavoli, A., Corani, G., Demšar, J., & Zaffalon, M. (2017). Time for a change: A tutorial for comparing multiple classifiers through Bayesian analysis. *Journal of Machine Learning Research, 18*(77), 1–36. https://jmlr.org/papers/v18/16-305.html

Alternatywa dla testów częstościowych: prawdopodobieństwo, że metoda jest lepsza, gorsza albo praktycznie równoważna (ROPE). Przydatne, jeśli różnice między naszym lasem a RF okażą się małe.

#### 40. Sivaprasad i in. (2020) – Koszt strojenia w benchmarkach
Sivaprasad, P. T., Mai, F., Vogels, T., Jaggi, M., & Fleuret, F. (2020). Optimizer benchmarking needs to account for hyperparameter tuning. In *Proceedings of the 37th International Conference on Machine Learning (ICML 2020)*, Proceedings of Machine Learning Research, Vol. 119 (pp. 9036–9045). https://proceedings.mlr.press/v119/sivaprasad20a.html

Pokazuje, że ranking metod zmienia się po doliczeniu kosztu strojenia. Dotyczy optymalizatorów sieci, ale argument przenosi się wprost na nas: koszt grid/random search trzeba w całości doliczyć do RF strojonego. Do uzasadnienia porównania „przy równym budżecie”.

### H5. Z bibliografii BiOPIC-forest [42]

Pozycje wybrane z listy literatury pracy [42]; uzasadnienie wyboru w [biopic-forest-analiza.md](../research/biopic-forest-analiza.md#6-ich-bibliografia-co-warto-sprawdzić). Opisy bibliograficzne przepisane z [42]; streszczenia oparte na tytułach i opisie w [42], pełnych tekstów jeszcze nie czytaliśmy.

#### 43. Wang, Wang, Li, Jiang, Ren i Nie (2023) – Schemat doboru wymiaru podprzestrzeni
Wang, Q., Wang, F., Li, Z., Jiang, P., Ren, F., & Nie, F. (2023). Efficient random subspace decision forests with a simple probability dimensionality setting scheme. *Information Sciences, 638*, Article 118993.

Las losowych podprzestrzeni, w którym liczba losowanych cech (odpowiednik `max_features`) jest ustalana prostym schematem probabilistycznym zamiast strojenia. Potencjalnie bardzo bliskie Forest-RK [18] i naszemu losowaniu `max_features`; z pełnego tekstu sprawdzić, czy wymiar jest losowany per drzewo, per węzeł, czy wyznaczany raz. Ci sami autorzy co [42].

#### 44. Adnan, Ip, Bewong i Islam (2021) – BDF
Adnan, M. N., Ip, R. H. L., Bewong, M., & Islam, M. Z. (2021). BDF: A new decision forest algorithm. *Information Sciences, 569*, 687–705.

Balanced Decision Forest: równoważy dwa źródła różnorodności, bootstrap (poziom danych) i podzbiory cech (poziom atrybutów). Kontynuacja linii Adnana [16], [25]. Przyda się przy dyskusji o interakcji `max_samples` i `max_features`.

#### 45. Sun, Wang, Li, Wang, Zhang i Liang (2024) – Wybór drzew według siły i korelacji
Sun, Z., Wang, G., Li, P., Wang, H., Zhang, M., & Liang, X. (2024). An improved random forest based on the classification accuracy and correlation measurement of decision trees. *Expert Systems with Applications, 237*(Part B), Article 121549.

Zostawia w lesie drzewa o wyższej dokładności i niższej korelacji, czyli wprost optymalizuje dwa składniki ograniczenia Breimana [1]. Przydatne do interpretacji wyników przez pryzmat siła–korelacja i jako kolejny przykład selekcji drzew obok [33], [34].

#### 46. Banfield, Hall, Bowyer i Kegelmeyer (2005) – Miary różnorodności i przerzedzanie zespołu
Banfield, R. E., Hall, L. O., Bowyer, K. W., & Kegelmeyer, W. P. (2005). Ensemble diversity measures and their application to thinning. *Information Fusion, 6*(1), 49–62. https://doi.org/10.1016/j.inffus.2004.04.005

Proponuje miarę różnorodności (*percentage correct diversity measure*) i używa jej do przerzedzania zespołów baggingu i RF. Uzupełnia Kunchevę i Whitaker [6] o zastosowanie miar właśnie do lasów.

#### 47. Rokach (2016) – Przegląd lasów decyzyjnych
Rokach, L. (2016). Decision forest: Twenty years of research. *Information Fusion, 27*, 111–125. https://doi.org/10.1016/j.inffus.2015.06.005

Przegląd metod budowy lasów decyzyjnych z 20 lat. Do rozdziału teoretycznego i jako ramy dla przeglądu literatury.

#### 48. Caruana, Niculescu-Mizil, Crew i Ksikes (2004) – Selekcja zespołu z biblioteki modeli
Caruana, R., Niculescu-Mizil, A., Crew, G., & Ksikes, A. (2004). Ensemble selection from libraries of models. In *Proceedings of the 21st International Conference on Machine Learning (ICML 2004)* (p. 18). ACM. https://doi.org/10.1145/1015330.1015432

Klasyka: z biblioteki setek modeli o różnych algorytmach i hiperparametrach zachłannie wybiera się zespół. Wczesne źródło idei „zespół z wielu konfiguracji zamiast jednej najlepszej”, obok [27] i [28]; ta sama metoda działa dziś w AutoML.

### H6. Z bibliografii i otoczenia Horna i in. [19]

Pozycje 54 i 56 pochodzą z listy literatury [19]. Pozycję 53 znaleziono, szukając prac o głębokości drzew w RF obok [19], a 55 jest cytowana w [53]. Prac cytujących [19] nie udało się jeszcze znaleźć (wersja czasopiśmiennicza wyszła na początku 2026 r., a Google Scholar i Semantic Scholar są z tego środowiska niedostępne); warto to sprawdzić w ResearchRabbit (*Later Work*) albo w Google Scholar („Cytowane przez”).

#### 53. Zhou i Mentch (2023) – Kiedy przycinać drzewa w lesie losowym
Zhou, S., & Mentch, L. (2023). Trees, forests, chickens, and eggs: When and why to prune trees in a random forest. *Statistical Analysis and Data Mining: The ASA Data Science Journal, 16*(1), 45–64. (arXiv:2103.16700)

Traktuje głębokość drzew jako regularyzację całego lasu: lasy z płytszymi drzewami są lepsze przy niskim stosunku sygnału do szumu, a przy wysokim wygrywają pełne drzewa. Pokazuje też, że skoki jakości przypisywane interpolacji (*double descent*) wynikają ze zwykłego uśredniania. Ważne dla nas z dwóch powodów: (1) częściowo równoważy wynik negatywny [19], bo płytkie drzewa nie zawsze szkodzą, zależy to od szumu; (2) daje hipotezę do eksperymentów: zysk z losowania `max_depth` powinien zależeć od poziomu szumu w danych (to samo przewiduje [12]). Kontynuacja [12] tych samych autorów.

#### 54. Segal (2004) – Benchmarki i regresyjny las losowy
Segal, M. R. (2004). *Machine learning benchmarks and random forest regression*. Center for Bioinformatics and Molecular Biostatistics, University of California, San Francisco. https://escholarship.org/uc/item/35x3v9t4

Jedna z pierwszych prac pokazujących, że w regresji ograniczanie rozmiaru drzew (liczby podziałów, minimalnego rozmiaru węzła) poprawia RF na zbiorach, na których pełne drzewa się przeuczają. Historyczne uzasadnienie, że `max_depth` i `min_samples_split` to hiperparametry, które w RF mają znaczenie. Cytowana w [19] i [53].

#### 55. Lin i Jeon (2006) – Las losowy jako adaptacyjne najbliższe sąsiedztwo
Lin, Y., & Jeon, Y. (2006). Random forests and adaptive nearest neighbors. *Journal of the American Statistical Association, 101*(474), 578–590. https://doi.org/10.1198/016214505000001230

Opisuje RF jako ważoną metodę najbliższych sąsiadów i pokazuje, że rozmiar liścia (`min_samples_leaf`) steruje kompromisem bias–wariancja, a rośnięcie drzew do końca nie jest w ogólności optymalne. Teoretyczne tło dla losowania `min_samples_leaf` i `max_depth`. Do rozdziału teoretycznego, przeglądowo.

#### 56. Mingers (1989) – Porównanie miar wyboru podziału
Mingers, J. (1989). An empirical comparison of selection measures for decision-tree induction. *Machine Learning, 3*(4), 319–342. https://doi.org/10.1023/A:1022645801436

Klasyczne porównanie kryteriów wyboru podziału (m.in. zysku informacji i Gini). Wniosek: wybór miary ma niewielki wpływ na dokładność drzewa, ale zmienia jego strukturę. Przyda się przy wariancie z losowym `criterion`: jeśli kryteria dają podobnie dokładne, a strukturalnie różne drzewa, to losowanie kryterium może zwiększać różnorodność bez dużej straty siły.

### H7. Z lektury Horna i in. [19] i Forest-RK [18]

Pozycja 57 to rozszerzona wersja Forest-RK z rozprawy pierwszego autora [18]; 58 jest cytowana w [19].

#### 57. Bernard (2009) – Rozprawa doktorska o lasach losowych (Forest-RK kierowany jakością cech)
Bernard, S. (2009). *Forêts aléatoires : De l'analyse des mécanismes de fonctionnement à la construction dynamique* [Rozprawa doktorska, Université de Rouen]. HAL. https://theses.hal.science/tel-00598441

Rozprawa pierwszego autora Forest-RK [18] (promotor L. Heutte), po francusku. W rozdziale 3 bada wpływ K (`max_features`) na 20 zbiorach i pokazuje, że √M zawodzi na zbiorach z dużym udziałem słabo dyskryminujących cech. Proponuje wersję Forest-RK, w której rozkład K w węźle zależy od zysku informacyjnego cech: N(√M, ⌈M/50⌉), a przy dominacji słabych cech rozkład jednostajny na {1, …, M}. W perspektywach wprost proponuje wariant z K losowanym raz na drzewo oraz badanie wpływu K na siłę i korelację drzew, czyli dwa elementy naszej pracy. Do 3.1 (precedens) i 4.3 (reguła rozkładu `max_features` zależna od danych).

#### 58. Bühlmann i Yu (2002) – Analiza baggingu i subagging
Bühlmann, P., & Yu, B. (2002). Analyzing bagging. *The Annals of Statistics, 30*(4), 927–961. https://doi.org/10.1214/aos/1031689014

Teoretyczna analiza baggingu; pokazuje m.in., że subagging (podpróbki bez zwracania, np. o połowie rozmiaru) daje dokładność zbliżoną do baggingu przy mniejszym koszcie. Do 4.3: decyzja, czy rozmiar próbki drzewa (`max_samples`) losujemy z bootstrapem, czy jako podpróbkę bez zwracania.

### H8. Dobór i losowanie liczby cech K (`max_features`)

Pozycje dopisane 27.10.2026 przez Mateusza. Wszystkie dotyczą K, czyli tego samego hiperparametru co Forest-RK [18] i rozprawa [57].

#### 59. Bernard, Heutte i Adam (2009) – Wpływ K na dokładność lasu losowego
Bernard, S., Heutte, L., & Adam, S. (2009). Influence of hyperparameters on random forest accuracy. In J. A. Benediktsson, J. Kittler, & F. Roli (Eds.), *Multiple classifier systems: 8th International Workshop, MCS 2009* (Lecture Notes in Computer Science, Vol. 5519, pp. 171–180). Springer. https://doi.org/10.1007/978-3-642-02326-2_18 (wersja autorska: HAL hal-00436358)

Bada wpływ K w Forest-RI. Wniosek z abstraktu: domyślne wartości K z literatury (np. √M) są zwykle bliskie optymalnych, ale na części zbiorów wszystkie są wyraźnie gorsze od optimum. Za kluczowy czynnik autorzy uznają informatywność cech. To prawdopodobnie artykułowa wersja analizy z rozdz. 3 rozprawy [57] (do sprawdzenia przy lekturze). Do 2.3 lub 3.1 (K domyślne nie zawsze wystarcza) oraz 4.3 (reguła rozkładu `max_features` zależna od jakości cech).

#### 60. Adnan (2014) – Dynamiczny dobór rozmiaru podprzestrzeni cech
Adnan, M. N. (2014). On dynamic selection of subspace for random forest. In X. Luo, J. X. Yu, & Z. Li (Eds.), *Advanced data mining and applications: 10th International Conference, ADMA 2014* (Lecture Notes in Computer Science, Vol. 8933, pp. 370–379). Springer. https://doi.org/10.1007/978-3-319-14717-8_29

K losowane w każdym węźle z przedziału, którego granice zależą od tego, jaką część próbki drzewa stanowią dane w węźle. Według abstraktu i opisu w pracy FastForest (arXiv:2004.02423) K **rośnie** w głąb drzewa, np. k = int(log₂(M·|D|/|D_i|)) + 1, gdzie |D_i| to liczba obserwacji w węźle. Uzasadnienie: w mniejszych węzłach mniej cech jest związanych z klasą, więc trzeba losować więcej kandydatów. Autor raportuje zysk głównie na danych z małą liczbą dobrych cech lub wysokim wymiarem. Do 3.1 (wariant Forest-RK, w którym K zależy od głębokości) i 4.3 (argument z pokryciem cech, ta sama intuicja co nasza reguła pokrycia).

#### 61. Kyrillidis i Zouzias (2014) – Niejednostajne losowanie cech w zespołach drzew
Kyrillidis, A., & Zouzias, A. (2014). Non-uniform feature sampling for decision tree ensembles. In *2014 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)* (pp. 4548–4552). IEEE. https://doi.org/10.1109/ICASSP.2014.6854463 (arXiv:1403.5877)

Zamiast losować cechy z równymi prawdopodobieństwami, losuje je proporcjonalnie do statystyk z macierzy danych: leverage scores albo norm kolumn. Według abstraktu daje to lepszy wynik niż jednostajne losowanie cech i wynik porównywalny z RF. Zmienia się tu *które* cechy są losowane, a nie *ile*, więc to inna oś niż K. Do 3.2 (inne źródła losowości) i 4.3 (alternatywa dla zależnego od danych rozkładu `max_features`: zamiast zwiększać K przy słabych cechach, można zwiększyć szansę wylosowania dobrych).

### Tropy do sprawdzenia (niezweryfikowane)

Raport sam oznacza je jako niepotwierdzone. Nie cytować przed odnalezieniem pełnego tekstu.
- ~~**On Dynamic Selection of Subspace for Random Forest**~~: potwierdzona, teraz pozycja 60.
- **ComboSplit: Combining Various Splitting Criteria for Building a Single Decision Tree**: łączenie kryteriów podziału w jednym drzewie, potencjalnie ważne dla wariantu z losowym `criterion`. Brak potwierdzonych metadanych.

## Uwagi o weryfikacji

- Dane bibliograficzne pozycji 8, 10, 11, 12, 14 i 15 oraz opisy pozycji 16, 17, 18, 19, 20 i 22 sprawdzono na stronach wydawców (JMLR, Numdam, NeurIPS, Springer, MDPI, ESANN, arXiv). Opis pozycji 21 (Maudes i in.) i sposób losowania K w pozycji 18 podano z pamięci, więc warto je potwierdzić w pełnym tekście. Pozostałe to klasyczne, często cytowane prace podane według znanych danych; automatyczne sprawdzenie DOI w Crossref nie było możliwe z tego środowiska, więc warto je kliknąć przed wstawieniem do bibliografii.
- Numer artykułu (359) dla Wood i in. (2023) oraz dokładny link w pozycji 15 warto potwierdzić na stronie wydawcy.
- **Sekcja H (18.10.2026):** w sieci potwierdzono istnienie i podstawowe dane pozycji 26, 30, 32, 33, 34, 36 i 40 (strony wydawców, PMLR, JMLR, arXiv, repozytoria uczelni). Pozycje 27, 28, 29, 31, 35, 38 i 39 to znane, często cytowane prace podane według znanych danych (dla 29 potwierdzono istnienie w repozytorium BYU). Bezpośrednie sprawdzenie DOI w Crossref nie było możliwe z tego środowiska.
- **Pozycja 25 (Adnan 2014) jest niepewna:** nie znaleziono jej w sieci, a DOI z raportu wskazuje w wynikach wyszukiwania na przedmowę do materiałów IRI 2014. Przed cytowaniem sprawdzić w IEEE Xplore; jeśli nie istnieje, cytować tylko [16].
- Strony, wolumin lub autorzy do uzupełnienia: 32 (wolumin, numer artykułu), 33 (lista autorów), 34 (strony), 37 (lista autorów).
- **Pozycja 41:** DOI i tytuł potwierdzone (DOI prowadzi do ScienceDirect, artykuł S1566253526005658). Autorów i wolumin uzupełnić ze strony wydawcy.
- **Pozycje 43–48 (19.10.2026):** opisy przepisane z bibliografii [42]. Istnienie 43, 47 i 48 potwierdzone w sieci (repozytorium NWPU, strona autora, ICML 2004). DOI dla 46, 47 i 48 podane według znanych danych, bez sprawdzenia w Crossref; dla 43, 44 i 45 DOI nie ustalono (uzupełnić ze ScienceDirect).
- **Pozycja 49:** dane bibliograficzne i DOI podane przez Mateusza; strony do uzupełnienia z IEEE Xplore.
- **Pozycja 52:** autorzy i arXiv potwierdzone. Wersja czasopiśmiennicza (prawdopodobnie *IEEE Transactions on Information Theory*, 2023) niepotwierdzona; przed cytowaniem sprawdzić i w razie potrzeby zamienić na nią.
- **Pozycje 53–56 (19.10.2026):** 54 i 56 przepisane z bibliografii [19] (strona Springer). Dla 53 dane czasopisma potwierdzone w CV autorki i w repozytorium NSF PAR, DOI nie ustalono (uzupełnić ze strony Wiley). Dla 54 potwierdzono stronę w eScholarship, dla 55 DOI w serwisie SUFE; wolumin i numer 55 (101(474)) podane według znanych danych. Opisy 53 i 54 oparte na abstraktach; opisy 55 i 56 podane z pamięci, pełnych tekstów nie czytaliśmy.
- **Pozycje 57–58 (26.10.2026):** 57 potwierdzona w HAL (tel-00598441, Université de Rouen, 2009, promotor L. Heutte); czytaliśmy fragmenty rozdz. 2 i 3. 58 przepisana z bibliografii [19]; DOI podany według znanych danych, bez sprawdzenia w Crossref.
- **Pozycje 59–61 (27.10.2026):** dane podane przez Mateusza i sprawdzone w sieci. 59: tytuł, autorzy i MCS 2009, s. 171–180 potwierdzone w HAL i DBLP; numer tomu LNCS (5519) i redaktorzy według znanych danych. 60: autor i DOI potwierdzone na stronie Springer Professional, strony 370–379 w DBLP; redaktorzy tomu według znanych danych; pełnego tekstu nie czytaliśmy, a opis metody oparto na abstrakcie i pracy FastForest. 61: autorzy i arXiv:1403.5877 potwierdzone; miejsce publikacji (ICASSP 2014), strony i DOI podane przez Mateusza, nie udało się ich potwierdzić w sieci (sprawdzić w IEEE Xplore).
