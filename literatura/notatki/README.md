# Notatki do pracy

Jeden plik na jeden rozdział pracy, z numeracją według [plan-pracy.md](../../plan/plan-pracy.md). Wewnątrz pliku nagłówki odpowiadają podrozdziałom, a wpisy idą w kolejności, w jakiej planujemy ich użyć. Plik rozdziału powstaje dopiero wtedy, gdy mamy do niego treść.

Numery źródeł w nawiasach kwadratowych, np. [24], odpowiadają pozycjom w [zrodla.md](../zrodla.md).

## Format wpisu

```
### Krótki tytuł
- **Treść:** co mówi źródło (fakt, wzór, wynik).
- **Źródło:** [nr] skrót, podrozdział / wzór / rysunek.
- **Użycie:** gdzie i po co użyjemy tego w pracy (także w innych rozdziałach).
```

Wpis trafia do rozdziału, w którym użyjemy go po raz pierwszy. Kolejne miejsca użycia są wymienione w polu „Użycie”.

## Przerobione źródła

| # | Pozycja | Rozdziały |
|---|---|---|
| 24 | Hastie i in., *ESL* (rozdz. 7.2–7.3, 8.7, 9.2, 15) | 2, 4 |
| 19 | Horn i in. 2026, Random Depth Forest (całość) | 2, 3 |
| 18 | Bernard i in. 2008, Forest-RK (całość) + rozprawa Bernarda 2009 [57] (fragmenty rozdz. 2 i 3) | 3, 4 |
| 16 | Adnan i Islam 2015, losowy rozmiar próbki (całość) | 3, 4 |

## Do przerobienia

Według [poradnik-czytania.md](../poradnik-czytania.md) (stan z 19.10.2026). W obrębie etapu kolejność jak w poradniku. ★ to priorytet.

| Etap | Pozycje |
|---|---|
| 1. Fundamenty | [1] Breiman 2001 ★★★, [50] Breiman 1996 ★★, [51] Friedman 2001 ★, [23] CART ★, [3] Biau i Scornet ★★, [47] Rokach ★★ |
| 2. Hiperparametry lasu | [9] Probst i in. ★★★, [53] Zhou i Mentch ★★★, [10] Tunability ★★, [11] Duroux i Scornet ★★, [12] Mentch i Zhou ★★, [13] Bergstra i Bengio ★★, [30] Liu i Mazumder ★★, [32] Liewlom i in. ★★, [2] Ho ★, [54] Segal ★, [55] Lin i Jeon ★, [56] Mingers ★ |
| 3. Prace podobne do naszej | ★★★: [42] BiOPIC-forest, [22] BoostForest, [26] TabPack; ★★: [17] Bader-El-Den, [43] Wang i in. 2023, [31] Martínez-Muñoz i Suárez, [20] HRF, [21] RFW, [4] Extra Trees, [27] Wenzel i in., [41] fCWRFO, [45] Sun i in., [59] Bernard i in. 2009 (wpływ K), [60] Adnan 2014 (K zależne od węzła); ★: [61] Kyrillidis i Zouzias, [44] BDF, [25] Adnan 2014, [29] Gashler i in., [49] Cheng i in., [52] WildWood, [5] Rotation Forest, [28] Lévesque i in., [48] Caruana i in., [33] Khan i in., [34] D2TS |
| 4. Różnorodność | [6] Kuncheva i Whitaker ★★★, [8] Wood i in. ★★, [7] Brown i in. ★, [46] Banfield i in. ★, [35] Krogh i Vedelsby ★ |
| 5. Benchmarki i protokół | [15] Grinsztajn i in. ★★, [14] OpenML-CC18 ★★, [36] OpenML-CTR23 ★★, [38] Demšar ★★, [39] Benavoli i in. ★, [40] Sivaprasad i in. ★, [37] TabArena ★ |
