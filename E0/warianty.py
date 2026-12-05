"""E0: rejestr wariantow krokow 1-6. Opis toku rozumowania: E0/README.md.

Zasada krokow 1-5: losujemy tylko badana grupe (albo pare grup), pozostale parametry maja
wartosci domyslne RF (K = sqrt(p) w klasyfikacji / p w regresji, splitter best, kryterium
gini / squared_error, pelne drzewa, BR = 1), chyba ze opis mowi inaczej.
Zakresy losowania sa robocze (jak w A_p); ich dokladne granice uzasadnia LHS w kroku 7.
"""

from dataclasses import replace

from hdrf import SamplingConfig
from wspolne import Variant

# Stary domyslny A_p: BR ~ U[0,7; 1] (domyslne w pakiecie jest teraz BR = 1).
BASE = SamplingConfig(bootstrap_bounds=(0.7, 1.0))


def k_full(task_type, p):
    """K = p w obu zadaniach."""
    return {"max_features": p}


def k_small(task_type, p):
    """Mniejsze K: sqrt(p) w klasyfikacji (domyslne RF), p/3 w regresji (Breiman)."""
    return {} if task_type == "classification" else {"max_features": max(1, p // 3)}


RF = Variant("RF domyslny", (), opis="punkt odniesienia: HDRF bez losowania = RF ze scikit-learn")
AP = Variant("A_p", ("complexity", "criterion", "max_features", "max_samples", "splitter"), BASE,
             opis="pelny HDRF A_p (domyslny SamplingConfig)")

# ---------------------------------------------------------------- krok 1: zlozonosc
# 1a: tylko tryb depth (P(depth) = 1), lisc = 1, zakres [d_min, D_full], d_min = ceil(log2 n).
DEPTH = SamplingConfig(depth_mode_prob=1.0)
K1A = [
    Variant("1a: glebokosc jednostajna", ("complexity",), replace(DEPTH, depth_distribution="uniform"),
            opis="D jednostajnie na {d_min, ..., D_full}"),
    Variant("1a: glebokosc log", ("complexity",), replace(DEPTH, depth_distribution="log_full"),
            opis="D_full + 1 - D ~ LogUnif{1..m}: masa przy pelnym drzewie (A_p)"),
    Variant("1a: glebokosc waska", ("complexity",), replace(DEPTH, depth_distribution="narrow"),
            opis="D = D_full / D_full-1 / D_full-2 z prawd. 0,8 / 0,17 / 0,03 (promotor)"),
    Variant("1a: glebokosc jednostajna od 1", ("complexity",),
            replace(DEPTH, depth_distribution="uniform", depth_low_coef=0.0),
            opis="kontrola: D jednostajnie na {1, ..., D_full} (Horn i in.), z plytkimi drzewami"),
]
# 1a, czesc "granice": rozklad log (A_p), inna dolna granica d_min = ceil(c * log2 n).
K1A_GRANICE = [
    Variant(f"1a: glebokosc log, d_min = {c:g} log n".replace(".", ","), ("complexity",),
            replace(DEPTH, depth_distribution="log_full", depth_low_coef=c),
            opis=f"jak 1a log, ale d_min = ceil({c:g} * log2 n)")
    for c in (0.5, 0.75, 1.5)
]
# 1b: tylko tryb leaf (P(depth) = 0), glebokosc bez limitu, zakres {1, ..., 5}.
LEAF = SamplingConfig(depth_mode_prob=0.0, leaf_max=5)
K1B = [
    Variant("1b: lisc jednostajny", ("complexity",), replace(LEAF, leaf_distribution="uniform"),
            opis="L jednostajnie na {1, ..., 5}"),
    Variant("1b: lisc log", ("complexity",), replace(LEAF, leaf_distribution="log"),
            opis="L ~ LogUnif{1..5}, P(L=1) = 0,39 (A_p)"),
    Variant("1b: lisc waski", ("complexity",), replace(LEAF, leaf_distribution="narrow"),
            opis="L = 1 / 2 / 3 z prawd. 0,8 / 0,17 / 0,03 (promotor)"),
]
# 1b, czesc "zakresy": rozklad log (A_p) na szerszych zakresach {1, ..., L_max}.
K1B_ZAKRESY = [
    Variant(f"1b: lisc log, L_max = {m}", ("complexity",), replace(LEAF, leaf_distribution="log", leaf_max=m),
            opis=f"L ~ LogUnif{{1..{m}}}")
    for m in (10, 20)
]


def k1c(depth="log_full", leaf="log"):
    """1c: oba ograniczenia naraz vs jedno na drzewo (tryb z P(depth) = 0,5), rozklady z 1a i 1b."""
    cfg = replace(BASE, depth_distribution=depth, leaf_distribution=leaf)
    tag = f"(D {depth}, L {leaf})"
    return [
        Variant(f"1c: naraz {tag}", ("complexity",), replace(cfg, complexity_scheme="joint"),
                opis="kazde drzewo: max_depth i min_samples_leaf jednoczesnie"),
        Variant(f"1c: tryb 50/50 {tag}", ("complexity",), replace(cfg, depth_mode_prob=0.5),
                opis="kazde drzewo: max_depth (prawd. 0,5) albo min_samples_leaf"),
    ]


# ---------------------------------------------------------------- krok 2: splitter x K
def k2_variant(pi, k):
    fixed = k_full if k == "p" else k_small
    k_name = "K=p" if k == "p" else "K=sqrt(p) | p/3"
    randomize = ("splitter",) if pi > 0 else ()
    return Variant(f"2: pi={pi:g}, {k_name}", randomize, replace(BASE, splitter_random_prob=pi), fixed,
                   opis=f"P(random) = {pi:g}, K stale: {'p' if k == 'p' else 'sqrt(p) (klas.) / p/3 (regr.)'}")


K2 = [k2_variant(pi, k) for k in ("small", "p") for pi in (0.0, 0.5, 1.0)]

# ---------------------------------------------------------------- krok 3: rozklad K przy pi = 0,5
SPLIT = replace(BASE, splitter_random_prob=0.5)
K3 = [
    k2_variant(0.5, "p"),  # odniesienie: stale K = p
    Variant("3: K = p (0,65), reszta jednostajnie", ("splitter", "max_features"), SPLIT,
            opis="K = p z prawd. 0,65, reszta jednostajnie na {ceil(p/2), ..., p-1} (A_p)"),
    Variant("3: K = p (0,65), reszta log", ("splitter", "max_features"),
            replace(SPLIT, features_distribution="log"),
            opis="K = p z prawd. 0,65, reszta log-jednostajnie na [p/2, p) (A_p sprzed 25.11)"),
    Variant("3: K jednostajnie na [p/2, p]", ("splitter", "max_features"),
            replace(SPLIT, features_full_prob=0.0, features_distribution="uniform_full"),
            opis="K jednostajnie na {ceil(p/2), ..., p}, bez osobnej masy w p"),
    Variant("3: K odwrocony log na [p/2, p]", ("splitter", "max_features"),
            replace(SPLIT, features_full_prob=0.0, features_distribution="reverse_log"),
            opis="p + 1 - K ~ LogUnif: masa przy p, malejaca w dol do p/2"),
    Variant("3: K odwrocony log na [1, p]", ("splitter", "max_features"),
            replace(SPLIT, features_full_prob=0.0, features_distribution="reverse_log", features_down=float("inf")),
            opis="p + 1 - K ~ LogUnif{1..p}: masa przy p, caly zakres"),
]
# 3, czesc "bez_splittera": losowane tylko K, splitter best (reszta jak w RF).
NOSPLIT = replace(BASE, features_full_prob=0.0)
K3_BEZ_SPLITTERA = [
    Variant("3b: K wokol domyslnego", ("max_features",), replace(NOSPLIT, features_distribution="around_default"),
            opis="K ~ U[sqrt(p)/2, 2 sqrt(p)] (klas.) / U[p/6, 2p/3] (regr.)"),
    Variant("3b: K jednostajnie na [1, p]", ("max_features",),
            replace(NOSPLIT, features_distribution="uniform_full", features_down=float("inf")),
            opis="K ~ U{1, ..., p}"),
    Variant("3b: K odwrocony log na [1, p]", ("max_features",),
            replace(NOSPLIT, features_distribution="reverse_log", features_down=float("inf")),
            opis="p + 1 - K ~ LogUnif{1..p}"),
    Variant("3b: K jak w A_p", ("max_features",), BASE,
            opis="K = p z prawd. 0,65, reszta U[p/2, p) (A_p), bez losowego splittera"),
]

# ---------------------------------------------------------------- krok 4: kryterium
K4 = [Variant("4: kryterium losowane", ("criterion",), BASE,
              opis="jednostajnie gini/entropy albo squared_error/friedman_mse")]
# Kontrola (tylko klasyfikacja): czy zysk daje mieszanka kryteriow, czy sama entropia.
K4_ENTROPIA = Variant("4: entropia stale", (), BASE, lambda t, p: {"criterion": "entropy"},
                      opis="kontrola: kazde drzewo z entropia, bez losowania (tylko klasyfikacja)",
                      task_types=("classification",))

# ---------------------------------------------------------------- krok 5: BR
K5 = [
    Variant("5: BR jednostajnie [0,7; 1]", ("max_samples",), BASE, opis="BR ~ U[0,7; 1] (A_p)"),
    Variant("5: BR trojkatny, moda 1", ("max_samples",),
            replace(BASE, bootstrap_distribution="triangular_high"),
            opis="gestosc rosnie liniowo do 1 na [0,7; 1]"),
    Variant("5: BR = 0,85 stale", (), BASE, lambda t, p: {"max_samples": 0.85},
            opis="srodek zakresu, bez losowania"),
]

# Zakresy BR (rozklad jednostajny); BR > 1: bootstrap wiekszy niz n (ze zwracaniem).
K5_ZAKRESY = [
    Variant(f"5: BR jednostajnie [{lo:g}; {hi:g}]".replace(".", ","), ("max_samples",),
            replace(BASE, bootstrap_bounds=(lo, hi)), opis=f"BR ~ U[{lo:g}; {hi:g}]")
    for lo, hi in ((1.0, 1.3), (0.7, 1.3), (0.4, 1.0), (1.0, 1.6), (0.4, 1.6))
]

# ---------------------------------------------------------------- krok 6: alternatywne A_p
# Pelny A_p z jedna zmiana wzgledem domyslnego SamplingConfig; reszta jak w A_p.
FULL = AP.randomize
K6 = [
    AP,
    Variant("6: A_p, glebokosc jednostajna", FULL, replace(BASE, depth_distribution="uniform"),
            opis="jak A_p, ale D jednostajnie na {d_min, ..., D_full} (zwyciezca 1a)"),
    Variant("6: A_p, ograniczenia naraz", FULL, replace(BASE, complexity_scheme="joint"),
            opis="jak A_p (D log, L log), ale kazde drzewo ma max_depth i min_samples_leaf jednoczesnie"),
    Variant("6: A_p bez BR i bez losowania K", tuple(g for g in FULL if g not in ("max_samples", "max_features")),
            BASE, k_full, opis="jak A_p, ale BR = 1 i K = p stale (wnioski z ablacji)"),
    Variant("6: A_p, BR jednostajnie [1; 1,3]", FULL, replace(BASE, bootstrap_bounds=(1.0, 1.3)),
            opis="jak A_p, ale BR ~ U[1; 1,3] (bootstrap wiekszy niz n; krok 5, zakresy)"),
    Variant("6: A_p, BR jednostajnie [0,7; 1,3]", FULL, replace(BASE, bootstrap_bounds=(0.7, 1.3)),
            opis="jak A_p, ale BR ~ U[0,7; 1,3] (symetrycznie wokol 1; krok 5, zakresy)"),
    Variant("6: A_p bez BR, K odwrocony log na [1, p]", tuple(g for g in FULL if g != "max_samples"),
            replace(BASE, features_full_prob=0.0, features_distribution="reverse_log", features_down=float("inf")),
            opis="jak A_p z BR = 1, ale p + 1 - K ~ LogUnif{1..p} (krok 3)"),
]
RF_SRODKA = Variant("6: RF ze srodka A_p", (), BASE, center_of=AP,
                    opis="RF ze srodka A_p jak w E1: K i BR = mediany A_p, max_leaf_nodes = mediana lisci A_p")

# Ablacja: pelny A_p bez jednej grupy; grupa wylaczona ma wartosc domyslna RF (pelne drzewa,
# splitter best, gini / squared_error, BR = 1), poza K: stale K = p (wartosc modalna A_p), bo
# K = sqrt(p) przy losowym progu mieszaloby dwie zmiany naraz (krok 2).
GROUP_NAMES = {"complexity": "zlozonosci", "splitter": "splittera", "max_features": "losowania K",
               "criterion": "kryterium", "max_samples": "BR"}
K6_ABLACJA = [
    Variant(f"6: A_p bez {label}", tuple(g for g in FULL if g != group), BASE,
            k_full if group == "max_features" else None,
            opis=f"jak A_p, ale bez losowania {group}" + (" (K = p stale)" if group == "max_features" else ""))
    for group, label in GROUP_NAMES.items()
]

# ---------------------------------------------------------------- krok 7: LHS stalych A_p
# Ostateczny A_p przed LHS: A_p z BR = 1 (wnioski z krokow 5 i 6).
AP_BR1 = next(v for v in K6_ABLACJA if v.name == "6: A_p bez BR")
# A_p asymetryczny (wnioski z LHS, krok 7): klasyfikacja woli mniej losowych progow i wiekszych lisci,
# regresja - malych lisci i czestszego trybu glebokosci. Pozostale stale jak w A_p (bez wplywu w LHS).
AP_ASYM = Variant("6: A_p asymetryczny", AP_BR1.randomize,
                  replace(AP_BR1.config, splitter_random_prob=0.35, leaf_max=10),
                  config_reg=replace(AP_BR1.config, depth_mode_prob=0.7, leaf_max=3),
                  opis="A_p z BR = 1; klas.: pi = 0,35, L_max = 10; regr.: P(depth) = 0,7, L_max = 3")
LHS_SEED, LHS_N = 2026, 30
# Zakresy 6 stalych; L_max losowane w skali log (ciagle w [ln 2, ln 16)) i zaokraglane w dol: {2..15}.
LHS_RANGES = {"pi": (0.1, 0.9), "w": (0.3, 0.9), "a": (1.5, 4.0),
              "p_depth": (0.2, 0.8), "c": (0.5, 1.2), "leaf_max": (2, 15)}


def lhs_configs(n=LHS_N, seed=LHS_SEED):
    """n konfiguracji LHS (Latin hypercube) 6 stalych A_p z BR = 1: (nazwa, stale, SamplingConfig)."""
    import numpy as np
    from scipy.stats import qmc
    scaled = dict(LHS_RANGES, leaf_max=(np.log(2), np.log(16)))
    lows, highs = zip(*scaled.values())
    unit = qmc.LatinHypercube(d=len(scaled), seed=seed, optimization="random-cd").random(n)
    out = []
    for i, (pi, w, a, p_depth, c, log_leaf) in enumerate(qmc.scale(unit, lows, highs)):
        const = {"pi": float(pi), "w": float(w), "a": float(a), "p_depth": float(p_depth),
                 "c": float(c), "leaf_max": int(min(15, np.floor(np.exp(log_leaf))))}
        cfg = replace(BASE, splitter_random_prob=const["pi"], features_full_prob=const["w"],
                      features_down=const["a"], depth_mode_prob=const["p_depth"],
                      depth_low_coef=const["c"], leaf_max=const["leaf_max"])
        out.append((f"7: LHS{i:02d}", const, cfg))
    return out


K7 = [Variant(name, AP_BR1.randomize, cfg,
              opis=", ".join(f"{k}={v:.3g}" for k, v in const.items()))
      for name, const, cfg in lhs_configs()]

KROKI = {
    "1": {"a": [RF] + K1A, "b": [RF] + K1B, "c": [RF] + k1c(),
          "a_granice": [RF, K1A[1]] + K1A_GRANICE, "b_zakresy": [RF, K1B[1]] + K1B_ZAKRESY},
    "2": {"": [RF] + K2},
    "3": {"": [RF] + K3, "bez_splittera": [RF, k2_variant(0.0, "p")] + K3_BEZ_SPLITTERA},
    "4": {"": [RF] + K4, "entropia": [RF] + K4 + [K4_ENTROPIA]},
    "5": {"": [RF] + K5, "zakresy": [RF, K5[0]] + K5_ZAKRESY},
    "6": {"": [RF, RF_SRODKA] + K6, "ablacja": [RF, AP, RF_SRODKA] + K6_ABLACJA,
          "asymetryczny": [RF, AP_BR1, AP_ASYM]},
    "7": {"": [RF, AP_BR1] + K7},
}
