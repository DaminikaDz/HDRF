"""E0, krok 1: zlozonosc drzewa (complexity) w izolacji; pozostale parametry domyslne RF.

1a  ksztalt rozkladu glebokosci (tylko tryb depth, lisc = 1, zakres [ceil(log2 n), D_full]):
    jednostajny, log z masa przy pelnym drzewie (A_p), waski (0,8 / 0,17 / 0,03 na D_full,
    D_full-1, D_full-2) i kontrola z plytkimi drzewami (jednostajny na {1, ..., D_full}).
1b  ksztalt rozkladu liscia (tylko tryb leaf, glebokosc bez limitu, zakres {1, ..., 5}):
    jednostajny, log-jednostajny (A_p), waski (0,8 / 0,17 / 0,03 na L = 1, 2, 3).
1c  oba ograniczenia naraz vs jedno na drzewo (tryb, P(depth) = 0,5); rozklady wybrane
    w 1a i 1b (domyslnie log i log; po analizie 1a/1b: --glebokosc / --lisc).

1a_granice  rozklad log, inna dolna granica d_min = ceil(c * log2 n), c in {0,5; 0,75; 1,5}.
1b_zakresy  rozklad log liscia na {1, ..., 10} i {1, ..., 20}.

    python E0/krok1_zlozonosc.py                    # wszystkie czesci
    python E0/krok1_zlozonosc.py --czesc a_granice b_zakresy
    python E0/krok1_zlozonosc.py --czesc a b
    python E0/krok1_zlozonosc.py --czesc c --glebokosc uniform --lisc narrow
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # wspolne, warianty

import wspolne  # noqa: E402
from warianty import KROKI, RF, k1c


def add_args(parser):
    parser.add_argument("--glebokosc", default="log_full", choices=("uniform", "log_full", "narrow"),
                        help="rozklad glebokosci w 1c (wybrany w 1a)")
    parser.add_argument("--lisc", default="log", choices=("uniform", "log", "narrow"),
                        help="rozklad liscia w 1c (wybrany w 1b)")


if __name__ == "__main__":
    wspolne.cli(__doc__, lambda a: {**KROKI["1"], "c": [RF] + k1c(a.glebokosc, a.lisc)}, add_args)
