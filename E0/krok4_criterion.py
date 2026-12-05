"""E0, krok 4: losowanie samego kryterium podzialu; pozostale parametry domyslne RF.

Spodziewany efekt bliski zeru; kryterium zostaje w A_p, jesli nie szkodzi (wklad w polaczeniu
z innymi grupami sprawdzi ablacja na pelnej puli zbiorow).
Czesc "entropia" (kontrola, tylko klasyfikacja): stala entropia vs losowane kryterium, czyli czy
zysk daje mieszanka kryteriow, czy sama entropia.

    python E0/krok4_criterion.py                    # wszystkie czesci
    python E0/krok4_criterion.py --czesc entropia   # tylko kontrola z entropia
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # wspolne, warianty

import wspolne  # noqa: E402
from warianty import KROKI

if __name__ == "__main__":
    wspolne.cli(__doc__, KROKI["4"])
