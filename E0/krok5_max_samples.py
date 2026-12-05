"""E0, krok 5: rozmiar proby bootstrapowej BR w izolacji; pozostale parametry domyslne RF.

Na roboczym zakresie [0,7; 1]: jednostajny (A_p), trojkatny z moda w 1 i stale BR = 0,85.
Dolna granice uzasadnia LHS (krok 7).
Czesc "zakresy": BR jednostajnie na innych przedzialach, tez z BR > 1 (bootstrap wiekszy niz n):
[1; 1,3], [0,7; 1,3], [0,4; 1], [1; 1,6], [0,4; 1,6].

    python E0/krok5_max_samples.py                   # wszystkie czesci
    python E0/krok5_max_samples.py --czesc zakresy   # tylko zakresy BR
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # wspolne, warianty

import wspolne  # noqa: E402
from warianty import KROKI

if __name__ == "__main__":
    wspolne.cli(__doc__, KROKI["5"])
