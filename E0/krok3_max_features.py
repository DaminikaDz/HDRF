"""E0, krok 3: rozklad K (max_features) razem ze splitterem pi = 0,5 z kroku 2.

Rozklady blisko p na roboczym zakresie [p/2, p]: K = p z prawd. 0,65 i reszta jednostajnie
(A_p) albo log-jednostajnie (A_p sprzed 25.11), jednostajny na [p/2, p] bez osobnej masy w p,
odwrocony log (masa przy p). Odniesienie: stale K = p (krok 2). Pozostale parametry domyslne RF.
Dolna granice p/2 i mase w p uzasadnia LHS (krok 7). Dodatkowo odwrocony log na calym [1, p].
Czesc "bez_splittera": losowane tylko K (splitter best): wokol domyslnego (sqrt(p) / p/3),
jednostajnie i odwrocony log na [1, p], rozklad K z A_p; odniesienie: stale K = p (krok 2).

    python E0/krok3_max_features.py                          # wszystkie czesci
    python E0/krok3_max_features.py --czesc bez_splittera
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # wspolne, warianty

import wspolne  # noqa: E402
from warianty import KROKI

if __name__ == "__main__":
    wspolne.cli(__doc__, KROKI["3"])
