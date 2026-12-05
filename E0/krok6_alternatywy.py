"""E0, krok 6b: alternatywne zestawy A_p (te same zbiory, foldy i bootstrapy co kroki 1-5).

Kazdy wariant to pelny A_p z jedna zmiana, wybrana na podstawie krokow 1-5:
- A_p (odniesienie, domyslny SamplingConfig);
- A_p z jednostajnym rozkladem glebokosci (1a);
- A_p z ograniczeniami naraz, D i L log-jednostajne (1c).
Najlepszy zestaw idzie do LHS (krok 7). Kolejne alternatywy dopisujemy w warianty.K6.
Czesc "ablacja": A_p bez jednej grupy naraz (wklad grupy w polaczeniu z pozostalymi).
Porownanie z RF ze srodka i ET ze srodka: krok6_ap.py.

    python E0/krok6_alternatywy.py [--lista]          # wszystkie czesci
    python E0/krok6_alternatywy.py --czesc ablacja   # tylko ablacja
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # wspolne, warianty

import wspolne  # noqa: E402
from warianty import KROKI  # noqa: E402

if __name__ == "__main__":
    wspolne.cli(__doc__, KROKI["6"])
