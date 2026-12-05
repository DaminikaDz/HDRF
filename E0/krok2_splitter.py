"""E0, krok 2: splitter w izolacji, razem z wyborem K; pozostale parametry domyslne RF.

Siatka P(random) = pi w {0, 0,5, 1} x K w {mniejsze, p}; mniejsze K = sqrt(p) w klasyfikacji
(domyslne RF) i p/3 w regresji (Breiman). pi = 0 z domyslnym K to RF domyslny.
Pytania: czy mieszanka 0,5 jest lepsza od czystych typow i czy K = p kompensuje losowy prog.

    python E0/krok2_splitter.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # wspolne, warianty

import wspolne  # noqa: E402
from warianty import K2, RF

if __name__ == "__main__":
    wspolne.cli(__doc__, {"": [RF] + K2})
