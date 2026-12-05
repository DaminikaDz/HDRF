"""E0, krok 7: LHS (Latin hypercube sampling, hipersescian lacinski) stalych A_p z BR = 1.

Wspolny LHS 6 stalych (rozklady z krokow 1-6 bez zmian):
pi = P(splitter random) [0,1; 0,9], w = P(K = p) [0,3; 0,9], a (K >= p/a) [1,5; 4],
P(depth) [0,2; 0,8], c (d_min = ceil(c * log2 n)) [0,5; 1,2], L_max {2..15} (skala log).
30 konfiguracji (warianty.lhs_configs, ziarno 2026) + A_p z BR = 1 + RF domyslny; protokol E0.
Pierwszy LHS (stary A_p, osobny protokol): archiwum/lhs_pierwszy*.py, results/kalibracja_*.

Dwa etapy:
1) przesiew na 5 foldach:          python E0/krok7_lhs.py --folds 5
2) najlepsze + A_p na 10 foldach:  python E0/krok7_lhs.py --folds 10 --tylko "7: LHS03" "7: LHS17"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # wspolne, warianty

import wspolne  # noqa: E402
from warianty import AP_BR1, KROKI, RF  # noqa: E402


def add_args(parser):
    parser.add_argument("--tylko", nargs="*", help="tylko te konfiguracje LHS (+ RF i A_p z BR = 1)")


def parts(args):
    variants = KROKI["7"][""]
    if args.tylko:
        unknown = set(args.tylko) - {v.name for v in variants}
        if unknown:
            raise SystemExit(f"nieznane konfiguracje: {sorted(unknown)}")
        variants = [RF, AP_BR1] + [v for v in variants if v.name in args.tylko]
    return {"": variants}


if __name__ == "__main__":
    wspolne.cli(__doc__, parts, add_args)
