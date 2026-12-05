"""E0, krok 6: zlozony HDRF A_p na 16 zbiorach deweloperskich: A_p vs RF domyslny, RF ze srodka
i ET ze srodka (ten sam kod co E1: e1.run_fold), protokol krokow 1-5 (B = 150, 10 foldow).

Wyniki: results/E0/B<B>_F<foldy>/krok6_ap/<task_id>_{curves,folds}.csv. Gdy kroki 1-5 wskaza
inne rozklady niz w A_p, tu dopisujemy alternatywne zestawy i wybieramy najlepszy.

    python E0/krok6_ap.py [--trees 150] [--folds 10]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # wspolne, warianty

import argparse

import pandas as pd

import wspolne  # noqa: E402
from e1 import MODELS, run_fold

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=int, nargs="*", default=wspolne.TASKS)
    parser.add_argument("--trees", type=int, default=wspolne.N_TREES)
    parser.add_argument("--folds", type=int, default=wspolne.N_FOLDS)
    args = parser.parse_args()
    out = wspolne.results_dir(args.trees, args.folds) / "krok6_ap"
    out.mkdir(parents=True, exist_ok=True)
    grid = {k for k in wspolne.K_GRID if k <= args.trees} | {args.trees}
    for task_id in args.tasks:
        if (out / f"{task_id}_folds.csv").exists():
            continue
        task = wspolne.load_e0_task(task_id)
        meta = {"task_id": task_id, "dataset": task.name, "task_type": task.task_type}
        curves, folds = [], []
        for fold in range(args.folds):
            c, f = run_fold(task, fold, args.trees, grid)
            curves += [{**meta, **r} for r in c]
            folds += [{**meta, **r} for r in f]
        pd.DataFrame(curves).to_csv(out / f"{task_id}_curves.csv", index=False)
        pd.DataFrame(folds).to_csv(out / f"{task_id}_folds.csv", index=False)
        last = pd.DataFrame(curves)
        last = last[last.k == args.trees].groupby("model")[wspolne.MAIN[task.task_type]].mean()
        print(f"{task.name}: " + ", ".join(f"{m} {last[m]:.4g}" for m in MODELS), flush=True)
