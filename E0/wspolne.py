"""E0: wspolny protokol krokow 1-6 (16 zbiorow deweloperskich, wspolne ziarna, wznawianie).

Wariant = HDRF z wybranymi grupami losowanymi (`randomize`), stalymi rozkladow
(`SamplingConfig`) i wartosciami parametrow nielosowanych (`fixed`; domyslnie wartosci RF
ze scikit-learn: K = sqrt(p) / p, best, gini / squared_error, pelne drzewa, BR = 1).
"RF domyslny" to HDRF bez losowania (randomize = ()), czyli las rownowazny RandomForest
ze scikit-learn, z tymi samymi bootstrapami co pozostale warianty (porownania parami).

Protokol: 16 zbiorow deweloperskich, 10 oryginalnych foldow OpenML, B = 150 drzew
(krzywe z E1 stabilizuja sie wczesniej), ziarno foldu 42 + fold. Miary przy k = 50, 100, 150.
Wynik wariantu na zbiorze: results/E0/B<B>_F<foldy>/<wariant>/<task_id>.csv (wiersz na fold x k).
Ten sam wariant uzyty w kilku krokach liczy sie raz. Analiza: python wyniki.py e0.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # katalog HDRF
sys.path[:0] = [str(ROOT), str(ROOT / "E0")]
os.chdir(ROOT)

import argparse  # noqa: E402
import re  # noqa: E402
import unicodedata  # noqa: E402
from collections.abc import Callable  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from time import perf_counter  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data_loader import load_e0_task  # noqa: E402
from e1 import evaluate  # noqa: E402
from hdrf import HDRFClassifier, HDRFRegressor, SamplingConfig  # noqa: E402
from hdrf.center import marginal_medians  # noqa: E402
from hdrf.sampling import default_params  # noqa: E402

BASE_SEED = 42
# 16 zbiorow deweloperskich, od najtanszych (jak w kalibracji).
TASKS = (361055, 361077, 361070, 361278, 361275, 361065, 361082, 361085, 361097, 361074,
         361282, 361279, 361079, 361068, 361274, 361292)
N_TREES, N_FOLDS = 150, 10
K_GRID = (50, 100, 150)
MAIN = {"classification": "log_loss", "regression": "rmse"}


@dataclass(frozen=True)
class Variant:
    name: str
    randomize: tuple[str, ...] = ()
    config: SamplingConfig = field(default_factory=SamplingConfig)
    # (task_type, p) -> fixed_params dla parametrow nielosowanych; None = domyslne RF
    fixed: Callable[[str, int], dict] | None = None
    opis: str = ""
    task_types: tuple[str, ...] = ("classification", "regression")  # zadania, na ktorych liczymy wariant
    # RF ze srodka wariantu center_of (jak w E1): K i BR = mediany rozkladow center_of,
    # max_leaf_nodes = mediana liczby lisci drzew center_of w tym samym foldzie (z jego wynikow).
    center_of: "Variant | None" = None
    center_splitter: str = "best"
    config_reg: SamplingConfig | None = None  # inna konfiguracja w regresji (A_p asymetryczny); None = config

    def config_for(self, task_type: str) -> SamplingConfig:
        return self.config_reg if task_type == "regression" and self.config_reg else self.config


def slug(name: str) -> str:
    """Nazwa katalogu wariantu (ASCII)."""
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9.=]+", "_", text).strip("_")


def results_dir(n_trees=N_TREES, n_folds=N_FOLDS) -> Path:
    return ROOT / "results" / "E0" / f"B{n_trees}_F{n_folds}"


def variant_file(variant, task_id, n_trees=N_TREES, n_folds=N_FOLDS) -> Path:
    return results_dir(n_trees, n_folds) / slug(variant.name) / f"{task_id}.csv"


def center_params(variant, task, X_tr, fold, n_trees, n_folds):
    """Parametry RF ze srodka variant.center_of w foldzie (jak empirical_center, limit='leaves')."""
    ref = pd.read_csv(variant_file(variant.center_of, task.task_id, n_trees, n_folds))
    leaves = ref[(ref.fold == fold) & (ref.k == n_trees)].median_leaves.iloc[0]
    n, p = X_tr.shape
    center = default_params(task.task_type, n, p)
    center.update(marginal_medians(task.task_type, n, p, variant.center_of.config, seed=BASE_SEED + fold))
    center.pop("mode")
    center.pop("min_samples_split")
    center["max_leaf_nodes"] = max(2, int(round(leaves)))
    return {**center, "splitter": variant.center_splitter}


def run_variant(variant, task, n_trees, n_folds):
    clf = task.task_type == "classification"
    labels = np.unique(task.y) if clf else None
    Model = HDRFClassifier if clf else HDRFRegressor
    grid = {k for k in K_GRID if k <= n_trees} | {n_trees}
    fixed = variant.fixed(task.task_type, task.X.shape[1]) if variant.fixed else None
    rows = []
    for fold in range(n_folds):
        X_tr, X_te, y_tr, y_te = task.get_fold(fold)
        center = {}
        if variant.center_of:
            fixed = center = center_params(variant, task, X_tr, fold, n_trees, n_folds)
        t0 = perf_counter()
        model = Model(n_estimators=n_trees, randomize=variant.randomize, sampling_config=variant.config_for(task.task_type),
                      fixed_params=fixed, random_state=BASE_SEED + fold, n_jobs=-1).fit(X_tr, y_tr)
        fit_seconds = perf_counter() - t0
        curve, info = evaluate(model, X_te, y_te, labels, grid)
        modes = pd.Series([p["mode"] for p in model.tree_params_]).value_counts(normalize=True)
        extra = {"fit_seconds": fit_seconds, "d_full": model.d_full_,
                 "share_depth_mode": float(modes.get("depth", 0.0)), **info}
        if center:
            extra.update(center_leaves=center["max_leaf_nodes"], center_K=center["max_features"],
                         center_BR=center["max_samples"])
        rows += [{"variant": variant.name, "task_id": task.task_id, "dataset": task.name,
                  "task_type": task.task_type, "fold": fold, **r, **extra} for r in curve]
    return pd.DataFrame(rows)


def run(variants, tasks=TASKS, n_trees=N_TREES, n_folds=N_FOLDS):
    """Liczy brakujace (wariant, zbior); gotowe pliki pomija."""
    start = perf_counter()
    for task_id in tasks:
        todo = [v for v in variants if not variant_file(v, task_id, n_trees, n_folds).exists()]
        if not todo:
            continue
        task = load_e0_task(task_id)
        todo = [v for v in todo if task.task_type in v.task_types]
        # RF ze srodka po wariancie odniesienia (potrzebuje jego liczby lisci).
        todo.sort(key=lambda v: v.center_of is not None)
        for v in todo:
            ref = v.center_of
            if ref and ref not in todo and not variant_file(ref, task_id, n_trees, n_folds).exists():
                raise RuntimeError(f"{v.name}: brak wynikow wariantu odniesienia {ref.name}")
        if not todo:
            continue
        print(f"\n=== {task.name} ({task.task_type}, X={task.X.shape}) ===", flush=True)
        for v in todo:
            t0 = perf_counter()
            frame = run_variant(v, task, n_trees, n_folds)
            path = variant_file(v, task_id, n_trees, n_folds)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".part")
            frame.to_csv(tmp, index=False)
            tmp.replace(path)
            last = frame[frame.k == n_trees]
            metric = MAIN[task.task_type]
            print(f"  {v.name:<44} {perf_counter() - t0:6.0f}s  {metric} {last[metric].mean():.5g}  "
                  f"liscie {last.median_leaves.median():.0f}", flush=True)
    print(f"\nGotowe w {(perf_counter() - start) / 60:.1f} min. Analiza: python wyniki.py e0", flush=True)


def cli(description, parts, add_args=None):
    """CLI kroku: parts = {czesc: [warianty]} albo funkcja args -> taki slownik (gdy warianty
    zaleza od dodatkowych argumentow z add_args); domyslnie wszystkie czesci po kolei."""
    parser = argparse.ArgumentParser(description=description,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--czesc", nargs="*", help="czesci kroku (domyslnie wszystkie)")
    parser.add_argument("--tasks", type=int, nargs="*", default=TASKS)
    parser.add_argument("--trees", type=int, default=N_TREES)
    parser.add_argument("--folds", type=int, default=N_FOLDS)
    parser.add_argument("--lista", action="store_true", help="wypisz warianty i zakoncz")
    if add_args:
        add_args(parser)
    args = parser.parse_args()
    if callable(parts):
        parts = parts(args)
    chosen = args.czesc or list(parts)
    unknown = set(chosen) - set(parts)
    if unknown:
        parser.error(f"nieznane czesci {sorted(unknown)}; dostepne: {sorted(parts)}")
    variants = list({v.name: v for part in chosen for v in parts[part]}.values())
    for v in variants:
        print(f"- {v.name}: {v.opis}")
    if not args.lista:
        run(variants, args.tasks, args.trees, args.folds)
