"""E1: HDRF A_p vs RF domyslny, RF ze srodka i ET ze srodka na 74 zbiorach (krzywe po liczbie drzew).

Na kazdym z 10 oryginalnych foldow OpenML uczymy po kolei (jeden model w pamieci naraz):
- "HDRF A_p": HDRF z rozkladami z SamplingConfig() (ostateczny A_p z E0, BR = 1),
- "HDRF A_p asymetryczny" (opcja --asym): inne stale w klasyfikacji i regresji
  (E0, krok 7 / warianty.AP_ASYM; wyniki LHS),
- "RF ze srodka": hdrf.center.empirical_center(limit='leaves') wzgledem tego HDRF,
- "ET ze srodka": te same parametry i ziarno co RF ze srodka, ale splitter = 'random'
  we wszystkich drzewach (losowe progi jak w Extra Trees; bootstrap BR zostaje),
- "RF domyslny": RandomForest* ze scikit-learn z ustawieniami domyslnymi.
Kazdy las ma B drzew; jakosc liczymy dla pierwszych k drzew, k z K_GRID (k <= B).
Ziarno foldu: 42 + fold (jak w E0). Miara glowna: log-loss / RMSE; obok Brier score i accuracy / R^2.
Brier = srednia po obserwacjach z sum_c (p_c - [y = c])^2; w odroznieniu od log-loss
nie wybucha, gdy wszystkie drzewa daja prawdziwej klasie p = 0.

Wyniki w --out (domyslnie results/e1):
  <task_id>_curves.csv  - wiersz na fold x model x k (miary jakosci),
  <task_id>_folds.csv   - wiersz na fold x model (czasy, liscie, srodek, diagnostyka drzew),
Przerwany przebieg mozna wznowic: gotowe foldy sa pomijane. Gdy w foldzie brakuje tylko
ET ze srodka (dodany po pierwszym przebiegu), uczymy sam ten model; parametry srodka
odtwarzamy z zapisanych center_leaves / center_K / center_BR.
Opcja --rf-z <katalog>: RF domyslny (scikit-learn, te same foldy i ziarna) przepisujemy
z wczesniejszego przebiegu zamiast liczyc go ponownie.
Analiza wynikow (tabele, testy, wykresy): python wyniki.py e1

    python e1.py --tasks 11 361234 --trees 50 --folds 2 --out results/e1_smoke
    python e1.py                      # pelny E1 (kilka godzin)
"""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error, r2_score

from e1_data import e1_tasks, load_e1_task
from hdrf import HDRFClassifier, HDRFRegressor, SamplingConfig, empirical_center
from hdrf.center import marginal_medians
from hdrf.diagnostics import diagnostics_from_outputs
from hdrf.sampling import default_params

BASE_SEED = 42
K_GRID = (1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500, 700)
HDRF_NAME, CENTER_NAME, RF_NAME = "HDRF A_p", "RF ze srodka", "RF domyslny"
ET_CENTER_NAME = "ET ze srodka"
ASYM_NAME = "HDRF A_p asymetryczny"
MODELS = (HDRF_NAME, CENTER_NAME, ET_CENTER_NAME, RF_NAME)
# A_p asymetryczny (jak E0/warianty.AP_ASYM): klasyfikacja pi = 0,35, L_max = 10;
# regresja P(depth) = 0,7, L_max = 3; reszta jak SamplingConfig() (BR = 1).
ASYM_CONFIG = {"classification": replace(SamplingConfig(), splitter_random_prob=0.35, leaf_max=10),
               "regression": replace(SamplingConfig(), depth_mode_prob=0.7, leaf_max=3)}
# Miara: czy mniejsza jest lepsza.
METRICS = {"classification": {"log_loss": True, "brier": True, "accuracy": False},
           "regression": {"rmse": True, "r2": False}}
MAIN = {"classification": "log_loss", "regression": "rmse"}


def tree_outputs(model, X, labels):
    """Wyjscia kolejnych drzew na X; klasyfikacja: prawdopodobienstwa w kolumnach `labels`."""
    X = np.asarray(X, dtype=np.float32)
    trees = model.estimators_
    if labels is None:
        return Parallel(n_jobs=-1, prefer="threads")(delayed(t.predict)(X) for t in trees)
    # Drzewa (HDRF i RF) ucza sie na kodach model.classes_; mapujemy je na pelna liste etykiet.
    to_labels = np.searchsorted(labels, model.classes_)

    def proba(tree):
        out = np.zeros((len(X), len(labels)))
        out[:, to_labels[tree.classes_.astype(int)]] = tree.predict_proba(X)
        return out

    return Parallel(n_jobs=-1, prefer="threads")(delayed(proba)(t) for t in trees)


def curve(outputs, y_test, labels, grid):
    """Miary jakosci lasu z pierwszych k drzew, dla k z grid."""
    rows, total = [], np.zeros_like(outputs[0])
    for i, out in enumerate(outputs, start=1):
        total += out
        if i not in grid:
            continue
        pred = total / i
        if labels is None:
            rows.append({"k": i, "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
                         "r2": r2_score(y_test, pred)})
        else:
            onehot = np.searchsorted(labels, y_test)[:, None] == np.arange(len(labels))
            rows.append({"k": i, "log_loss": log_loss(y_test, pred, labels=labels),
                         "brier": float(np.mean(np.sum((pred - onehot) ** 2, axis=1))),
                         "accuracy": accuracy_score(y_test, labels[pred.argmax(axis=1)])})
    return rows


def evaluate(model, X_te, y_te, labels, grid):
    t0 = perf_counter()
    outputs = tree_outputs(model, X_te, labels)
    target = y_te if labels is None else np.searchsorted(labels, y_te)
    diag = diagnostics_from_outputs(outputs, target, labels is not None)
    rows = curve(outputs, y_te, labels, grid)
    leaves = [t.get_n_leaves() for t in model.estimators_]
    depths = [t.get_depth() for t in model.estimators_]
    info = {"predict_seconds": perf_counter() - t0, "median_leaves": float(np.median(leaves)),
            "median_depth": float(np.median(depths)), **diag}
    return rows, info


def run_fold(task, fold, n_trees, grid, models=MODELS):
    clf = task.task_type == "classification"
    labels = np.unique(task.y) if clf else None
    X_tr, X_te, y_tr, y_te = task.get_fold(fold)
    seed = BASE_SEED + fold
    curves, infos = [], []

    def record(name, model, fit_seconds, extra=None):
        rows, info = evaluate(model, X_te, y_te, labels, grid)
        curves.extend({"fold": fold, "model": name, **r} for r in rows)
        infos.append({"fold": fold, "model": name, "fit_seconds": fit_seconds, **info, **(extra or {})})

    Model = HDRFClassifier if clf else HDRFRegressor
    t0 = perf_counter()
    # HDRF klasyczny jawnie: domyslne modele pakietu to od 30.11.2026 HDRF asymetryczny.
    hdrf = Model(n_estimators=n_trees, random_state=seed, sampling_config=SamplingConfig(),
                 n_jobs=-1).fit(X_tr, y_tr)
    record(HDRF_NAME, hdrf, perf_counter() - t0, {"d_full": hdrf.d_full_})
    if ASYM_NAME in models:
        t0 = perf_counter()
        asym = Model(n_estimators=n_trees, random_state=seed, sampling_config=ASYM_CONFIG[task.task_type],
                     n_jobs=-1).fit(X_tr, y_tr)
        record(ASYM_NAME, asym, perf_counter() - t0, {"d_full": asym.d_full_})
        del asym
    t0 = perf_counter()
    center, _ = empirical_center(X_tr, y_tr, task.task_type, reference=hdrf, random_state=seed)
    center_seconds = perf_counter() - t0
    del hdrf

    for name, splitter in ((CENTER_NAME, "best"), (ET_CENTER_NAME, "random")):
        t0 = perf_counter()
        model = Model(n_estimators=n_trees, randomize=(), fixed_params={**center, "splitter": splitter},
                      random_state=seed, n_jobs=-1).fit(X_tr, y_tr)
        record(name, model, perf_counter() - t0 + center_seconds, center_info(center))
        del model

    if RF_NAME in models:
        RF = RandomForestClassifier if clf else RandomForestRegressor
        t0 = perf_counter()
        model = RF(n_estimators=n_trees, random_state=seed, n_jobs=-1).fit(X_tr, y_tr)
        record(RF_NAME, model, perf_counter() - t0)
        del model
    return curves, infos


def center_info(center):
    return {"center_leaves": center["max_leaf_nodes"], "center_K": center["max_features"],
            "center_BR": center["max_samples"]}


def rebuild_center(task_type, X_tr, record, seed):
    """Parametry RF ze srodka z zapisanego foldu (jak empirical_center(limit='leaves'))."""
    n, p = X_tr.shape
    center = default_params(task_type, n, p)
    center.update(marginal_medians(task_type, n, p, SamplingConfig(), seed=seed))
    center.pop("mode")
    center.pop("min_samples_split")
    center["max_leaf_nodes"] = int(record.center_leaves)
    if center["max_features"] != int(record.center_K) or not np.isclose(center["max_samples"], record.center_BR):
        raise ValueError(f"Odtworzony srodek {center_info(center)} rozny od zapisanego")
    return center


def run_et_center(task, fold, n_trees, grid, record):
    """Sam ET ze srodka w foldzie, w ktorym RF ze srodka jest juz policzony."""
    clf = task.task_type == "classification"
    labels = np.unique(task.y) if clf else None
    X_tr, X_te, y_tr, y_te = task.get_fold(fold)
    seed = BASE_SEED + fold
    center = rebuild_center(task.task_type, X_tr, record, seed)
    Model = HDRFClassifier if clf else HDRFRegressor
    t0 = perf_counter()
    model = Model(n_estimators=n_trees, randomize=(), fixed_params={**center, "splitter": "random"},
                  random_state=seed, n_jobs=-1).fit(X_tr, y_tr)
    fit_seconds = perf_counter() - t0
    rows, info = evaluate(model, X_te, y_te, labels, grid)
    curves = [{"fold": fold, "model": ET_CENTER_NAME, **r} for r in rows]
    infos = [{"fold": fold, "model": ET_CENTER_NAME, "fit_seconds": fit_seconds, **info, **center_info(center)}]
    return curves, infos


def _save(frame, path):
    tmp = path.with_name(path.name + ".part")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def copy_rf(task_id, src, out_dir):
    """Przepisuje wiersze RF domyslny z wczesniejszego przebiegu (src) do pustego out_dir."""
    for kind in ("curves", "folds"):
        dst = out_dir / f"{task_id}_{kind}.csv"
        if not dst.exists() and (src / f"{task_id}_{kind}.csv").exists():
            frame = pd.read_csv(src / f"{task_id}_{kind}.csv")
            _save(frame[frame.model == RF_NAME], dst)


def run_task(row, n_trees, n_folds, out_dir, models=MODELS):
    grid = {k for k in K_GRID if k <= n_trees} | {n_trees}
    curves_path, folds_path = out_dir / f"{row.task_id}_curves.csv", out_dir / f"{row.task_id}_folds.csv"
    curves, folds = pd.DataFrame(), pd.DataFrame()
    done, et_only, rf_only = set(), set(), set()
    if folds_path.exists():  # wznowienie: foldy z kompletem modeli, bez samego ET albo z samym RF
        folds = pd.read_csv(folds_path)
        have = folds.groupby("fold").model.agg(set)
        done = {f for f, m in have.items() if m >= set(models)}
        et_only = {f for f, m in have.items() if m == set(models) - {ET_CENTER_NAME}}
        rf_only = {f for f, m in have.items() if m == {RF_NAME}}
        folds = folds[folds.fold.isin(done | et_only | rf_only)]
        curves = pd.read_csv(curves_path)
        curves = curves[curves.fold.isin(done | et_only | rf_only)]
    todo = [f for f in range(n_folds) if f not in done]
    if not todo:
        return
    task = load_e1_task(row.task_id)
    meta = {"task_id": row.task_id, "dataset": task.name, "task_type": task.task_type}
    print(f"\n=== {task.name} ({task.task_type}, X={task.X.shape}) ===", flush=True)
    for fold in todo:
        start = perf_counter()
        if fold in et_only:
            record = folds[(folds.fold == fold) & (folds.model == CENTER_NAME)].iloc[0]
            c, f = run_et_center(task, fold, n_trees, grid, record)
        elif fold in rf_only:
            c, f = run_fold(task, fold, n_trees, grid, [m for m in models if m != RF_NAME])
        else:
            c, f = run_fold(task, fold, n_trees, grid, models)
        curves = pd.concat([curves, pd.DataFrame([{**meta, **r} for r in c])], ignore_index=True)
        folds = pd.concat([folds, pd.DataFrame([{**meta, **r} for r in f])], ignore_index=True)
        _save(curves, curves_path)
        _save(folds, folds_path)
        main = MAIN[task.task_type]
        last = curves[(curves.fold == fold) & (curves.k == max(grid))].set_index("model")[main]
        print(f"  fold {fold}: {perf_counter() - start:.0f}s | {main} k={max(grid)}: "
              + ", ".join(f"{m} {last[m]:.4g}" for m in models if m in last.index), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trees", type=int, default=700)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--tasks", type=int, nargs="*", help="task_id (domyslnie wszystkie 74)")
    parser.add_argument("--out", type=Path, default=Path("results/e1"))
    parser.add_argument("--asym", action="store_true", help="dodaj HDRF A_p asymetryczny")
    parser.add_argument("--rf-z", type=Path, help="katalog z gotowym RF domyslny do przepisania")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    models = MODELS + (ASYM_NAME,) if args.asym else MODELS
    tasks = e1_tasks()
    if args.tasks:
        tasks = tasks[tasks.task_id.isin(args.tasks)]
    # Od najmniejszych zbiorow: szybko widac pierwsze wyniki.
    for row in tasks.assign(size=tasks.n * tasks.p_po_J1).sort_values("size").itertuples():
        if args.rf_z:
            copy_rf(row.task_id, args.rf_z, args.out)
        run_task(row, args.trees, args.folds, args.out, models)
    print("\nGotowe. Analiza: python wyniki.py e1", flush=True)


if __name__ == "__main__":
    main()
