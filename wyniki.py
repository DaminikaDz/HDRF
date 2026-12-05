"""Wyniki do pracy: jedno miejsce, z ktorego odczytujemy liczby, tabele i wykresy eksperymentow.

    python wyniki.py e0 [--krok 1 2]    # raport E0: kroki 1-5 (B = 150, 10 foldow)
    python wyniki.py e1                 # raport E1 (results/e1_v2; testy przy k = 500, wykresy)
    python wyniki.py e1 --k 300 --bez-wykresow
    python wyniki.py --lista            # dostepne eksperymenty

Kazdy eksperyment ma wlasna sekcje w tym pliku (funkcja raport_<eksperyment>) i zapisuje
do results/<eksperyment>/raport/:
  raport.txt - wszystkie liczby do pracy (to samo, co na ekranie),
  *.csv      - tabele (np. do LaTeX-a),
  *.png      - wykresy.
Konwencje wspolne: zysk modelu A wzgledem B na zbiorze = wzgledny spadek straty
-(L_A - L_B) / L_B (log-loss, Brier, RMSE) albo roznica (accuracy, R^2); dodatni = A lepszy.
Test Wilcoxona (znakowanych rang) na zyskach po zbiorach, bez poprawki na wielokrotne testy.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr, wilcoxon  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


# ================================================================ wspolne

class Report:
    """Zbiera tekst raportu (ekran + raport.txt) i zapisuje tabele."""

    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.lines = []

    def __call__(self, text=""):
        print(text, flush=True)
        self.lines.append(str(text))

    def section(self, title):
        self(f"\n{'=' * 4} {title} {'=' * max(4, 70 - len(title))}")

    def table(self, frame, name=None, floats="{:.4g}", index=False):
        with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_columns", 50):
            self(frame.to_string(index=index, float_format=lambda v: floats.format(v)))
        if name:
            frame.to_csv(self.folder / f"{name}.csv", index=index)

    def save(self):
        (self.folder / "raport.txt").write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def gain(means, model, baseline, lower_better):
    """Zysk `model` wzgledem `baseline` na zbior (kolumny `means` = modele)."""
    diff = means[model] - means[baseline]
    return (-diff / means[baseline] if lower_better else diff).dropna()


def test_row(g):
    """Mediana / srednia zysku, wygrane-remisy-porazki i p Wilcoxona."""
    p = wilcoxon(g).pvalue if len(g) >= 5 and (g != 0).any() else np.nan
    return {"n": len(g), "median": g.median(), "mean": g.mean(), "wins": int((g > 0).sum()),
            "ties": int((g == 0).sum()), "losses": int((g < 0).sum()), "p": p}


def style(ax):
    ax.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#666666")
    ax.tick_params(colors="#666666", labelsize=8)


# ================================================================ E1

# Nazwy w raporcie. W klasyfikacji wersja asymetryczna nie wchodzi do wynikow (decyzja 30.11.2026):
# ostateczny HDRF ma tam te same ustawienia w obu wariantach, wiec jest jeden model i jeden wynik.
CLS_HDRF, REG_HDRF, REG_ASYM = "HDRF klasyczny/asymetryczny", "HDRF klasyczny", "HDRF asymetryczny"
E1_METRICS = {  # (kolumna, nazwa, mniejsza = lepsza)
    "classification": [("log_loss", "log-loss", True), ("accuracy", "accuracy", False), ("brier", "Brier", True)],
    "regression": [("rmse", "RMSE", True), ("r2", "R2", False)],
}
TASK_PL = {"classification": "klasyfikacja", "regression": "regresja"}


def _unit(lower):
    return "%" if lower else "p.p."


def _e1_load(out):
    """Krzywe i foldy E1 z nazwami modeli do raportu; tylko zbiory z kompletem foldow i modeli."""
    from e1 import ASYM_NAME, CENTER_NAME, ET_CENTER_NAME, HDRF_NAME, RF_NAME
    curves = pd.concat([pd.read_csv(p) for p in sorted(out.glob("*_curves.csv"))], ignore_index=True)
    folds = pd.concat([pd.read_csv(p) for p in sorted(out.glob("*_folds.csv"))], ignore_index=True)
    names = {CENTER_NAME: "RF ze środka", ET_CENTER_NAME: "ET ze środka", RF_NAME: "RF domyślny"}

    def rename(d):
        cls = d.task_type == "classification"
        d = d[~(cls & (d.model == ASYM_NAME))].copy()
        cls = d.task_type == "classification"
        d.loc[cls & (d.model == HDRF_NAME), "model"] = CLS_HDRF
        d.loc[~cls & (d.model == HDRF_NAME), "model"] = REG_HDRF
        d.loc[d.model == ASYM_NAME, "model"] = REG_ASYM
        d["model"] = d.model.replace(names)
        return d

    curves, folds = rename(curves), rename(folds)
    order = [CLS_HDRF, REG_HDRF, REG_ASYM, "RF ze środka", "ET ze środka", "RF domyślny"]
    models = {t: [m for m in order if m in set(folds.model[folds.task_type == t])] for t in E1_METRICS}
    n_models = folds.task_type.map({t: len(m) for t, m in models.items()})
    full = folds.assign(n_models=n_models).groupby(["task_id", "fold"]).agg(
        got=("model", "nunique"), need=("n_models", "first"))
    full = (full.got == full.need).groupby("task_id").sum()
    complete = full[full == full.max()].index
    return (curves[curves.task_id.isin(complete)], folds[folds.task_id.isin(complete)], models,
            full, complete)


def _e1_pairs(models):
    """(model, wzgledem): kazdy HDRF z kazdym punktem odniesienia, asym. vs klasyczny, ET vs RF ze srodka."""
    hdrf = [m for m in models if m.startswith("HDRF")]
    pairs = [(a, b) for a in hdrf for b in models if not b.startswith("HDRF")]
    if REG_ASYM in hdrf and REG_HDRF in hdrf:
        pairs.append((REG_ASYM, REG_HDRF))
    if "ET ze środka" in models and "RF ze środka" in models:
        pairs.append(("ET ze środka", "RF ze środka"))
    return pairs


def raport_e1(args):
    """E1: HDRF vs RF domyslny, RF ze srodka, ET ze srodka na 74 zbiorach (krzywe po k)."""
    from e1_data import e1_tasks

    out = args.katalog or (RESULTS / "e1_v2" if (RESULTS / "e1_v2").exists() else RESULTS / "e1")
    rep = Report(out / "raport")
    k = args.k
    curves, folds, models, full, complete = _e1_load(out)
    mean_curves = curves.groupby(["task_id", "task_type", "dataset", "model", "k"]).mean(
        numeric_only=True).drop(columns="fold").reset_index()
    at_k = mean_curves[mean_curves.k == k]
    rf = "RF domyślny"

    rep.section("E1: dane")
    rep(f"katalog: {out}")
    rep(f"zbiory z kompletem {int(full.max())} foldow i modeli: {len(complete)} z {len(full)}"
        + ("" if len(complete) == len(full) else f" (pominiete: {sorted(set(full.index) - set(complete))})"))
    for t, ms in models.items():
        rep(f"{TASK_PL[t]} ({at_k[at_k.task_type == t].dataset.nunique()} zbiorow): " + ", ".join(ms))
    rep(f"miary przy k = {k} drzewach; wynik zbioru = srednia po foldach")
    rep("zysk = wzgledny spadek straty w % (log-loss, Brier, RMSE) albo roznica w p.p. (accuracy, R2); "
        "dodatni = pierwszy model lepszy. p = test Wilcoxona na zyskach po zbiorach, bez poprawki.")

    # --- dla kazdej pary zadanie-miara: tabela zyskow (% / p.p.) i tabela wartosci miary
    for t, mets in E1_METRICS.items():
        sub = at_k[at_k.task_type == t]
        ms = models[t]
        for metric, name, lower in mets:
            values = sub.pivot(index="dataset", columns="model", values=metric)[ms]
            rep.section(f"E1 {TASK_PL[t]}, {name}: zysk [{_unit(lower)}]")
            rows = []
            for a, b in _e1_pairs(ms):
                g = gain(values, a, b, lower) * 100
                r = test_row(g)
                rows.append({"model": a, "wzgledem": b, "srednia": r["mean"], "mediana": r["median"],
                             "najgorszy": g.min(), "najlepszy": g.max(), "wygrane": r["wins"],
                             "remisy": r["ties"], "porazki": r["losses"], "p": r["p"]})
            rep.table(pd.DataFrame(rows), f"{t}_{metric}_zysk", floats="{:.3g}")
            rep.section(f"E1 {TASK_PL[t]}, {name}: wartosci miary")
            ranks = values.rank(axis=1, ascending=lower)
            raw = pd.DataFrame({"srednia": values.mean(), "mediana": values.median(), "min": values.min(),
                                "max": values.max(), "srednia_ranga": ranks.mean(),
                                "najlepszy_na": (ranks == 1).sum()}).loc[ms].reset_index()
            rep.table(raw, f"{t}_{metric}_wartosci", floats="{:.4g}")
            values.to_csv(rep.folder / f"{t}_{metric}_zbiory_wartosci.csv")
            per = pd.DataFrame({m: gain(values, m, rf, lower) * 100 for m in ms if m != rf})
            per.sort_values(per.columns[0]).to_csv(rep.folder / f"{t}_{metric}_zbiory_zysk_vs_RF.csv")

    # --- krzywe: przy ilu drzewach model dorownuje RF domyslnemu z k drzew
    rep.section(f"E1: najmniejsze k, przy ktorym model dorownuje RF domyslnemu z k = {k} drzew")
    rows = []
    for t, mets in E1_METRICS.items():
        for metric, name, lower in mets[:2]:
            piv = mean_curves[mean_curves.task_type == t].pivot_table(
                index=["dataset", "k"], columns="model", values=metric)
            ref = piv[rf].xs(k, level="k")
            for model in models[t]:
                need = []
                for dataset, part in piv[model].groupby(level="dataset"):
                    part = part.droplevel("dataset")
                    ok = part.index[part <= ref[dataset]] if lower else part.index[part >= ref[dataset]]
                    need.append(ok.min() if len(ok) else np.nan)
                # "nigdy" liczymy jako nieskonczonosc, zeby mediana nie pomijala takich zbiorow.
                need = pd.Series(need, dtype=float)
                q = need.fillna(np.inf).quantile([0.25, 0.5, 0.75], interpolation="higher")
                rows.append({"zadanie": TASK_PL[t], "miara": name, "model": model, "k_mediana": q[0.5],
                             "k_q25": q[0.25], "k_q75": q[0.75], "nigdy": int(need.isna().sum()),
                             "n": len(need)})
    rep("(nigdy = zbiory, na ktorych model nie dorownuje w calym zakresie k; w kwantylach jako inf)")
    rep.table(pd.DataFrame(rows), "krzywe_k_rownowazne", floats="{:.0f}")

    per_set = _e1_strength(rep, folds, at_k, models, e1_tasks().set_index("task_id"))
    hours = folds.groupby("model").fit_seconds.sum() / 3600
    rep("\nczas uczenia, suma po zbiorach i foldach [h]: " + ", ".join(f"{m} {v:.2f}" for m, v in hours.items()))

    if not args.bez_wykresow:
        plots = e1_plots(mean_curves, models, k, rep.folder) + e1_strength_plot(per_set, rep.folder)
        rep("\nwykresy: " + ", ".join(p.name for p in plots))
    rep.save()
    rep(f"\nzapisano w {rep.folder}")


def _e1_strength(rep, folds, at_k, models, meta):
    """Sila i korelacja drzew (Breiman 2001) oraz dekompozycja ambiguity (Krogh, Vedelsby 1995).

    tree_score: jakosc pojedynczego drzewa (accuracy w klasyfikacji, RMSE w regresji);
    tree_corr: srednia korelacja bledow par drzew; amb_share: ambiguity / sredni blad^2 drzewa,
    czyli czesc bledu pojedynczego drzewa, ktora znika po usrednieniu lasu.
    """
    rep.section("E1: sila i korelacja drzew - mediany po zbiorach")
    rep("sila drzewa: accuracy pojedynczego drzewa (klasyfikacja) / RMSE pojedynczego drzewa (regresja); "
        "korelacja: srednia korelacja bledow par drzew; amb_share: ile bledu sredniego drzewa znika po "
        "usrednieniu (blad lasu = sredni blad drzewa * (1 - amb_share))")
    cols = ["tree_score", "tree_corr", "amb_share", "median_leaves", "median_depth", "fit_seconds"]
    per_ds = folds.groupby(["task_type", "task_id", "model"])[cols].median()
    rows = []
    for t, ms in models.items():
        med = per_ds.xs(t, level="task_type").groupby(level="model").median().loc[ms]
        rows.append(med.reset_index().assign(zadanie=TASK_PL[t]))
    rep.table(pd.concat(rows)[["zadanie", "model"] + cols], "sila_korelacja", floats="{:.4g}")

    # Na zbiorze: zmiana sily, korelacji i amb_share kazdego HDRF wzgledem RF domyslnego i zwiazek z zyskiem.
    frames, corr_rows = [], []
    for t, mets in E1_METRICS.items():
        sub = at_k[at_k.task_type == t]
        d = per_ds.xs(t, level="task_type")
        for model, rf in [(m, b) for b in ("RF domyślny", "RF ze środka") for m in models[t]
                          if m.startswith("HDRF")]:
            frame = pd.DataFrame({"zadanie": TASK_PL[t], "model": model, "wzgledem": rf,
                                  "dataset": meta.nazwa, "n": meta.n, "p": meta.p_po_J1})
            for metric, name, lower in mets:
                v = sub.pivot(index="task_id", columns="model", values=metric)
                frame[f"zysk_{metric}"] = gain(v, model, rf, lower) * 100
            frame = frame.dropna(subset=[f"zysk_{mets[0][0]}"])
            a, b = d.xs(model, level="model"), d.xs(rf, level="model")
            rel = (a.tree_score - b.tree_score) / b.tree_score * 100
            frame["d_sila_%"] = rel if t == "classification" else -rel  # + = mocniejsze drzewa HDRF
            frame["d_korelacja"] = a.tree_corr - b.tree_corr
            frame["d_amb_share"] = a.amb_share - b.amb_share
            frame["liscie_x_RF"] = a.median_leaves / b.median_leaves
            frames.append(frame)
            target = frame[f"zysk_{mets[0][0]}"]
            weaker, decor = frame["d_sila_%"] < 0, frame.d_korelacja < 0
            rep(f"\n{TASK_PL[t]}, {model} vs {rf} ({len(frame)} zbiorow): drzewa slabsze na "
                f"{weaker.sum()}, mniej skorelowane na {decor.sum()}, oba naraz na {(weaker & decor).sum()}; "
                f"wiekszy amb_share na {(frame.d_amb_share > 0).sum()}")
            rep(f"  mediany: d_sila {frame['d_sila_%'].median():+.2f}%, d_korelacja "
                f"{frame.d_korelacja.median():+.3f}, d_amb_share {frame.d_amb_share.median():+.3f}, "
                f"liscie x{frame.liscie_x_RF.median():.2f}")
            log_n = np.log10(frame.n.clip(upper=50000))
            feats = {"log_n": log_n, "log_p": np.log10(frame.p), "log_n_over_p": log_n - np.log10(frame.p),
                     "d_sila_%": frame["d_sila_%"], "d_korelacja": frame.d_korelacja,
                     "d_amb_share": frame.d_amb_share, "liscie_x_RF": frame.liscie_x_RF}
            if t == "classification":
                feats["zysk_accuracy"] = frame.zysk_accuracy
            for f, x in feats.items():
                r, p = spearmanr(x, target)
                corr_rows.append({"zadanie": TASK_PL[t], "model": model, "wzgledem": rf, "cecha": f,
                                  "rho": r, "p": p})
            if t == "classification":
                better = target > 0
                rep(f"  log-loss lepszy na {better.sum()} zbiorach, z tego accuracy lepsza na "
                    f"{(better & (frame.zysk_accuracy > 0)).sum()}, gorsza na "
                    f"{(better & (frame.zysk_accuracy < 0)).sum()}")
    rep.section("E1: od czego zalezy zysk HDRF w mierze glownej (Spearman)")
    rep.table(pd.DataFrame(corr_rows), "zaleznosci", floats="{:.3f}")
    per_set = pd.concat(frames).reset_index()
    per_set.to_csv(rep.folder / "zbiory.csv", index=False)
    rep.section("E1: zbiory (rosnaco wg zysku w mierze glownej)")
    for (t, model, rf), part in per_set.groupby(["zadanie", "model", "wzgledem"], sort=False):
        part = part.dropna(axis=1, how="all")
        main = [c for c in part.columns if c.startswith("zysk_")][0]
        rep(f"\n{t}, {model} vs {rf}:")
        rep.table(part.sort_values(main).drop(columns=["zadanie", "model", "wzgledem", "task_id"]),
                  floats="{:.3g}")
    return per_set


# ---------------------------------------------------------------- E1: wykresy

def _e1_style():
    # Okabe-Ito (bezpieczne dla daltonistow), stale przypisanie model -> kolor i znacznik.
    colors = {CLS_HDRF: "#0072B2", REG_HDRF: "#56B4E9", REG_ASYM: "#0072B2", "RF domyślny": "#E69F00",
              "RF ze środka": "#009E73", "ET ze środka": "#CC79A7"}
    markers = {CLS_HDRF: "o", REG_HDRF: "v", REG_ASYM: "o", "RF domyślny": "s", "RF ze środka": "^",
               "ET ze środka": "D"}
    return colors, markers


def _gain_curves(curves, metric, lower, ref_k):
    """Zysk wzgledem RF domyslnego przy k = ref_k, na zbior (% albo p.p.); indeks (zbior, k), kolumny = modele."""
    piv = curves.pivot_table(index=["dataset", "k"], columns="model", values=metric)
    ref = piv["RF domyślny"].xs(ref_k, level="k")
    if lower:
        return -(piv.div(ref, axis=0, level="dataset") - 1) * 100
    return piv.sub(ref, axis=0, level="dataset") * 100


def _k_axis(ax, ks):
    ax.set_xscale("log")
    if len(ks) > 8:  # pelny zakres: bez gestych 300-700
        ks = [k for k in ks if k in (1, 2, 5, 10, 20, 50, 100, 200, 500)]
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.minorticks_off()


E1_PLOT_METRICS = {  # (kolumna, nazwa, mniejsza = lepsza); Brier tylko w tabelach
    "classification": [("log_loss", "log-loss", True), ("accuracy", "accuracy", False)],
    "regression": [("rmse", "RMSE", True), ("r2", "R²", False)],
}


def _plot_models(models, task):
    # Na wykresach tylko model koncowy (HDRF asymetryczny); HDRF klasyczny zostaje w tabelach.
    return [m for m in models[task] if m != REG_HDRF]


def _gain_axes(ax_full, ax_zoom, g, ms, name, lower, ref_k, colors, markers):
    """Para paneli dla jednej miary: caly zakres k i k >= 50; mediana zysku po zbiorach, wiecej = lepiej."""
    ink, muted = "#222222", "#666666"
    unit = _unit(lower)
    what = "względny zysk" if lower else "różnica"
    med = g.groupby(level="k").median()
    for ax, part, title in [(ax_full, med, "cały zakres k"), (ax_zoom, med[med.index >= 50], "k ≥ 50 (przybliżenie)")]:
        ks = list(part.index)
        for m in ms:
            ax.plot(ks, part[m], color=colors[m], marker=markers[m], markersize=4, linewidth=2, label=m)
        ax.axhline(0, color=muted, linewidth=0.8, linestyle="--")
        _k_axis(ax, ks)
        style(ax)
        ax.set_xlabel("liczba drzew k", color=ink, fontsize=9)
        ax.set_ylabel(f"{name}: {what} vs RF domyślny\nprzy k={ref_k} [{unit}] (wyżej = lepiej)", color=ink,
                      fontsize=9)
        ax.set_title(f"{name}: {title}", color=ink, fontsize=10, loc="left")
    # Przy k = 1 strata bywa wielokrotnie wieksza niz RF przy k = 500: os symlog, zeby bylo widac obie skale.
    if med.min().min() < -200:
        ax_full.set_yscale("symlog", linthresh=10)
        ax_full.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))


def _legend(fig, axes, loc="outside upper center"):
    handles, names = [], []
    for ax in axes:
        for h, n in zip(*ax.get_legend_handles_labels()):
            if n not in names:
                handles.append(h)
                names.append(n)
    fig.legend(handles, names, loc=loc, ncol=len(names), frameon=False, fontsize=9)


def e1_plots(curves, models, ref_k, folder):
    """Wykresy E1 w osobnym folderze; wszystko jako zysk wzgledem RF domyslnego przy k = ref_k."""
    colors, markers = _e1_style()
    ink, muted = "#222222", "#666666"
    folder = folder / "wykresy"
    folder.mkdir(exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    paths = []

    for t, mets in E1_PLOT_METRICS.items():
        ms = _plot_models(models, t)
        sub = curves[curves.task_type == t]
        gains = {metric: _gain_curves(sub, metric, lower, ref_k) for metric, _, lower in mets}
        n_sets = sub.dataset.nunique()

        # Zbiorczy dla zadania: wiersz = miara, kolumny = caly zakres k i przyblizenie.
        fig, axes = plt.subplots(len(mets), 2, figsize=(10, 3.3 * len(mets)), constrained_layout=True)
        for row, (metric, name, lower) in enumerate(mets):
            _gain_axes(*axes[row], gains[metric], ms, name, lower, ref_k, colors, markers)
        fig.suptitle(f"{TASK_PL[t]} ({n_sets} zbiorów): mediana po zbiorach zysku względem RF domyślnego "
                     f"z k={ref_k} drzew", color=ink, fontsize=11)
        _legend(fig, axes.flat, "outside lower center")
        paths.append(folder / f"{TASK_PL[t]}_zbiorczy.png")
        fig.savefig(paths[-1], dpi=160)
        plt.close(fig)

        for metric, name, lower in mets:
            # Jedna miara: te same dwa panele.
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
            _gain_axes(*axes, gains[metric], ms, name, lower, ref_k, colors, markers)
            fig.suptitle(f"{TASK_PL[t]} ({n_sets} zbiorów), {name}: mediana po zbiorach", color=ink, fontsize=11)
            _legend(fig, axes, "outside lower center")
            paths.append(folder / f"{TASK_PL[t]}_{metric}.png")
            fig.savefig(paths[-1], dpi=160)
            plt.close(fig)

            # Kazdy zbior osobno, k >= 20.
            g = gains[metric]
            g = g[g.index.get_level_values("k") >= 20]
            order = g[ms[0]].xs(ref_k, level="k").sort_values().index
            ncols = 6
            nrows = int(np.ceil(len(order) / ncols))
            fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.0 * nrows), constrained_layout=True)
            for ax, dataset in zip(axes.flat, order):
                part = g.xs(dataset, level="dataset")
                for m in ms:
                    ax.plot(part.index, part[m], color=colors[m], linewidth=1.6, label=m)
                ax.axhline(0, color=muted, linewidth=0.7, linestyle="--")
                ax.set_xscale("log")
                ax.set_xticks([20, 100, 500])
                ax.set_xticklabels(["20", "100", "500"])
                ax.minorticks_off()
                ax.set_title(dataset[:28], fontsize=8, color=ink)
                style(ax)
                ax.tick_params(labelsize=7)
            for ax in list(axes.flat)[len(order):]:
                ax.set_visible(False)
            fig.suptitle(f"{TASK_PL[t]}, {name}: zysk względem RF domyślnego z k={ref_k} drzew "
                         f"[{_unit(lower)}] (wyżej = lepiej); oś x: liczba drzew k (od 20); "
                         f"zbiory od najgorszego wyniku HDRF", fontsize=10, color=ink)
            _legend(fig, [axes.flat[0]], "outside lower center")
            paths.append(folder / f"{TASK_PL[t]}_{metric}_zbiory.png")
            fig.savefig(paths[-1], dpi=130)
            plt.close(fig)
    return paths


def e1_strength_plot(per_set, folder):
    """Na zbiorze: zmiana sily drzewa (x) i korelacji bledow (y) HDRF wzgledem RF; kolor = zysk."""
    ink, muted = "#222222", "#666666"
    per_set = per_set[per_set.model != REG_HDRF]
    groups = list(per_set.groupby(["wzgledem", "zadanie", "model"], sort=False))
    ncols = per_set.groupby(["zadanie", "model"]).ngroups
    nrows = int(np.ceil(len(groups) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 4.0 * nrows), constrained_layout=True,
                             squeeze=False)
    for ax, ((rf, t, model), part) in zip(axes.flat, groups):
        part = part.dropna(axis=1, how="all")
        main = [c for c in part.columns if c.startswith("zysk_")][0]
        lim = max(5, np.nanpercentile(part[main].abs(), 90))
        sc = ax.scatter(part["d_sila_%"], part.d_korelacja, c=part[main].clip(-lim, lim), cmap="RdBu",
                        vmin=-lim, vmax=lim, s=34, edgecolors="#444444", linewidths=0.4)
        ax.axhline(0, color=muted, linewidth=0.8, linestyle="--")
        ax.axvline(0, color=muted, linewidth=0.8, linestyle="--")
        ax.set_xlabel(f"zmiana siły drzewa vs {rf} [%] (więcej = mocniejsze)", color=ink, fontsize=8)
        ax.set_ylabel(f"zmiana korelacji błędów vs {rf}", color=ink, fontsize=8)
        ax.set_title(f"{t}: {model} vs {rf}", color=ink, fontsize=9, loc="left")
        style(ax)
        bar = fig.colorbar(sc, ax=ax, shrink=0.85)
        bar.set_label(f"zysk {main[5:].replace('_', '-')} vs {rf} [%] (niebieski = HDRF lepszy)", fontsize=8,
                      color=ink)
        bar.ax.tick_params(labelsize=7)
    path = folder / "wykresy" / "sila_korelacja.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [path]


# ================================================================ E0

def raport_e0(args):
    """E0: kroki 1-5 (decyzje o rozkladach w izolacji) na 16 zbiorach deweloperskich."""
    sys.path.insert(0, str(HERE / "E0"))
    import wspolne
    from warianty import KROKI, RF

    base = wspolne.results_dir(args.trees, args.folds)
    rep = Report(base / "raport")
    k = args.trees if args.k == 500 else args.k  # --k domyslnie jak w E1; tu liczba drzew lasu
    frames = [pd.read_csv(p) for p in base.glob("*/*.csv") if p.parent.name not in ("raport", "krok6_ap")]
    if not frames:
        rep(f"brak wynikow w {base}")
        return
    data = pd.concat(frames, ignore_index=True)
    data = data[data.k == k]
    done = data.groupby(["variant", "task_id"]).fold.nunique()
    done = done[done == args.folds].reset_index()
    data = data.merge(done[["variant", "task_id"]], on=["variant", "task_id"])

    rep.section(f"E0: protokol B = {args.trees}, {args.folds} foldow, miary przy k = {k}")
    rep("zysk vs RF: dla straty wzgledny spadek w % (dodatni = lepiej niz RF), dla accuracy roznica w p.p.; "
        "ranga: srednia po zbiorach miejsca wsrod wariantow czesci (bez RF), 1 = najlepszy. "
        "Bez testow statystycznych (decyzje robocze; test tylko dla pelnego A_p).")
    steps = [s for s in KROKI if not args.krok or s in args.krok]
    for step in steps:
        for part, variants in KROKI[step].items():
            names = [v.name for v in variants]
            if step == "1" and part == "c":  # 1c moze miec kilka zestawow rozkladow (--glebokosc / --lisc)
                names = [RF.name] + sorted(n for n in data.variant.unique() if n.startswith("1c:"))
            _e0_part(rep, data, f"{step}{part}", names, RF.name)
    rep.save()
    rep(f"\nzapisano w {rep.folder}")


def _e0_part(rep, data, label, names, rf_name):
    sub = data[data.variant.isin(names)]
    # Tylko zbiory, na ktorych sa wszystkie warianty czesci.
    have = sub.groupby("task_id").variant.nunique()
    sub = sub[sub.task_id.isin(have[have == len(names)].index)]
    rep.section(f"E0 krok {label}")
    if sub.empty:
        rep("brak kompletnych wynikow")
        return
    means = sub.groupby(["task_type", "dataset", "variant"]).mean(numeric_only=True)
    rows, per_set = [], []
    main = {"classification": "log_loss", "regression": "rmse"}
    for task_type, metric in main.items():
        if task_type not in means.index.get_level_values("task_type"):
            continue
        m = means.xs(task_type, level="task_type")
        loss = m[metric].unstack("variant")
        gain = -(loss.sub(loss[rf_name], axis=0)).div(loss[rf_name], axis=0) * 100
        ranks = loss.drop(columns=rf_name).rank(axis=1).mean() if loss.shape[1] > 1 else pd.Series(dtype=float)
        leaves = m.median_leaves.unstack("variant").median()
        time = (m.fit_seconds.unstack("variant").div(m.fit_seconds.unstack("variant")[rf_name], axis=0)).median()
        for name in names:
            row = {"task_type": task_type, "variant": name, "n_sets": len(loss),
                   "rank": ranks.get(name, np.nan), f"gain_{metric}_med_%": gain[name].median(),
                   "wins_vs_RF": int((gain[name] > 0).sum()), "median_leaves": leaves[name],
                   "time_vs_RF": time[name]}
            if task_type == "classification":
                acc = m.accuracy.unstack("variant")
                brier = m.brier.unstack("variant")
                row["d_acc_med_pp"] = ((acc[name] - acc[rf_name]) * 100).median()
                row["gain_brier_med_%"] = (-(brier[name] - brier[rf_name]) / brier[rf_name] * 100).median()
            rows.append(row)
        per_set.append(gain.assign(task_type=task_type))
    table = pd.DataFrame(rows)
    rep.table(table, f"krok{label}", floats="{:.3g}")
    # Ranga laczna (oba zadania): miejsce na zbiorze wedlug miary glownej.
    if table.task_type.nunique() == 2:
        pooled = []
        for task_type, metric in main.items():
            loss = means.xs(task_type, level="task_type")[metric].unstack("variant").drop(columns=rf_name)
            pooled.append(loss.rank(axis=1))
        pooled = pd.concat(pooled)
        rep(f"\nranga laczna ({len(pooled)} zbiorow): "
            + ", ".join(f"{n} {v:.2f}" for n, v in pooled.mean().sort_values().items()))
    sets = pd.concat(per_set).reset_index()
    sets.to_csv(rep.folder / f"krok{label}_zbiory.csv", index=False)
    rep(f"\nzysk vs RF na zbiorach (miara glowna, %):")
    rep.table(sets.set_index(["task_type", "dataset"]).drop(columns=rf_name), floats="{:+.2f}", index=True)


# ================================================================ wejscie

EXPERIMENTS = {"e0": raport_e0, "e1": raport_e1}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", nargs="?", choices=sorted(EXPERIMENTS))
    parser.add_argument("--lista", action="store_true", help="wypisz dostepne eksperymenty")
    parser.add_argument("--k", type=int, default=500, help="liczba drzew, przy ktorej robimy testy")
    parser.add_argument("--bez-wykresow", action="store_true")
    parser.add_argument("--katalog", type=Path, help="inny katalog wynikow (domyslnie results/<eksperyment>)")
    parser.add_argument("--krok", nargs="*", help="E0: ktore kroki (domyslnie wszystkie)")
    parser.add_argument("--trees", type=int, default=150, help="E0: liczba drzew w protokole")
    parser.add_argument("--folds", type=int, default=10, help="E0: liczba foldow w protokole")
    args = parser.parse_args()
    if args.lista or not args.experiment:
        for name, func in EXPERIMENTS.items():
            print(f"{name}: {func.__doc__.splitlines()[0]}")
        return
    sys.path.insert(0, str(HERE))
    EXPERIMENTS[args.experiment](args)


if __name__ == "__main__":
    main()
