"""Tabele do prezentacji (slajdy E0) jako przezroczyste PNG do wklejenia w Canvie.

Liczby: results/E0/B150_F10/raport (kroki 1-6, `python wyniki.py e0`) oraz dokumentacja (krok 7, LHS).
Uruchomienie: py -3 results/prezentacja/tabele.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent
INK, MUTED, RULE = "#2b2b2b", "#6b6b6b", "#2b2b2b"
GOOD, BAD = "#1f5fa8", "#a83a2c"  # niebieski jak akcent slajdow; czerwony tylko dla strat
FONT = "DejaVu Sans Mono"


def color_of(cell):
    s = cell.strip()
    if s.startswith("+"):
        return GOOD
    if s.startswith("−") or s.startswith("-"):
        return BAD
    return INK


def table(name, header, rows, widths, note=None, colored=(), bold_rows=(), bold_cells=(), center_cols=(),
          title=None, fontsize=15, row_h=0.52):
    """Rysuje tabele: tytul, naglowek pogrubiony (header=None: bez naglowka), poziome linie jak na slajdach,
    kolory zyskow w kolumnach `colored`."""
    total_w = sum(widths)
    lines = [max(c.count("\n") + 1 for c in r if c is not None) for r in rows]
    heights = [row_h * n for n in lines]
    head_h = row_h * max(h.count("\n") + 1 for h in header) if header else 0
    title_h = 0.75 if title else 0
    note_h = 0.45 if note else 0
    fig_h = title_h + head_h + sum(heights) + note_h + 0.15
    fig = plt.figure(figsize=(total_w, fig_h), dpi=200)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, total_w)
    ax.set_ylim(fig_h, 0)
    ax.axis("off")
    xs = [sum(widths[:i]) + 0.12 for i in range(len(widths))]

    y = 0.05
    if title:
        ax.text(0.12, y + title_h / 2, title, va="center", ha="left", fontsize=fontsize + 5, fontweight="bold",
                color=INK, family=FONT)
        y += title_h
    if not header:
        ax.plot([0, total_w], [y, y], color=RULE, linewidth=1.6)
    for j, (x, h) in enumerate(zip(xs, header or [])):
        if j in center_cols:
            x = sum(widths[:j]) + widths[j] / 2
        ax.text(x, y + head_h / 2, h, va="center", ha="center" if j in center_cols else "left", fontsize=fontsize, fontweight="bold",
                color=INK, family=FONT, linespacing=1.25)
    if header:
        y += head_h
        ax.plot([0, total_w], [y, y], color=RULE, linewidth=1.6)
    for i, (r, h) in enumerate(zip(rows, heights)):
        for j, (x, c) in enumerate(zip(xs, r)):
            if c is None:  # komorka scalona z poprzednia
                continue
            col = color_of(c) if j in colored else INK
            weight = "bold" if i in bold_rows or (i, j) in bold_cells else "normal"
            if j + 1 < len(r) and r[j + 1] is None:  # ta sama wartosc w obu kolumnach: srodek scalonego pola
                mid = sum(widths[:j]) + (widths[j] + widths[j + 1]) / 2
                ax.text(mid, y + h / 2, c, va="center", ha="center", fontsize=fontsize, color=col,
                        family=FONT, fontweight=weight, linespacing=1.25, multialignment="center")
                continue
            if j in center_cols:
                mid = sum(widths[:j]) + widths[j] / 2
                ax.text(mid, y + h / 2, c, va="center", ha="center", fontsize=fontsize, color=col, family=FONT,
                        fontweight=weight, linespacing=1.25, multialignment="center")
                continue
            ax.text(x, y + h / 2, c, va="center", ha="left", fontsize=fontsize, color=col, family=FONT,
                    fontweight=weight, linespacing=1.25)
        y += h
        if i < len(rows) - 1:
            ax.plot([0, total_w], [y, y], color=RULE, linewidth=0.5, alpha=0.45)
    ax.plot([0, total_w], [y, y], color=RULE, linewidth=1.6)
    if note:
        ax.text(0.12, y + 0.3, note, va="center", ha="left", fontsize=fontsize - 4, color=MUTED, family=FONT)
    path = OUT / f"{name}.png"
    fig.savefig(path, transparent=True)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- E0: losowanie pojedyncze (kroki 1-5)
table(
    "E0_1_pojedyncze",
    ["hiperparametr", "najlepszy rozkład w izolacji", "klasyfikacja", "regresja"],
    [
        ["min_samples_leaf", "jednostajny na {1, …, 5}", "+0,50% (6/8)", "+0,36% (6/8)"],
        ["max_depth", "jednostajny na [⌈log₂ n⌉, D_full]", "+0,43% (7/8)", "+0,11% (5/8)"],
        ["criterion", "gini / entropia po równo", "+0,44% (7/8)", "+0,06% (6/8)"],
        ["max_features", "jednostajny wokół domyślnego", "+0,11% (6/8)", "+0,50% (6/8)"],
        ["splitter", "best / random po równo", "−0,17% (3/8)", "+0,78% (5/8)"],
        ["BR", "jednostajny na [0,7; 1]", "−0,13% (2/8)", "+0,18% (6/8)"],
    ],
    widths=[3.6, 6.4, 2.9, 2.9],
    colored=(2, 3),
    note="mediana zysku vs RF domyślny (log-loss / RMSE); w nawiasie: zbiory z poprawą",
)

# ---------------------------------------------------------------- E0: losowanie naraz (krok 6)
table(
    "E0_2_naraz",
    ["wariant HDRF (wszystkie grupy losowane)", "klasyfikacja", "regresja"],
    [
        ["HDRF wstępny (BR ∈ [0,7; 1])", "+1,90% (7/8)", "+1,21% (7/8)"],
        ["bez losowania splittera", "+0,57% (4/8)", "+0,42% (6/8)"],
        ["bez losowania złożoności", "+0,40% (5/8)", "+1,04% (7/8)"],
        ["bez losowania kryterium", "+1,63% (6/8)", "+1,23% (7/8)"],
        ["głębokość i liść naraz (zamiast trybu)", "+1,74% (7/8)", "+0,64% (5/8)"],
        ["bez losowania BR (BR = 1)", "+1,97% (7/8)", "+1,40% (7/8)"],
    ],
    widths=[8.4, 3.0, 3.0],
    colored=(1, 2),
    bold_rows=(5,),
    note="mediana zysku vs RF domyślny (log-loss / RMSE); w nawiasie: zbiory z poprawą",
)

# ---------------------------------------------------------------- E0: LHS (krok 7)
table(
    "E0_3_LHS",
    ["stała", "znaczenie", "zakres LHS", "klasyfikacja", "regresja"],
    [
        ["π", "udział losowych progów", "[0,1; 0,9]", "−0,68 ***", "+0,33"],
        ["L_max", "maks. min_samples_leaf", "{2, …, 15}", "+0,31", "−0,69 ***"],
        ["P(depth)", "udział trybu głębokości", "[0,2; 0,8]", "−0,06", "+0,42 *"],
        ["w", "P(K = p)", "[0,3; 0,9]", "−0,03", "+0,06"],
        ["a", "dolna granica K = p/a", "[1,5; 4]", "+0,02", "−0,04"],
        ["c", "d_min = ⌈c · log₂ n⌉", "[0,5; 1,2]", "−0,14", "+0,06"],
    ],
    widths=[2.3, 5.4, 2.9, 2.9, 2.6],
    note="korelacja Spearmana: wartość stałej vs zysk (30 konfiguracji); * p < 0,05, *** p < 0,001",
)

# ---------------------------------------------------------------- E0: ostateczne rozklady HDRF
table(
    "E0_4_rozklady_HDRF",
    ["hiperparametr", "rozkład w HDRF", "klasyfikacja", "regresja"],
    [
        ["złożoność", "z prawd. P(depth) tryb głębokości,\ninaczej tryb liścia\n(jedno ograniczenie na drzewo)",
         "P(depth) = 0,5", "P(depth) = 0,7"],
        ["max_depth\n(tryb głębokości)",
         "odwrócony log-jednostajny na {d_min, …, D_full}\n(najczęściej pełne drzewo);\nmin_samples_leaf = 1",
         "d_min = ⌈log₂ n⌉", None],
        ["min_samples_leaf\n(tryb liścia)", "log-jednostajny na {1, …, L_max}\n(najczęściej 1); max_depth bez limitu",
         "L_max = 5", "L_max = 3"],
        ["splitter", "random z prawd. π, inaczej best", "π = 0,5", None],
        ["max_features", "K = p z prawd. w, inaczej\njednostajny na {⌈p/a⌉, …, p − 1}",
         "w = 0,65;  a = 2", None],
        ["criterion", "jednostajny z dwóch", "gini / entropia", "MSE / friedman_mse"],
    ],
    widths=[3.9, 8.2, 3.3, 3.6],
    bold_cells={(0, 2), (0, 3), (2, 2), (2, 3)},
    center_cols=(2, 3),
)

# ---------------------------------------------------------------- E0: zlozonosc (dwa tryby)
table(
    "E0_5_zlozonosc",
    ["", "tryb głębokości", "tryb liścia"],
    [
        ["prawd. wyboru", "P(depth) = 0,5 / 0,7", "1 − P(depth)"],
        ["co losujemy", "max_depth ∈ {d_min, …, D_full}", "min_samples_leaf ∈ {1, …, L_max}"],
        ["rozkład", "log, masa przy pełnym drzewie", "log-jednostajny"],
        ["stałe", "d_min = ⌈log₂ n⌉", "L_max = 5 / 3"],
        ["drugi parametr", "min_samples_leaf = 1", "max_depth bez limitu"],
        ["ograniczenie", "globalne: całe drzewo\nucięte na tej samej głębokości",
         "lokalne: węzeł nie dzieli się,\ngdy ma mało obserwacji"],
    ],
    widths=[3.4, 6.2, 6.2],
    note="x / y = klasyfikacja / regresja;  D_full = mediana głębokości 5 pełnych drzew pilotażowych",
)
# ---------------------------------------------------------------- E1: modele referencyjne
table(
    "E1_1_modele",
    ["model", "po co w porównaniu", "max_features", "złożoność drzewa", "splitter", "criterion"],
    [
        ["RF ze środka", "czy zysk daje różnorodność\ndrzew, a nie samo przesunięcie\nśrednich hiperparametrów",
         "K = p\n(mediana z HDRF)", "max_leaf_nodes =\nmediana liczby liści\ndrzew HDRF", "best",
         "gini (klas.)\nMSE (regr.)"],
        ["ET ze środka", "czy zysk to nie sam efekt\nlosowych progów\n(jak Extra Trees)", "K = p\n(mediana z HDRF)",
         "jak RF ze środka", "random", "gini (klas.)\nMSE (regr.)"],
        ["RF domyślny", "praktyczny punkt odniesienia\n(scikit-learn)", "√p (klas.)\np (regr.)", "pełne drzewa",
         "best", "gini (klas.)\nMSE (regr.)"],
    ],
    widths=[3.0, 6.2, 3.3, 3.9, 2.0, 2.7],
    bold_cells={(0, 0), (1, 0), (2, 0)},
    title="Modele referencyjne",
)

# ---------------------------------------------------------------- E1: zalozenia porownania
table(
    "E1_0_zalozenia",
    None,
    [
        ["liczba drzew", "lasy po 700 drzew"],
        ["porównanie", "przy 500 drzewach"],
        ["test", "test Wilcoxona (pary wyników na zbiorach)"],
    ],
    # Wszystkie tabele E1 maja te sama szerokosc (21,2): po wklejeniu na szerokosc slajdu
    # tytuly i tekst wygladaja jednakowo.
    widths=[5.2, 16.0],
    bold_cells={(i, 0) for i in range(3)},
    title="Założenia porównania",
)

# ---------------------------------------------------------------- E1: wyniki regresji (HDRF = asymetryczny)
REG_COLS = dict(widths=[5.8, 4.2, 4.2, 3.8, 3.2], bold_cells={(0, 0), (1, 0), (2, 0)},
                colored=(1, 2), center_cols=(1, 2, 3, 4))
table(
    "E1_2_regresja_RMSE",
    ["HDRF względem", "średnia", "mediana", "wygrane", "p"],
    [
        ["RF domyślny", "+0,93%", "+1,47%", "27/29", "< 0,001"],
        ["RF ze środka", "+0,82%", "+1,45%", "25/29", "< 0,001"],
        ["ET ze środka", "+0,39%", "+0,33%", "19/29", "0,25"],
    ],
    title="Regresja: zysk w RMSE",
    **REG_COLS,
)
table(
    "E1_3_regresja_R2",
    ["HDRF względem", "średnia", "mediana", "wygrane", "p"],
    [
        ["RF domyślny", "+0,87 p.p.", "+0,37 p.p.", "27/29", "< 0,001"],
        ["RF ze środka", "+0,87 p.p.", "+0,40 p.p.", "26/29", "< 0,001"],
        ["ET ze środka", "+0,32 p.p.", "+0,10 p.p.", "18/29", "0,08"],
    ],
    title="Regresja: zysk w R²",
    **REG_COLS,
)
# ---------------------------------------------------------------- E1: wyniki klasyfikacji (HDRF klas. = asym.)
table(
    "E1_4_klasyfikacja_log_loss",
    ["HDRF względem", "średnia", "mediana", "wygrane", "p"],
    [
        ["RF domyślny", "+9,93%", "+5,96%", "42/45", "< 0,001"],
        ["RF ze środka", "+4,26%", "+4,54%", "36/45", "< 0,001"],
        ["ET ze środka", "+3,08%", "+1,48%", "30/45", "< 0,001"],
    ],
    title="Klasyfikacja: zysk w log-loss",
    **REG_COLS,
)
table(
    "E1_5_klasyfikacja_accuracy",
    ["HDRF względem", "średnia", "mediana", "wygrane", "p"],
    [
        ["RF domyślny", "+0,11 p.p.", "0,00 p.p.", "22/45", "0,67"],
        ["RF ze środka", "+0,54 p.p.", "+0,40 p.p.", "39/45", "< 0,001"],
        ["ET ze środka", "+0,14 p.p.", "+0,02 p.p.", "24/45", "0,44"],
    ],
    title="Klasyfikacja: zysk w accuracy",
    **REG_COLS,
)
table(
    "E1_6_klasyfikacja_Brier",
    ["HDRF względem", "średnia", "mediana", "wygrane", "p"],
    [
        ["RF domyślny", "+5,50%", "+1,64%", "34/45", "< 0,001"],
        ["RF ze środka", "+3,46%", "+3,79%", "38/45", "< 0,001"],
        ["ET ze środka", "+1,95%", "+1,00%", "34/45", "0,002"],
    ],
    title="Klasyfikacja: zysk w Brier score",
    **REG_COLS,
)
print("zapisano w", OUT)
