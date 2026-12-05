"""Jakosc prawdopodobienstw (hdrf.calibration)."""

import dataclasses
import math

import numpy as np
import pytest
from sklearn.calibration import calibration_curve
from sklearn.datasets import make_classification
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import log_loss

import hdrf
from hdrf import HDRFClassifier, HDRFRegressor
from hdrf.calibration import (
    brier_decomposition, calibration_report, paired_loss_difference, probability_report,
    tree_zero_fraction,
)
from hdrf.metrics import aligned_proba, evaluate, sample_losses, score_predictions


def _skalibrowane(n=2000, klasy=3, seed=0):
    """y losowane z proba: model idealnie skalibrowany."""
    rng = np.random.default_rng(seed)
    proba = rng.dirichlet(np.ones(klasy), size=n)
    y = (rng.random(n)[:, None] > np.cumsum(proba, axis=1)).sum(axis=1)
    return y, proba


@pytest.fixture(scope="module")
def lasy():
    X, y = make_classification(n_samples=400, n_features=8, n_informative=5, n_classes=3,
                               random_state=0)
    y = np.array(["a", "b", "c"])[y]
    X_tr, y_tr, X_te, y_te = X[:200], y[:200], X[200:], y[200:]
    modele = {
        "hdrf": HDRFClassifier(n_estimators=30, random_state=1).fit(X_tr, y_tr),
        "rf": RandomForestClassifier(n_estimators=30, random_state=1).fit(X_tr, y_tr),
        "et": ExtraTreesClassifier(n_estimators=30, random_state=1).fit(X_tr, y_tr),
    }
    return modele, X_te, y_te


# --- calibration_report -----------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
def test_classwise_binary_matches_sklearn_calibration_curve(strategy):
    y, proba = _skalibrowane(klasy=2, seed=1)
    raport = calibration_report(y, proba, kind="classwise", n_bins=10, strategy=strategy,
                                n_bootstrap=0)
    tabela = raport.bins
    klasa1 = (tabela["class"] == 1) & (tabela["count"] > 0)
    prob_true, prob_pred = calibration_curve(y, proba[:, 1], n_bins=10, strategy=strategy)
    assert np.array_equal(tabela["observed"][klasa1], prob_true)
    assert np.array_equal(tabela["mean_predicted"][klasa1], prob_pred)


def test_ece_mce_small_example_by_hand():
    # top-label: pewnosci 0.9, 0.9 (jedno trafienie), 0.6, 0.7 (oba trafione); 2 przedzialy
    proba = np.array([[0.9, 0.1], [0.9, 0.1], [0.4, 0.6], [0.3, 0.7]])
    y = np.array([0, 1, 1, 1])
    raport = calibration_report(y, proba, n_bins=2, n_bootstrap=0)
    # przedzial [0.5, 1]: wszystkie 4; srednia pewnosc 0.775, trafienia 3/4
    assert raport.ece == pytest.approx(abs(0.75 - 0.775))
    assert raport.mce == pytest.approx(abs(0.75 - 0.775))
    assert list(raport.bins["count"]) == [0, 4]
    raport = calibration_report(y, proba, n_bins=4, n_bootstrap=0)
    # [0.5, 0.75): 0.6, 0.7 -> trafienia 1, srednio 0.65; [0.75, 1]: 0.9, 0.9 -> 1/2
    assert raport.ece == pytest.approx(0.5 * 0.35 + 0.5 * 0.4)
    assert raport.mce == pytest.approx(0.4)
    assert raport.ece_ci is None and raport.ece_bias is None


def test_ece_small_for_calibrated_and_large_for_overconfident():
    y, proba = _skalibrowane(n=3000, seed=2)
    dobry = calibration_report(y, proba, n_bootstrap=300, random_state=0)
    assert dobry.ece < 0.03
    # ECE skalibrowanego modelu jest obciazone w gore: bootstrap to widzi, a przedzial bazowy
    # schodzi wyraznie ponizej ECE (w strone 0), zamiast lezec nad nim jak percentylowy.
    assert dobry.ece_bias > 0
    assert 0.0 <= dobry.ece_ci[0] < dobry.ece / 2 and dobry.ece_ci[1] > dobry.ece_ci[0]
    ostre = proba ** 4
    ostre /= ostre.sum(axis=1, keepdims=True)
    zly = calibration_report(y, ostre, n_bootstrap=0)
    assert zly.ece > 3 * dobry.ece
    zly_ci = calibration_report(y, ostre, n_bootstrap=300, random_state=0)
    assert zly_ci.ece_ci[0] < zly_ci.ece < zly_ci.ece_ci[1]
    assert abs(zly_ci.ece_bias) < 0.1 * zly_ci.ece
    assert calibration_report(y, ostre, kind="classwise", n_bootstrap=0).ece > calibration_report(
        y, proba, kind="classwise", n_bootstrap=0).ece


@pytest.mark.parametrize("kind", ["top_label", "classwise"])
@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
def test_ece_basic_bootstrap_interval_and_bias(kind, strategy):
    y, proba = _skalibrowane(n=400, seed=15)
    raport = calibration_report(y, proba, kind=kind, strategy=strategy, n_bins=8,
                                n_bootstrap=40, confidence=0.9, random_state=3)
    rng = np.random.default_rng(3)
    repliki = []
    for _ in range(40):
        idx = rng.integers(0, len(y), len(y))
        repliki.append(calibration_report(y[idx], proba[idx], kind=kind, strategy=strategy,
                                          n_bins=8, n_bootstrap=0).ece)
    dolny, gorny = np.quantile(repliki, [0.05, 0.95])
    e = raport.ece
    assert raport.ece_ci == pytest.approx((max(0.0, 2 * e - gorny), max(0.0, 2 * e - dolny)),
                                          rel=1e-12, abs=1e-15)
    assert raport.ece_bias == pytest.approx(np.mean(repliki) - e, rel=1e-12, abs=1e-15)
    assert "ece_bias" in raport.to_dict()


def test_bootstrap_is_reproducible_with_seed():
    y, proba = _skalibrowane(n=500, seed=3)
    a = calibration_report(y, proba, n_bootstrap=100, random_state=7)
    b = calibration_report(y, proba, n_bootstrap=100, random_state=7)
    c = calibration_report(y, proba, n_bootstrap=100, random_state=8)
    assert a.ece_ci == b.ece_ci != c.ece_ci
    assert a.ece == c.ece
    inne = np.roll(proba, 1, axis=0)
    p = paired_loss_difference(y, proba, inne, n_bootstrap=100, random_state=7)
    q = paired_loss_difference(y, proba, inne, n_bootstrap=100, random_state=7)
    assert p.mean_delta_ci == q.mean_delta_ci
    assert paired_loss_difference(y, proba, proba, n_bootstrap=0).mean_delta_ci is None


def test_classwise_skips_absent_zero_classes():
    y, proba = _skalibrowane(n=500, klasy=3, seed=4)
    poszerzone = np.column_stack([proba, np.zeros(len(y))])
    a = calibration_report(y, proba, kind="classwise", n_bootstrap=0)
    b = calibration_report(y, poszerzone, kind="classwise", labels=[0, 1, 2, 3], n_bootstrap=0)
    assert a.ece == b.ece
    assert list(b.class_ece["class"]) == [0, 1, 2]


def test_calibration_report_table_and_frame():
    y, proba = _skalibrowane(n=300, seed=5)
    raport = calibration_report(y, proba, kind="classwise", n_bins=5, n_bootstrap=0)
    tabela = raport.to_frame()
    assert len(tabela) == 3 * 5
    assert list(tabela.columns) == ["class", "lower", "upper", "count", "mean_predicted",
                                    "observed", "gap"]
    assert tabela.groupby("class")["count"].sum().tolist() == [300] * 3
    puste = tabela["count"] == 0
    assert tabela.loc[puste, "observed"].isna().all()
    slownik = raport.to_dict()
    assert slownik["kind"] == "classwise" and "bins" not in slownik
    with pytest.raises(ValueError, match="read-only"):
        raport.bins["count"][0] = 5
    with pytest.raises(dataclasses.FrozenInstanceError):
        raport.ece = 0.0


# --- brier_decomposition ----------------------------------------------------------------


@pytest.mark.parametrize("klasy", [2, 4])
@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
def test_brier_identity_matches_metrics(klasy, strategy):
    y, proba = _skalibrowane(n=1500, klasy=klasy, seed=6)
    proba = proba ** 1.5
    proba /= proba.sum(axis=1, keepdims=True)
    rozklad = brier_decomposition(y, proba, strategy=strategy)
    brier = score_predictions(y, y_proba=proba, metrics="brier")["brier"]
    assert rozklad.brier == brier
    suma = rozklad.reliability - rozklad.resolution + rozklad.uncertainty + rozklad.within_bin
    assert suma == pytest.approx(brier, rel=1e-12)
    czestosci = np.bincount(y, minlength=klasy) / len(y)
    assert rozklad.uncertainty == pytest.approx(np.sum(czestosci * (1 - czestosci)), rel=1e-12)
    klasy_tab = rozklad.per_class
    assert np.sum(klasy_tab["brier"]) == pytest.approx(brier, rel=1e-12)
    assert np.allclose(klasy_tab["reliability"] - klasy_tab["resolution"]
                       + klasy_tab["uncertainty"] + klasy_tab["within_bin"], klasy_tab["brier"],
                       rtol=1e-12)


def test_brier_unique_bins_has_no_within_term():
    y, proba = _skalibrowane(n=400, seed=7)
    proba = np.round(proba, 1)
    proba /= proba.sum(axis=1, keepdims=True)
    rozklad = brier_decomposition(y, proba, n_bins=None)
    assert rozklad.strategy == "unique" and rozklad.n_bins is None
    assert abs(rozklad.within_bin) < 1e-14
    assert np.all(np.abs(rozklad.per_class["within_bin"]) < 1e-14)


def test_brier_reliability_grows_with_miscalibration():
    y, proba = _skalibrowane(n=3000, seed=8)
    ostre = proba ** 4
    ostre /= ostre.sum(axis=1, keepdims=True)
    assert brier_decomposition(y, ostre).reliability > 5 * brier_decomposition(y, proba).reliability


# --- probability_report -----------------------------------------------------------------


def _z_zerami(seed=9, n=400):
    y, proba = _skalibrowane(n=n, seed=seed)
    rng = np.random.default_rng(seed)
    zle = rng.random(n) < 0.1
    proba[zle] = np.eye(3)[(y[zle] + 1) % 3]
    proba[:5] = np.eye(3)[y[:5]]
    return y, proba


def test_probability_report_counts_by_hand():
    y, proba = _z_zerami()
    raport = probability_report(y, proba, small=(1e-3, 0.05), thresholds=(0.5, 0.99))
    p = proba[np.arange(len(y)), y]
    straty = sample_losses(y, proba)
    assert raport.n_zero == np.sum(p == 0) > 0
    assert raport.frac_zero == np.mean(p == 0)
    assert raport.loss_share_zero == pytest.approx(straty[p == 0].sum() / straty.sum())
    assert list(raport.small["count"]) == [np.sum(p < 1e-3), np.sum(p < 0.05)]
    assert raport.log_loss == pytest.approx(log_loss(y, proba), rel=1e-12)
    assert raport.loss_max == pytest.approx(-np.log(np.finfo(float).eps))

    pewnosc, trafienie = proba.max(axis=1), proba.argmax(axis=1) == y
    for i, t in enumerate((0.5, 0.99)):
        maska = pewnosc >= t
        bledy = maska & ~trafienie
        assert raport.confidence["coverage"][i] == maska.mean()
        assert raport.confidence["accuracy"][i] == trafienie[maska].mean()
        assert raport.confidence["n_errors"][i] == bledy.sum()
        assert raport.confidence["error_loss_share"][i] == pytest.approx(
            straty[bledy].sum() / straty.sum())


def test_probability_report_top_shares():
    y, proba = _z_zerami()
    raport = probability_report(y, proba, top=(0.01, 0.1, 0.5, 1.0))
    udzialy = raport.top["loss_share"]
    assert np.all(np.diff(udzialy) >= 0) and udzialy[-1] == pytest.approx(1.0)
    straty = np.sort(sample_losses(y, proba))[::-1]
    assert udzialy[1] == pytest.approx(straty[:40].sum() / straty.sum())
    assert list(raport.to_frame().columns) == ["threshold", "coverage", "accuracy", "n_errors",
                                               "error_loss_share"]


def test_probability_report_with_tree_zero_fraction(lasy):
    modele, X, y = lasy
    model = modele["rf"]
    proba = model.predict_proba(X)
    frakcja = tree_zero_fraction(model, X, y)
    raport = probability_report(y, proba, tree_zero_fraction=frakcja)
    assert raport.tree_zero_mean == pytest.approx(frakcja.mean())
    assert raport.frac_all_trees_zero == np.mean(frakcja == 1)
    assert raport.frac_any_tree_zero == np.mean(frakcja > 0)
    assert raport.frac_all_trees_zero == raport.frac_zero
    with pytest.raises(ValueError, match="ksztalt"):
        probability_report(y, proba, tree_zero_fraction=frakcja[:-1])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        probability_report(y, proba, tree_zero_fraction=frakcja * 2)


# --- paired_loss_difference -------------------------------------------------------------


def test_paired_loss_difference_definitions():
    y, a = _z_zerami(seed=10)
    _, b = _skalibrowane(n=len(y), seed=10)
    wynik = paired_loss_difference(y, a, b, n_bootstrap=200, random_state=0)
    assert wynik.mean_delta == pytest.approx(log_loss(y, a) - log_loss(y, b), rel=1e-12)
    assert wynik.n_b_better + wynik.n_a_better + wynik.n_ties == len(y)
    assert np.array_equal(wynik.delta, sample_losses(y, a) - sample_losses(y, b))
    p_a = a[np.arange(len(y)), y]
    assert wynik.n_zero_a == np.sum(p_a == 0) and wynik.n_zero_b == 0
    assert wynik.gain_share_zero_a == pytest.approx(wynik.delta[p_a == 0].sum() / wynik.delta.sum())
    assert wynik.gain_share_small_a >= wynik.gain_share_zero_a
    assert wynik.mean_delta_ci[0] <= wynik.mean_delta <= wynik.mean_delta_ci[1]
    assert np.all(np.diff(wynik.top["gain_share"]) >= 0)
    assert paired_loss_difference(y, a, b, top=1.0, n_bootstrap=0).top["gain_share"][0] ==         pytest.approx(1.0)

    odwrotnie = paired_loss_difference(y, b, a, n_bootstrap=0)
    assert np.array_equal(odwrotnie.delta, -wynik.delta)
    assert (odwrotnie.n_a_better, odwrotnie.n_b_better) == (wynik.n_b_better, wynik.n_a_better)
    assert math.isnan(odwrotnie.gain_share_zero_a)  # suma delt < 0


def test_paired_brier_and_unclipped():
    y, a = _z_zerami(seed=11)
    _, b = _skalibrowane(n=len(y), seed=11)
    brier = paired_loss_difference(y, a, b, loss="brier", n_bootstrap=0)
    oczekiwane = (score_predictions(y, y_proba=a, metrics="brier")["brier"]
                  - score_predictions(y, y_proba=b, metrics="brier")["brier"])
    assert brier.mean_delta == pytest.approx(oczekiwane, rel=1e-12)
    surowe = paired_loss_difference(y, a, b, clip=False, n_bootstrap=0)
    assert np.array_equal(np.isinf(surowe.delta), a[np.arange(len(y)), y] == 0)
    tabela = surowe.to_frame()
    assert list(tabela.columns) == ["loss_a", "loss_b", "delta", "p_true_a", "p_true_b"]


def test_paired_unsorted_labels_and_shape_errors():
    rng = np.random.default_rng(12)
    y = rng.choice(["x", "y", "z"], size=200)
    a = rng.dirichlet(np.ones(3), 200)
    b = rng.dirichlet(np.ones(3), 200)
    wynik = paired_loss_difference(y, a, b, labels=["x", "y", "z"], n_bootstrap=0)
    perm = [2, 0, 1]
    przestawione = paired_loss_difference(y, a[:, perm], b[:, perm],
                                          labels=np.array(["x", "y", "z"])[perm], n_bootstrap=0)
    assert np.array_equal(wynik.delta, przestawione.delta)
    with pytest.raises(ValueError, match="kolumn"):
        paired_loss_difference(y, a, b[:, :2], labels=["x", "y", "z"])
    with pytest.raises(ValueError, match="wierszy"):
        paired_loss_difference(y, a, b[:10], labels=["x", "y", "z"])
    with pytest.raises(ValueError, match="loss"):
        paired_loss_difference(y, a, b, labels=["x", "y", "z"], loss="zero_one")


# --- tree_zero_fraction -----------------------------------------------------------------


@pytest.mark.parametrize("nazwa", ["hdrf", "rf", "et"])
def test_tree_zero_fraction_matches_loop(lasy, nazwa):
    modele, X, y = lasy
    model = modele[nazwa]
    kody = np.searchsorted(model.classes_, y)
    zera = np.zeros(len(y))
    for drzewo in model.estimators_:
        proba = np.zeros((len(y), len(model.classes_)))
        proba[:, drzewo.classes_.astype(int)] = drzewo.predict_proba(X.astype(np.float32))
        zera += proba[np.arange(len(y)), kody] == 0
    frakcja = tree_zero_fraction(model, X, y)
    assert np.array_equal(frakcja, zera / len(model.estimators_))
    las = model.predict_proba(X)[np.arange(len(y)), kody]
    assert np.array_equal(frakcja == 1, las == 0)
    assert np.array_equal(tree_zero_fraction(model, X, y, n_jobs=3), frakcja)


def test_tree_zero_fraction_unknown_class_and_errors(lasy):
    modele, X, y = lasy
    model = modele["hdrf"]
    y2 = y.copy()
    y2[:3] = "d"
    frakcja = tree_zero_fraction(model, X, y2, labels=["a", "b", "c", "d"])
    assert np.all(frakcja[:3] == 1)
    assert np.array_equal(frakcja[3:], tree_zero_fraction(model, X, y)[3:])
    with pytest.raises(ValueError, match="spoza labels"):
        tree_zero_fraction(model, X, y2)
    with pytest.raises(ValueError, match="nie zawiera klas modelu"):
        tree_zero_fraction(model, X, y, labels=["a", "b"])
    with pytest.raises(ValueError, match="obserwacji"):
        tree_zero_fraction(model, X, y[:-1])
    Xr = np.random.default_rng(0).normal(size=(50, 3))
    regresor = HDRFRegressor(n_estimators=5, random_state=0).fit(Xr, Xr[:, 0])
    with pytest.raises(ValueError, match="klasyfikatorow"):
        tree_zero_fraction(regresor, Xr, Xr[:, 0])


# --- aligned_proba ----------------------------------------------------------------------


def test_aligned_proba_superset(lasy):
    modele, X, y = lasy
    model = modele["hdrf"]
    proba, labels = aligned_proba(model, X)
    assert np.array_equal(proba, model.predict_proba(X))
    assert np.array_equal(labels, model.classes_)
    poszerzone, labels = aligned_proba(model, X, labels=["d", "a", "c", "b"])
    assert list(labels) == ["a", "b", "c", "d"]
    assert np.array_equal(poszerzone[:, :3], proba) and not poszerzone[:, 3].any()
    assert evaluate(model, X, y, labels=labels) == score_predictions(y, y_proba=poszerzone,
                                                                     labels=labels)
    with pytest.raises(ValueError, match="klasyfikatorow"):
        Xr = np.random.default_rng(0).normal(size=(30, 3))
        aligned_proba(HDRFRegressor(n_estimators=3).fit(Xr, Xr[:, 0]), Xr)


# --- walidacja ----------------------------------------------------------------------------


@pytest.mark.parametrize("wywolanie, komunikat", [
    (lambda y, p: calibration_report(y, p, kind="ovo"), "kind"),
    (lambda y, p: calibration_report(y, p, strategy="kmeans"), "strategy"),
    (lambda y, p: calibration_report(y, p, n_bins=0), "n_bins"),
    (lambda y, p: calibration_report(y, p, n_bins=True), "n_bins"),
    (lambda y, p: calibration_report(y, p, confidence=1.0), "confidence"),
    (lambda y, p: calibration_report(y, p, n_bootstrap=-1), "n_bootstrap"),
    (lambda y, p: brier_decomposition(y, p, n_bins=2.5), "n_bins"),
    (lambda y, p: probability_report(y, p, top=(0.0,)), "top"),
    (lambda y, p: probability_report(y, p, small=(1.0,)), "small"),
    (lambda y, p: probability_report(y, p, thresholds=()), "puste"),
    (lambda y, p: paired_loss_difference(y, p, p, top=(1.5,)), "top"),
])
def test_parameter_validation(wywolanie, komunikat):
    y, proba = _skalibrowane(n=50, seed=13)
    with pytest.raises(ValueError, match=komunikat):
        wywolanie(y, proba)


def test_input_validation():
    y = np.array([0, 1, 1])
    with pytest.raises(ValueError, match="NaN"):
        calibration_report(y, np.array([[0.5, 0.5], [np.nan, np.nan], [0.2, 0.8]]))
    with pytest.raises(ValueError, match=r"spoza \[0, 1\]"):
        brier_decomposition(y, np.array([[1.2, -0.2], [0.5, 0.5], [0.2, 0.8]]))
    with pytest.raises(ValueError, match="spoza labels"):
        probability_report(np.array([0, 1, 2]), np.full((3, 2), 0.5), labels=[0, 1])
    with pytest.warns(UserWarning, match="nie sumuja sie do 1"):
        calibration_report(y, np.array([[0.5, 0.6], [0.5, 0.5], [0.2, 0.8]]), n_bootstrap=0)
    with pytest.warns(UserWarning, match="nie sumuja sie do 1") as zapis:
        paired_loss_difference(y, np.array([[0.5, 0.6], [0.5, 0.5], [0.2, 0.8]]),
                               np.full((3, 2), 0.5), n_bootstrap=0)
    assert len(zapis) == 1 and zapis[0].filename == __file__


def test_binary_one_dimensional_proba():
    y, proba = _skalibrowane(n=300, klasy=2, seed=14)
    for funkcja in (lambda p: calibration_report(y, p, n_bootstrap=0).ece,
                    lambda p: brier_decomposition(y, p).brier,
                    lambda p: probability_report(y, p).log_loss):
        assert funkcja(proba[:, 1]) == pytest.approx(funkcja(proba), rel=1e-12)


def test_calibration_module_is_exported():
    assert hdrf.calibration.calibration_report is calibration_report
    assert "calibration" in hdrf.__all__
