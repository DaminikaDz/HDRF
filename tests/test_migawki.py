"""Zgodnosc z migawkami z tagu thesis-e1 repozytorium pracy.

Migawki generuje HDRF/tests/snapshots/make_snapshots.py (tylko w repozytorium pracy).
Wylosowane konfiguracje drzew, bootstrapy, ziarna, D_full i klasy musza byc identyczne,
predykcje z tolerancja 1e-12 (dopuszcza tylko inna kolejnosc sumowania drzew).

Przy zmianach API (np. nowy SamplingConfig) dostosowujemy tylko `zbuduj`, nigdy migawek.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from hdrf import HDRFClassifier, HDRFRegressor, SamplingConfig

MIGAWKI = Path(__file__).resolve().parent / "migawki"
_DANE = json.loads((MIGAWKI / "thesis_e1.json").read_text(encoding="utf-8"))
_TABLICE = np.load(MIGAWKI / "thesis_e1.npz")
LICZBA_DRZEW = _DANE["meta"]["n_estimators"]


def zbuduj(estymator, argumenty, n_jobs=None):
    """Estymator z argumentow zapisanych w migawce (sampling_config jako slownik pol).

    W pracy (thesis-e1) SamplingConfig(**pola) mial pozostale pola z HDRF klasycznego, wiec
    od v0.1 odpowiada mu SamplingConfig.preset("classic", **pola). Brak klucza = model koncowy.
    """
    argumenty = dict(argumenty)
    if "sampling_config" in argumenty:
        pola = dict(argumenty["sampling_config"])
        if "bootstrap_bounds" in pola:
            pola["bootstrap_bounds"] = tuple(pola["bootstrap_bounds"])
        argumenty["sampling_config"] = SamplingConfig.preset("classic", **pola)
    if "randomize" in argumenty:
        argumenty["randomize"] = tuple(argumenty["randomize"])
    klasa = {"HDRFClassifier": HDRFClassifier, "HDRFRegressor": HDRFRegressor}[estymator]
    return klasa(n_estimators=LICZBA_DRZEW, n_jobs=n_jobs, **argumenty)


def stan_po_treningu(model):
    stan = {"tree_params": model.tree_params_, "bootstrap_info": model.bootstrap_info_,
            "tree_seeds": model.tree_seeds_, "d_full": model.d_full_}
    if hasattr(model, "classes_"):
        stan["classes"] = model.classes_.tolist()
    return json.loads(json.dumps(stan, default=lambda v: v.item()))


def test_migawki_z_tagu_thesis_e1():
    assert _DANE["meta"]["tag"] == "thesis-e1" and not _DANE["meta"]["dirty"]


@pytest.mark.parametrize("nazwa", sorted(_DANE["cases"]))
@pytest.mark.parametrize("n_jobs", [1, 2])
def test_zgodnosc_z_migawka(nazwa, n_jobs):
    przypadek = _DANE["cases"][nazwa]
    X, y, X_test = (_TABLICE[f"{nazwa}/{k}"] for k in ("X", "y", "X_test"))
    model = zbuduj(przypadek["estimator"], przypadek["kwargs"], n_jobs=n_jobs).fit(X, y)

    stan = stan_po_treningu(model)
    for klucz, oczekiwane in przypadek["state"].items():
        assert stan[klucz] == oczekiwane, f"{nazwa}: zmienil sie {klucz}"

    wyjscia = {"predict": model.predict(X_test)}
    if hasattr(model, "predict_proba"):
        wyjscia["predict_proba"] = model.predict_proba(X_test)
    for klucz, wartosc in wyjscia.items():
        oczekiwane = _TABLICE[f"{nazwa}/{klucz}"]
        if wartosc.dtype.kind in "fc":
            np.testing.assert_allclose(wartosc, oczekiwane, rtol=0, atol=1e-12, err_msg=f"{nazwa}: {klucz}")
        else:
            np.testing.assert_array_equal(wartosc, oczekiwane, err_msg=f"{nazwa}: {klucz}")
