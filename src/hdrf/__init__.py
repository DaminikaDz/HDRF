"""HDRF: heterogeniczny las losowy (rozklady losowania z kalibracji E0).

Bez sampling_config modele uzywaja stalych modelu koncowego (HDRF asymetryczny, default_config).
Punktem wyjscia byl pakiet z tagu thesis-e1 (repozytorium pracy, katalog HDRF/); zgodnosc
wynikow z praca pilnuja migawki w tests/migawki, zmiany opisuje CHANGELOG.md.
"""

from importlib.metadata import PackageNotFoundError, version

from .center import empirical_center
from .forest import HDRFClassifier, HDRFRegressor
from .sampling import HYPERPARAMETERS, SamplingConfig, default_config, default_params
from . import calibration, diagnostics, evaluation, inspection, metrics  # hdrf.metrics itd., jak sklearn.metrics

try:
    __version__ = version("hdrf")
except PackageNotFoundError:  # uruchomienie z katalogu zrodel bez instalacji
    __version__ = "0+nieznana"

__all__ = [
    "HDRFClassifier", "HDRFRegressor", "HYPERPARAMETERS",
    "SamplingConfig", "default_config", "default_params", "empirical_center",
    "calibration", "diagnostics", "evaluation", "inspection", "metrics", "__version__",
]
