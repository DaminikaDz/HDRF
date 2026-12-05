"""Wspolne elementy obiektow wynikowych modulow analitycznych (modul prywatny)."""

from dataclasses import fields
from types import MappingProxyType

import numpy as np


def _frozen(array):
    array = np.array(array, copy=True)
    array.setflags(write=False)
    return array


def _columns(mapping):
    return MappingProxyType({key: _frozen(value) for key, value in mapping.items()})


def _pandas():
    try:
        import pandas
    except ImportError:  # pragma: no cover - zalezy od srodowiska
        raise ImportError("to_frame() wymaga pandas: pip install pandas "
                          "(albo dodatek biblioteki .[analiza])") from None
    return pandas


class _Result:
    """Wspolne metody wynikow: to_dict() - pola skalarne (liczby, napisy, krotki)."""

    def to_dict(self):
        out = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, (np.ndarray, MappingProxyType)):
                continue
            out[field.name] = value
        return out
