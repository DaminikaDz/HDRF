"""Kolejka krokow E0 w jednym procesie (do uruchamiania na serwerze przez E0/serwer.ps1).

    python E0/kolejka.py "krok1_zlozonosc.py --czesc a_granice b_zakresy" "krok3_max_features.py"

Kroki ida po kolei; blad jednego przerywa kolejke. Komputer nie usypia, dopoki kolejka dziala.
"""
import shlex
import subprocess
import sys
from pathlib import Path
from time import perf_counter

E0 = Path(__file__).resolve().parent

if __name__ == "__main__":
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # bez usypiania
    start = perf_counter()
    for step in sys.argv[1:]:
        script, *args = shlex.split(step)
        print(f"\n##### {step}", flush=True)
        code = subprocess.call([sys.executable, "-u", str(E0 / script), *args], cwd=E0.parent)
        if code:
            print(f"##### BLAD ({code}) w: {step}", flush=True)
            sys.exit(code)
    print(f"\n##### Kolejka gotowa w {(perf_counter() - start) / 60:.1f} min", flush=True)
