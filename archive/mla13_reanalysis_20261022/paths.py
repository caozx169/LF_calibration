"""Shared locations for the 2026-10-22 13x13 MLA re-analysis scripts.

ROOT is the repository; OUT holds every output (local, not versioned); TOOLS is
archive/scripts_202610_circle_v5 for the shared RAW/lattice helpers.  tee(name)
mirrors stdout into OUT/name so console tables are kept with the run.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TOOLS = ROOT / "archive/scripts_202610_circle_v5"
OUT = ROOT / "runs/20261022_13x13_mla_reanalysis"
OUT.mkdir(parents=True, exist_ok=True)
for p in (str(HERE), str(TOOLS)):
    if p not in sys.path:
        sys.path.insert(0, p)


class _Tee:
    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def tee(name):
    sys.stdout = _Tee(OUT / name)
