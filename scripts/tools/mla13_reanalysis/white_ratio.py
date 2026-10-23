"""Pool the 10/19 and 10/20 whites on the same lattice (10/19 centres) and compare micro-images."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
import sys, json
from pathlib import Path
import numpy as np
from analyze_13x13_white_mixing import pool, read_mono8, NB, HALF, BIN
c19 = np.load(ROOT / "runs/20261019_circle_disparity/validated_inner_disk/mla_centers_ideal.npy")
c20 = np.load(ROOT / "runs/20261020_recalibration/white/centers_ideal_yx.npy")
w19 = np.mean([read_mono8(p).astype(np.float32) for p in sorted((ROOT / "runs/20261019_circle_disparity/source_white").glob("*.raw"))], axis=0)
w20 = np.load(ROOT / "runs/20261020_recalibration/source_raw/white_mean.npy").astype(np.float32)
nr, nc = c19.shape[:2]
out = {}
for zy, fy in zip("TMB", (.12, .5, .88)):
    for zx, fx in zip("LCR", (.12, .5, .88)):
        r0, c0 = int(fy * nr) - 45, int(fx * nc) - 45
        rows, cols = np.arange(r0, r0 + 90), np.arange(c0, c0 + 90)
        a = pool(w19, c19, rows, cols); b = pool(w20, c19, rows, cols); b2 = pool(w20, c20, rows, cols)
        np.save(OUT / f"w19_{zy}{zx}.npy", a); np.save(OUT / f"w20_{zy}{zx}.npy", b); np.save(OUT / f"w20own_{zy}{zx}.npy", b2)
        print(zy + zx, "mean19 %.1f mean20 %.1f" % (np.nanmean(a), np.nanmean(b)), flush=True)
