"""13x13 angular-mixing test on the 2026-10-19 white RAW (M12 method, 13x13 geometry).

Pools native pixels by their continuous offset from the white-derived lattice
centre (no interpolation) to obtain the mean micro-image at 0.25 px resolution,
then compares it with an ideal plenoptic micro-image: a uniform pupil disk
(F-matched, radius ~6.5 px) convolved with lenslet diffraction and pixel area.

Outputs per field zone: 13x13 view intensities relative to the centre view, the
light level at the cell corners (outside the pupil image, where an ideal camera
has almost none), the radial profile, and the first-harmonic modulation.  A
"core + angularly unselective floor" decomposition predicts the centroid baseline
fraction kappa for the +/-1, +/-2 views, to be compared with probe P1.

The same pooling is applied to bright-disk interiors of the local circle-target
RAW, so the floor can be attributed to the camera rather than to the white source.

Read-only: RAW and calibration assets are not modified.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_20261019_circle_disparity import read_mono8

RUN = Path("runs/20261019_circle_disparity")
SCENE_RAW = {1: RUN / "debug_raw/p01/point01.raw", 7: RUN / "debug_raw/p07/point07.raw",
             8: RUN / "debug_raw/point08.raw", 9: RUN / "debug_raw/p09/point09.raw"}
P1_RESULTS = Path("runs/20261021_circle_centroid_p1/p1_results.json")
BIN = .25
HALF = 9.75
NB = int(round(2 * HALF / BIN))
PITCH = 13.0114
LAMBDA_N_PX = .55 * 2.8 / 3.2   # lenslet diffraction scale lambda*N_MLA in sensor px


def pool(image: np.ndarray, centers: np.ndarray, rows: np.ndarray, cols: np.ndarray):
    """Mean micro-image over the rows x cols block of lenslets."""
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    return pool_pairs(image, centers, rr.ravel(), cc.ravel())


def pool_pairs(image: np.ndarray, centers: np.ndarray, rows: np.ndarray, cols: np.ndarray):
    """Mean micro-image on a BIN grid of continuous pixel offsets from lattice centres."""
    acc = np.zeros(NB * NB)
    cnt = np.zeros(NB * NB)
    k = int(np.ceil(HALF)) + 1
    oy, ox = np.mgrid[-k:k + 1, -k:k + 1]
    for s in range(0, len(rows), 2000):
        cy, cx = centers[rows[s:s + 2000], cols[s:s + 2000], 0], centers[rows[s:s + 2000], cols[s:s + 2000], 1]
        py = np.floor(cy)[:, None, None].astype(int) + oy[None]
        px = np.floor(cx)[:, None, None].astype(int) + ox[None]
        ok = (py >= 0) & (py < image.shape[0]) & (px >= 0) & (px < image.shape[1])
        dy = py - cy[:, None, None]
        dx = px - cx[:, None, None]
        iy = np.floor((dy + HALF) / BIN).astype(int)
        ix = np.floor((dx + HALF) / BIN).astype(int)
        ok &= (iy >= 0) & (iy < NB) & (ix >= 0) & (ix < NB)
        vals = image[np.clip(py, 0, image.shape[0] - 1), np.clip(px, 0, image.shape[1] - 1)]
        idx = (iy * NB + ix)[ok]
        acc += np.bincount(idx, weights=vals[ok].astype(np.float64), minlength=NB * NB)
        cnt += np.bincount(idx, minlength=NB * NB)
    with np.errstate(invalid="ignore"):
        return (acc / cnt).reshape(NB, NB)


def view_map(mi: np.ndarray) -> np.ndarray:
    """13x13 view intensities: mean of bins within +/-0.5 px of each integer offset."""
    g = -HALF + BIN * (np.arange(NB) + .5)
    out = np.zeros((13, 13))
    for iv, v in enumerate(range(-6, 7)):
        for iu, u in enumerate(range(-6, 7)):
            sel = (np.abs(g - v) < .5)[:, None] & (np.abs(g - u) < .5)[None, :]
            out[iv, iu] = np.nanmean(mi[sel])
    return out


def metrics(mi: np.ndarray) -> dict:
    g = -HALF + BIN * (np.arange(NB) + .5)
    yy, xx = np.meshgrid(g, g, indexing="ij")
    rr = np.hypot(xx, yy)
    centre = np.nanmean(mi[rr <= .5])
    pupil = np.nanmean(mi[rr <= 5.5])
    corner = (np.abs(np.abs(xx) - PITCH / 2) <= .75) & (np.abs(np.abs(yy) - PITCH / 2) <= .75)
    floor = np.nanmean(mi[corner])
    vm = view_map(mi)
    radial = [float(np.nanmean(mi[(rr >= a) & (rr < a + .5)])) for a in np.arange(0, 6.5, .5)]
    axis = [float(np.nanmean(mi[(np.abs(yy) <= .5) & (np.abs(np.abs(xx) - a) <= .25)])) for a in np.arange(0, 9.5, .5)]
    # toward the cell corners: |x| ~ |y| within 0.35 px, distance from centre in 0.5 px steps up to 9.2 px
    diag_band = np.abs(np.abs(xx) - np.abs(yy)) <= .5
    diag = [float(np.nanmean(mi[diag_band & (np.abs(rr - a) <= .25)])) for a in np.arange(0, 9.5, .5)]
    return dict(centre=float(centre), pupil_mean=float(pupil), corner_floor=float(floor),
                floor_over_pupil=float(floor / pupil), floor_over_centre=float(floor / centre),
                view_map_rel=(vm / vm[6, 6]).tolist(), radial_profile_0_to_6p5=radial,
                axis_profile_0_to_9=axis, diagonal_profile_0_to_9=diag)


def modulation(image: np.ndarray, y0: int, x0: int, size: int = 140) -> float:
    """First-harmonic modulation 2|c1|/c0 of a Hann-windowed block at the lattice frequency."""
    blk = image[y0:y0 + size, x0:x0 + size].astype(np.float64)
    w = np.outer(np.hanning(size), np.hanning(size))
    yy, xx = np.mgrid[:size, :size]
    c0 = np.sum(w * blk)
    vals = []
    for fx, fy in [(1 / PITCH, 0), (0, 1 / PITCH)]:
        c1 = np.sum(w * blk * np.exp(-2j * np.pi * (fx * xx + fy * yy)))
        vals.append(2 * abs(c1) / c0)
    return float(np.mean(vals))


def ideal_microimage(radius: float, floor: float = 0.0, ss: int = 8) -> np.ndarray:
    """Periodic F-matched pupil disks * lenslet diffraction * pixel box, on the pooling grid.

    floor adds an angularly unselective component as a uniform fraction of the
    mean cell irradiance (the 'halo' limit that carries no pupil position).
    """
    n = int(2 * 20 * ss)
    step = 1 / ss
    g = (np.arange(n) - n / 2 + .5) * step
    yy, xx = np.meshgrid(g, g, indexing="ij")
    img = np.zeros_like(xx)
    for j in range(-2, 3):
        for i in range(-2, 3):
            img += np.hypot(xx - i * PITCH, yy - j * PITCH) <= radius
    # lenslet diffraction (square aperture, incoherent, lambda*N = LAMBDA_N_PX) then pixel area
    fx = np.fft.fftfreq(n, d=step)
    FX, FY = np.meshgrid(fx, fx, indexing="xy")
    tri = lambda f: np.clip(1 - np.abs(f) * LAMBDA_N_PX, 0, None)   # OTF of sinc^2 with first zero at lambda*N
    otf = tri(FX) * tri(FY) * np.sinc(FX) * np.sinc(FY)
    img = np.real(np.fft.ifft2(np.fft.fft2(img) * otf))
    mean_cell = img[(np.abs(xx) < PITCH / 2) & (np.abs(yy) < PITCH / 2)].mean()
    img = (1 - floor) * img + floor * mean_cell
    out = np.full((NB, NB), np.nan)
    gb = -HALF + BIN * (np.arange(NB) + .5)
    ix = np.clip(np.round((gb - g[0]) / step).astype(int), 0, n - 1)
    out[:] = img[np.ix_(ix, ix)]
    return out


def kappa_prediction(floor_fraction: float, radius: float) -> dict:
    """Centroid baseline fraction for views +/-1, +/-2 under core + unselective floor.

    Pixel s receives core light from pupil position ~s (narrow kernel) and a floor
    that carries the pupil-mean position (0).  E[m | s] = (core * s + floor * 0)/(core + floor).
    """
    core = 1 - floor_fraction
    return {f"u={u}": float(core / (core + floor_fraction)) for u in (1, 2)}


def scene_pool(centers, raw_path: Path, circle: dict):
    """Pool micro-images of lenslets inside the bright disk, away from the cross and laser spot."""
    image = read_mono8(raw_path)
    cx, cy, r = circle["cx"], circle["cy"], circle["r"]
    rows, cols = np.mgrid[0:centers.shape[0], 0:centers.shape[1]]
    rho = np.hypot(cols - cx, rows - cy)
    arm = .17 * r
    sel = (rho <= .62 * r) & (np.abs(cols - cx) > arm) & (np.abs(rows - cy) > arm)
    return pool_pairs(image, centers, rows[sel], cols[sel]), int(sel.sum())


def plot(out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False,
                         "font.size": 9, "axes.edgecolor": "#8a8984", "xtick.color": "#52514e", "ytick.color": "#52514e"})
    res = json.loads((out / "white_mixing.json").read_text(encoding="utf-8"))
    blue, orange, aqua, gray = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2"
    measured = np.load(out / "white_microimage_MC.npy")
    ideal = ideal_microimage(6.5)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.6), facecolor="#fcfcfb")
    ext = [-HALF, HALF, HALF, -HALF]
    for ax, img, title in [(axes[0, 0], measured / np.nanmean(measured[np.hypot(*np.meshgrid(
            *(2 * [-HALF + BIN * (np.arange(NB) + .5)]))) <= 5.5]), "实测：视场中心90×90颗微透镜的平均微像"),
                           (axes[0, 1], ideal / np.nanmean(ideal[np.hypot(*np.meshgrid(
            *(2 * [-HALF + BIN * (np.arange(NB) + .5)]))) <= 5.5]), "理想：F数匹配光瞳圆盘⊗微透镜衍射⊗像元")]:
        im = ax.imshow(img, extent=ext, cmap="Blues", vmin=0, vmax=1.4)
        for k in (-PITCH / 2, PITCH / 2):
            ax.axhline(k, color="#52514e", linewidth=.6, linestyle=":"); ax.axvline(k, color="#52514e", linewidth=.6, linestyle=":")
        ax.set(title=title, xlabel="相对格点中心 x（sensor px）", ylabel="y（sensor px）")
        fig.colorbar(im, ax=ax, fraction=.046, label="相对光瞳内平均")
    ax = axes[1, 0]
    xs = np.arange(0, 9.5, .5)
    mc = res["zones"]["MC"]
    idl = res["ideal"]["r=6.5"]
    for key, style, marker, name in [("axis_profile_0_to_9", "-", "o", "沿轴（指向单元边）"),
                                     ("diagonal_profile_0_to_9", "--", "^", "沿对角（指向单元四角）")]:
        ax.plot(xs, np.array(mc[key]) / mc["pupil_mean"], linestyle=style, marker=marker, color=blue,
                linewidth=2, markersize=5, label=f"实测，{name}")
        ax.plot(xs, np.array(idl[key]) / idl["pupil_mean"], linestyle=style, marker=marker, color=orange,
                linewidth=2, markersize=5, label=f"理想，{name}")
    ax.axvline(PITCH / 2, color="#8a8984", linewidth=.8, linestyle=":")
    ax.axvline(PITCH / np.sqrt(2), color="#8a8984", linewidth=.8, linestyle=":")
    ax.set(title="视场中心剖面（6.5 px为单元边，9.2 px为单元角）", xlabel="离格点中心的距离（px）",
           ylabel="相对光瞳内平均", ylim=(0, 1.3))
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax = axes[1, 1]
    names = [a + b for a in "TMB" for b in "LCR"]
    grid = np.array([res["zones"][n]["floor_over_pupil"] for n in names]).reshape(3, 3)
    mod = np.array([res["zones"][n]["modulation"] for n in names]).reshape(3, 3)
    im = ax.imshow(grid, cmap="Oranges", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"底光 {grid[i, j]:.2f}\n调制 {mod[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="#0b0b0b")
    ax.set_xticks(range(3), ["左", "中", "右"]); ax.set_yticks(range(3), ["上", "中", "下"])
    ax.set_title("视场分区：单元四角亮度/光瞳内平均（理想%.3f）与调制度（理想%.2f）" % (
        res["ideal"]["r=6.5"]["floor_over_pupil"], res["ideal"]["r=6.5"]["modulation"]))
    fig.colorbar(im, ax=ax, fraction=.046)
    fig.tight_layout()
    fig.savefig(out / "white_mixing.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs/20261021_13x13_white_mixing"))
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        plot(args.out)
        return
    centers = np.load(RUN / "validated_inner_disk/mla_centers_ideal.npy")
    whites = sorted((RUN / "source_white").glob("*.raw"))
    white = np.mean([read_mono8(p).astype(np.float32) for p in whites], axis=0)
    sat = float(np.mean(white >= 250))

    nr, nc = centers.shape[:2]
    zones = {}
    for zy, fy in zip("TMB", (.12, .5, .88)):
        for zx, fx in zip("LCR", (.12, .5, .88)):
            r0, c0 = int(fy * nr) - 45, int(fx * nc) - 45
            mi = pool(white, centers, np.arange(r0, r0 + 90), np.arange(c0, c0 + 90))
            yc, xc = centers[r0 + 45, c0 + 45]
            m = metrics(mi)
            m["modulation"] = modulation(white, int(yc) - 70, int(xc) - 70)
            m["lenslet_rows_cols"] = [r0, r0 + 90, c0, c0 + 90]
            zones[zy + zx] = m
            np.save(args.out / f"white_microimage_{zy}{zx}.npy", mi)
            print(zy + zx, "floor/pupil %.3f  floor/centre %.3f  mod %.3f  view(6,6)/centre %.3f" % (
                m["floor_over_pupil"], m["floor_over_centre"], m["modulation"], m["view_map_rel"][12][12]), flush=True)

    # ideal reference: corner floor, view intensities, profiles and analytic first-harmonic modulation
    from scipy.special import j1
    ideal = {}
    for radius in (6.25, 6.5, 6.75):
        mm = metrics(ideal_microimage(radius))
        x = 2 * np.pi * radius / PITCH
        mod = 2 * abs(2 * j1(x) / x) * (1 - LAMBDA_N_PX / PITCH) * np.sinc(1 / PITCH)
        ideal[f"r={radius}"] = dict(floor_over_pupil=mm["floor_over_pupil"], floor_over_centre=mm["floor_over_centre"],
                                    view_6_6=mm["view_map_rel"][12][12], view_6_0=mm["view_map_rel"][6][12],
                                    modulation=float(mod), pupil_mean=mm["pupil_mean"],
                                    axis_profile_0_to_9=mm["axis_profile_0_to_9"],
                                    diagonal_profile_0_to_9=mm["diagonal_profile_0_to_9"])
    print("ideal", {k: {kk: round(vv, 4) for kk, vv in v.items() if not isinstance(vv, list)} for k, v in ideal.items()}, flush=True)

    # angularly unselective floor fraction: measured corner floor minus ideal corner floor,
    # expressed as a fraction of the pupil-mean irradiance
    mc = zones["MC"]
    ideal_floor = ideal["r=6.5"]["floor_over_pupil"]
    floor_fraction = (mc["floor_over_pupil"] - ideal_floor) / (1 - ideal_floor)
    pred = kappa_prediction(floor_fraction, 6.5)
    p1 = json.loads(P1_RESULTS.read_text(encoding="utf-8")) if P1_RESULTS.exists() else None

    # scene check: bright-disk interiors of the local circle-target RAW
    scene = {}
    if p1:
        for row in p1["data_1019"]["rows"]:
            if row["point"] not in SCENE_RAW:
                continue
            circle = dict(cx=row["center_xy"][0], cy=row["center_xy"][1], r=row["radius"])
            smi, n = scene_pool(centers, SCENE_RAW[row["point"]], circle)
            sm = metrics(smi)
            # white over the same lenslets as the scene pooling, so field position and phase coverage match
            rows_, cols_ = np.mgrid[0:centers.shape[0], 0:centers.shape[1]]
            rho = np.hypot(cols_ - circle["cx"], rows_ - circle["cy"]); arm = .17 * circle["r"]
            sel = (rho <= .62 * circle["r"]) & (np.abs(cols_ - circle["cx"]) > arm) & (np.abs(rows_ - circle["cy"]) > arm)
            wmi = pool_pairs(white, centers, rows_[sel], cols_[sel])
            wm = metrics(wmi)
            scene[str(row["point"])] = dict(lenslets=n, scene_floor_over_pupil=sm["floor_over_pupil"],
                                            white_same_field_floor_over_pupil=wm["floor_over_pupil"],
                                            scene_floor_over_centre=sm["floor_over_centre"],
                                            white_same_field_floor_over_centre=wm["floor_over_centre"],
                                            scene_axis_profile=sm["axis_profile_0_to_9"],
                                            white_axis_profile=wm["axis_profile_0_to_9"])
            np.save(args.out / f"scene_microimage_p{row['point']:02d}.npy", smi)
            print("scene", row["point"], n, "floor/pupil scene %.3f white %.3f" % (
                sm["floor_over_pupil"], wm["floor_over_pupil"]), flush=True)

    result = dict(
        purpose="13x13 white angular-mixing test; independent check of the core + wide-halo reading of P1",
        white_frames=[p.name for p in whites], white_fraction_ge_250=sat,
        pooling=dict(bin_px=BIN, half_window_px=HALF, zone_lenslets="90x90 per zone (sub-pixel lattice phase coverage > 1 px)", pitch_px=PITCH),
        corner_definition="bins within 0.75 px of the four cell corners (|dx|,|dy| ~ pitch/2)",
        ideal_model="periodic uniform pupil disks (F-matched radius ~6.5 px) * square-lenslet diffraction (lambda*N=%.3f px) * 1 px pixel box" % LAMBDA_N_PX,
        zones=zones, ideal=ideal,
        unselective_floor_fraction_centre=float(floor_fraction),
        kappa_prediction_core_plus_floor=pred,
        p1_centroid_kappa_range=[0.36, 0.40],
        scene_check=scene,
    )
    (args.out / "white_mixing.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(dict(floor_fraction=floor_fraction, kappa_pred=pred), indent=1))


if __name__ == "__main__":
    main()
