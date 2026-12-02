"""Offline audit of P10's uniform-floor interpretation, using existing assets only.

Writes an isolated analysis directory. Does not operate cameras or replace any
calibration. White-image fits are diagnostic paraxial models, not metrology of
the installed gap. Scene measurements retain the archived target positions and
the existing centroid/gain-correction conventions, with cross9 reproduction.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.special import j1
from threadpoolctl import threadpool_limits

from analyze_20261019_circle_disparity import build_sampling_maps, read_mono8, VIEW_OFFSETS
from probe_circle_centroid_p1 import centroid, WINDOW, RING

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/20261022_13x13_evidence_audit"
P10 = ROOT / "runs/20261021_13x13_white_mixing"
P11 = ROOT / "runs/20261021_circle_centroid_longrange/longrange_results.json"
RUN20 = ROOT / "runs/20261020_recalibration"
UV = np.array([(u, v) for v in range(-6, 7) for u in range(-6, 7)], float)
CENTER = 84


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


class WhiteModel:
    """Periodic lenslet geometry under an incoherent uniform circular input cone.

    q=g/f, R=g/(2 F_image pitch), d/p=39.6/41.6. Circular-aperture
    diffraction and pixel integration are approximate. R and q vary separately
    because the image-side working F number was not measured. No AR damage or
    measured surface error is introduced. Missing mechanisms remain residuals.
    """
    def __init__(self, n=128):
        self.n = n
        k = np.fft.fftfreq(n, d=1/n)
        self.ky, self.kx = np.meshgrid(k, k, indexing="ij")
        self.kr = np.hypot(self.kx, self.ky)
        self.fill = np.pi/4 * (39.6/41.6)**2
        self.a = 39.6/(2*41.6)
        self.pixel = np.sinc(self.kx/13.0114)*np.sinc(self.ky/13.0114)
        self.gaps = -self.fill*self.disk_cf(self.a)
        self.gaps[0, 0] += 1
        g = -9.75 + .25*(np.arange(78)+.5)
        yy, xx = np.meshgrid(g, g, indexing="ij")
        self.sel = (np.abs(xx) < 13.0114/2) & (np.abs(yy) < 13.0114/2)
        self.x = xx[self.sel]/13.0114
        self.y = yy[self.sel]/13.0114

    def disk_cf(self, radius):
        z = 2*np.pi*radius*self.kr
        return np.divide(2*j1(z), z, out=np.ones_like(z), where=z != 0)

    def render(self, params, kind):
        q, radius, extra = params[:3]
        dx, dy = params[3:]
        pupil = self.disk_cf(radius)
        if kind == "uniform_floor":
            # extra is the fraction of total mean flux assigned to a constant.
            coeff = (1-extra)*pupil
            coeff[0, 0] = 1
            q = 1
        else:
            trans = 1. if kind == "transparent_gaps" else 0.
            coeff = pupil*(self.fill*self.disk_cf(abs(1-q)*self.a) + trans*self.gaps)
            # extra is additional isotropic blur in native sensor pixels.
            coeff *= np.exp(-2*np.pi**2*(extra/13.0114)**2*self.kr**2)
        nu = np.clip(.55*(116.48*q/39.6)*self.kr/41.6, 0, 1)
        diff = 2/np.pi*(np.arccos(nu)-nu*np.sqrt(1-nu**2))
        img = np.fft.ifft2(coeff*self.pixel*diff).real*self.n**2
        coords = np.array([(self.y-dy)*self.n, (self.x-dx)*self.n])
        values = map_coordinates(img, coords, order=1, mode="grid-wrap")
        return values/values.mean()

    def fit(self, measured, kind):
        obs = measured[self.sel]
        valid = np.isfinite(obs)
        obs = obs/np.nanmean(obs)
        def residual(t):
            pred = self.render(t, kind)
            pred = pred/np.mean(pred[valid])
            return (pred-obs)[valid]
        if kind == "uniform_floor":
            # q is fixed here; width and floor are allowed to compete.
            lo, hi = [1-1e-8, .40, 0, -.07, -.07], [1+1e-8, .80, .95, .07, .07]
            starts = [[1, r, floor, 0, 0] for r in [.49, .60, .69] for floor in [.3, .65]]
        else:
            lo, hi = [.70, .40, 0, -.07, -.07], [1.65, .80, 2., .07, .07]
            starts = [[q, r, .2, 0, 0] for q in [.9, 1.2, 1.45] for r in [.5, .63]]
        best = None
        for start in starts:
            fit = least_squares(residual, start, bounds=(lo, hi),
                                max_nfev=100, ftol=2e-6, xtol=2e-6, gtol=2e-6)
            if best is None or np.sum(fit.fun**2) < np.sum(best.fun**2):
                best = fit
        pred = self.render(best.x, kind)
        pred = pred/np.mean(pred[valid])
        amp = float(np.sqrt(np.mean((obs[valid]-1)**2)))
        return dict(parameters=dict(zip(["gap_over_f", "pupil_radius_over_pitch",
                                         "floor_flux_fraction" if kind == "uniform_floor" else "extra_blur_sensor_px",
                                         "phase_x_over_pitch", "phase_y_over_pitch"], map(float, best.x))),
                    normalized_rmse=float(np.sqrt(np.mean((pred[valid]-obs[valid])**2))),
                    residual_over_modulation_rms=float(np.sqrt(np.mean((pred[valid]-obs[valid])**2))/amp),
                    measured_modulation_rms=amp, finite_bins=int(valid.sum()), prediction=pred.tolist())


def white_fits():
    model = WhiteModel()
    saved = OUT/"white_model_fits.json"
    result = json.loads(saved.read_text(encoding="utf-8"))["results"] if saved.exists() else {}
    sources = [f"white_microimage_{z}.npy" for z in ["TL", "TC", "TR", "ML", "MC", "MR", "BL", "BC", "BR"]]
    sources += [f"scene_microimage_p{p:02d}.npy" for p in [1, 7, 8, 9]]
    for name in sources:
        if name in result:
            continue
        mi = np.load(P10/name)
        result[name] = {kind: model.fit(mi, kind) for kind in ["uniform_floor", "masked_geometry", "transparent_gaps"]}
        print("white fit", name, {k: round(v["normalized_rmse"], 4) for k, v in result[name].items()}, flush=True)
        save("white_model_fits.json", dict(
            assumptions="Paraxial diagnostic, uniform circular illumination, circular lenslets d=39.6um p=41.6um; effective pupil radius and gap ratio independent. Fits are descriptions, not identification of installed g/f.",
            results=result))
    # Entire scene images are transfer checks; no scene parameters are fitted here.
    transfer = {}
    for name in [f"scene_microimage_p{p:02d}.npy" for p in [1,7,8,9]]:
        obs = np.load(P10/name)[model.sel]
        valid = np.isfinite(obs); obs = obs/np.nanmean(obs)
        transfer[name] = {}
        for kind, fitted in result["white_microimage_MC.npy"].items():
            par = list(fitted["parameters"].values())
            pred = model.render(par, kind); pred /= np.mean(pred[valid])
            transfer[name][kind] = float(np.sqrt(np.mean((pred[valid]-obs[valid])**2)))
    save("white_model_fits.json", dict(
        assumptions="Paraxial diagnostic, uniform circular illumination, circular lenslets d=39.6um p=41.6um; effective pupil radius and gap ratio independent. Models have different parameter counts. Fits are descriptions, not identification of installed g/f. Sparse scene bins are excluded consistently from each residual.",
        results=result, white_MC_to_scene_no_refit_rmse=transfer))
    plot_white(model, result)


def plot_white(model, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(12, 7))
    for row, name in enumerate(["white_microimage_MC.npy", "scene_microimage_p07.npy"]):
        mi = np.load(P10/name)[model.sel]; mi /= np.nanmean(mi)
        obs_im = axs[row, 0].imshow(mi.reshape(52, 52), cmap="viridis", vmin=.4, vmax=1.5)
        axs[row, 0].set_title(name.replace("microimage_", ""))
        fig.colorbar(obs_im, ax=axs[row, 0], fraction=.046, label="Measured / mean")
        for ax, kind in zip(axs[row, 1:], ["uniform_floor", "transparent_gaps"]):
            r = result[name][kind]; pred = np.array(r["prediction"])
            residual_im = ax.imshow((pred-mi).reshape(52, 52), cmap="coolwarm", vmin=-.2, vmax=.2)
            ax.set_title(f"{kind}\nRMSE={r['normalized_rmse']:.3f}, residual/mod={r['residual_over_modulation_rms']:.2f}")
            fig.colorbar(residual_im, ax=ax, fraction=.046, label="Predicted - measured")
    fig.tight_layout(); fig.savefig(OUT/"white_models.png", dpi=140); plt.close(fig)


def centroids_all(stack, cx, cy, radius):
    """Archived centroid and first-order gain correction generalized to 169 views."""
    xy = np.array([centroid(v, cx, cy, radius)[0] for v in stack])
    reach = int(np.ceil(WINDOW*radius))+2
    x0, y0 = int(np.floor(cx))-reach, int(np.floor(cy))-reach
    sl = (slice(y0, y0+2*reach+1), slice(x0, x0+2*reach+1))
    yy, xx = np.mgrid[sl].astype(float)
    rr = np.hypot(xx-cx, yy-cy)
    center = stack[CENTER][sl].astype(float)
    interior = rr <= .85*radius
    bright = (center > .6*np.median(center[interior])) & interior
    bright = cv2.erode(bright.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    ring_bg = np.median(center[(rr >= RING[0]*radius) & (rr <= RING[1]*radius)])
    w = np.where(rr <= WINDOW*radius, center-ring_bg, 0.)
    mx, my = np.sum(w*xx)/w.sum(), np.sum(w*yy)/w.sum()
    var = np.array([np.sum(w*(xx-mx)**2), np.sum(w*(yy-my)**2)])/w.sum()
    design = np.c_[np.ones(bright.sum()), xx[bright]-cx, yy[bright]-cy]
    ratios = stack[:, sl[0], sl[1]][:, bright].astype(float)/center[bright]
    coef = np.linalg.lstsq(design, ratios.T, rcond=None)[0].T
    gradients = coef[:, 1:]/coef[:, :1]
    corrected = xy-gradients*var
    return xy, corrected


def angular_measurements(limit=None):
    data = json.loads(P11.read_text(encoding="utf-8"))
    # All 3 repeats at every near distance; one frame at each far/lateral position.
    selected = [r for r in data["frames"] if int(r["group"]) <= 24]
    used_far = set()
    for r in data["frames"]:
        if int(r["group"]) >= 26 and r["group"] not in used_far:
            selected.append(r); used_far.add(r["group"])
    if limit:
        selected = selected[:limit]
    centers = np.load(RUN20/"white/centers_ideal_yx.npy")
    _, _, colunit, rowunit = build_sampling_maps(centers)
    white = np.load(RUN20/"source_raw/white_mean.npy", mmap_mode="r")
    c9 = [int(np.flatnonzero(np.all(UV == [u, v], axis=1))[0]) for v, u in VIEW_OFFSETS]
    uv9 = UV[c9]
    rows = []
    for number, old in enumerate(selected):
        raw = read_mono8(RUN20/"source_raw"/old["group"]/old["name"]).astype(np.float32)
        cx, cy = old["center_xy"]; radius = old["radius"]
        reach = int(np.ceil(1.32*radius))+5
        x0, y0 = int(np.floor(cx))-reach, int(np.floor(cy))-reach
        x1, y1 = x0+2*reach+1, y0+2*reach+1
        if x0 < 0 or y0 < 0 or x1 > centers.shape[1] or y1 > centers.shape[0]:
            raise ValueError("Archived target crop leaves lattice")
        cc = centers[y0:y1, x0:x1]
        stack, flats = [], []
        for u, v in UV:
            mapx = np.asarray(cc[..., 1]+u*colunit[0]+v*rowunit[0], np.float32)
            mapy = np.asarray(cc[..., 0]+u*colunit[1]+v*rowunit[1], np.float32)
            stack.append(cv2.remap(raw, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
            flats.append(cv2.remap(white, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        stack, flats = np.array(stack), np.array(flats)
        unflat, rawcorr = centroids_all(stack, cx-x0, cy-y0, radius)
        flat, flatcorr = centroids_all(stack/np.maximum(flats, 1e-6), cx-x0, cy-y0, radius)
        variants = dict(raw=unflat, flat=flat, rawcorr=rawcorr, flatcorr=flatcorr)
        parity = {}
        for key, oldkey in [("raw", "centroid_raw_D"), ("flat", "centroid_flat_D"),
                            ("rawcorr", "centroid_raw_gaincorr_D")]:
            xy = variants[key]
            disparity = -np.sum((xy[c9]-xy[CENTER])*uv9)/np.sum(uv9**2)
            parity[key] = float(disparity-old[oldkey])
        if max(abs(v) for v in parity.values()) > 2e-5:
            raise AssertionError(f"cross9 reproduction failed: {parity}")
        row = {k: old[k] for k in ["group", "name", "reference_m", "reference_kind", "anchor", "center_xy", "radius"]}
        row.update(parity=parity, displacements={k: (v-v[CENTER]).tolist() for k, v in variants.items()},
                   white_relative=(np.mean(flats, axis=(1, 2))/np.mean(flats[CENTER])).tolist())
        rows.append(row)
        if number % 6 == 0 or number == len(selected)-1:
            print("angular", number+1, "/", len(selected), old["group"], "parity", max(abs(v) for v in parity.values()), flush=True)
    save("angular169_frames.json", dict(uv=UV.tolist(), rows=rows))


def angular_summary():
    data = json.loads((OUT/"angular169_frames.json").read_text(encoding="utf-8"))
    grouped = {}
    for r in data["rows"]:
        grouped.setdefault(r["group"], []).append(r)
    tr = [rs for g, rs in sorted(grouped.items()) if int(g) <= 21]
    if len(tr) < 3:
        print("cross9 parity checked; slope summary requires at least 3 distances", flush=True)
        return
    z = np.array([rs[0]["reference_m"] for rs in tr])
    radius_z = np.median([rs[0]["radius"]*rs[0]["reference_m"] for rs in tr])
    fview = radius_z/.375
    ideal_A = fview**2*.0000416/(2.8*13)
    fitout = {}
    norm = np.sum(UV**2, axis=1)
    for variant in ["raw", "flat", "rawcorr", "flatcorr"]:
        xy = np.array([np.median([r["displacements"][variant] for r in rs], axis=0) for rs in tr])
        d = np.divide(-np.sum(xy*UV[None], axis=2), norm[None], out=np.zeros((len(tr), 169)), where=norm[None] > 0)
        X = np.c_[1/z, np.ones(len(z))]
        a, c = np.linalg.lstsq(X, d, rcond=None)[0]
        rms = np.sqrt(np.mean((d-X@np.vstack([a, c]))**2, axis=0))
        cross = {}
        for u in range(1, 7):
            sel = ((np.abs(UV[:, 0]) == u) & (UV[:, 1] == 0)) | ((np.abs(UV[:, 1]) == u) & (UV[:, 0] == 0))
            cross[str(u)] = dict(A_mean=float(a[sel].mean()), kappa_mean=float(a[sel].mean()/ideal_A),
                                 A_by_direction=a[sel].tolist(), rms_by_direction=rms[sel].tolist())
        fitout[variant] = dict(A=a.tolist(), C=c.tolist(), rms=rms.tolist(), kappa=(a/ideal_A).tolist(), cross=cross)
    save("angular169_summary.json", dict(training_groups=[rs[0]["group"] for rs in tr],
        nominal_A_px_m=float(ideal_A), target_physical_radius_m=.375,
        caution="Nominal A uses user approximate target size and image-side F/2.8 assumption. Absolute kappa is conditional; relative angle variation uses the same target and references.",
        cross9_max_reproduction_error=max(abs(v) for r in data["rows"] for v in r["parity"].values()),
        fits=fitout))
    for v in ["flat", "rawcorr", "flatcorr"]:
        print("angular summary", v, {u: round(r["kappa_mean"], 3) for u, r in fitout[v]["cross"].items()}, flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, variant in zip(axs[:2], ["rawcorr", "flatcorr"]):
        values = np.array(fitout[variant]["kappa"]).reshape(13, 13)
        values[6,6] = np.nan
        im = ax.imshow(values, extent=[-6.5,6.5,6.5,-6.5], vmin=-.3, vmax=.8, cmap="coolwarm")
        ax.set_title(f"Apparent slope / nominal: {variant}")
        ax.set(xlabel="u", ylabel="v"); fig.colorbar(im, ax=ax, fraction=.045)
    for variant in ["rawcorr", "flatcorr", "flat"]:
        axs[2].plot(range(1,7), [fitout[variant]["cross"][str(u)]["kappa_mean"] for u in range(1,7)], "o-", label=variant)
    axs[2].axhline(.384, color="gray", linestyle="--", label="P10 constant 0.384")
    axs[2].set(xlabel="Cross angular radius", ylabel="Apparent slope / nominal")
    axs[2].legend(); fig.tight_layout(); fig.savefig(OUT/"angular169.png", dpi=150); plt.close(fig)


def field_audit():
    """Nested empirical field check with whole far anchors held out, including negative results."""
    source = ROOT/"docs/calibration/evidence/20261021_centroid_field_loao/field_loao.json"
    groups = json.loads(source.read_text(encoding="utf-8"))["groups"]
    anchors = ["26", "29", "32", "35", "38", "41"]
    near = [groups[f"{i:02d}"] for i in range(1,22)]
    iv = np.array([1/r["reference_m"] for r in near])
    y = np.array([r["y_px"] for r in near])
    xyfit = np.polyfit(iv, y, 1)
    correlations = dict(correlation_invZ_y=float(np.corrcoef(iv, y)[0,1]),
                        y_per_inverse_depth_px_m=float(xyfit[0]),
                        y_fit_residual_px=float(np.std(y-np.polyval(xyfit, iv))),
                        within_anchor_y_span_px={a: float(np.ptp([r["y_px"] for r in groups.values() if r["anchor"]==a])) for a in anchors})
    old = json.loads((ROOT/"docs/calibration/evidence/20261021_circle_centroid_p1/p1_full_1019.json").read_text(encoding="utf-8"))
    old_rows = [next(r for r in old["rows"] if r["point"]==i) for i in range(1,22)]
    old_y = np.array([r["center_xy"][1] for r in old_rows])
    old_iv = 1/np.array(old["laser_m"])
    correlations["1019_correlation_invZ_y"] = float(np.corrcoef(old_iv, old_y)[0,1])
    def features(rows, kind):
        return np.array([[1/r["Z_size"], 1]+([r["x_norm"]] if kind in ["x", "xy"] else [])+
                         ([(r["y_px"]-268)/537] if kind=="xy" else []) for r in rows])
    results = {}
    for observer in ["centroid_raw_gaincorr_D", "edge_D"]:
        results[observer] = {}
        for kind in ["none", "x", "xy"]:
            predictions, coefs = [], []
            for held in anchors:
                train = [r for r in groups.values() if int(r["group"])<=21 or
                         (r["anchor"] in anchors and r["anchor"]!=held)]
                X = features(train, kind)
                coef = np.linalg.lstsq(X, [r[observer] for r in train], rcond=None)[0]
                coefs.append(coef.tolist())
                for r in [r for r in groups.values() if r["anchor"]==held]:
                    feature = features([r], kind)[0]
                    invpred = (r[observer]-feature[1:]@coef[1:])/coef[0]
                    pred = 1/invpred if invpred>0 else None
                    predictions.append(dict(group=r["group"], held_out_anchor=held, predicted_m=pred,
                                            direct_reference_m=r["reference_m"] if r["group"]==held else None,
                                            radius_derived_reference_m=r["Z_size"],
                                            error_m=None if pred is None else pred-r["Z_size"]))
            absolute = [r for r in predictions if r["direct_reference_m"] is not None and r["group"]!="43"]
            errors = [r["error_m"] for r in absolute if r["error_m"] is not None]
            train_all = [r for r in groups.values() if int(r["group"])<=21 or r["anchor"] in anchors]
            coef_all = np.linalg.lstsq(features(train_all, kind), [r[observer] for r in train_all], rcond=None)[0]
            near_predictions = []
            for g in ["22", "23", "24"]:
                r = groups[g]; feature = features([r], kind)[0]
                invpred = (r[observer]-feature[1:]@coef_all[1:])/coef_all[0]
                pred = 1/invpred if invpred>0 else None
                near_predictions.append(dict(group=g, predicted_m=pred, reference_m=r["reference_m"],
                                             error_m=None if pred is None else pred-r["reference_m"]))
            results[observer][kind] = dict(far_direct_n=len(absolute), failures=len(absolute)-len(errors),
                far_direct_mae_m=float(np.mean(np.abs(errors))), far_direct_max_m=float(np.max(np.abs(errors))),
                A_range=[float(np.min(np.array(coefs)[:,0])), float(np.max(np.array(coefs)[:,0]))],
                coefficients=coefs, predictions=predictions, near_holdout_predictions=near_predictions,
                near_holdout_mae_m=float(np.mean([abs(r["error_m"]) for r in near_predictions if r["error_m"] is not None])))
    save("field_identifiability.json", dict(
        protocol="Nested none/x/xy empirical models. Each fold fits near groups 01-21 and the other five far anchors, holding out every view-position group of one anchor. All absolute far errors count the six laser anchors. Tile-estimated anchor43 and all its shifted groups are excluded entirely. Shifted-group Z_size is radius-derived as in P12. Near groups22-24 are predicted with all six far anchors and near01-21 for training. Not a validated production calibration.",
        confounding=correlations, results=results))
    print("field identifiability", correlations, flush=True)
    for observer, variants in results.items():
        print(observer, {k: round(v["far_direct_mae_m"], 3) for k,v in variants.items()}, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["white", "angular", "summary", "field", "all"])
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        if args.stage in ["white", "all"]:
            white_fits()
        if args.stage in ["angular", "all"]:
            angular_measurements(args.limit)
            angular_summary()
        elif args.stage == "summary":
            angular_summary()
        if args.stage in ["field", "all"]:
            field_audit()


if __name__ == "__main__":
    main()
