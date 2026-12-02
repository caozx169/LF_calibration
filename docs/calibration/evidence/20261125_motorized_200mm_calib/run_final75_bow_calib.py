"""Final 75-frame calibration with shared physical board-bow correction -> non-degenerate K/D + coef + field offset."""
import json
import os
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import cv2
cv2.setNumThreads(4)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg, optimize

t0 = time.time()
OUT = r"D:\20261125\calib_200mm_cross5x5"
z63 = np.load(os.path.join(OUT, "cross5x5_corners_v2.npz"))
z12 = np.load(os.path.join(OUT, "tilt_10m_corners.npz"))

nr, nc = [int(v) for v in z63["image_hw"]]
UV_ALL = z63["uv_all"].astype(np.float64)
SIDE = np.array([0, 1, 2, 3, 5, 6, 7, 8])
UV = UV_ALL[SIDE]
NORM2 = np.sum(UV**2, axis=1)
pitch_mm = 13.0144 * 0.0032  # 0.041646 mm

fnames = list(z63["filenames"]) + list(z12["filenames"])
N63 = len(z63["filenames"])
N = len(fnames)
is_tilt = np.array([False] * N63 + [True] * (N - N63), dtype=bool)
sb_xy = np.concatenate([z63["sb_corners_xy"], z12["sb_corners_xy"]], axis=0)
lk_xy = np.concatenate([z63["lk_corners_xy"], z12["lk_corners_xy"]], axis=0)

# Enforce consistent RIGHT-HANDED front-face ordering on ALL 75 frames across ALL 9 views!
sb_rh = sb_xy.copy()
lk_rh = lk_xy.copy()
for i in range(N):
    g = sb_rh[i, 4].reshape(5, 8, 2)
    vc = g[0, -1] - g[0, 0]
    vr = g[-1, 0] - g[0, 0]
    if (vc[0] * vr[1] - vc[1] * vr[0]) < 0:
        sb_rh[i] = sb_rh[i].reshape(9, 5, 8, 2)[:, ::-1, :, :].reshape(9, 40, 2)
        lk_rh[i] = lk_rh[i].reshape(9, 5, 8, 2)[:, ::-1, :, :].reshape(9, 40, 2)

# Station IDs for 63 corridor frames
times63 = [int(str(fn).split("_")[1][8:10]) * 3600 + int(str(fn).split("_")[1][10:12]) * 60 + int(str(fn).split("_")[1][12:14]) for fn in z63["filenames"]]
st63 = np.zeros(N63, dtype=int)
for i in range(1, N63):
    st63[i] = st63[i - 1] + (1 if times63[i] - times63[i - 1] > 25 else 0)
n_st63 = int(st63.max()) + 1

X0 = np.array([(c - 3.5) * 100.0 for r in range(5) for c in range(8)], dtype=np.float64)
Y0 = np.array([(r - 2.0) * 100.0 for r in range(5) for c in range(8)], dtype=np.float64)
u_b = X0 / 350.0
v_b = Y0 / 200.0
obj_flat = np.column_stack([X0, Y0, np.zeros_like(X0)]).astype(np.float32)
cpts_rh = [sb_rh[i, 4].reshape(-1, 1, 2).astype(np.float32) for i in range(N)]


def board_from_params(bparams, deg=2):
    if deg == 2:
        bx, by, bxy = bparams
        Z0 = bx * (u_b**2) + by * (v_b**2) + bxy * (u_b * v_b)
    elif deg == 3:
        bx, by, bxy, bx3, bx2y, bxy2, by3 = bparams
        Z0 = (bx * (u_b**2) + by * (v_b**2) + bxy * (u_b * v_b)
              + bx3 * (u_b**3 - 0.6 * u_b) + bx2y * (u_b**2 * v_b)
              + bxy2 * (u_b * v_b**2) + by3 * (v_b**3 - 0.6 * v_b))
    elif deg == 4:
        bx, by, bxy, bx4, by4, bx2y2 = bparams
        Z0 = (bx * (u_b**2) + by * (v_b**2) + bxy * (u_b * v_b)
              + bx4 * (u_b**4) + by4 * (v_b**4) + bx2y2 * (u_b**2 * v_b**2))
    Z0 = Z0 - Z0.mean()
    return np.column_stack([X0, Y0, Z0]).astype(np.float32)


def eval_pnp_bow(K, D, obj, indices=None):
    idxs = list(range(N)) if indices is None else list(indices)
    res, pves, Zs = [], [], np.zeros((len(idxs), 40), dtype=np.float64)
    for k, i in enumerate(idxs):
        _, rv, tv = cv2.solvePnP(obj_flat, cpts_rh[i], K, D, flags=cv2.SOLVEPNP_IPPE)
        _, rv, tv = cv2.solvePnP(obj, cpts_rh[i], K, D, rv, tv, True, flags=cv2.SOLVEPNP_ITERATIVE)
        rv, tv = cv2.solvePnPRefineLM(obj, cpts_rh[i], K, D, rv, tv)
        pr, _ = cv2.projectPoints(obj, rv, tv, K, D)
        diff = cpts_rh[i].reshape(-1, 2) - pr.reshape(-1, 2)
        res.append(diff.ravel())
        pves.append(float(np.sqrt(np.mean(np.sum(diff**2, axis=1)))))
        R, _ = cv2.Rodrigues(rv)
        Zs[k] = ((obj.astype(np.float64) @ R.T) + tv.ravel())[:, 2]
    return np.concatenate(res), np.array(pves), Zs


def fit_joint_bow(label, deg=2, free_pp=True):
    nb = {2: 3, 3: 7, 4: 6}[deg]
    if free_pp:
        p0 = [4800.0, (nc - 1) / 2.0, (nr - 1) / 2.0, 2.9] + [0.0] * nb
        lb = [2000.0, 150.0, 100.0, -5.0] + [-30.0] * nb
        ub = [7000.0, 560.0, 440.0, 10.0] + [30.0] * nb
        ds = [2e-3, 1e-3, 1e-3, 1e-2] + [5e-2] * nb
    else:
        p0 = [4800.0, 2.9] + [0.0] * nb
        lb = [2000.0, -5.0] + [-30.0] * nb
        ub = [7000.0, 10.0] + [30.0] * nb
        ds = [2e-3, 1e-2] + [5e-2] * nb

    def unpack(p):
        if free_pp:
            f, cx, cy, k1 = p[:4]
            bp = p[4:]
        else:
            f, k1 = p[:2]
            cx, cy = (nc - 1) / 2.0, (nr - 1) / 2.0
            bp = p[2:]
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]], dtype=np.float64)
        D = np.array([k1, 0, 0, 0, 0], dtype=np.float64)
        return K, D, board_from_params(bp, deg=deg), bp

    sol = optimize.least_squares(
        lambda p: eval_pnp_bow(*unpack(p)[:3])[0],
        p0, bounds=(lb, ub), diff_step=ds, ftol=1e-6, xtol=1e-5, max_nfev=40
    )
    K, D, obj, bp = unpack(sol.x)
    r, pve, Z75 = eval_pnp_bow(K, D, obj)
    J = sol.jac
    s2 = float(np.sum(r**2) / (len(r) - N * 6 - len(sol.x)))
    se = np.sqrt(np.maximum(np.diag(s2 * np.linalg.inv(J.T @ J)), 0.0))
    cvs = [100.0 * float(np.std(Z75[:N63][st63 == s].mean(1)) / np.mean(Z75[:N63][st63 == s].mean(1))) for s in range(n_st63) if (st63 == s).sum() >= 3]
    z_sag_pp = float(obj[:, 2].max() - obj[:, 2].min())
    info = {
        "label": label, "deg": deg, "free_pp": free_pp,
        "rms75": round(float(np.sqrt(np.mean(pve**2))), 4),
        "rms63": round(float(np.sqrt(np.mean(pve[:N63]**2))), 4),
        "rms12": round(float(np.sqrt(np.mean(pve[N63:]**2))), 4),
        "f_mm": round(float(K[0, 0] * pitch_mm), 2), "f_se_mm": round(float(se[0] * pitch_mm), 2),
        "fx_px": round(float(K[0, 0]), 2),
        "cx": round(float(K[0, 2]), 2), "cx_se": round(float(se[1] if free_pp else 0.0), 2),
        "cy": round(float(K[1, 2]), 2), "cy_se": round(float(se[2] if free_pp else 0.0), 2),
        "k1": round(float(D[0]), 4), "k1_se": round(float(se[3 if free_pp else 1]), 4),
        "station63_Z_CV_pct": round(float(np.mean(cvs)), 4),
        "board_sag_pp_mm": round(z_sag_pp, 2),
        "bow_params_mm": [round(float(v), 3) for v in bp],
        "Z63_range_m": [round(float(Z75[:N63].min() / 1000.0), 2), round(float(Z75[:N63].max() / 1000.0), 2)],
        "Z12_range_m": [round(float(Z75[N63:].min() / 1000.0), 2), round(float(Z75[N63:].max() / 1000.0), 2)],
    }
    print(f"BOW_CALIB {label:18s}: rms75={info['rms75']:.4f} (63:{info['rms63']:.4f}, 12:{info['rms12']:.4f}) | f={info['f_mm']:.2f}+-{info['f_se_mm']:.2f}mm | pp=({info['cx']:.1f}+-{info['cx_se']:.1f},{info['cy']:.1f}+-{info['cy_se']:.1f}) | k1={info['k1']:.3f}+-{info['k1_se']:.3f} | sag_pp={z_sag_pp:.2f}mm | stCV={info['station63_Z_CV_pct']:.3f}%", flush=True)
    return info, K, D, obj, Z75, pve


print("=== STAGE 3 (BOW-CORRECTED NON-DEGENERATE INTRINSICS) ===", flush=True)
info_d2_fix, K_d2_fix, D_d2_fix, obj_d2_fix, Z_d2_fix, pve_d2_fix = fit_joint_bow("deg2_fixpp", deg=2, free_pp=False)
info_d2_fre, K_d2_fre, D_d2_fre, obj_d2_fre, Z_d2_fre, pve_d2_fre = fit_joint_bow("deg2_freepp", deg=2, free_pp=True)
info_d3_fre, K_d3_fre, D_d3_fre, obj_d3_fre, Z_d3_fre, pve_d3_fre = fit_joint_bow("deg3_freepp", deg=3, free_pp=True)
info_d4_fre, K_d4_fre, D_d4_fre, obj_d4_fre, Z_d4_fre, pve_d4_fre = fit_joint_bow("deg4_freepp", deg=4, free_pp=True)

# Use deg2_freepp (clean, minimal 3-param quadratic bow, zero overfitting!) as primary K/D, and cross-check deg3_freepp!
K_pri, D_pri, obj_pri, Z_pri, info_pri = K_d2_fre, D_d2_fre, obj_d2_fre, Z_d2_fre, info_d2_fre
f_eff_mm = K_pri[0, 0] * pitch_mm

# ============================================================================
# STAGE 4: 75-frame Coef & Field Offset (using bow-corrected free K/D!)
# ============================================================================
y_all = lk_rh[:, 4, :, 1]
Y_LO = max(0.0, float(np.floor(y_all.min() - 5)))
Y_HI = min(float(nr - 1), float(np.ceil(y_all.max() + 5)))


def make_basis_fn(kind):
    if kind == "curve_only":
        return 0, lambda xy: np.zeros(xy.shape[:-1] + (0,), dtype=np.float64)
    if kind == "poly1_xy":
        def bfn(xy):
            xn = (xy[..., 0] - (nc - 1) / 2.0) / ((nc - 1) / 2.0)
            yn = (xy[..., 1] - (nr - 1) / 2.0) / ((nr - 1) / 2.0)
            return np.stack([np.ones_like(xn), xn, yn], axis=-1)
        return 3, bfn
    if kind == "poly2_xy":
        def bfn(xy):
            xn = (xy[..., 0] - (nc - 1) / 2.0) / ((nc - 1) / 2.0)
            yn = (xy[..., 1] - (nr - 1) / 2.0) / ((nr - 1) / 2.0)
            return np.stack([np.ones_like(xn), xn, yn, xn**2, xn * yn, yn**2], axis=-1)
        return 6, bfn
    if kind in ("bilinear_4x2_band", "bilinear_5x2_band", "bilinear_5x3_band"):
        nx, ny = {"bilinear_4x2_band": (4, 2), "bilinear_5x2_band": (5, 2), "bilinear_5x3_band": (5, 3)}[kind]
        nn = nx * ny
        def bfn(xy):
            tx = np.clip(xy[..., 0] / float(nc - 1), 0.0, 1.0) * (nx - 1)
            ty = np.clip((xy[..., 1] - Y_LO) / (Y_HI - Y_LO), 0.0, 1.0) * (ny - 1)
            ix = np.minimum(np.floor(tx).astype(int), nx - 2)
            iy = np.minimum(np.floor(ty).astype(int), ny - 2)
            fx, fy = tx - ix, ty - iy
            out = np.zeros(xy.shape[:-1] + (nn,), dtype=np.float64)
            flat = out.reshape(-1, nn)
            rows = np.arange(len(flat))
            for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
                flat[rows, ((iy + dy) * nx + ix + dx).ravel()] += w.ravel()
            return out
        return nn, bfn
    raise ValueError(kind)


frames = []
for i in range(N):
    frames.append({
        "idx": i, "is_tilt": bool(is_tilt[i]),
        "center": lk_rh[i, 4], "side": lk_rh[i, SIDE],
        "delta": lk_rh[i, SIDE] - lk_rh[i, 4][None, :, :],
        "Z": Z_pri[i],
    })

order_z = sorted(range(N), key=lambda k: float(frames[k]["Z"].mean()))
n20 = max(1, int(np.ceil(0.20 * N)))
near_te, near_tr = order_z[:n20], order_z[n20:]
far_te, far_tr = order_z[-n20:], order_z[:-n20]

models = ["curve_only", "poly1_xy", "poly2_xy", "bilinear_4x2_band", "bilinear_5x2_band", "bilinear_5x3_band"]
suite = {}
full_fits = {}

print("\n=== STAGE 4 (BOW-CORRECTED FREE K: f=%.2f mm, k1=%.3f) ===" % (f_eff_mm, D_pri[0]), flush=True)
for mname in models:
    nn, bfn = make_basis_fn(mname)
    npar = 2 + 8 * 2 * nn
    qs, bs, ws = [], [], []
    for f in frames:
        w = bfn(f["side"])
        ws.append(w)
        q = np.zeros((npar, npar)); b = np.zeros(npar)
        des = np.c_[1000.0 / f["Z"], np.ones(40)]
        q[:2, :2] = 8.0 * (des.T @ des)
        proj = np.einsum("vnc,vc->vn", f["delta"], UV) / NORM2[:, None]
        b[:2] = des.T @ proj.sum(axis=0)
        if nn > 0:
            for v in range(8):
                wv = w[v]
                for comp in range(2):
                    fi = slice(2 + (v * 2 + comp) * nn, 2 + (v * 2 + comp + 1) * nn)
                    q[fi, fi] = (wv.T @ wv) / NORM2[v]
                    cr = (UV[v, comp] / NORM2[v]) * (des.T @ wv)
                    q[:2, fi] = cr; q[fi, :2] = cr.T
                    b[fi] = (wv.T @ f["delta"][v, :, comp]) / NORM2[v]
        qs.append(q); bs.append(b)
    Q_all, B_all = sum(qs), sum(bs)

    def fit_qb(Q, B, check_cond=False):
        ids = np.arange(npar) if nn == 0 else np.r_[0, np.arange(2, npar)]
        qq = Q[np.ix_(ids, ids)]; bb = B[ids]
        sc = np.sqrt(np.maximum(np.diag(qq), 0.0))
        corr = qq / sc[:, None] / sc[None, :]
        cond = None
        if check_cond:
            eig = linalg.eigvalsh(corr)
            cond = round(float(np.sqrt(eig[-1] / max(eig[0], 1e-30))), 2)
        sol = linalg.solve(corr, bb / sc, assume_a="pos") / sc
        beta = np.zeros(npar); beta[ids] = sol
        if nn > 0:
            field = beta[2:].reshape(8, 2, nn)
            w_c = bfn(np.array([[(nc - 1) / 2.0, (nr - 1) / 2.0]]))
            f_c = np.einsum("ni,vci->vc", w_c, field)
            q_shift = float(np.mean(np.einsum("vc,vc->v", f_c, UV) / NORM2))
            if mname in ("poly1_xy", "poly2_xy"):
                field[:, :, 0] -= q_shift * UV
            else:
                field -= q_shift * UV[:, :, None]
            beta[1] += q_shift
        return beta, cond

    def eval_sub(beta, te_ids):
        alongs, perps, errs, rels, zpf, ztf = [], [], [], [], [], []
        n_inv = 0
        A, C = beta[0], beta[1]
        for k in te_ids:
            f = frames[k]
            off = np.einsum("vni,vci->vnc", ws[k], beta[2:].reshape(8, 2, nn)) if nn > 0 else 0.0
            d_pred = A * (1000.0 / f["Z"]) + C
            res = f["delta"] - off - UV[:, None, :] * d_pred[None, :, None]
            al = np.einsum("vnc,vc->vn", res, UV) / NORM2[:, None]
            pp = (res[..., 1] * UV[:, 0, None] - res[..., 0] * UV[:, 1, None]) / NORM2[:, None]
            alongs.append(float(np.sqrt(np.mean(al**2))))
            perps.append(float(np.sqrt(np.mean(pp**2))))
            d_bar = (np.einsum("vnc,vc->vn", f["delta"] - off, UV) / NORM2[:, None]).mean(axis=0)
            inv_z = (d_bar - C) / A
            ok = inv_z > 0
            n_inv += int((~ok).sum())
            if ok.any():
                zt = f["Z"][ok] / 1000.0
                zp = 1.0 / inv_z[ok]
                errs.append(np.abs(zp - zt))
                rels.append(100.0 * np.abs(zp - zt) / zt)
                zpf.append(float(np.median(zp))); ztf.append(float(np.mean(zt)))
        ae = np.concatenate(errs); ar = np.concatenate(rels)
        return {
            "along_rms_px": round(float(np.mean(alongs)), 4),
            "perp_rms_px": round(float(np.mean(perps)), 4),
            "depth_MAE_m": round(float(np.mean(ae)), 3),
            "depth_RMSE_m": round(float(np.sqrt(np.mean(ae**2))), 3),
            "depth_rel_MAE_pct": round(float(np.mean(ar)), 2),
            "invalid_corners": n_inv, "z_true_f": ztf, "z_pred_f": zpf,
        }

    beta_full, cond_f = fit_qb(Q_all, B_all, check_cond=True)
    full_fits[mname] = (beta_full, ws, qs, bs)

    loo_al, loo_pp, loo_err, loo_rel, loo_zp, loo_zt = [], [], [], [], [], []
    loo_inv = 0
    for k in range(N):
        bk, _ = fit_qb(Q_all - qs[k], B_all - bs[k])
        ek = eval_sub(bk, [k])
        loo_al.append(ek["along_rms_px"]); loo_pp.append(ek["perp_rms_px"])
        loo_err.append(ek["depth_MAE_m"]); loo_rel.append(ek["depth_rel_MAE_pct"])
        loo_inv += ek["invalid_corners"]
        loo_zp.extend(ek["z_pred_f"]); loo_zt.extend(ek["z_true_f"])

    # Out-of-sample test: train ONLY on 63 corridor frames (19-47m), test on 12 tilted (~14.8m)!
    b63, _ = fit_qb(sum(qs[:N63]), sum(bs[:N63]))
    e63_12 = eval_sub(b63, list(range(N63, N)))
    bn, _ = fit_qb(sum(qs[j] for j in near_tr), sum(bs[j] for j in near_tr))
    en = eval_sub(bn, near_te)
    bf, _ = fit_qb(sum(qs[j] for j in far_tr), sum(bs[j] for j in far_tr))
    ef = eval_sub(bf, far_te)

    zt_a, zp_a = np.array(loo_zt), np.array(loo_zp)
    bins = {}
    for bnm, lo, hi in [("14_17m_tilt", 12, 17.5), ("18_25m", 17.5, 25.5), ("25_35m", 25.5, 36.0), ("36_49m", 36.0, 52.0)]:
        bm = (zt_a >= lo) & (zt_a < hi)
        if bm.any():
            bins[bnm] = {"n": int(bm.sum()), "MAE_m": round(float(np.mean(np.abs(zp_a[bm] - zt_a[bm]))), 3),
                         "rel_pct": round(float(100.0 * np.mean(np.abs(zp_a[bm] - zt_a[bm]) / zt_a[bm])), 2)}

    A_f, C_f = float(beta_full[0]), float(beta_full[1])
    z0_m = float(-A_f / C_f)
    b_step = float(abs(A_f) * pitch_mm / (f_eff_mm / 1000.0))
    suite[mname] = {
        "cond": cond_f, "A_px_m": round(A_f, 4), "C_px_center_gauge": round(C_f, 5),
        "Z0_center_m": round(z0_m, 2), "B_step_mm": round(b_step, 3),
        "model_D_eq_minus_d_coef": {"a_mm": round(-A_f * 1000.0, 2), "b_mm": 0.0, "c": round(-C_f, 5)},
        "LOO_75": {
            "along_rms_px": round(float(np.mean(loo_al)), 4), "perp_rms_px": round(float(np.mean(loo_pp)), 4),
            "depth_MAE_m": round(float(np.mean(loo_err)), 3), "depth_rel_MAE_pct": round(float(np.mean(loo_rel)), 2),
            "invalid_corners": loo_inv, "by_depth_bin": bins,
        },
        "train63_test12tilt": {k: v for k, v in e63_12.items() if not k.endswith("_f")},
        "near_20pct": {k: v for k, v in en.items() if not k.endswith("_f")},
        "far_20pct": {k: v for k, v in ef.items() if not k.endswith("_f")},
    }
    print(f"  {mname:18s} | cond={cond_f:5.1f} | A={A_f:7.3f} C={C_f:+.4f} Z0={z0_m:5.1f}m B={b_step:.2f}mm | LOO75 along={suite[mname]['LOO_75']['along_rms_px']:.4f}px MAE={suite[mname]['LOO_75']['depth_MAE_m']:.3f}m ({suite[mname]['LOO_75']['depth_rel_MAE_pct']:.2f}%) | tr63->te12={e63_12['depth_rel_MAE_pct']:.2f}% | Near={en['depth_rel_MAE_pct']:.2f}% Far={ef['depth_rel_MAE_pct']:.2f}%", flush=True)

best_m = min(("poly2_xy", "bilinear_4x2_band", "bilinear_5x2_band", "bilinear_5x3_band"), key=lambda m: suite[m]["LOO_75"]["depth_rel_MAE_pct"])
print(f"\nFINAL_BEST_MODEL: {best_m} -> LOO75 MAE={suite[best_m]['LOO_75']['depth_MAE_m']}m ({suite[best_m]['LOO_75']['depth_rel_MAE_pct']}%), bins={suite[best_m]['LOO_75']['by_depth_bin']}", flush=True)

# Save final clean bundle + report
beta_b, ws_b, qs_b, bs_b = full_fits[best_m]
beta_c, _, _, _ = full_fits["curve_only"]
np.savez_compressed(
    os.path.join(OUT, "calib_200mm_cross5x5_final75_bundle.npz"),
    K=K_pri, D=D_pri, image_hw=np.array([nr, nc]), uv_all=UV_ALL, y_band=np.array([Y_LO, Y_HI]),
    board_3d_mm=obj_pri, curve_only_A_px_m=beta_c[0], curve_only_C_px=beta_c[1],
    best_field_model=np.array(best_m), best_field_beta=beta_b, Z_pnp_mm=Z_pri, is_tilt=is_tilt,
)
with open(os.path.join(OUT, "final75_report.json"), "w", encoding="utf-8") as f:
    json.dump({
        "intrinsics_bow_models": {"deg2_fixpp": info_d2_fix, "deg2_freepp": info_d2_fre, "deg3_freepp": info_d3_fre, "deg4_freepp": info_d4_fre},
        "selected_K": info_pri, "best_field_model": best_m, "field_suite_75": suite,
    }, f, indent=2, ensure_ascii=False)

# Plot Final 2x2 QA figure
fig, axes = plt.subplots(2, 2, figsize=(14, 10.2), constrained_layout=True)

# (0,0) Board 3D bow surface recovered (in mm)
ax = axes[0, 0]
uu, vv = np.mgrid[-1:1.01:0.05, -1:1.01:0.05]
bx, by, bxy = info_d2_fre["bow_params_mm"]
zz = bx * uu**2 + by * vv**2 + bxy * uu * vv
zz -= zz.mean()
im0 = ax.imshow(zz.T, cmap="coolwarm", extent=[-350, 350, 200, -200], aspect="equal")
plt.colorbar(im0, ax=ax, fraction=0.046, label="Out-of-plane bow dZ (mm)")
ax.set(xlabel="Board long axis X (mm)", ylabel="Board short axis Y (mm)",
       title=f"Recovered KT Board Bow (p-p {info_d2_fre['board_sag_pp_mm']:.1f} mm: bx={bx:+.2f}, by={by:+.2f}, bxy={bxy:+.2f} mm)")

# (0,1) Disparity vs 1/Z across full 14.8 - 47.4 m range
inv_z_f, d_raw_f, d_cor_f = [], [], []
A_b, C_b = beta_b[0], beta_b[1]
nn_b, bfn_b = make_basis_fn(best_m)
fb_arr = beta_b[2:].reshape(8, 2, nn_b)
for k, f in enumerate(frames):
    inv_z_f.append(float(np.mean(1000.0 / f["Z"])))
    d_raw_f.append(float(np.median((np.einsum("vnc,vc->vn", f["delta"], UV) / NORM2[:, None]).mean(0))))
    off = np.einsum("vni,vci->vnc", ws_b[k], fb_arr)
    d_cor_f.append(float(np.median((np.einsum("vnc,vc->vn", f["delta"] - off, UV) / NORM2[:, None]).mean(0))))
inv_z_f = np.array(inv_z_f); d_raw_f = np.array(d_raw_f); d_cor_f = np.array(d_cor_f)
r2_raw = float(np.corrcoef(inv_z_f, d_raw_f)[0, 1]**2)
r2_cor = float(np.corrcoef(inv_z_f, d_cor_f)[0, 1]**2)
axes[0, 1].scatter(inv_z_f, d_raw_f, s=22, color="#94a3b8", alpha=0.6, label=f"No field (R2={r2_raw:.4f})")
axes[0, 1].scatter(inv_z_f[~is_tilt], d_cor_f[~is_tilt], s=26, color="#2563eb", alpha=0.9, label=f"+ {best_m} corridor 63 (R2={r2_cor:.5f})")
axes[0, 1].scatter(inv_z_f[is_tilt], d_cor_f[is_tilt], s=44, marker="^", color="#16a34a", edgecolor="k", lw=0.5, label=f"+ {best_m} tilt 12 (~{Z_pri[N63:].mean()/1000:.1f} m)")
xx = np.linspace(0.0, inv_z_f.max() * 1.05, 100)
axes[0, 1].plot(xx, A_b * xx + C_b, "k--", lw=1.3, label=f"d={A_b:.2f}/Z_m{C_b:+.4f} (Z0={-A_b/C_b:.1f}m)")
axes[0, 1].axhline(0, color="gray", lw=0.7, ls=":")
axes[0, 1].set(xlabel="Calibrated PnP 1/Z (1/m)", ylabel="Normalized disparity (px/step)", title="75-Frame Disparity vs 1/Z (14.8-47.4 m)")
axes[0, 1].grid(alpha=0.25); axes[0, 1].legend(fontsize=8)

# (1,0) 75-fold LOO Depth Prediction
Q_t = sum(qs_b); B_t = sum(bs_b); ids_b = np.r_[0, np.arange(2, len(beta_b))]
zt_l, zp_l = [], []
for k in range(N):
    qq = (Q_t - qs_b[k])[np.ix_(ids_b, ids_b)]; bb = (B_t - bs_b[k])[ids_b]
    sc_ = np.sqrt(np.diag(qq))
    sol = linalg.solve(qq / sc_[:, None] / sc_[None, :], bb / sc_, assume_a="pos") / sc_
    bk = np.zeros(len(beta_b)); bk[ids_b] = sol
    f = frames[k]
    off = np.einsum("vni,vci->vnc", ws_b[k], bk[2:].reshape(8, 2, nn_b))
    d_bar = (np.einsum("vnc,vc->vn", f["delta"] - off, UV) / NORM2[:, None]).mean(0)
    zp = 1.0 / ((d_bar - bk[1]) / bk[0])
    zt_l.append(float(np.mean(f["Z"]) / 1000.0)); zp_l.append(float(np.median(zp)))
zt_l = np.array(zt_l); zp_l = np.array(zp_l)
axes[1, 0].scatter(zt_l[~is_tilt], zp_l[~is_tilt], s=26, color="#2563eb", alpha=0.85, label="Corridor 63 (LOO)")
axes[1, 0].scatter(zt_l[is_tilt], zp_l[is_tilt], s=44, marker="^", color="#16a34a", edgecolor="k", lw=0.5, label="Tilted 12 (LOO)")
axes[1, 0].plot([13, 50], [13, 50], "k--", lw=1.2)
axes[1, 0].set(xlim=(13, 50), ylim=(13, 52), xlabel="Calibrated PnP Z (m)", ylabel="75-fold LOO LF Z (m)",
               title=f"75-Fold LOO Depth ({best_m}: MAE={suite[best_m]['LOO_75']['depth_MAE_m']:.2f}m / {suite[best_m]['LOO_75']['depth_rel_MAE_pct']:.2f}%)")
axes[1, 0].grid(alpha=0.25); axes[1, 0].legend(fontsize=8)

# (1,1) Spatial Field Map
gy, gx = np.mgrid[int(Y_LO):int(Y_HI):4, 10:nc - 10:4]
gxy = np.stack([gx, gy], axis=-1).astype(np.float64)
gw = bfn_b(gxy)
gf = np.einsum("hwi,vci->vhwc", gw, fb_arr)
gf_along = np.mean(np.einsum("vhwc,vc->vhw", gf, UV) / NORM2[:, None, None], axis=0)
im_f = axes[1, 1].imshow(gf_along, cmap="RdBu_r", extent=[10, nc - 10, Y_HI, Y_LO], aspect="auto")
plt.colorbar(im_f, ax=axes[1, 1], fraction=0.046, label="Mean F_along (px/step)")
axes[1, 1].set(xlabel="x (view px)", ylabel="y (view px, 8%-71% band)", title=f"Fitted Spatial Field ({best_m}, range=[{gf_along.min():+.3f}, {gf_along.max():+.3f}] px/step)")

fig.suptitle(f"Final 75-Frame Calibration (Bow-Corrected Free K: f={f_eff_mm:.2f}+-{info_pri['f_se_mm']:.2f} mm, cx={K_pri[0,2]:.1f}, cy={K_pri[1,2]:.1f}, k1={D_pri[0]:.3f})")
fig.savefig(os.path.join(OUT, "final75_calib_qa.png"), dpi=160)
plt.close(fig)
print(f"DONE in {time.time() - t0:.1f}s", flush=True)
