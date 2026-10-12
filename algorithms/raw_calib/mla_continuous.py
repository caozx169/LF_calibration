"""Opt-in continuous-window and pixel-integrated MLA center observers.

These return image-defined centers, not certified optical ray origins. The
existing production NCC/circle path is unchanged. All coordinates are XY0.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.special import expit

from .mla_calibration import fit_circle_algebraic


def subpixel_ncc_peak(correlation, coarse_xy, template_size=9):
    """Fit a full quadratic to the 3x3 NCC neighborhood of a declared peak."""
    x, y = np.asarray(coarse_xy, int) - template_size // 2
    if x < 1 or y < 1 or x+1 >= correlation.shape[1] or y+1 >= correlation.shape[0]:
        return np.full(2, np.nan), False
    yy, xx = np.mgrid[-1:2, -1:2]
    design = np.c_[xx.ravel()**2, yy.ravel()**2, (xx*yy).ravel(),
                   xx.ravel(), yy.ravel(), np.ones(9)]
    value = np.asarray(correlation[y-1:y+2, x-1:x+2], float).ravel()
    coeff = np.linalg.lstsq(design, value, rcond=None)[0]
    hessian = np.array([[2*coeff[0], coeff[2]], [coeff[2], 2*coeff[1]]])
    if not np.isfinite(coeff).all() or np.linalg.eigvalsh(hessian).max() >= -1e-9:
        return np.full(2, np.nan), False
    delta = -np.linalg.solve(hessian, coeff[3:5])
    if not np.isfinite(delta).all() or abs(delta).max() > .75:
        return np.full(2, np.nan), False
    return np.asarray(coarse_xy, float) + delta, True


def continuous_circle(image, center_xy, *, iterations=1, damping=.5):
    """Resample the original circle11 at a continuous center; optionally iterate.

    Interpolation is part of the treatment. A 21x21 native crop includes the
    interpolation halo. Failure never silently returns the input center.
    """
    origin = np.rint(center_xy).astype(int) - 10
    x, y = origin
    crop = np.asarray(image[y:y+21, x:x+21], np.float32)
    if crop.shape != (21, 21) or not np.isfinite(crop).all():
        return dict(xy=np.full(2, np.nan), valid=False, reason="native_crop", iterations=0)
    start = np.asarray(center_xy, float)
    current = start.copy()
    yy, xx = np.mgrid[-5:6, -5:6]
    last_step = np.inf
    converged = False
    for i in range(iterations):
        coordinates = np.array([yy+current[1]-origin[1], xx+current[0]-origin[0]])
        patch = map_coordinates(crop, coordinates, order=3, mode="nearest", prefilter=True)
        cx, cy, radius, ok = fit_circle_algebraic(patch)
        if not ok or not np.isfinite([cx, cy, radius]).all():
            return dict(xy=np.full(2, np.nan), valid=False, reason="circle_failure", iterations=i+1)
        step = np.array([cx-5, cy-5])
        last_step = float(np.linalg.norm(step))
        if iterations == 1:
            current += step
        else:
            current += damping*step
        if np.linalg.norm(current-start) > 2:
            return dict(xy=np.full(2, np.nan), valid=False, reason="left_identity", iterations=i+1)
        if last_step < .005:
            converged = True
            break
    return dict(xy=current, valid=True, reason="valid", iterations=i+1,
                converged=converged, last_step_px=last_step, radius=float(radius))


def integrated_pupil(image, coarse_xy, seed_xy, *, samples=4):
    """Fit a pixel-integrated soft circular pupil with a linear illumination plane.

    Four geometric parameters (center, radius, edge width) and four linear
    photometric parameters (amplitude, pupil x/y gradient, background). This
    model does not include asymmetric pupil clipping or unknown neighbor PSFs.
    """
    coarse = np.asarray(coarse_xy, int)
    x, y = coarse
    patch = np.asarray(image[y-4:y+5, x-4:x+5], float)
    failure = dict(xy=np.full(2, np.nan), valid=False, reason="patch_or_contrast")
    if patch.shape != (9, 9) or not np.isfinite(patch).all():
        return failure
    lo, hi = np.percentile(patch, [5, 95])
    if hi-lo <= 1e-6:
        return failure
    target = ((patch-lo)/(hi-lo)).ravel()
    yy, xx = np.mgrid[-4:5, -4:5]
    q = (np.arange(samples)+.5)/samples-.5
    qy, qx = np.meshgrid(q, q, indexing="ij")
    sx = xx.ravel()[:, None]+qx.ravel()
    sy = yy.ravel()[:, None]+qy.ravel()
    seed = np.asarray(seed_xy, float)-coarse

    def solve(parameters):
        dx, dy = sx-parameters[0], sy-parameters[1]
        pupil = expit((parameters[2]-np.sqrt(dx*dx+dy*dy+1e-12))/parameters[3])
        design = np.c_[pupil.mean(1), (pupil*dx/4).mean(1),
                       (pupil*dy/4).mean(1), np.ones(len(target))]
        photo = np.linalg.lstsq(design, target, rcond=None)[0]
        return design@photo-target, photo

    lower = np.r_[seed-1.5, 3., .08]
    upper = np.r_[seed+1.5, 4.6, 1.0]
    fit = least_squares(lambda p: solve(p)[0], np.r_[seed, 3.9, .22],
                        bounds=(lower, upper), loss="linear", max_nfev=35,
                        ftol=1e-7, xtol=1e-7, gtol=1e-7)
    residual, photo = solve(fit.x)
    center = coarse+fit.x[:2]
    good = bool(fit.success and np.isfinite(center).all() and photo[0] > 0
                and np.linalg.norm(center-seed_xy) < 2)
    return dict(xy=center if good else np.full(2, np.nan), valid=good,
                reason="valid" if good else "fit_or_identity", parameters=fit.x,
                photometric=photo, normalized_RMS=float(np.sqrt(np.mean(residual**2))),
                evaluations=int(fit.nfev), bound=bool(np.any(fit.active_mask)))
