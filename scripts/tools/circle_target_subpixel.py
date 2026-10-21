"""Measure a bright circular disk inside a dark annulus, in view pixels.

Hough locates the disk on a locally normalized image. Measurement uses the
outward dark-going edge of that same disk on floating-point intensities.
Each view is fit independently; no depth values enter detection or fitting.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import least_squares


def locate_disk(view):
    h, w = view.shape
    x0, x1 = int(.26*w), int(.69*w)
    y0, y1 = int(.22*h), int(.77*h)
    crop = view[y0:y1, x0:x1]
    lo, hi = np.percentile(crop, [5, 90])
    scaled = np.clip((crop-lo)/max(hi-lo, 1e-6)*255, 0, 255).astype(np.uint8)
    scaled = cv2.GaussianBlur(scaled, (5, 5), 1.)
    circles = cv2.HoughCircles(scaled, cv2.HOUGH_GRADIENT, 1, 30,
                              param1=80, param2=40, minRadius=45, maxRadius=120)
    if circles is None:
        raise ValueError('No disk found in the fixed target ROI')
    seed = circles[0, 0].astype(float)
    seed[:2] += [x0, y0]
    # Hough may select either concentric edge. Select the inner disk by its
    # negative outward contrast, without using a laser distance or prior radius.
    theta = np.linspace(0, 2*np.pi, 360, endpoint=False)
    radii = np.arange(45., 122., .25)
    xy = seed[None,None,:2] + np.column_stack([np.cos(theta),np.sin(theta)])[:,None]*radii[None,:,None]
    radial = map_coordinates(np.asarray(view,float),[xy[...,1],xy[...,0]],order=1)
    profile = gaussian_filter1d(np.mean(radial,axis=0),2.)
    seed[2] = radii[np.argmax(-np.gradient(profile))]
    return seed


def measure_disk(view, seed=None, n_angles=720):
    seed = locate_disk(view) if seed is None else np.asarray(seed, float).copy()
    theta = np.linspace(0, 2*np.pi, n_angles, endpoint=False)
    unit = np.column_stack([np.cos(theta), np.sin(theta)])
    delta = np.arange(-6., 6.0001, .125)
    params = seed.copy()
    image = np.asarray(view, np.float64)
    for _ in range(3):
        radial = params[2] + delta
        pts = params[None, None, :2] + unit[:, None] * radial[None, :, None]
        profile = map_coordinates(image, [pts[..., 1], pts[..., 0]], order=1, mode='nearest')
        smooth = gaussian_filter1d(profile, .6/.125, axis=1)
        gradient = -np.gradient(smooth, .125, axis=1)
        idx = np.argmax(gradient, axis=1)
        idx = np.clip(idx, 1, len(delta)-2)
        rows = np.arange(n_angles)
        left, peak, right = gradient[rows, idx-1], gradient[rows, idx], gradient[rows, idx+1]
        denom = left - 2*peak + right
        sub = np.divide(.5*(left-right), denom, out=np.zeros_like(denom), where=np.abs(denom)>1e-10)
        sub = np.clip(sub, -.75, .75)
        r = params[2] + delta[idx] + sub*.125
        edge = params[:2] + unit*r[:, None]
        contrast = np.median(profile[:, :12], axis=1) - np.median(profile[:, -12:], axis=1)
        valid = ((idx > 8) & (idx < len(delta)-9) &
                 (contrast > max(2., .20*np.median(contrast))) & (peak > 1.))
        if valid.sum() < n_angles*.7:
            raise ValueError(f'Insufficient disk edge coverage: {valid.sum()}/{n_angles}')
        selected = edge[valid]
        fit = least_squares(lambda p: np.linalg.norm(selected-p[:2], axis=1)-p[2],
                            params, loss='soft_l1', f_scale=.25, max_nfev=60,
                            bounds=(seed-[5, 5, 6], seed+[5, 5, 6]),
                            ftol=1e-11, xtol=1e-11, gtol=1e-11)
        params = fit.x
    residual = np.linalg.norm(selected-params[:2], axis=1)-params[2]
    coverage = float(valid.mean())
    rms = float(np.sqrt(np.mean(residual**2)))
    ok = bool(fit.success and coverage >= .85 and rms < 1.0 and np.max(abs(params-seed)) < 4.9)
    return dict(cx=float(params[0]), cy=float(params[1]), radius=float(params[2]),
                coverage=coverage, edge_rms=rms, contrast=float(np.median(contrast[valid])),
                valid=ok, edge_xy=selected, seed=seed)
