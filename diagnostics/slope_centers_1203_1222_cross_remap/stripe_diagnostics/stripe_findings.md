# Edge-view stripe findings

## Background

We investigated the bright/dark stripe artifacts visible in remapped slope-map sub-aperture views, especially near the angular edge views.

The relevant diagnostic data are under:

- `diagnostics/slope_centers_1203_1222_cross_remap/`
- `diagnostics/slope_centers_1203_1222_cross_remap/stripe_diagnostics/`

The 2x2 comparison remapped two slope maps with two ideal center grids:

- `slope1203_centers1203_bilinear.tif`
- `slope1203_centers1222_bilinear.tif`
- `slope1222_centers1203_bilinear.tif`
- `slope1222_centers1222_bilinear.tif`

All four remaps use the same bilinear sub-view extraction convention:

- `Nnum = 9`
- `crop_h = 768`
- `crop_w = 1024`
- `flip_h = True`
- `flip_w = True`

## Important clarification about the overlay image

`D:\BBNC\Dataset\20251222\raw_calib_assets\view_bad_mask_overlay.tif` should not be interpreted as the raw remapped slope sub-view stack.

It is an RGB `uint8` diagnostic overlay:

- base image: each view independently normalized by its own 1%-99% percentile range
- overlay: semi-transparent red bad-pixel mask

This per-view normalization hides inter-view brightness differences and vignetting. We verified that rebuilding the overlay from `slope1203_centers1203_bilinear.tif` plus `view_bad_mask.tif` reproduces the stored overlay exactly, pixel for pixel.

Therefore the overlay is useful for checking bad-mask locations, but not for judging the true slope intensity distribution or edge-view vignetting.

## What the stripe looks like

The artifact is not just global vignetting. It appears as broad bright/dark bands in the remapped sub-view images.

Observed pattern:

- top and bottom edge views show mostly horizontal bands
- left and right edge views show mostly vertical bands
- center view is much weaker
- corner views are darker overall and show more grid-like low-frequency structure

Useful visual diagnostics:

- `1222_1222_edge_center_common_scale.png`
- `1222_1222_top_mid_crop_raw_highpass.png`
- `1222_1222_center_crop_raw_highpass.png`
- `1203_1203_edge_center_common_scale.png`

The stripe period is broad, roughly tens to about 100 sub-view pixels, so it is not a single-pixel bad-pixel issue and should not be treated as sparse bad pixels.

## Slope map versus centers

The 2x2 comparison showed that changing the slope map changes the visible stripe/cleanliness more than changing the centers.

Global percentile examples:

| Remap | p1 | median | p99 |
|---|---:|---:|---:|
| `1203 slope + 1203 centers` | 2.0105 | 13.9176 | 21.3880 |
| `1203 slope + 1222 centers` | 2.0126 | 13.9320 | 21.3860 |
| `1222 slope + 1203 centers` | 3.1469 | 16.3357 | 22.6931 |
| `1222 slope + 1222 centers` | 3.1544 | 16.3522 | 22.6985 |

The 1203 centers used in the formal assets are exactly equal to the centers re-extracted from the 1203 slope map in the 2x2 diagnostic.

The 1222 centers differ from 1203/formal centers by an affine-like systematic offset:

- median delta `(1222 - 1203)` is about `(dy, dx) = (0.1914, 0.0476)` pixels
- magnitude median is about `0.203` pixels
- magnitude p95 is about `0.304` pixels
- magnitude max is about `0.352` pixels
- after fitting a simple plane to the delta field, residual magnitude is only about `0.001` pixels

So the 1203 and 1222 ideal centers are not identical, but their difference is mostly global affine-like geometry, not local random error.

## Local centers versus ideal centers

We tested whether using local centers would reduce stripes.

Diagnostic setup:

- slope map: 1222 slope
- compare remap using:
  - 1222 `centers_ideal`
  - 1222 `centers_local`, with missing local centers filled by ideal centers

Result: local centers made the edge-view stripes stronger, not weaker.

Examples:

| View | Dominant stripe metric | Local / Ideal |
|---|---:|---:|
| top-mid view 4 | row-profile RMS | 3.56x |
| mid-left view 36 | col-profile RMS | 2.57x |
| mid-right view 44 | col-profile RMS | 2.82x |
| bottom-mid view 76 | row-profile RMS | 3.18x |

This indicates that local center perturbations amplify angular-edge sampling phase variation. The ideal affine lattice acts as a regularizer and suppresses part of the local stripe structure.

## Working interpretation

The stripe artifact is mainly a physical/optical sampling effect in angular edge views.

Sub-view remapping samples each micro-lens image at a fixed relative angular offset. Center views sample near the micro-lens image center, where the response is relatively flat. Edge views sample near the micro-lens image boundary, where intensity changes rapidly because of:

- micro-lens aperture roll-off
- angular vignetting
- field-dependent micro-lens image shape
- pixel/CFA sampling phase
- local deviations between real micro-lens centers and the global ideal lattice
- possible nonuniform white-board illumination and lens shading

When the requested angular sample lies on a steep response slope, a small center or sampling-position error becomes a visible intensity error. Because the sampling error is correlated along MLA rows or columns, it appears as horizontal or vertical bands in the remapped sub-view.

This also explains the directionality:

- top/bottom views are more sensitive to vertical sampling-position errors, so they produce horizontal bands
- left/right views are more sensitive to horizontal sampling-position errors, so they produce vertical bands

## Is center extraction good enough?

Current evidence suggests that center extraction is not the main cause.

Reasons:

- 1203 and 1222 ideal centers differ only by a small affine-like field.
- Replacing 1203 centers with 1222 centers does not remove the stripe artifact.
- Using local centers makes edge-view stripe metrics worse.
- The stripe direction and strength follow angular edge-view geometry, which is expected from sampling micro-lens image boundaries.

The centers still matter, but mostly as a modulation factor. Cleaner white data should still be preferred for center extraction, and the final center grid should remain an ideal/global lattice rather than raw local centers.

## Practical recommendations

1. Keep using `centers_ideal` for formal remapping.

   Directly using `centers_local` is not recommended because it introduces local angular jitter and worsens edge-view stripe structure.

2. Prefer centers extracted from the cleaner 1222 white slope map.

   The 1222 centers are slightly different from 1203/formal centers and come from better white data. They are likely the better calibration asset, even though they do not eliminate the edge stripes by themselves.

3. Do not classify these broad stripes as sparse bad pixels.

   Bad-pixel detection should focus on local outliers. The stripe pattern is low/mid-frequency shading structure, not isolated defective pixels.

4. White normalization should remove much of this fixed pattern when applied consistently.

   Since the artifact is visible in the slope/white response domain, raw samples divided by matching remapped white views should suppress it. The main risk is when bad pixels, saturation, or interpolation errors corrupt the white view.

5. Treat outer angular views as lower quality.

   The most extreme views naturally have stronger vignetting and are more sensitive to sampling errors. Downstream algorithms can reduce their weight or crop to a smaller angular radius if needed.

6. If more diagnosis is needed, run a field-dependent residual model.

   A possible next diagnostic is to compare `slope_view / smooth(slope_view)` across views and quantify whether the stripe pattern is stable enough to be treated as a fixed white-field correction term.

## Bottom line

The bright/dark stripes in edge sub-view slope maps are real, but they are not evidence that the MLA centers are fundamentally wrong.

They are best explained as angular-edge white-response structure: edge views sample steep micro-lens image boundaries, and small sampling-position variations are amplified into row/column banding. Ideal centers regularize this effect; local centers make it worse. The correct response is to keep ideal centers, use clean white calibration, avoid treating broad stripes as bad pixels, and rely on consistent white normalization or angular-view weighting for downstream processing.
