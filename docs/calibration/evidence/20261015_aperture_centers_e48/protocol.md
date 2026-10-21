# Five-aperture MLA-center comparison

Primary question: can a stopped-aperture White improve the deployed ideal-grid extraction or downstream calibrated geometry? An absence of significance alone will not establish optimality.

All production assets and original inputs stay read-only. Study output lives under this directory. Hardware is the user-identified 65MP Mono/105mm/F2.8 MLA; MER3 observations are excluded.

White-only design, fixed before scene scoring:
- Fifty current RAW frames: F2.8/F4/F5.6/F8/F16, ten per stop, fixed exposure/gain/focus.
- Explicit nearest-cell mapping to the existing 20251222 full-grid indices. Validate index identity and report full-field differences; do not inherit identity from shape or dates.
- 31x41 cells for mean-image morphology/local-center observations and fixed five-fold spatial validation. A separate 11x15 subset for all ten repeat frames per stop. All failures remain in denominators.
- Observers: exact indexed production NCC/circle11, existing continuous NCC/circle, and an experimental pixel-integrated soft pupil with illumination plane; pupil radius bounds scale with declared stop, not scene results. F16 bound/identifiability failures remain visible.
- Six fixed full-grid candidates: exact saved ideal; current F2.8 production-circle affine; current F4 production-circle affine; F4 integrated-pupil affine; F5.6 integrated-pupil affine; F4 integrated-pupil affine plus a 5x7 smooth local residual. Geometry does not choose or tune candidates.
- White repeatability, between-stop stability, spatial held-out image-center residuals, sampling-phase and common-view effects are separate.

Geometry: reuse E40 engine on 20251222's source-bound 43 checker +107 real RAWs. Fixed encoded observations, core9, same source White/flat and badmask, exact baseline replay. Preserve own/all/pairwise supports and observation failures. Fit A/C and the same 3x4 two-dimensional angular field using checker training folds only; hold out checker frames. Real scenes do not fit parameters. Refit central K/T as a separate diagnostic. Run depth-group holdout in addition to index5 if observations support it, with source K/T and depth reference limitations explicit.

Report frame-level paired changes and bootstrap confidence intervals. Show whether intervals exclude a practical 2% relative depth-MAE improvement, alongside absolute mm; this is a research-resolution criterion, not user/application depth tolerance. Report coverage, tails, and angular residuals even when mean depth changes are small. Do not pick a winning stop on test scores or rewrite the existing registry. A candidate becoming useful does not authorize replacing production until reviewable results exist.
