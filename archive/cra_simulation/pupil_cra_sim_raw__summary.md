# CRA raw-mosaic simulation

This run simulates a raw MLA mosaic first, then remaps it into sub-views
using the same fixed-offset sampling convention as the real pipeline.

The pupil is a flat-top disk with only a 1-2 px edge transition.
CRA is modeled as a field-angle-linear scale and shift applied inside each MLA patch.

## Parameters

- output_dir: D:\BBNC\LF_calibration_v2\diagnostics\pupil_cra_sim_raw
- grid_h: 256
- grid_w: 320
- patch_size: 9
- nnum: 9
- crop_h: 256
- crop_w: 320
- pupil_radius_px: 3.65
- edge_width_px: 1.5
- cra_scale_strength: 0.16
- cra_shift_strength_px: 0.65

## CRA ranges

- scale_x_min: 0.8400000333786011
- scale_x_max: 1.159999966621399
- scale_y_min: 0.8400000333786011
- scale_y_max: 1.159999966621399
- shift_x_min: -0.6499999761581421
- shift_x_max: 0.6499999761581421
- shift_y_min: -0.6499999761581421
- shift_y_max: 0.6499999761581421

## Raw

- shape: (2304, 2880)
- dtype: float32
- p1_p50_p99: [0.0, 0.573077380657196, 1.0]

## Selected remapped views

### top_mid view_index=4
- p1_p50_p99: [0.0, 0.1613876223564148, 0.9992695719003677]
- row_profile_rms: 0.0044685229659080505
- col_profile_rms: 0.00044689892092719674

### mid_left view_index=36
- p1_p50_p99: [0.0, 0.16082808375358582, 0.9992194247245788]
- row_profile_rms: 0.000617651327047497
- col_profile_rms: 0.0028919491451233625

### center view_index=40
- p1_p50_p99: [1.0, 1.0, 1.0]
- row_profile_rms: 1.1920928955078125e-07
- col_profile_rms: 1.1920928955078125e-07

### mid_right view_index=44
- p1_p50_p99: [0.12205866694450379, 0.16518059372901917, 0.18316876888275146]
- row_profile_rms: 0.0008833878091536462
- col_profile_rms: 6.458703865064308e-05

### bottom_mid view_index=76
- p1_p50_p99: [0.12214857578277588, 0.1651964783668518, 0.1831741029024124]
- row_profile_rms: 8.72250966494903e-05
- col_profile_rms: 0.0006380651611834764
