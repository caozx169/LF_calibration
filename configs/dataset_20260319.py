CONFIG = {
    "dataset_name": "20260319",
    "paths": {
        "output_root": r"D:\BBNC\Dataset\20260319",
        "raw_calib": {
            "data_dir": r"E:\rawdata\20260319\white",
            "sum_dir": r"E:\rawdata\20260319\white",
        },
        "checkerboard_sets": [
            {
                "name": "checkerboard",
                "input_root": r"E:\rawdata\20260319\checker",
                "preprocess_dir": r"D:\BBNC\Dataset\20260319\checker_remap",
            },
            {
                "name": "checkerboard2",
                "input_root": r"E:\rawdata\20260319\checker2",
                "preprocess_dir": r"D:\BBNC\Dataset\20260319\checker2_remap",
            },
        ],
        "real_sets": [
            {
                "name": "real1",
                "input_root": r"E:\rawdata\20260319\real1",
                "output_dir": r"D:\BBNC\Dataset\20260319\real_remap",
            },
        ],
    },
    "raw_calib_options": {
        "ext_slope": {
            "sat_threshold": 250.0,
            "low_threshold": 10.0,
        },
        "mla_calibration": {
            "template_size": 9,
            "radius": None,
            "refine_size": 11,
            "corr_threshold": 0.5,
            "nms_size": 9,
            "row_col_gap_min": 6.0,
            "lattice_tol_ratio": 0.6,
            "lattice_model": "affine",
        },
        "ext_bad_pixels": {
            "pitch": 9.0,
            "circ_radius": 3.0,
            "core_hole_radius": 1.5,
            "peak_median_filter_size": 15,
            "area_median_filter_size": 15,
            "peak_ratio_threshold": 0.65,
            "area_deviation_threshold": 8.0,
            "area_min": 15.0,
            "area_max": 81.0,
            "core_min_ratio": 0.6,
            "dead_slope_min": 0.0,
            "dead_slope_max": 15.0,
            "hot_slope_threshold": 60.0,
            "hot_bias_threshold": 50.0,
            "unstable_fit_threshold": 0.95,
            "median_blur_size": 5,
        },
    },
    "preprocess": {
        "Nnum": 9,
        "crop_h": 768,
        "crop_w": 1024,
        "flip_h": True,
        "flip_w": True,
        "input_postfix": ".bmp",
        "overexposed_grid_size": 5,
    },
    "checkerboard": {
        "square_size": 20,
        "grid_size": 9,
        "view_grid_size": 5,
        "center_uv": [5, 5],
        "center_focal_m": 50e-3,
        "pixel_size_m": 2.4e-6,
        "center_calib_source": "checkerboard",
        "field_calib_sources": ["checkerboard", "checkerboard2"],
    },
    "extract_options": {
        "enable_white_balance": False,
        "enable_bad_pixel_mask": False,
        "enable_field_offset": True,
        "export_projected_depth": True,
    },
    "matlab": {
        "show_figures": False,
        "save_figures": True,
    },
}

