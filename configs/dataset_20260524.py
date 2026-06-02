CONFIG = {
    "dataset_name": "20260524",
    "paths": {
        "output_root": r"D:\BBNC\Dataset\20260524",
        "raw_calib": {
            "data_dir": r"E:\rawdata\20260524\white",
            "sum_dir": r"E:\rawdata\20260524\white\sum",
        },
        "checkerboard_sets": [
            {
                "name": "checkerboard",
                "input_root": r"E:\rawdata\20260524\checker",
                "preprocess_dir": r"D:\BBNC\Dataset\20260524\checker_remap",
            },
            {
                "name": "checkerboard2",
                "input_root": r"E:\rawdata\20260524\checker2",
                "preprocess_dir": r"D:\BBNC\Dataset\20260524\checker2_remap",
            },
        ],
        "real_sets": [
            {
                "name": "real1",
                "input_root": r"E:\rawdata\20260524\real",
                "output_dir": r"D:\BBNC\Dataset\20260524\real_remap",
            },
            {
                "name": "pointboard",
                "input_root": r"E:\rawdata\20260524\pointboard",
                "output_dir": r"D:\BBNC\Dataset\20260524\pointboard_remap",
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
            "refine_method": "circle",
            "paraboloid_contrast_threshold": 2.0,
            "paraboloid_rel_rmse_threshold": 0.15,
            "min_success_rate": 0.90,
            "min_grid_occupancy": 0.85,
        },
        "ext_bad_pixels": {
            "dead_slope_min": 0.0,
            "dead_slope_max": 15.0,
            "hot_slope_threshold": 60.0,
            "hot_bias_threshold": 50.0,
            "unstable_fit_threshold": 0.95,
            "context_size": 51,
            "output_size": 25,
            "peak_dark_ratio": 0.8,
            "peak_bright_ratio": 1.45,
        },
    },
    "preprocess": {
        "Nnum": 9,
        "crop_h": 400,
        "crop_w": 608,
        "flip_h": False,
        "flip_w": False,
        "input_postfix": ".bmp",
        "overexposed_grid_size": 5,
        "enable_highlight_processing": False,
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
    "prefield": {
        "sets": ["checkerboard", "checkerboard2", "pointboard"],
    },
    "photometric_refine": {
        "sets": ["checkerboard", "checkerboard2", "pointboard"],
    },
    "apply_fieldoffset": {
        "sets": ["pointboard", "real1"],
    },
    "fieldoffset_quality": {
        "sets": ["checkerboard", "checkerboard2", "pointboard"],
    },
    "depth_cache": {
        "sets": ["checkerboard", "checkerboard2", "pointboard", "real1"],
    },
    "extract_options": {
        "enable_white_balance": True,
        "enable_bad_pixel_mask": True,
        "enable_field_offset": True,
        "export_projected_depth": True,
    },
    "matlab": {
        "show_figures": False,
        "save_figures": True,
    },
}
