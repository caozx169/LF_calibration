CONFIG = {
    "dataset_name": "20260526",
    "paths": {
        "output_root": r"D:\BBNC\Dataset\20260526",
        "raw_calib": {
            "data_dir": r"E:\rawdata\20260526",
            "sum_dir": r"E:\rawdata\20260526\white\sum",
        },
        "checkerboard_sets": [
            {
                "name": "checkerboard",
                "input_root": r"E:\rawdata\20260526\checker",
                "preprocess_dir": r"D:\BBNC\Dataset\20260526\checker_remap",
            },
        ],
        "real_sets": [
            {
                "name": "real1",
                "input_root": r"E:\rawdata\20260526\real",
                "output_dir": r"D:\BBNC\Dataset\20260526\real_remap",
            },
        ],
    },
    "raw_calib_options": {
        "mla_calibration": {
            "refine_method": "circle",
            "refine_size": 11,
        },
    },
    "preprocess": {
        "Nnum": 9,
        "view_spec": "all",
        "white_view_spec": "circle3.5",
        "crop_h": 768,
        "crop_w": 1024,
        "flip_h": True,
        "flip_w": True,
        "input_postfix": ".bmp",
        "output_scale": 320.0,
        "output_dtype": "uint8",
        "enable_highlight_processing": False,
        "overexposed_grid_size": 5,
    },
    "checkerboard": {
        "square_size": 25,
        "grid_size": 9,
        "view_grid_size": 5,
        "field_view_spec": "circle3.5",
        "center_uv": [5, 5],
        "center_focal_m": 25e-3,
        "pixel_size_m": 3.2e-6,
        "center_calib_source": "checkerboard",
        "field_calib_sources": ["checkerboard"],
        "depth_min": 500,
        "depth_max": 1800,
        "block_size": [768, 1024],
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
