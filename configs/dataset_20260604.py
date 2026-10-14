CONFIG = {
    "dataset_name": "20260604",
    "paths": {
        "output_root": r"D:\BBNC\Dataset\20260604",
        "raw_calib": {
            "data_dir": r"E:\rawdata\20260526_2",
            "sum_dir": r"E:\rawdata\20260526_2\white\sum",
            "asset_dir": r"D:\BBNC\Dataset\20260526_2\raw_calib_assets",
        },
        "checkerboard_sets": [
            {
                "name": "checkerboard",
                "input_root": 'D:\\BBNC\\LF_calibration_v2\\scratch\\raw_20260604_valid\\checker',
                "preprocess_dir": r"D:\BBNC\Dataset\20260604\checker_remap",
            },
        ],
        "real_sets": [
            {
                "name": "psf",
                "input_root": 'D:\\BBNC\\LF_calibration_v2\\scratch\\raw_20260604_valid\\psf',
                "output_dir": r"D:\BBNC\Dataset\20260604\psf_remap",
            },
        ],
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
        "center_focal_m": 50e-3,
        "pixel_size_m": 3.2e-6,
        "center_calib_source": "checkerboard",
        "field_calib_sources": ["checkerboard"],
        "depth_min": 500,
        "depth_max": 1800,
    },
    "prefield": {
        "sets": ["checkerboard", "psf"],
    },
    "depth_cache": {
        "sets": ["checkerboard", "psf"],
    },
    "projection": {
        "sets": ["psf"],
        "source": "cache",
    },
    "extract_options": {
        "enable_white_balance": True,
        "enable_bad_pixel_mask": True,
        "enable_field_offset": True,
    },
    "matlab": {
        "show_figures": False,
        "save_figures": True,
    },
}
