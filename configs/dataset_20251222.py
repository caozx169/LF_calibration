CONFIG = {
    "dataset_name": "20251222",
    "paths": {
        "output_root": r"D:\BBNC\Dataset\20251222",
        "raw_calib": {
            "data_dir": r"E:\rawdata\20251203",
            "sum_dir": r"E:\rawdata\20251203\sum",
        },
        "checkerboard_sets": [
            {
                "name": "checkerboard",
                "input_root": r"E:\rawdata\20251222\checkboard",
                "preprocess_dir": r"D:\BBNC\Dataset\20251222\checkboard_remap",
            },
            {
                "name": "checkerboard2",
                "input_root": r"E:\rawdata\20251222\checkboard2",
                "preprocess_dir": r"D:\BBNC\Dataset\20251222\checkboard2_remap",
            },
        ],
        "real_sets": [
            # {
            #     "name": "real1",
            #     "input_root": r"E:\rawdata\20251222\real1",
            #     "output_dir": r"D:\BBNC\Dataset\20251222\real_remap",
            # },
            {
                "name": "pointboard",
                "input_root": r"E:\rawdata\20251222\pointboard",
                "output_dir": r"D:\BBNC\Dataset\20251222\pointboard_remap",
            },
        ],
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
        "center_focal_m": 105e-3,
        "pixel_size_m": 3.2e-6,
        "center_calib_source": "checkerboard",
        "field_calib_sources": ["checkerboard", "checkerboard2"],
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
