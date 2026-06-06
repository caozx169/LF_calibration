CONFIG = {
    "dataset_name": "20251031",
    "paths": {
        "output_root": r"D:\BBNC\Dataset\20251031\noscan3",
        "raw_calib": {
            "data_dir": r"E:\rawdata\20251222",
            "sum_dir": r"E:\rawdata\20251222\white",
        },
        "checkerboard_sets": [
            {
                "name": "checkerboard",
                "input_root": r"F:\20251031\checkboard",
                "preprocess_dir": r"D:\BBNC\Dataset\20251031\noscan3\checkboard_remap",
            },
            {
                "name": "checkerboard2",
                "input_root": r"F:\20251031\checkboard2",
                "preprocess_dir": r"D:\BBNC\Dataset\20251031\noscan3\checkboard2_remap",
            },
        ],
        "real_sets": [
            {
                "name": "real1",
                "input_root": r"F:\20251031\real",
                "output_dir": r"D:\BBNC\Dataset\20251031\noscan3\real_remap",
            },
            {
                "name": "real2",
                "input_root": r"F:\20251109\real",
                "output_dir": r"D:\BBNC\Dataset\20251031\noscan3\real2_remap",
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
        "flip_w": False,
        "input_postfix": ".bmp",
        "output_scale": 320.0,
        "output_dtype": "uint8",
        "enable_highlight_processing": False,
        "overexposed_grid_size": 5,
    },
    "center_calib": {
        "intrinsic_source": "dataset_20251222",
    },
    "checkerboard": {
        "square_size": 20,
        "grid_size": 9,
        "view_grid_size": 5,
        "field_view_spec": "circle3.5",
        "center_uv": [5, 5],
        "center_focal_m": 105e-3,
        "pixel_size_m": 3.2e-6,
        "center_calib_source": "checkerboard",
        "field_calib_sources": ["checkerboard", "checkerboard2"],
    },
    "photometric_refine": {
        "sets": ["checkerboard", "checkerboard2", "real1", "real2"],
        "sample_lists": {
            "real1": r"configs\sample_lists\20251031_real1_lambertian_strict.txt",
            "real2": r"configs\sample_lists\20251031_real2_lambertian_strict.txt",
        },
    },
    "apply_fieldoffset": {
        "sets": ["real1", "real2"],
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
