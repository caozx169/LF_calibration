from pathlib import Path

import cv2
import numpy as np
import tifffile as tiff


INPUT_PATH = Path(r"E:\rawdata\20260319\checker\00003\Pic_20.bmp")
OUTPUT_PATH = Path("check.tif")
GRID_SIZE = 9
RESIZE_SCALE = 9.0 / 9.007


def extract_views(image: np.ndarray, grid_size: int) -> tuple[np.ndarray, int, int]:
    """Realign a resized raw LF image into a regular stack of sub-views."""
    drop_rows = image.shape[0] % grid_size
    drop_cols = image.shape[1] % grid_size
    cropped = image[drop_rows:, drop_cols:]
    view_h = cropped.shape[0] // grid_size
    view_w = cropped.shape[1] // grid_size
    views = np.empty((grid_size * grid_size, view_h, view_w), dtype=cropped.dtype)

    index = 0
    for v in range(grid_size):
        for u in range(grid_size):
            views[index] = cropped[v::grid_size, u::grid_size]
            index += 1
    return views, drop_rows, drop_cols


def main() -> None:
    image = cv2.imread(str(INPUT_PATH), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Failed to read input image: {INPUT_PATH}")

    resized = cv2.resize(
        image,
        dsize=None,
        fx=RESIZE_SCALE,
        fy=RESIZE_SCALE,
        interpolation=cv2.INTER_LINEAR,
    )
    views, drop_rows, drop_cols = extract_views(resized, GRID_SIZE)
    tiff.imwrite(OUTPUT_PATH, views)

    print(f"input_shape={image.shape}")
    print(f"resized_shape={resized.shape}")
    print(f"drop_rows={drop_rows}, drop_cols={drop_cols}")
    print(f"output_stack_shape={views.shape}")
    print(f"saved_to={OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
