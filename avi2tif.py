from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import tifffile


INPUT_ROOT = Path(r"E:\rawdata\20260319\white")
OUTPUT_ROOT: Path | None = None
OUTPUT_SUFFIX = ""



def find_avi_files(input_root: Path) -> list[Path]:
    """Find all AVI files under the input root recursively.

    Args:
        input_root: Root directory containing AVI files.

    Returns:
        Sorted AVI file paths.
    """
    return sorted(path for path in input_root.rglob("*.avi") if path.is_file())



def frame_to_green(frame: np.ndarray) -> np.ndarray:
    """Extract the green channel from a decoded frame.

    Args:
        frame: Decoded video frame.

    Returns:
        Green channel as float32 array.
    """
    if frame.ndim == 2:
        return frame.astype(np.float32)
    if frame.ndim == 3 and frame.shape[2] >= 2:
        return frame[:, :, 1].astype(np.float32)
    raise ValueError(f"Unsupported frame shape: {frame.shape}")



def average_green_channel(video_path: Path) -> np.ndarray:
    """Compute the frame-wise average of the green channel for one AVI.

    Args:
        video_path: Source AVI path.

    Returns:
        Mean green-channel image in float32.

    Raises:
        RuntimeError: If the AVI cannot be opened or contains no readable frames.
    """
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open AVI: {video_path}")

    frame_sum: np.ndarray | None = None
    frame_count = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            green = frame_to_green(frame)
            if frame_sum is None:
                frame_sum = np.zeros_like(green, dtype=np.float64)
            frame_sum += green
            frame_count += 1
    finally:
        capture.release()

    if frame_sum is None or frame_count == 0:
        raise RuntimeError(f"No readable frames found in AVI: {video_path}")

    return (frame_sum / frame_count).astype(np.float32)



def build_output_path(video_path: Path, input_root: Path, output_root: Path | None, suffix: str) -> Path:
    """Build the output TIFF path for one AVI.

    Args:
        video_path: Source AVI path.
        input_root: Root search directory.
        output_root: Optional output root.
        suffix: Optional filename suffix before `.tif`.

    Returns:
        Output TIFF path.
    """
    tif_name = f"{video_path.stem}{suffix}.tif"
    if output_root is None:
        return video_path.with_name(tif_name)

    relative_parent = video_path.parent.relative_to(input_root)
    return output_root / relative_parent / tif_name



def process_all(input_root: Path, output_root: Path | None, suffix: str) -> None:
    """Process all AVI files under the input root.

    Args:
        input_root: Root directory containing AVI files.
        output_root: Optional output root directory.
        suffix: Optional filename suffix before `.tif`.
    """
    avi_files = find_avi_files(input_root)
    if not avi_files:
        raise FileNotFoundError(f"No AVI files found under: {input_root}")

    for index, video_path in enumerate(avi_files, start=1):
        output_path = build_output_path(video_path, input_root, output_root, suffix)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        mean_green = average_green_channel(video_path)
        tifffile.imwrite(output_path, mean_green.astype(np.float32))
        print(f"[{index}/{len(avi_files)}] {video_path} -> {output_path}")



def main() -> None:
    """Run the AVI-to-TIFF conversion with fixed paths."""
    if not INPUT_ROOT.exists():
        raise FileNotFoundError(f"Input root does not exist: {INPUT_ROOT}")
    if not INPUT_ROOT.is_dir():
        raise NotADirectoryError(f"Input root is not a directory: {INPUT_ROOT}")

    process_all(INPUT_ROOT, OUTPUT_ROOT, OUTPUT_SUFFIX)


if __name__ == "__main__":
    main()
