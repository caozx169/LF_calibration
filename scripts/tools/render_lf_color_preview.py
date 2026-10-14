"""Render provisional RGB LF views and a sweep GIF from a native BayerRG8 RAW.

Reorder the actual CFA samples before interpolating missing colours within each
spatial view. White-phase centres and foam response maps remain trial assets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image, ImageDraw, ImageFont


def decode_view(raw, dark, slope, good, sensor_y, sensor_x):
    """Keep measured CFA values, fill missing channels by spatial interpolation."""
    valid = good[sensor_y, sensor_x]
    value = np.zeros(valid.shape, np.float32)
    value[valid] = ((raw[sensor_y, sensor_x][valid].astype(np.float32)
                     - dark[sensor_y, sensor_x][valid])
                    / slope[sensor_y, sensor_x][valid])
    # BayerRG8 / full-frame native RGGB: R at even y/even x; B at odd/odd.
    red = (sensor_y % 2 == 0) & (sensor_x % 2 == 0)
    blue = (sensor_y % 2 == 1) & (sensor_x % 2 == 1)
    colour_masks = [red, ~(red | blue), blue]
    kernel = np.outer([1, 2, 1], [1, 2, 1]).astype(np.float32)
    rgb = np.zeros((*value.shape, 3), np.float32)
    complete = np.ones(value.shape, bool)
    for channel, colour in enumerate(colour_masks):
        measured = valid & colour
        weight = cv2.filter2D(measured.astype(np.float32), -1, kernel,
                              borderType=cv2.BORDER_REFLECT_101)
        numerator = cv2.filter2D(np.where(measured, value, 0), -1, kernel,
                                 borderType=cv2.BORDER_REFLECT_101)
        supported = weight > 0
        np.divide(numerator, weight, out=rgb[..., channel], where=supported)
        rgb[..., channel][measured] = value[measured]
        complete &= supported
    return rgb, complete


def display_rgb(linear_rgb, white_point):
    linear = np.clip(linear_rgb / white_point, 0, 1)
    srgb = np.where(linear <= 0.0031308, 12.92 * linear,
                    1.055 * np.power(linear, 1 / 2.4) - 0.055)
    return np.rint(srgb * 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--response-assets", type=Path, required=True)
    parser.add_argument("--dark-capture", type=Path, required=True)
    parser.add_argument("--centers", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--angular-size", type=int, default=7)
    parser.add_argument("--frame-ms", type=int, default=90)
    parser.add_argument("--preview-width", type=int, default=480)
    parser.add_argument("--palette-colors", type=int, default=96)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    if args.angular_size < 3 or args.angular_size % 2 != 1:
        raise ValueError("Expected an odd angular size of at least 3")
    if args.frame_ms < 10 or args.frame_ms % 10:
        raise ValueError("GIF duration must be a positive multiple of 10 ms")
    if args.preview_width < 200 or not 16 <= args.palette_colors <= 256:
        raise ValueError("Expected preview width >=200 and 16..256 palette colours")
    metadata = json.loads((args.capture / "capture_metadata.json").read_text(encoding="utf-8"))
    features = metadata["features"]
    if features["PixelFormat"][1] != "BayerRG8":
        raise ValueError("This preview expects native BayerRG8 / RGGB")
    if features["OffsetX"] or features["OffsetY"] or features["ReverseX"] or features["ReverseY"]:
        raise ValueError("This CFA convention expects native full-frame orientation")
    dark_manifest = json.loads((args.dark_capture / "capture_manifest.json").read_text(encoding="utf-8"))
    if (features["DeviceSerialNumber"] != dark_manifest["serial"]
            or features["Gain"] != dark_manifest["gain_db_actual"]):
        raise ValueError("Scene serial/gain must match dark capture")
    exposure_ms = features["ExposureTime"] / 1000
    level = min(dark_manifest["levels"], key=lambda item: abs(item["actual_exposure_ms"] - exposure_ms))
    if abs(level["actual_exposure_ms"] - exposure_ms) > 1e-5:
        raise ValueError("An exactly matching dark exposure is required")
    raw = tifffile.imread(args.capture / "scene_raw.tif")
    dark = tifffile.imread(args.dark_capture / "mean" / Path(level["mean_path"]).name)
    slope = tifffile.imread(args.response_assets / "slope_map.tif")
    fits = tifffile.imread(args.response_assets / "fits_map.tif")
    centers = np.load(args.centers)
    if raw.ndim != 2 or raw.dtype != np.uint8 or not (raw.shape == slope.shape == fits.shape == dark.shape):
        raise ValueError("Expected matching native RAW and paired response/dark shapes")
    if centers.ndim != 3 or centers.shape[-1] != 2 or not np.isfinite(centers).all():
        raise ValueError("Expected finite [rows,cols,(y,x)] centres")
    good = np.isfinite(slope) & (slope > 0) & np.isfinite(fits) & (fits > .99)
    good &= np.isfinite(dark)
    nearest = np.rint(centers).astype(np.int32)
    margin = args.angular_size // 2
    if (nearest[..., 0].min() < margin or nearest[..., 1].min() < margin
            or nearest[..., 0].max() + margin >= raw.shape[0]
            or nearest[..., 1].max() + margin >= raw.shape[1]):
        raise ValueError("Requested angular grid exceeds native sensor coverage")
    linear_views, masks, offsets = [], [], []
    for dv in range(-margin, margin + 1):
        for du in range(-margin, margin + 1):
            view, valid = decode_view(raw, dark, slope,
                                       good, nearest[..., 0] + dv, nearest[..., 1] + du)
            linear_views.append(view / exposure_ms)
            masks.append(valid)
            offsets.append([dv, du])
        print(json.dumps({"event": "rgb_angular_row", "completed_views": len(offsets)}), flush=True)
    center_index = len(offsets) // 2
    center = linear_views[center_index]
    luminance = center @ np.array([.2126, .7152, .0722], np.float32)
    white_point = float(np.percentile(luminance[masks[center_index]], 99))
    if not np.isfinite(white_point) or white_point <= 0:
        raise ValueError("Scene lacks a usable positive display range")
    views = [display_rgb(view, white_point) for view in linear_views]
    del linear_views
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(output / "rgb_trial_views.tif", np.stack(views), photometric="rgb")
    tifffile.imwrite(output / "rgb_trial_validity.tif", np.stack(masks).astype(np.uint8), photometric="minisblack")
    Image.fromarray(views[center_index]).save(output / "center_color.png")
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
    small_font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 14)
    tile = 230
    title = 26
    sheet = Image.new("RGB", (args.angular_size * tile, args.angular_size * (tile + title)), (18, 23, 31))
    sheet_draw = ImageDraw.Draw(sheet)
    for index, view in enumerate(views):
        row, col = divmod(index, args.angular_size)
        x, y = col * tile, row * (tile + title)
        sheet.paste(Image.fromarray(view).resize((tile, tile), Image.Resampling.LANCZOS), (x, y + title))
        sheet_draw.text((x + 8, y + 3), f"v={offsets[index][0]:+d}  u={offsets[index][1]:+d}", font=font, fill=(225, 234, 244))
    sheet.save(output / "all49_color_sheet.jpg", quality=93)

    # Serpentine neighbours, then retrace: all 49 captured views, no synthetic
    # intermediate cameras or registration. Loop closure is also one grid step.
    scan = [row * args.angular_size + col for row in range(args.angular_size)
            for col in (range(args.angular_size) if row % 2 == 0 else reversed(range(args.angular_size)))]
    sequence = scan + scan[-2:0:-1]
    for a, b in zip(sequence, sequence[1:] + sequence[:1]):
        if sum(abs(offsets[a][i] - offsets[b][i]) for i in (0, 1)) != 1:
            raise RuntimeError("Sweep frames must use adjacent captured viewpoints")
    source_h, source_w = views[0].shape[:2]
    main_w = args.preview_width
    main_h = round(source_h * main_w / source_w)
    thumbnail = 40
    grid_side = thumbnail * args.angular_size
    gap = 16
    grid_x = main_w + gap
    header = 38
    canvas_size = (grid_x + grid_side + gap, main_h + header + 34)
    base = Image.new("RGB", canvas_size, (18, 23, 31))
    grid_y = header + 2
    for index, view in enumerate(views):
        row, col = divmod(index, args.angular_size)
        thumb = Image.fromarray(view).resize((thumbnail - 2, thumbnail - 2), Image.Resampling.LANCZOS)
        base.paste(thumb, (grid_x + col * thumbnail + 1, grid_y + row * thumbnail + 1))
    draw = ImageDraw.Draw(base)
    draw.text((grid_x, 10), "7 x 7 captured views", font=font, fill=(225, 234, 244))
    draw.text((grid_x, grid_y + grid_side + 18), "Green box = current view", font=small_font, fill=(90, 239, 167))
    draw.text((grid_x, grid_y + grid_side + 45), "49 views, forward / reverse", font=small_font, fill=(225, 234, 244))
    draw.text((12, main_h + header + 8), "Same RAW exposure | actual viewpoint changes", font=small_font, fill=(225, 234, 244))
    # One palette for all frames prevents GIF palette changes from adding flicker.
    palette_source = Image.new("RGB", (448, 576))
    palette_source.paste(sheet.resize((448, 448), Image.Resampling.LANCZOS), (0, 0))
    # A tiny coloured object should survive a mostly neutral checkerboard scene.
    # Give the most chromatic actually measured display colours extra palette
    # weight; this changes only GIF quantization, never the decoded views.
    samples = np.concatenate([view[::8, ::8].reshape(-1, 3) for view in views])
    chroma = samples.max(axis=1) - samples.min(axis=1)
    colour_sample_count = max(1, len(samples) // 20)
    colourful = samples[np.argpartition(chroma, -colour_sample_count)[-colour_sample_count:]]
    selected = colourful[np.linspace(0, len(colourful) - 1, 448 * 128, dtype=int)]
    palette_source.paste(Image.fromarray(selected.reshape(128, 448, 3)), (0, 448))
    palette_draw = ImageDraw.Draw(palette_source)
    palette_draw.rectangle((0, 0, 30, 30), fill=(18, 23, 31))
    palette_draw.rectangle((32, 0, 62, 30), fill=(90, 239, 167))
    palette = palette_source.quantize(colors=args.palette_colors, method=Image.Quantize.MEDIANCUT)
    frames = []
    for index in range(len(views)):
        frame = base.copy()
        main_view = Image.fromarray(views[index]).resize((main_w, main_h), Image.Resampling.LANCZOS)
        frame.paste(main_view, (0, header))
        draw = ImageDraw.Draw(frame)
        dv, du = offsets[index]
        draw.text((12, 10), f"View {index + 1:02d}/49     v={dv:+d}  u={du:+d}", font=font, fill=(225, 234, 244))
        row, col = divmod(index, args.angular_size)
        x, y = grid_x + col * thumbnail, grid_y + row * thumbnail
        draw.rectangle((x, y, x + thumbnail - 1, y + thumbnail - 1), outline=(90, 239, 167), width=3)
        frames.append(frame.quantize(palette=palette, dither=Image.Dither.NONE))
    gif_path = output / "all49_color_sweep.gif"
    print(json.dumps({"event": "saving_gif", "frames": len(sequence)}), flush=True)
    frames[sequence[0]].save(gif_path, save_all=True,
                             append_images=[frames[index] for index in sequence[1:]],
                             duration=args.frame_ms, loop=0, optimize=False, disposal=1)
    with Image.open(gif_path) as gif:
        if gif.n_frames != len(sequence) or gif.info.get("loop") != 0:
            raise RuntimeError("Saved GIF frame count / looping differs from requested sweep")
        for index in range(gif.n_frames):
            gif.seek(index)
            gif.load()
    summary = {
        "status": "PROVISIONAL_RGB_PREVIEW", "capture": str(args.capture.resolve()),
        "centers": str(args.centers.resolve()), "response_assets": str(args.response_assets.resolve()),
        "dark_capture": str(args.dark_capture.resolve()), "exposure_ms": exposure_ms,
        "gain_db": features["Gain"], "sensor_cfa": "native RGGB; R even/even, B odd/odd",
        "sampling": "nearest actual sensor pixel to each provisional centre plus integer angular offset",
        "reconstruction": "3x3 spatial normalized tent interpolation within each view; measured CFA samples retained",
        "response": "(RAW - exposure-matched dark) / (foam slope DN/ms * exposure ms)",
        "display": "shared centre P99 luminance white point and sRGB transfer; no per-frame normalization",
        "display_white_point": white_point, "view_shape_h_w_rgb": list(views[0].shape),
        "angular_offsets_dv_du": offsets,
        "rgb_supported_fraction_by_view": [float(mask.mean()) for mask in masks],
        "center_mean_rgb_display": views[center_index].mean(axis=(0, 1)).tolist(),
        "gif_frame_view_indices": sequence, "gif_frame_ms": args.frame_ms,
        "gif_frames": len(sequence), "gif_size_bytes": gif_path.stat().st_size,
        "gif_canvas_w_h": list(canvas_size), "gif_palette_colours": args.palette_colors,
        "gif_palette_sampling": "shared montage plus higher-chroma actual RGB samples to preserve small coloured objects",
        "limitations": ["Provisional white-phase lattice, not refined optical axes or geometric rectification.",
                        "Nearest sampling has subpixel angular quantization; CFA interpolation is a trial decoder.",
                        "Foam reference colour and scene illumination are uncharacterized; no colour-chart matrix.",
                        "Background saturation remains from the captured RAW; no recovered clipped information."]}
    (output / "color_preview.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ["status", "view_shape_h_w_rgb", "gif_frames", "gif_frame_ms", "gif_size_bytes", "center_mean_rgb_display"]}), flush=True)


if __name__ == "__main__":
    main()
