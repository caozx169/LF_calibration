"""Generate 3 clean, minimal-label 3D assembly renders for the STL handoff package.
No slicer instructions or prose notes; purely shows how the 9 printed parts assemble.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from render_v7_views import OrthoScene, build_hardware_meshes, draw_callout, font, look_at_basis, world_to_px

ROOT = SRC_DIR.parent
STL_DIR = ROOT / "v7_pla_stl"
OUT_DIR = ROOT / "renders"


def build_full_scene() -> OrthoScene:
    manifest = json.loads((STL_DIR / "manifest.json").read_text(encoding="utf-8"))
    scene = OrthoScene()
    for _, hm, col in build_hardware_meshes():
        scene.add_mesh(hm, col)

    custom_colors = {
        "C3_": (230, 166, 52),
        "C4_": (212, 146, 44),
        "C1L": (235, 178, 66),
        "C1R": (235, 178, 66),
        "C2L": (244, 152, 42),
        "C2R": (244, 152, 42),
        "C5L": (62, 168, 178),
        "C5R": (62, 168, 178),
    }
    for item in manifest:
        if item.get("is_tool"):
            continue
        m = trimesh.load(STL_DIR / item["file"], force="mesh")
        m.apply_transform(np.array(item["xform_4x4"], dtype=np.float64))
        scene.add_mesh(m, custom_colors.get(item["file"][:3], (230, 166, 52)))
    return scene


def render_iso_view(
    scene: OrthoScene,
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    title: str,
    callouts: list[tuple[tuple[float, float, float], tuple[int, int], str, tuple[int, int, int]]],
    out_path: Path,
) -> None:
    W, H = 1800, 1200
    bg = (247, 249, 246)
    basis = look_at_basis(eye, target, (0.0, 1.0, 0.0))
    origin = np.array(target, dtype=np.float64)
    img, meta = scene.render(basis, origin, W, H - 70, margin_px=64, bg_rgb=bg)

    canvas = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, W, 70], fill=(34, 44, 40))
    draw.text((34, 20), title, font=font(24, True), fill=(244, 248, 244))
    canvas.paste(img, (0, 70))

    draw = ImageDraw.Draw(canvas)
    for pt3, tx2, label, col in callouts:
        px, py = world_to_px(meta, pt3)
        draw_callout(draw, (px, py + 70), (tx2[0], tx2[1] + 70), label, font(18, True), color=col, bg=(255, 254, 250))

    canvas.save(out_path)
    print(f"Saved {out_path}")


def render_orthographic(scene: OrthoScene, out_path: Path) -> None:
    W, H = 2000, 1360
    bg = (244, 247, 243)
    card_bg = (250, 251, 249)
    canvas = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(canvas)

    draw.rectangle([0, 0, W, 70], fill=(34, 44, 40))
    draw.text((34, 20), "Nikon 70-200 + MARS-6500 支架总装三视图（共 8 个打印件）", font=font(24, True), fill=(244, 248, 244))

    boxes = {
        "top": (24, 92, 1240, 710),
        "side": (24, 730, 1240, 1336),
        "front": (1260, 92, 1976, 1336),
    }
    for x0, y0, x1, y1 in boxes.values():
        draw.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=card_bg, outline=(190, 198, 192), width=2)

    origin = np.array([0.0, -30.0, 20.0])

    # Top view
    b_top = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    img_t, _ = scene.render(b_top, origin, boxes["top"][2] - boxes["top"][0] - 8, boxes["top"][3] - boxes["top"][1] - 44, world_bounds=(-170.0, 195.0, -135.0, 135.0), margin_px=24, bg_rgb=card_bg)
    canvas.paste(img_t, (boxes["top"][0] + 4, boxes["top"][1] + 40))
    draw.text((boxes["top"][0] + 18, boxes["top"][1] + 10), "俯视图 Top", font=font(18, True), fill=(36, 48, 42))

    # Side view
    b_side = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    img_s, _ = scene.render(b_side, origin, boxes["side"][2] - boxes["side"][0] - 8, boxes["side"][3] - boxes["side"][1] - 44, world_bounds=(-170.0, 195.0, -88.0, 92.0), margin_px=24, bg_rgb=card_bg)
    canvas.paste(img_s, (boxes["side"][0] + 4, boxes["side"][1] + 40))
    draw.text((boxes["side"][0] + 18, boxes["side"][1] + 10), "侧视图 Side", font=font(18, True), fill=(36, 48, 42))

    # Front view
    b_front = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
    img_f, _ = scene.render(b_front, origin, boxes["front"][2] - boxes["front"][0] - 8, boxes["front"][3] - boxes["front"][1] - 44, world_bounds=(-135.0, 135.0, -98.0, 98.0), margin_px=28, bg_rgb=card_bg)
    canvas.paste(img_f, (boxes["front"][0] + 4, boxes["front"][1] + 40))
    draw.text((boxes["front"][0] + 18, boxes["front"][1] + 10), "正视图 Front", font=font(18, True), fill=(36, 48, 42))

    canvas.save(out_path)
    print(f"Saved {out_path}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scene = build_full_scene()

    # 1. Front-Right 3/4 Isometric
    render_iso_view(
        scene,
        eye=(255.0, 165.0, 315.0),
        target=(0.0, -32.0, 35.0),
        title="整机装配效果 1：前侧等轴视角（橙/青色为打印件）",
        callouts=[
            ((86.0, 14.0, 156.0), (1480, 500), "C5R 编码器桥盖", (20, 126, 136)),
            ((90.0, 2.0, 108.0), (1490, 680), "C2R 变焦轴承座", (184, 92, 16)),
            ((98.0, -78.0, 52.0), (1450, 880), "C1R 变焦立架", (168, 108, 18)),
            ((-84.0, 6.0, 96.0), (290, 360), "C5L 编码器桥盖", (20, 126, 136)),
            ((-72.0, 16.0, 50.0), (285, 250), "C2L 对焦轴承座", (184, 92, 16)),
            ((8.0, -94.0, 68.0), (540, 955), "C3 镜头脚座垫高块", (168, 108, 18)),
        ],
        out_path=OUT_DIR / "assembly_view_1_front_iso.png",
    )

    # 2. Rear-Left 3/4 Isometric
    render_iso_view(
        scene,
        eye=(-260.0, 140.0, -245.0),
        target=(0.0, -35.0, 15.0),
        title="整机装配效果 2：后侧等轴视角（展示 C4 相机后托与 C1L 背面斜筋）",
        callouts=[
            ((-42.0, -90.0, -76.0), (340, 860), "C4 相机后托", (168, 96, 18)),
            ((-88.0, -64.0, -2.0), (1440, 835), "C1L 对焦立架", (168, 108, 18)),
            ((-85.0, -12.0, 50.0), (1470, 660), "C2L 电机轴承座", (184, 92, 16)),
            ((-82.0, 4.0, 95.0), (1470, 500), "C5L 编码器桥盖", (20, 126, 136)),
            ((-25.0, -88.0, 10.0), (580, 980), "C3 镜头脚座垫高块", (168, 108, 18)),
        ],
        out_path=OUT_DIR / "assembly_view_2_rear_iso.png",
    )

    # 3. Clean 3-view orthographic + T1
    render_orthographic(scene, OUT_DIR / "assembly_view_3_orthographic.png")


if __name__ == "__main__":
    main()
