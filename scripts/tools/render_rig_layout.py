"""Render the motorized light-field cart physical layout & airflow schematic
directly from docs/calibration/registry/rig_layout.yaml.

Usage:
    C:/Users/Admin/.conda/envs/soap/python.exe scripts/tools/render_rig_layout.py
"""
from __future__ import annotations

import argparse
import pathlib
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import yaml

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REPO = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_YAML = REPO / "docs" / "calibration" / "registry" / "rig_layout.yaml"
DEFAULT_OUT = REPO / "docs" / "calibration" / "assets" / "rig_layout" / "rig_layout_schematic.png"


def _by_id(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for sec in ("structure_and_barriers", "optical_and_sensing", "compute_and_power"):
        for item in cfg.get(sec, []):
            out[item["id"]] = item
    return out


def _rect_zy(ax, bbox: dict[str, list[float]], **kwargs) -> None:
    z0, z1 = bbox["z"]
    y0, y1 = bbox["y"]
    ax.add_patch(patches.Rectangle((z0, y0), z1 - z0, y1 - y0, **kwargs))


def _rect_xz(ax, bbox: dict[str, list[float]], **kwargs) -> None:
    x0, x1 = bbox["x"]
    z0, z1 = bbox["z"]
    ax.add_patch(patches.Rectangle((x0, z0), x1 - x0, z1 - z0, **kwargs))


def render_schematic(yaml_path: pathlib.Path, out_path: pathlib.Path) -> None:
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    items = _by_id(cfg)

    cart = items["CART-FRAME"]["bbox_mm"]
    top_bb = items["TOP-BREADBOARD-6060"]["bbox_mm"]
    mid_sh = items["MID-SHELF"]["bbox_mm"]
    mbb = items["SUB-MBB3030"]["bbox_mm"]
    cam = items["CAMERA-MARS6500"]
    lens = items["LENS-70-200E"]
    lidar = items["LIDAR-TITAN-M1R"]
    laptop = items["LAPTOP-P16GEN2"]
    bricks = items["POWER-BRICKS-AND-HUB"]

    x_opt, y_opt = cam["optical_axis_xy_mm"]
    z_front = float(lens["front_element_z_mm"])
    r_pup = 0.5 * float(lens["pupil_diameter_mm"])
    z_cart_max = float(cart["z"][1])
    recess_mm = z_cart_max - z_front
    dy_lidar = float(lidar["offset_from_lens_front_mm"]["dy"])
    y_lidar_c = float(lidar["window_center_mm"][1])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_s, ax_t) = plt.subplots(1, 2, figsize=(14.6, 6.8), dpi=140, gridspec_kw={"width_ratios": [1.30, 1.0]})
    fig.patch.set_facecolor("#ffffff")

    # =========================================================================
    # LEFT: Side View (Y-Z)
    # =========================================================================
    ax = ax_s
    ax.set_xlim(-240, 940)
    ax.set_ylim(-50, 1210)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.22, ls="--")
    ax.axhline(0, color="#64748b", lw=1.6)
    ax.text(-225, 18, "地面 Y=0", fontsize=8, color="#475569")

    # Cart legs, casters & lower rail
    for z_leg in [cart["z"][0], cart["z"][1] - 40]:
        ax.add_patch(patches.Rectangle((z_leg, 65), 40, top_bb["y"][0] - 65, facecolor="#1e293b", edgecolor="#0f172a", lw=1.0, alpha=0.88))
    for z_c in [cart["z"][0] + 20, cart["z"][1] - 20]:
        ax.add_patch(patches.Circle((z_c, 32), 28, facecolor="#334155", edgecolor="#0f172a", lw=1.2))
    ax.add_patch(patches.Rectangle((40, 80), cart["z"][1] - 80, 35, facecolor="#334155", edgecolor="#0f172a", lw=0.8, alpha=0.75))

    # Middle shelf & Top 600x600 solid breadboard
    _rect_zy(ax, mid_sh, facecolor="#334155", edgecolor="#0f172a", lw=1.2)
    ax.text(0.5 * sum(mid_sh["z"]), mid_sh["y"][0] - 32, f"中层实体板 Y≈{int(round(mid_sh['y'][1]))} mm",
            ha="center", fontsize=8.3, color="#334155", fontweight="bold")
    _rect_zy(ax, top_bb, facecolor="#0f172a", edgecolor="#020617", lw=1.5)
    ax.annotate(f"顶层 600×600 实体面包板\n(上下隔热屏障, Y={int(top_bb['y'][1])})",
                xy=(455, top_bb["y"][0]), xytext=(390, 675),
                arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.2),
                fontsize=8.2, fontweight="bold", color="#0f172a", ha="center",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#f1f5f9", edgecolor="#64748b"))

    # MBB-3030, Camera, C4 riser, Lens & front pupil-mask slot
    _rect_zy(ax, mbb, facecolor="#475569", edgecolor="#0f172a", lw=1.0)
    ax.add_patch(patches.Rectangle((cam["bbox_mm"]["z"][0] + 5, mbb["y"][1]), 85, cam["bbox_mm"]["y"][0] - mbb["y"][1],
                                   facecolor="#64748b", edgecolor="#1e293b", lw=1.0))
    _rect_zy(ax, cam["bbox_mm"], facecolor="#0f172a", edgecolor="#38bdf8", lw=1.6)
    ax.text(0.5 * sum(cam["bbox_mm"]["z"]), y_opt, "MARS\n6500", ha="center", va="center", fontsize=7.6, color="white", fontweight="bold")

    lz0, lz1 = lens["bbox_mm"]["z"]
    ax.add_patch(patches.Rectangle((lz0, lens["bbox_mm"]["y"][0] + 4), lz1 - lz0 - 20, 82, facecolor="#1e293b", edgecolor="#0f172a", lw=1.2))
    ax.add_patch(patches.Rectangle((lz1 - 20, y_opt - 55), 20, 110, facecolor="#334155", edgecolor="#0f172a", lw=1.2))
    ax.add_patch(patches.Rectangle((lz0 + 85, y_opt - 43), 30, 86, facecolor="#ca8a04", edgecolor="#713f12", lw=0.8, alpha=0.85))
    ax.text(lz0 + 100, y_opt, "70-200E\nF2.8", ha="center", va="center", fontsize=7.6, color="white", fontweight="bold")

    # White PLA C7 gantry + Titan M1-R LiDAR
    lb = lidar["bbox_mm"]
    ax.add_patch(patches.Rectangle((lb["z"][0] - 10, mbb["y"][1]), 22, lb["y"][0] - mbb["y"][1], facecolor="#e2e8f0", edgecolor="#64748b", lw=1.0, alpha=0.9))
    ax.add_patch(patches.Rectangle((lb["z"][1] - 28, mbb["y"][1]), 22, lb["y"][0] - mbb["y"][1], facecolor="#e2e8f0", edgecolor="#64748b", lw=1.0, alpha=0.9))
    ax.add_patch(patches.Rectangle((lb["z"][0] - 10, lb["y"][0] - 14.5), lb["z"][1] - lb["z"][0] + 4, 14.5, facecolor="#e2e8f0", edgecolor="#64748b", lw=1.0))
    _rect_zy(ax, lb, facecolor="#cbd5e1", edgecolor="#475569", lw=1.4)
    ax.text(0.5 * sum(lb["z"]), y_lidar_c, "Titan M1-R 雷达", ha="center", va="center", fontsize=8.3, color="#0f172a", fontweight="bold")

    # Optical axis & FOV cone
    ax.plot([cam["bbox_mm"]["z"][0], 920], [y_opt, y_opt], color="#dc2626", ls="-.", lw=1.3, label=f"主镜头光轴 (Y={int(y_opt)} mm)")
    zs_cone = np.array([z_front, 920.0])
    y_top_200 = y_opt + r_pup + (zs_cone - z_front) * np.tan(np.deg2rad(3.2))
    y_bot_200 = y_opt - r_pup - (zs_cone - z_front) * np.tan(np.deg2rad(3.2))
    ax.fill_between(zs_cone, y_bot_200, y_top_200, color="#ef4444", alpha=0.14, label="200 mm 视场光锥")
    y_bot_70 = y_opt - r_pup - (zs_cone - z_front) * np.tan(np.deg2rad(9.0))
    clr_70 = y_opt - r_pup - recess_mm * np.tan(np.deg2rad(9.0)) - top_bb["y"][1]
    ax.plot(zs_cone, y_bot_70, color="#f97316", ls=":", lw=1.1, label=f"70 mm 下缘 (Z={int(z_cart_max)} 净空 ≈{int(round(clr_70))} mm)")

    ax.annotate("", xy=(z_front, 825), xytext=(z_cart_max, 825), arrowprops=dict(arrowstyle="<->", color="#2563eb", lw=1.3))
    ax.text(0.5 * (z_front + z_cart_max), 837, f"前口缩进 ≈{int(round(recess_mm))} mm", ha="center", fontsize=8, color="#1d4ed8", fontweight="bold")
    ax.annotate("", xy=(302, y_opt), xytext=(302, y_lidar_c), arrowprops=dict(arrowstyle="<->", color="#0284c7", lw=1.2))
    ax.text(314, 0.5 * (y_opt + y_lidar_c), f"ΔY≈+{int(round(dy_lidar))} mm", fontsize=7.8, color="#0369a1", fontweight="bold")

    # Laptop & Power bricks on middle shelf
    lap_b = laptop["bbox_mm"]
    lap_ex = laptop["thermal"]["exhaust_origin_mm"]
    lap_dir = laptop["thermal"]["exhaust_dir_unit"]
    lap_rear = float(lap_dir[2]) < 0.0
    ax.add_patch(patches.Rectangle((lap_b["z"][0], lap_b["y"][0]), lap_b["z"][1] - lap_b["z"][0], 28,
                                   facecolor="#1e293b", edgecolor="#ef4444", lw=1.3))
    scr_z = lap_b["z"][0] if lap_rear else (lap_b["z"][1] - 14)
    ax.add_patch(patches.Rectangle((scr_z, lap_b["y"][0] + 28), 14, lap_b["y"][1] - lap_b["y"][0] - 28,
                                   facecolor="#334155", edgecolor="#0f172a", lw=1.2))
    lap_lbl = "P16 Gen 2\n红条排风朝后(-Z)\n背离光路" if lap_rear else "P16 Gen 2\n键盘朝后(-Z)\n红条排风朝前(+Z)"
    ax.text(0.5 * sum(lap_b["z"]), lap_b["y"][0] + 95, lap_lbl, ha="center", va="center",
            fontsize=7.8, color="#0f172a", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#f0fdf4" if lap_rear else "#fff7ed",
                      edgecolor="#16a34a" if lap_rear else "#ea580c", alpha=0.92))
    _rect_zy(ax, bricks["bbox_mm"], facecolor="#475569", edgecolor="#0f172a", lw=1.1)
    ax.text(0.5 * sum(bricks["bbox_mm"]["z"]), 0.5 * sum(bricks["bbox_mm"]["y"]), "3–4 只电源块",
            ha="center", va="center", fontsize=7.8, color="white", fontweight="bold")

    # Airflow arrows from YAML exhaust origins/directions
    cam_ex = cam["thermal"]["exhaust_origin_mm"]
    for dy in [-18, 0, 18]:
        ax.annotate("", xy=(cam_ex[2] - 125, cam_ex[1] + dy), xytext=(cam_ex[2] - 5, cam_ex[1] + dy),
                    arrowprops=dict(arrowstyle="->", color="#dc2626", lw=2.0))
    ax.text(cam_ex[2] - 145, cam_ex[1] + 52, "相机 TEC 排风\n严格朝后(-Z)", ha="center", fontsize=8.1, color="#b91c1c", fontweight="bold")

    lid_ex = lidar["thermal"]["exhaust_origin_mm"]
    for dz in [-40, 0, 40]:
        ax.annotate("", xy=(lid_ex[2] + dz, lid_ex[1] + 87), xytext=(lid_ex[2] + dz, lid_ex[1] + 4),
                    arrowprops=dict(arrowstyle="->", color="#ea580c", lw=1.8))
    ax.text(lid_ex[2], lid_ex[1] + 100, "雷达散热向上浮升(+Y)", ha="center", fontsize=8.1, color="#c2410c", fontweight="bold")

    if lap_rear:
        for dy in [-12, 6, 24]:
            ax.annotate("", xy=(lap_ex[2] - 125, lap_ex[1] + dy), xytext=(lap_ex[2] - 4, lap_ex[1] + dy),
                        arrowprops=dict(arrowstyle="->", color="#16a34a", lw=2.0))
        ax.text(lap_ex[2] - 135, lap_ex[1] - 58, "中层主机排风朝后(-Z)\n直接排出车外、远离光路",
                ha="center", va="center", fontsize=7.8, color="#166534", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.24", facecolor="#f0fdf4", edgecolor="#16a34a", alpha=0.92))
    else:
        ax.annotate("", xy=(lap_ex[2] + 115, lap_ex[1] + 70), xytext=(lap_ex[2] + 2, lap_ex[1] + 7),
                    arrowprops=dict(arrowstyle="->", color="#f97316", lw=2.0, ls="--"))
        ax.annotate("", xy=(z_cart_max + 45, 675), xytext=(515, 480),
                    arrowprops=dict(arrowstyle="->", color="#f97316", lw=1.8, ls="--"))
        ax.annotate("", xy=(z_cart_max + 85, 875), xytext=(z_cart_max + 45, 680),
                    arrowprops=dict(arrowstyle="->", color="#f97316", lw=1.5, ls=":"))
        ax.text(780, 470, "中层排风朝前(+Z):\n轻载采图极弱且被\n顶板隔断；仅重度\nGPU(>100W)时可能\n绕前沿 Z=600 上升",
                ha="center", va="center", fontsize=7.6, color="#9a3412",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffedd5", edgecolor="#fb923c", alpha=0.92))

    # Rear cables
    ax.plot([cam["bbox_mm"]["z"][0], -35, -35, lap_b["z"][0]], [895, 860, 450, 425], color="#2563eb", lw=1.5, alpha=0.75)
    ax.plot([lb["z"][0], -20, -20, lap_b["z"][0]], [1030, 990, 470, 430], color="#0d9488", lw=1.5, alpha=0.75)
    ax.text(-128, 635, "相机与雷达线缆\n全从后沿(-Z)下走", ha="center", fontsize=7.8, color="#1d4ed8")

    ax.set_xlabel("沿光轴前后方向 Z (mm)  [0=推车后沿 → 600=推车前沿]", fontsize=9)
    ax.set_ylabel("距地面高度 Y (mm)", fontsize=9)
    ax.set_title("侧视图 (Y–Z)：三层高度、实体隔板与热风流向", fontsize=10.8, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    # =========================================================================
    # RIGHT: Top View (X-Z)
    # =========================================================================
    ax = ax_t
    ax.set_xlim(-380, 380)
    ax.set_ylim(-160, 820)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.22, ls="--")

    _rect_xz(ax, top_bb, facecolor="#f1f5f9", edgecolor="#0f172a", lw=1.8)
    ax.text(-285, 570, "顶层 600×600 面包板", fontsize=8.3, color="#334155", fontweight="bold")

    _rect_xz(ax, lap_b, facecolor="#ffedd5", edgecolor="#ea580c", ls="--", lw=1.3, alpha=0.55)
    ax.text(-288, 70, f"下层(Y={int(mid_sh['y'][1])})\nP16 Gen 2", fontsize=7.5, color="#9a3412", fontweight="bold")
    _rect_xz(ax, bricks["bbox_mm"], facecolor="#e2e8f0", edgecolor="#64748b", ls="--", lw=1.1, alpha=0.5)
    ax.text(0.5 * sum(bricks["bbox_mm"]["x"]), 525, f"下层(Y={int(mid_sh['y'][1])}) 电源适配器群", ha="center", fontsize=7.6, color="#475569")

    _rect_xz(ax, mbb, facecolor="#cbd5e1", edgecolor="#0f172a", lw=1.4, alpha=0.85)
    ax.text(mbb["x"][0] + 10, mbb["z"][1] - 21, "MBB-3030", fontsize=7.8, color="#0f172a", fontweight="bold")

    _rect_xz(ax, cam["bbox_mm"], facecolor="#0f172a", edgecolor="#38bdf8", lw=1.4)
    ax.add_patch(patches.Rectangle((lens["bbox_mm"]["x"][0], lz0), lens["bbox_mm"]["x"][1] - lens["bbox_mm"]["x"][0], lz1 - lz0 - 20,
                                   facecolor="#1e293b", edgecolor="#0f172a", lw=1.2))
    ax.add_patch(patches.Rectangle((x_opt - 60, lz1 - 20), 120, 20, facecolor="#334155", edgecolor="#0f172a", lw=1.2))

    ax.add_patch(patches.Rectangle((x_opt - 113, 175), 62, 65, facecolor="#b91c1c", edgecolor="#7f1d1d", lw=1.0, alpha=0.90))
    ax.text(x_opt - 82, 207, "对焦\nEAFN", ha="center", va="center", fontsize=7.2, color="white", fontweight="bold")
    ax.add_patch(patches.Rectangle((x_opt + 51, 225), 62, 65, facecolor="#b91c1c", edgecolor="#7f1d1d", lw=1.0, alpha=0.90))
    ax.text(x_opt + 82, 257, "变焦\nEAFN", ha="center", va="center", fontsize=7.2, color="white", fontweight="bold")

    _rect_xz(ax, lb, facecolor="none", edgecolor="#0284c7", ls="-", lw=1.8)
    ax.text(x_opt, 175, "雷达(上方)\nΔX≈0", ha="center", va="center", fontsize=7.8, color="#0369a1", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#0284c7", alpha=0.88))

    ax.plot([x_opt, x_opt], [cam["bbox_mm"]["z"][0], 800], color="#dc2626", ls="-.", lw=1.3)
    zs_t = np.array([z_front, 800.0])
    x_r = x_opt + r_pup + (zs_t - z_front) * np.tan(np.deg2rad(4.3))
    x_l = x_opt - r_pup - (zs_t - z_front) * np.tan(np.deg2rad(4.3))
    ax.fill_betweenx(zs_t, x_l, x_r, color="#ef4444", alpha=0.14)
    ax.text(x_opt, 755, "主光轴 +Z (朝向目标)", ha="center", fontsize=8.3, color="#b91c1c", fontweight="bold")

    for dx in [-22, 0, 22]:
        ax.annotate("", xy=(x_opt + dx, -95), xytext=(x_opt + dx, cam_ex[2] - 5),
                    arrowprops=dict(arrowstyle="->", color="#dc2626", lw=2.0))
    ax.text(x_opt, -130, "相机 TEC 排风 (-Z)", ha="center", fontsize=8.2, color="#b91c1c", fontweight="bold")

    if lap_rear:
        for dx in [-95, 95]:
            ax.annotate("", xy=(dx, lap_ex[2] - 105), xytext=(dx, lap_ex[2] - 4),
                        arrowprops=dict(arrowstyle="->", color="#16a34a", lw=1.8, ls="--"))
        ax.text(-190, -108, "P16 排风(-Z)", ha="center", fontsize=7.8, color="#166534", fontweight="bold")
    else:
        for dx in [-55, 0, 55]:
            ax.annotate("", xy=(dx, lap_ex[2] + 110), xytext=(dx, lap_ex[2] + 5),
                        arrowprops=dict(arrowstyle="->", color="#f97316", lw=1.6, ls="--"))

    ax.add_patch(patches.Rectangle((175, 220), 105, 110, facecolor="#dbeafe", edgecolor="#2563eb", lw=1.0, alpha=0.85))
    ax.text(227, 275, "光瞳插片\n放置区", ha="center", va="center", fontsize=7.4, color="#1d4ed8")

    ax.set_xlabel("横向位置 X (mm)  [-300 左侧 ← 0 光轴中线 → +300 右侧]", fontsize=9)
    ax.set_ylabel("前后位置 Z (mm)  [0=推车后沿 → 600=前沿]", fontsize=9)
    ax.set_title("俯视图 (X–Z)：面包板居中、双电机、雷达与下层布局", fontsize=10.8, fontweight="bold")

    fig.suptitle(f"电动变焦光场移动台架空间布局与热流/风道示意图（{cfg.get('layout_id', '')}）", fontsize=12.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Rendered {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Render rig_layout_schematic.png from rig_layout.yaml")
    ap.add_argument("--yaml", type=pathlib.Path, default=DEFAULT_YAML)
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    render_schematic(args.yaml, args.out)


if __name__ == "__main__":
    main()
