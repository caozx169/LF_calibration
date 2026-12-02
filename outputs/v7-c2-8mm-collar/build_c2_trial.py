"""Generate the two V7 C2 trial parts for the 8 mm shaft collar.

Pass Carbon's original build_v7_pla_stl.py as the first argument.
Dimensions are in millimeters from the EAFN mounting face toward the lens.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import runpy

from shapely.geometry import LineString, Point, box


REAR_SEAT_SHIFT = 4.0
TOOL_WINDOW_START = 30.0
TOOL_WINDOW_END = 36.0
TOOL_WINDOW_WIDTH = 4.5


def geometry_at(slabs, z):
    return next(area for lower, upper, area in slabs if lower < z < upper)


def trial_slabs(original):
    revised = []
    for start, end, area in original:
        if (start, end) == (34.0, 40.0):
            end += REAR_SEAT_SHIFT
        elif (start, end) == (40.0, 40.4):
            start += REAR_SEAT_SHIFT
            end += REAR_SEAT_SHIFT
        elif (start, end) == (40.4, 49.0):
            start += REAR_SEAT_SHIFT

        limits = sorted([start, end] + [
            z for z in (TOOL_WINDOW_START, TOOL_WINDOW_END) if start < z < end
        ])
        for lower, upper in zip(limits, limits[1:]):
            z = (lower + upper) / 2
            cutout = box(-TOOL_WINDOW_WIDTH / 2, 0, TOOL_WINDOW_WIDTH / 2, 21)
            section = area.difference(cutout) if TOOL_WINDOW_START < z < TOOL_WINDOW_END else area
            revised.append((lower, upper, section))
    return revised


def verify_sections(original, revised):
    boundaries = sorted({z for low, high, _ in original + revised for z in (low, high)})
    for a, b in zip(boundaries, boundaries[1:]):
        z = (a + b) / 2
        old = geometry_at(original, z)
        new = geometry_at(revised, z)
        assert new.difference(old).area < 1e-7, f"Unexpected added material at z={z}"
        if z < TOOL_WINDOW_START or z > 44.4:
            assert old.symmetric_difference(new).area < 1e-7, f"Interface changed at z={z}"

    # Insert the rear bearing through the rear face and seat it at z=38..44.
    # Its Ø19 swept envelope is clear through every section before the shoulder.
    bearing = Point(0, 0).buffer(9.5, quad_segs=32)
    for start, end, solid in revised:
        if end <= 44.0:
            assert solid.intersection(bearing).area < 1e-7, f"Rear insertion blocked at z={start}"

    assert geometry_at(revised, 44.2).covers(Point(0,8.5))
    assert geometry_at(revised, 44.7).covers(Point(8.5,0))
    assert not geometry_at(revised, 52.5).covers(Point(8.5,0))
    tool = LineString([(0,6),(0,19)]).buffer(1.25)
    for start, end, solid in revised:
        if end > 31.75 and start < 34.25:
            assert solid.intersection(tool).area < 1e-7, f"Collar tool blocked at z={start}"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("carbon_generator", type=Path)
    cli.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = cli.parse_args()

    carbon = runpy.run_path(str(args.carbon_generator))
    original = carbon["make_c2r_slabs"]()
    revised = trial_slabs(original)
    verify_sections(original, revised)
    for name, slabs in (
        ("C2L_focus_8mm_collar.stl", carbon["mirror_slabs_x"](revised)),
        ("C2R_zoom_8mm_collar.stl", revised),
    ):
        vertices, faces = carbon["build_solid_from_slabs"](slabs)
        carbon["write_binary_stl"](args.out / name, vertices, faces, f"V7 collar trial {name}")
        print(f"{name}: {len(faces)} triangles")


if __name__ == "__main__":
    main()
