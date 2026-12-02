"""Read the exported meshes and check topology and the critical C2 openings."""
from collections import deque
from pathlib import Path
import struct
import sys

import numpy as np


def triangles(path):
    with path.open("rb") as stream:
        stream.seek(80)
        count = struct.unpack("<I", stream.read(4))[0]
        records = np.fromfile(stream, dtype=[("normal", "<f4", 3), ("verts", "<f4", (3, 3)), ("tag", "<u2")])
    assert len(records) == count
    return records["verts"].astype(float)


def verify_volume(tris):
    vertices, vertex_ids = np.unique(tris.reshape(-1, 3), axis=0, return_inverse=True)
    faces = vertex_ids.reshape(-1, 3)
    edges = np.stack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=1).reshape(-1, 2)
    _, edge_ids, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    assert np.all(counts == 2), "Each edge must have two incident faces"
    paired = np.argsort(edge_ids).reshape(-1, 2)
    direction = edges[:, 0] < edges[:, 1]
    assert np.all(direction[paired[:, 0]] != direction[paired[:, 1]]), "Faces must have consistent winding"
    neighbors = [[] for _ in faces]
    for a, b in paired // 3:
        neighbors[a].append(b)
        neighbors[b].append(a)
    seen = {0}
    queue = deque([0])
    while queue:
        for nxt in neighbors[queue.popleft()]:
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    assert len(seen) == len(faces), "Expected one connected part"
    double_areas = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    assert np.all(double_areas > 1e-12), "Degenerate STL triangle"
    volume = np.einsum("ij,ij->", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])) / 6
    assert volume > 0
    return volume


def ray_hits(tris, axis, a, b):
    plane = [i for i in range(3) if i != axis]
    projected = tris[:, :, plane]
    point = np.array([a, b])
    lower, upper = projected.min(axis=1), projected.max(axis=1)
    relevant = np.all((lower <= point) & (point <= upper), axis=1)
    faces = tris[relevant]
    v0, v1, v2 = projected[relevant].transpose(1, 0, 2)
    e1, e2, target = v1 - v0, v2 - v0, point - v0
    cross = lambda p, q: p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]
    denominator = cross(e1, e2)
    valid = np.abs(denominator) > 1e-10
    u = cross(target[valid], e2[valid]) / denominator[valid]
    v = cross(e1[valid], target[valid]) / denominator[valid]
    inside = (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)
    hits = (faces[valid, 0, axis] * (1 - u - v)
            + faces[valid, 1, axis] * u + faces[valid, 2, axis] * v)
    return np.unique(np.round(hits[inside], 5))


def verify(source: Path, output: Path) -> None:
    bolt_coordinates = [
        (23, -13), (23, 13), (33.5, -9), (33.5, 9),
        (-10, -28), (-10, -50), (28, -28), (28, -50), (28, -39),
    ]
    for sign, side in ((-1, "L_focus"), (1, "R_zoom")):
        path = output / f"C2{side}_8mm_collar.stl"
        original = source / "v7_pla_stl" / f"C2{side}_motor_bearing_block.stl"
        old = triangles(original)
        mesh = triangles(path)
        assert np.allclose(old.min(axis=(0, 1)), mesh.min(axis=(0, 1))), path
        assert np.allclose(old.max(axis=(0, 1)), mesh.max(axis=(0, 1))), path
        assert verify_volume(mesh) < verify_volume(old), path

        for x, y in [(0, 0), *bolt_coordinates]:
            assert len(ray_hits(mesh, 2, sign * x, y)) == 0, (side, x, y)
        assert np.allclose(ray_hits(mesh, 2, sign * 0.25, 8.5), [44.0, 52.0], atol=1e-4)
        assert np.allclose(ray_hits(mesh, 2, sign * 8.5, 0.25), [44.4, 52.0], atol=1e-4)
        for x in (-1.2, 0.0, 1.2):
            for z in (31.8, 33.0, 34.2):
                assert np.all(ray_hits(mesh, 1, x, z) < 6), (side, x, z)
        print(f"{path.name}: one watertight volume, {len(mesh)} triangles, "
              "bearing shoulders, shaft and fastener holes, and collar key access verified")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(__file__).resolve().parent)
