from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import open3d as o3d
import pyrender
import tifffile as tif
import trimesh
from scipy.io import loadmat


def mesh_gen(x, y, z):
    m, n = z.shape
    mask = np.where(z > 0, 1, 0)
    vertices = np.zeros((int(np.sum(mask)), 3))
    mask1 = np.zeros((m, n))
    threshold = 10
    mask1[:-1, :-1] = mask[:-1, :-1] * mask[1:, :-1] * mask[1:, 1:]
    d1 = np.abs(z[:-1, :-1] - z[1:, :-1])
    d2 = np.abs(z[:-1, :-1] - z[1:, 1:])
    mask1[:-1, :-1] *= np.where(d1 <= threshold, 1, 0) * np.where(d2 <= threshold, 1, 0)

    mask2 = np.zeros((m, n))
    mask2[:-1, :-1] = mask[:-1, :-1] * mask[:-1, 1:] * mask[1:, 1:]
    d1 = np.abs(z[:-1, :-1] - z[:-1, 1:])
    d2 = np.abs(z[:-1, :-1] - z[1:, 1:])
    mask2[:-1, :-1] *= np.where(d1 <= threshold, 1, 0) * np.where(d2 <= threshold, 1, 0)

    faces = np.zeros((int(np.sum(mask1) + np.sum(mask2)), 3), dtype=int)
    valid_points = z > 0
    points_idx = np.where(valid_points)
    vertices[: len(points_idx[0])] = np.stack([x[points_idx], y[points_idx], z[points_idx]], axis=1)
    index_map = np.zeros((m, n))
    index_map[points_idx] = np.arange(len(points_idx[0]))

    mask1_idx = np.where(mask1[:-1, :-1])
    mask2_idx = np.where(mask2[:-1, :-1])
    numf = len(mask1_idx[0])
    faces[:numf] = np.stack([
        index_map[mask1_idx[0], mask1_idx[1]],
        index_map[mask1_idx[0] + 1, mask1_idx[1]],
        index_map[mask1_idx[0] + 1, mask1_idx[1] + 1],
    ], axis=1)
    faces[numf:numf + len(mask2_idx[0])] = np.stack([
        index_map[mask2_idx[0], mask2_idx[1]],
        index_map[mask2_idx[0] + 1, mask2_idx[1] + 1],
        index_map[mask2_idx[0], mask2_idx[1] + 1],
    ], axis=1)
    return {'vertices': vertices, 'faces': faces[: numf + len(mask2_idx[0])]}


def mesh_depth_project(vertices, faces, k, r, t, width, height):
    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(vertices)
    o3d_mesh.triangles = o3d.utility.Vector3iVector(faces)
    triangle_clusters, cluster_n_triangles, _ = o3d_mesh.cluster_connected_triangles()
    triangle_clusters = np.asarray(triangle_clusters)
    cluster_n_triangles = np.asarray(cluster_n_triangles)
    triangles_to_remove = cluster_n_triangles[triangle_clusters] < 5e3
    o3d_mesh.remove_triangles_by_mask(triangles_to_remove)
    o3d_mesh.remove_unreferenced_vertices()

    vertices = np.array(o3d_mesh.vertices)
    faces = np.array(o3d_mesh.triangles)
    vertices = (r @ vertices.T + t).T
    vertices[:, 2] = -vertices[:, 2]
    vertices[:, 1] = -vertices[:, 1]
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

    scene = pyrender.Scene(ambient_light=[0.4, 0.4, 0.4])
    camera = pyrender.IntrinsicsCamera(fx=k[0, 0], fy=k[1, 1], cx=k[0, 2], cy=k[1, 2])
    camera_pose = np.eye(4)
    scene.add(camera, pose=camera_pose)
    scene.add(pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=2.0), pose=camera_pose)
    scene.add(pyrender.Mesh.from_trimesh(mesh))
    renderer = pyrender.OffscreenRenderer(width, height)
    _, depth = renderer.render(scene)
    return depth


def project_depth_file(x_path, y_path, z_path, calibration_mat, width, height, output_path, valid_path=None):
    """Render the scanner point map into the light-field camera.

    valid_path: optional scanner validity map (non-zero = valid). Points outside it are dropped before
    meshing; without it every point with z > 0 is used, which includes points the scanner flagged as failed.
    """
    mat = loadmat(calibration_mat)
    r = mat['T'][:3, :3]
    t = mat['T'][:3, 3:] / 1e3
    k = mat['K']
    x = tif.imread(x_path)
    y = tif.imread(y_path)
    z = tif.imread(z_path)
    if valid_path is not None:
        valid = tif.imread(valid_path) != 0
        if valid.shape != z.shape:
            raise ValueError(f"validity map shape {valid.shape} != depth shape {z.shape}: {valid_path}")
        z = np.where(valid, z, 0).astype(z.dtype)
    mesh = mesh_gen(x, -y, z)
    vertices = mesh['vertices'] / 1e3
    faces = mesh['faces']
    depth = mesh_depth_project(vertices, faces, k, r, t, width, height)
    tif.imwrite(output_path, 1000 * depth)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rootpath', required=True)
    parser.add_argument('--outroot', required=True)
    parser.add_argument('--camposepath', required=True)
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--height', type=int, required=True)
    return parser


def main():
    args = build_parser().parse_args()
    root = Path(args.rootpath)
    outroot = Path(args.outroot)
    outroot.mkdir(parents=True, exist_ok=True)
    files = [file for file in os.listdir(root) if file.endswith('_z.tif')]
    for file in files:
        project_depth_file(
            root / file.replace('_z.tif', '_x.tif'),
            root / file.replace('_z.tif', '_y.tif'),
            root / file,
            args.camposepath,
            args.width,
            args.height,
            outroot / file.replace('_z.tif', '_z_proj.tif'),
        )


if __name__ == '__main__':
    main()
