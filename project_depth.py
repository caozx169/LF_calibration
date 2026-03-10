import os
import cv2
import trimesh
import pyrender
import argparse
import numpy as np
import open3d as o3d
import tifffile as tif
import matplotlib.pyplot as plt


import numpy as np
from scipy import ndimage
from scipy.io import loadmat

def mesh_gen(X, Y, Z):
    """
    生成3D网格
    
    参数:
    X, Y, Z: 网格坐标和高度数据
    is_smooth: 是否进行平滑处理
    
    返回:
    mesh: 包含顶点(V)和面(F)的字典
    """
    m, n = Z.shape
    TZ = Z.copy()
    dmax = np.max(TZ)
    TZ[TZ == 0] = dmax
    dmin = np.min(TZ)
    
    M = np.zeros((m, n))
    mask = np.where(Z > 0, 1, 0)
    
    
    # 初始化顶点和面的数组
    V = np.zeros((int(np.sum(mask)), 3))
    mask1 = np.zeros((m, n))
    th = 10
    
    # 计算mask1
    mask1[:-1, :-1] = mask[:-1, :-1] * mask[1:, :-1] * mask[1:, 1:]
    D1 = np.abs(Z[:-1, :-1] - Z[1:, :-1])
    D2 = np.abs(Z[:-1, :-1] - Z[1:, 1:])
    D1 = np.where(D1 <= th, 1, 0)
    D2 = np.where(D2 <= th, 1, 0)
    mask1[:-1, :-1] = mask1[:-1, :-1] * D1 * D2
    
    # 计算mask2
    mask2 = np.zeros((m, n))
    mask2[:-1, :-1] = mask[:-1, :-1] * mask[:-1, 1:] * mask[1:, 1:]
    D1 = np.abs(Z[:-1, :-1] - Z[:-1, 1:])
    D2 = np.abs(Z[:-1, :-1] - Z[1:, 1:])
    D1 = np.where(D1 <= th, 1, 0)
    D2 = np.where(D2 <= th, 1, 0)
    mask2[:-1, :-1] = mask2[:-1, :-1] * D1 * D2
    
    F = np.zeros((int(np.sum(mask1) + np.sum(mask2)), 3), dtype=int)
    numv = 0
    numf = 0
    
    # 生成顶点
    valid_points = Z > 0
    points_idx = np.where(valid_points)
    V[:len(points_idx[0])] = np.stack([X[points_idx], Y[points_idx], Z[points_idx]], axis=1)
    M[points_idx] = np.arange(len(points_idx[0]))
    numv = len(points_idx[0])

    # 生成面
    mask1_idx = np.where(mask1[:-1,:-1])
    mask2_idx = np.where(mask2[:-1,:-1])
    # 对mask1进行连通域分析，移除小于50个像素的区域
    # 第一种三角形
    F[numf:numf+len(mask1_idx[0])] = np.stack([
        M[mask1_idx[0], mask1_idx[1]],
        M[mask1_idx[0]+1, mask1_idx[1]], 
        M[mask1_idx[0]+1, mask1_idx[1]+1]
    ], axis=1)
    numf += len(mask1_idx[0])
    
    # 第二种三角形
    F[numf:numf+len(mask2_idx[0])] = np.stack([
        M[mask2_idx[0], mask2_idx[1]],
        M[mask2_idx[0]+1, mask2_idx[1]+1],
        M[mask2_idx[0], mask2_idx[1]+1]
    ], axis=1)
    numf += len(mask2_idx[0])
    
    # 裁剪多余的零行
    F = F[:numf]
    
    return {'vertices': V, 'faces': F}


def mesh_depth_project(vertices, faces, K, R, T, width, height):
    
    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(vertices)
    o3d_mesh.triangles = o3d.utility.Vector3iVector(faces)
    
    # 移除小连通分量
    triangle_clusters, cluster_n_triangles, cluster_area = o3d_mesh.cluster_connected_triangles()
    triangle_clusters = np.asarray(triangle_clusters)
    cluster_n_triangles = np.asarray(cluster_n_triangles)
    cluster_area = np.asarray(cluster_area)
    
    # 移除面积小于平均面积1/4的连通分量
    triangles_to_remove = cluster_n_triangles[triangle_clusters] < 5e3
    o3d_mesh.remove_triangles_by_mask(triangles_to_remove)
    
    # 移除孤立点
    o3d_mesh.remove_unreferenced_vertices()
    
    vertices = np.array(o3d_mesh.vertices)
    faces = np.array(o3d_mesh.triangles)
    vertices = (R@vertices.T + T).T
    vertices[:, 2] = -vertices[:, 2]
    # vertices[:, [0, 1]] = vertices[:, [1, 0]]
    vertices[:, 1] = -vertices[:, 1]
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

    # 2. 创建场景和相机
    scene = pyrender.Scene(ambient_light=[0.4, 0.4, 0.4])

    # 设置相机参数
    fx, fy = K[0, 0], K[1, 1]
    
    cx, cy = K[0, 2], K[1, 2]
    
    camera = pyrender.IntrinsicsCamera(
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy
    )

    camera_pose = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1.0]
    ])
    # 添加相机到场景
    scene.add(camera, pose=camera_pose)
    light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=2.0)
    scene.add(light, pose=camera_pose)

    # 将trimesh转换为pyrender mesh并添加到场景
    mesh_pyrender = pyrender.Mesh.from_trimesh(mesh)
    scene.add(mesh_pyrender)

    # 创建渲染器
    r = pyrender.OffscreenRenderer(width, height)

    # 渲染场景
    rgb, depth = r.render(scene)
    return depth


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--rootpath', type=str, default='D:/BBNC/Dataset/20241111/raw/depth/real')
    parser.add_argument('--outroot', type=str, default='D:/BBNC/Dataset/20241111/lf/real/chosenviews')
    parser.add_argument('--camposepath', type=str, default='D:/BBNC/Dataset/20241111/lf/calibration/iniCamPose.mat')
    parser.add_argument('--width', type=int, default=3111)
    parser.add_argument('--height', type=int, default=2328)
    args = parser.parse_args()
    root = args.rootpath
    outroot = args.outroot
    camposepath = args.camposepath
    files = [f for f in os.listdir(root) if f.endswith('_z.tif')]
    mat = loadmat(camposepath)
    R = mat['T'][:3, :3]
    T = mat['T'][:3, 3:] / 1e3
    K = mat['K']
    width, height = args.width, args.height
    for file in files:
        print(f'projecting {file}')
        x = tif.imread(os.path.join(root, file.replace('_z.tif', '_x.tif')))
        y = tif.imread(os.path.join(root, file.replace('_z.tif', '_y.tif')))
        z = tif.imread(os.path.join(root, file))
        mesh = mesh_gen(x, -y, z)
        vertices = mesh['vertices'] / 1e3
        faces = mesh['faces']
        depth = mesh_depth_project(vertices, faces, K, R, T, width, height)
        tif.imwrite(os.path.join(outroot, file.replace('_z.tif', '_z_proj.tif')), 1000*depth)
    