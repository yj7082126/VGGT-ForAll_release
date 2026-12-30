"""ScanNet++ DSLR undistortion and full-mesh Articulate3D projection utilities."""

from pathlib import Path

import cv2
import numpy as np
import torch
from plyfile import PlyData
from pytorch3d.renderer import MeshRasterizer, RasterizationSettings
from pytorch3d.structures import Meshes
from pytorch3d.utils.camera_conversions import cameras_from_opencv_projection


def qvec_to_rotation(qvec):
    w, x, y, z = np.asarray(qvec, dtype=np.float64)
    return np.array([[1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y], [2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x], [2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y]], dtype=np.float64)


def read_colmap_world_to_camera(path):
    poses = {}
    with Path(path).open() as stream:
        while line := stream.readline():
            if not line.strip() or line.startswith("#"): continue
            fields = line.split(); stream.readline()
            matrix = np.eye(4, dtype=np.float64)
            matrix[:3, :3] = qvec_to_rotation(fields[1:5]); matrix[:3, 3] = np.asarray(fields[5:8], dtype=float)
            poses[fields[9]] = matrix
    return poses


def load_aligned_mesh(mesh_path, parts_payload, device):
    ply = PlyData.read(mesh_path)
    vertices = np.column_stack([ply["vertex"][axis] for axis in "xyz"]).astype(np.float32)
    faces = np.vstack(ply["face"]["vertex_indices"]).astype(np.int64)
    part_id_by_face = np.full(len(faces), -1, dtype=np.int32)
    for part in parts_payload["data"]["annotations"]:
        indices = np.asarray(part.get("triIndices", []), dtype=np.int64)
        indices = indices[(indices >= 0) & (indices < len(faces))]
        part_id_by_face[indices] = int(part["partId"])
    mesh = Meshes(verts=[torch.from_numpy(vertices).to(device)], faces=[torch.from_numpy(faces).to(device)])
    return vertices, faces, part_id_by_face, mesh


def fisheye_parameters(transforms, image_size):
    width, height = image_size
    K = np.array([[transforms["fl_x"], 0, transforms["cx"]], [0, transforms["fl_y"], transforms["cy"]], [0, 0, 1]], dtype=np.float64)
    distortion = np.asarray([transforms[key] for key in ["k1", "k2", "k3", "k4"]], dtype=np.float64)
    K_new = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, distortion, (width, height), np.eye(3), balance=0.0)
    K_new[0, 2], K_new[1, 2] = width / 2, height / 2
    maps = cv2.fisheye.initUndistortRectifyMap(K, distortion, np.eye(3), K_new, (width, height), cv2.CV_32FC1)
    return K, distortion, K_new, maps


def undistort_frame(image_path, anon_path, maps):
    bgr = cv2.imread(str(image_path)); anon = cv2.imread(str(anon_path), cv2.IMREAD_GRAYSCALE)
    if bgr is None or anon is None: raise FileNotFoundError(image_path if bgr is None else anon_path)
    rgb = cv2.cvtColor(cv2.remap(bgr, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101), cv2.COLOR_BGR2RGB)
    valid = cv2.remap(anon, *maps, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) == 255
    return rgb, valid


def project_points(points, world_to_camera, K, image_size):
    points_h = np.c_[points, np.ones(len(points))]
    camera = (world_to_camera @ points_h.T).T[:, :3]; z = camera[:, 2]
    uv = np.column_stack([camera[:, 0] * K[0, 0] / np.maximum(z, 1e-8) + K[0, 2], camera[:, 1] * K[1, 1] / np.maximum(z, 1e-8) + K[1, 2]])
    width, height = image_size
    valid = np.isfinite(uv).all(1) & (z > 1e-5) & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    return uv, z, valid


def square_crop_from_bbox(bbox, image_size, context_scale=3.0, minimum_side=256):
    width, height = image_size
    x0, y0, x1, y1 = np.asarray(bbox, dtype=float)
    side = int(np.ceil(max(x1 - x0, y1 - y0) * context_scale)); side = min(max(side, minimum_side), min(width, height))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = int(round(cx - side / 2)); top = int(round(cy - side / 2))
    left = min(max(left, 0), width - side); top = min(max(top, 0), height - side)
    return left, top, left + side, top + side


def crop_intrinsics(K, crop_box, output_resolution):
    left, top, right, bottom = crop_box
    sx, sy = output_resolution / (right - left), output_resolution / (bottom - top)
    result = K.copy(); result[0] *= sx; result[1] *= sy; result[0, 2] = (K[0, 2] - left) * sx; result[1, 2] = (K[1, 2] - top) * sy; result[2, 2] = 1
    return result


def crop_resize(array, crop_box, resolution, interpolation):
    left, top, right, bottom = crop_box
    return cv2.resize(array[top:bottom, left:right], (resolution, resolution), interpolation=interpolation)


def rasterize_part_map(mesh, part_id_by_face, world_to_camera, K, resolution, device, bin_size=64, max_faces_per_bin=300_000, return_face_map=False):
    camera = cameras_from_opencv_projection(R=torch.from_numpy(world_to_camera[None, :3, :3]).float(), tvec=torch.from_numpy(world_to_camera[None, :3, 3]).float(), camera_matrix=torch.from_numpy(K[None]).float(), image_size=torch.tensor([[resolution, resolution]], dtype=torch.float32)).to(device)
    settings = RasterizationSettings(image_size=(resolution, resolution), blur_radius=0.0, faces_per_pixel=1, cull_to_frustum=True, bin_size=bin_size, max_faces_per_bin=max_faces_per_bin)
    with torch.inference_mode(): pixel_to_face = MeshRasterizer(cameras=camera, raster_settings=settings)(mesh).pix_to_face[0, ..., 0].cpu().numpy()
    part_map = np.full(pixel_to_face.shape, -1, dtype=np.int32); valid = pixel_to_face >= 0; part_map[valid] = part_id_by_face[pixel_to_face[valid]]
    return (part_map, pixel_to_face.astype(np.int32)) if return_face_map else part_map
