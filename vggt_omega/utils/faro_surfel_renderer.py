"""Native-resolution, point-identity-preserving Faro surfel rendering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class FaroSurfelRender:
    rgb: np.ndarray
    depth: np.ndarray
    coverage: np.ndarray
    center_coverage: np.ndarray
    point_index: np.ndarray
    label_map: np.ndarray | None
    normal_camera: np.ndarray | None


def annotation_mask_from_point_index(point_index, annotation_indices):
    """Recover a dense visible annotation mask from a rendered Faro index map."""
    point_index = np.asarray(point_index, dtype=np.int64)
    annotation_indices = np.asarray(annotation_indices, dtype=np.int64)
    valid = point_index >= 0
    output = np.zeros(point_index.shape, dtype=bool)
    if valid.any() and len(annotation_indices):
        output[valid] = np.isin(point_index[valid], annotation_indices, assume_unique=False)
    return output


class FaroSurfelRenderer:
    """Render metric Faro samples as depth-tested surfels.

    Every covered pixel retains the original Faro point identity that won the
    z-buffer. If normals are supplied, each splat is intersected with its local
    tangent plane; otherwise it is a camera-facing metric disk. No RGB-space
    inpainting or unconstrained nearest-neighbor hole filling is performed.
    """

    def __init__(self, surfel_radius_m=.0075, min_radius_px=1, max_radius_px=6,
                 chunk_size=32768, depth_tie_epsilon=1e-5, device=None):
        self.surfel_radius_m = float(surfel_radius_m)
        self.min_radius_px = int(min_radius_px)
        self.max_radius_px = int(max_radius_px)
        self.chunk_size = int(chunk_size)
        self.depth_tie_epsilon = float(depth_tie_epsilon)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _candidate_chunk(self, start, end, state):
        x, y, z = (state[key][start:end, None] for key in ("x", "y", "z"))
        u, v = state["u"][start:end, None], state["v"][start:end, None]
        radius_m, radius_px = state["radius_m"][start:end, None], state["radius_px"][start:end, None]
        dx, dy, offset2 = state["dx"], state["dy"], state["offset2"]
        px, py = u + dx, v + dy
        valid = (offset2 <= radius_px.square()) & (px >= 0) & (px < state["width"]) & (py >= 0) & (py < state["height"])
        ray_x = (px.to(torch.float32) - state["cx"]) / state["fx"]
        ray_y = (py.to(torch.float32) - state["cy"]) / state["fy"]

        if state["normals"] is None:
            candidate_depth = z.expand_as(ray_x)
            distance2 = (candidate_depth * ray_x - x).square() + (candidate_depth * ray_y - y).square()
        else:
            normal = state["normals"][start:end]
            nx, ny, nz = normal[:, 0, None], normal[:, 1, None], normal[:, 2, None]
            denominator = nx * ray_x + ny * ray_y + nz
            numerator = nx * x + ny * y + nz * z
            normal_valid = state["normal_valid"][start:end, None] & (denominator.abs() > 1e-6)
            plane_depth = numerator / torch.where(normal_valid, denominator, torch.ones_like(denominator))
            candidate_depth = torch.where(normal_valid, plane_depth, z.expand_as(ray_x))
            qx, qy = candidate_depth * ray_x, candidate_depth * ray_y
            distance2 = (qx - x).square() + (qy - y).square() + (candidate_depth - z).square()

        center = (dx == 0) & (dy == 0)
        valid &= (candidate_depth > 1e-6) & ((distance2 <= radius_m.square()) | center)
        linear = py * state["width"] + px
        local = state["local_index"][start:end, None].expand_as(linear)
        return linear[valid], candidate_depth[valid], local[valid]

    @torch.inference_mode()
    def __call__(self, points_world, colors, camera_to_world, intrinsics, image_shape,
                 normals_world=None, point_ids=None, point_labels=None, surfel_radius_m=None,
                 background=(0, 0, 0)):
        points_world = np.asarray(points_world, dtype=np.float32)
        colors = np.asarray(colors)
        camera_to_world = np.asarray(camera_to_world, dtype=np.float32)
        intrinsics = np.asarray(intrinsics, dtype=np.float32)
        height, width = map(int, image_shape[:2])
        assert points_world.ndim == 2 and points_world.shape[1] == 3
        assert len(colors) == len(points_world)

        rotation, translation = camera_to_world[:3, :3], camera_to_world[:3, 3]
        points_camera = (points_world - translation) @ rotation
        x, y, z = points_camera.T
        fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
        radius = self.surfel_radius_m if surfel_radius_m is None else surfel_radius_m
        radius = np.full(len(points_world), float(radius), np.float32) if np.ndim(radius) == 0 else np.asarray(radius, np.float32)
        assert radius.shape == (len(points_world),)

        finite = np.isfinite(points_camera).all(1) & np.isfinite(radius) & (radius > 0) & (z > 1e-6)
        u = np.rint(x * fx / np.maximum(z, 1e-6) + cx).astype(np.int64)
        v = np.rint(y * fy / np.maximum(z, 1e-6) + cy).astype(np.int64)
        radius_px = np.ceil(np.maximum(fx, fy) * radius / np.maximum(z, 1e-6)).astype(np.int64) + 1
        radius_px = np.clip(radius_px, self.min_radius_px, self.max_radius_px)
        in_render = finite & (u + radius_px >= 0) & (u - radius_px < width) & (v + radius_px >= 0) & (v - radius_px < height)
        visible_local = np.flatnonzero(in_render)

        center_coverage = np.zeros((height, width), dtype=bool)
        center_inside = finite & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        center_coverage[v[center_inside], u[center_inside]] = True
        if not len(visible_local):
            empty_rgb = np.broadcast_to(np.asarray(background, np.uint8), (height, width, 3)).copy()
            return FaroSurfelRender(empty_rgb, np.full((height, width), np.nan, np.float32), center_coverage.copy(), center_coverage,
                                     np.full((height, width), -1, np.int64), None, None)

        device = torch.device(self.device)
        offsets = np.arange(-self.max_radius_px, self.max_radius_px + 1, dtype=np.int64)
        dy, dx = np.meshgrid(offsets, offsets, indexing="ij")
        offset2 = dx * dx + dy * dy
        keep_offsets = offset2 <= self.max_radius_px ** 2
        normals_camera = None
        if normals_world is not None:
            normals_camera = np.asarray(normals_world, np.float32) @ rotation
            normal_norm = np.linalg.norm(normals_camera, axis=1, keepdims=True)
            normals_camera = normals_camera / np.maximum(normal_norm, 1e-12)

        tensor = lambda values, dtype=None: torch.as_tensor(values, dtype=dtype, device=device)
        state = {
            "x": tensor(x[visible_local], torch.float32), "y": tensor(y[visible_local], torch.float32), "z": tensor(z[visible_local], torch.float32),
            "u": tensor(u[visible_local], torch.int64), "v": tensor(v[visible_local], torch.int64),
            "radius_m": tensor(radius[visible_local], torch.float32), "radius_px": tensor(radius_px[visible_local], torch.int64),
            "local_index": tensor(visible_local, torch.int64), "dx": tensor(dx[keep_offsets][None], torch.int64),
            "dy": tensor(dy[keep_offsets][None], torch.int64), "offset2": tensor(offset2[keep_offsets][None], torch.int64),
            "normals": None if normals_camera is None else tensor(normals_camera[visible_local], torch.float32),
            "normal_valid": None if normals_camera is None else tensor(np.isfinite(normals_camera[visible_local]).all(1), torch.bool),
            "height": height, "width": width, "fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy),
        }

        best_depth = torch.full((height * width,), torch.inf, dtype=torch.float32, device=device)
        for start in range(0, len(visible_local), self.chunk_size):
            linear, candidate_depth, _ = self._candidate_chunk(start, min(start + self.chunk_size, len(visible_local)), state)
            best_depth.scatter_reduce_(0, linear, candidate_depth, reduce="amin", include_self=True)

        sentinel = len(points_world)
        best_local = torch.full((height * width,), sentinel, dtype=torch.int64, device=device)
        for start in range(0, len(visible_local), self.chunk_size):
            linear, candidate_depth, local = self._candidate_chunk(start, min(start + self.chunk_size, len(visible_local)), state)
            tied = candidate_depth <= best_depth[linear] + self.depth_tie_epsilon
            best_local.scatter_reduce_(0, linear[tied], local[tied], reduce="amin", include_self=True)

        best_local = best_local.cpu().numpy().reshape(height, width)
        depth = best_depth.cpu().numpy().reshape(height, width)
        coverage = best_local < sentinel
        depth[~coverage] = np.nan
        point_ids = np.arange(len(points_world), dtype=np.int64) if point_ids is None else np.asarray(point_ids, dtype=np.int64)
        assert point_ids.shape == (len(points_world),)
        point_index = np.full((height, width), -1, dtype=np.int64)
        point_index[coverage] = point_ids[best_local[coverage]]

        color_u8 = np.clip(colors * 255.0 if np.issubdtype(colors.dtype, np.floating) and colors.max(initial=0) <= 1 else colors, 0, 255).astype(np.uint8)
        rgb = np.broadcast_to(np.asarray(background, np.uint8), (height, width, 3)).copy()
        rgb[coverage] = color_u8[best_local[coverage]]
        label_map = None
        if point_labels is not None:
            point_labels = np.asarray(point_labels); assert point_labels.shape == (len(points_world),)
            label_map = np.full((height, width), -1, dtype=np.int64); label_map[coverage] = point_labels[best_local[coverage]]
        normal_map = None
        if normals_camera is not None:
            normal_map = np.full((height, width, 3), np.nan, np.float32); normal_map[coverage] = normals_camera[best_local[coverage]]
        return FaroSurfelRender(rgb, depth.astype(np.float32), coverage, center_coverage, point_index, label_map, normal_map)


def render_faro_surfels(points_world, colors, camera_to_world, intrinsics, image_shape, **kwargs):
    """Convenience wrapper using the default Faro surfel renderer."""
    renderer_keys = {"surfel_radius_m", "min_radius_px", "max_radius_px", "chunk_size", "depth_tie_epsilon", "device"}
    renderer = FaroSurfelRenderer(**{key: kwargs.pop(key) for key in list(kwargs) if key in renderer_keys})
    return renderer(points_world, colors, camera_to_world, intrinsics, image_shape, **kwargs)
