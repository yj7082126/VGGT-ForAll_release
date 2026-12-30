from __future__ import annotations

from typing import Any

import cv2
from vggt_omega.utils.image_utils.resize import (
    balanced_target_shape as _balanced_target_shape, round_to_patch_multiple as _round_to_patch_multiple,
)

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as TF

from vggt_omega.utils.pose_enc import extri_intri_to_pose_encoding
from .parser import DataParser, LmdbRef

def lookup_pose(parser, frame_id, pose_cache, time_d_thresh = 0.25):
    if frame_id in pose_cache:
        return pose_cache[frame_id]

    pose = parser.get_interpolated_pose(
        frame_id,
        pose_cache,
        time_d_thresh=time_d_thresh,
        interpolation_method="split",
    )
    if pose is not None:
        return pose
    return parser.get_nearest_pose(frame_id, pose_cache, time_d_thresh=time_d_thresh)

def _load_rgb_image_from_ref(parser: DataParser, frame_ref: str | LmdbRef) -> Image.Image:
    rgb = parser.read_rgb_frame(frame_ref)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    image = Image.fromarray(rgb)
    if image.mode == "RGBA":
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, image)
    return image.convert("RGB")


def _max_size_target_shape(aspect_ratio: float, image_resolution: int, patch_size: int) -> tuple[int, int]:
    if aspect_ratio >= 1.0:
        height = image_resolution
        width = _round_to_patch_multiple(image_resolution / aspect_ratio, patch_size)
    else:
        width = image_resolution
        height = _round_to_patch_multiple(image_resolution * aspect_ratio, patch_size)
    return height, width


def frame_info_from_image_size(
    width: int,
    height: int,
    mode: str = "balanced",
    image_resolution: int = 512,
    patch_size: int = 16,
) -> dict[str, Any]:
    """Compute VGGT crop/resize metadata without decoding or resizing RGB pixels."""
    aspect_ratio = height / max(width, 1)
    if aspect_ratio < 0.5:
        crop_width = min(width, max(1, int(round(height / 0.5))))
        crop_box = ((width - crop_width) // 2, 0, (width - crop_width) // 2 + crop_width, height)
    elif aspect_ratio > 2.0:
        crop_height = min(height, max(1, int(round(width * 2.0))))
        crop_box = (0, (height - crop_height) // 2, width, (height - crop_height) // 2 + crop_height)
    else:
        crop_box = (0, 0, width, height)
    crop_w, crop_h = crop_box[2] - crop_box[0], crop_box[3] - crop_box[1]
    aspect_ratio = crop_h / max(crop_w, 1)
    target_h, target_w = (_balanced_target_shape if mode == "balanced" else _max_size_target_shape)(aspect_ratio, image_resolution, patch_size)
    fit_scale = min(image_resolution / max(target_h, 1), image_resolution / max(target_w, 1))
    target_h = min(_round_to_patch_multiple(target_h * fit_scale, patch_size), image_resolution)
    target_w = min(_round_to_patch_multiple(target_w * fit_scale, patch_size), image_resolution)
    pad_h, pad_w = image_resolution - target_h, image_resolution - target_w
    pad_top, pad_left = pad_h // 2, pad_w // 2
    return {
        "orig_size_wh": (width, height), "crop_box_xyxy": crop_box,
        "crop_size_wh": (crop_w, crop_h), "resized_size_wh": (target_w, target_h),
        "pad_ltrb": (pad_left, pad_top, pad_w - pad_left, pad_h - pad_top),
        "final_size_wh": (image_resolution, image_resolution),
    }


def load_and_preprocess_frame_refs(
    parser: DataParser,
    frame_refs: list[str | LmdbRef],
    mode: str = "balanced",
    image_resolution: int = 512,
    patch_size: int = 16,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """
    SceneFun3D variant of image preprocessing that supports LMDB-backed frames.

    Returns:
        images: (N, 3, H, W)
        frame_infos: per-frame crop/resize/pad metadata for resizing depth/intrinsics
    """
    if len(frame_refs) == 0:
        raise ValueError("At least 1 frame is required")
    if mode not in ["balanced", "max_size"]:
        raise ValueError("Mode must be either 'balanced' or 'max_size'")
    if image_resolution <= 0 or patch_size <= 0:
        raise ValueError("image_resolution and patch_size must be positive")
    if image_resolution % patch_size != 0:
        raise ValueError("image_resolution must be divisible by patch_size")

    images: list[torch.Tensor] = []
    frame_infos: list[dict[str, Any]] = []
    to_tensor = TF.ToTensor()

    for frame_ref in frame_refs:
        image = _load_rgb_image_from_ref(parser, frame_ref)
        orig_w, orig_h = image.size
        info = frame_info_from_image_size(orig_w, orig_h, mode, image_resolution, patch_size)
        image = image.crop(info["crop_box_xyxy"])
        target_w, target_h = info["resized_size_wh"]

        image = image.resize((target_w, target_h), Image.Resampling.BICUBIC)
        tensor = to_tensor(image)
        pad_left, pad_top, pad_right, pad_bottom = info["pad_ltrb"]
        pad_h, pad_w = pad_top + pad_bottom, pad_left + pad_right
        if pad_h > 0 or pad_w > 0:
            tensor = torch.nn.functional.pad(
                tensor,
                (pad_left, pad_right, pad_top, pad_bottom),
                mode="constant",
                value=1.0,
            )

        images.append(tensor)
        frame_infos.append(info)

    return torch.stack(images), frame_infos


def load_and_preprocess_frame_refs_scaled(
    parser: DataParser,
    frame_refs: list[str | LmdbRef],
    reference_frame_infos: list[dict[str, Any]],
    scale: int,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Decode a native-resolution RGB pyramid level exactly aligned to a reference level.

    Pixels are resized directly from the native crop; the reference RGB tensor is never
    upsampled. Integer-scaled resize and padding metadata make the two grids exactly
    corresponding while preserving native high-frequency image evidence.
    """
    if scale < 1 or int(scale) != scale:
        raise ValueError("scale must be a positive integer")
    if len(frame_refs) != len(reference_frame_infos):
        raise ValueError("frame_refs and reference_frame_infos must have equal length")
    scale = int(scale)
    images, frame_infos = [], []
    to_tensor = TF.ToTensor()
    for frame_ref, reference in zip(frame_refs, reference_frame_infos):
        image = _load_rgb_image_from_ref(parser, frame_ref)
        if image.size != tuple(reference["orig_size_wh"]):
            raise ValueError(f"Native RGB size {image.size} differs from reference {reference['orig_size_wh']}")
        crop_box = tuple(reference["crop_box_xyxy"])
        resized_w, resized_h = (int(value) * scale for value in reference["resized_size_wh"])
        pad_left, pad_top, pad_right, pad_bottom = (int(value) * scale for value in reference["pad_ltrb"])
        crop_w, crop_h = reference["crop_size_wh"]
        if crop_w < resized_w or crop_h < resized_h:
            raise ValueError(
                f"Native crop {crop_w}x{crop_h} is too small for genuine {resized_w}x{resized_h} detail"
            )
        image = image.crop(crop_box).resize((resized_w, resized_h), Image.Resampling.BICUBIC)
        tensor = to_tensor(image)
        if pad_left or pad_top or pad_right or pad_bottom:
            tensor = torch.nn.functional.pad(
                tensor, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=1.0,
            )
        final_w, final_h = (int(value) * scale for value in reference["final_size_wh"])
        if tuple(tensor.shape[-2:]) != (final_h, final_w):
            raise ValueError(f"Scaled RGB shape {tuple(tensor.shape[-2:])} differs from {(final_h, final_w)}")
        frame_infos.append({
            "orig_size_wh": tuple(reference["orig_size_wh"]),
            "crop_box_xyxy": crop_box,
            "crop_size_wh": tuple(reference["crop_size_wh"]),
            "resized_size_wh": (resized_w, resized_h),
            "pad_ltrb": (pad_left, pad_top, pad_right, pad_bottom),
            "final_size_wh": (final_w, final_h),
        })
        images.append(tensor)
    return torch.stack(images), frame_infos


def resize_intrinsics_from_frame_infos(
    intrinsics: np.ndarray,
    frame_infos: list[dict[str, Any]],
) -> np.ndarray:
    """Resize per-frame intrinsics to match `load_and_preprocess_frame_refs` output."""
    scaled = intrinsics.copy().astype(np.float32)
    for i, info in enumerate(frame_infos):
        crop_left, crop_top, _, _ = info["crop_box_xyxy"]
        crop_w, crop_h = info["crop_size_wh"]
        resized_w, resized_h = info["resized_size_wh"]
        pad_left, pad_top, _, _ = info["pad_ltrb"]

        scaled[i, 0, 2] -= crop_left
        scaled[i, 1, 2] -= crop_top

        sx = resized_w / float(max(crop_w, 1))
        sy = resized_h / float(max(crop_h, 1))
        scaled[i, 0, 0] *= sx
        scaled[i, 0, 2] *= sx
        scaled[i, 1, 1] *= sy
        scaled[i, 1, 2] *= sy

        scaled[i, 0, 2] += pad_left
        scaled[i, 1, 2] += pad_top
    return scaled


def resize_depth_sequence_from_frame_infos(
    parser: DataParser,
    depth_refs: list[str | LmdbRef],
    frame_infos: list[dict[str, Any]],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Resize depth maps and masks to match `load_and_preprocess_frame_refs` output."""
    depth_maps: list[np.ndarray] = []
    masks: list[np.ndarray] = []

    for depth_ref, info in zip(depth_refs, frame_infos):
        depth = parser.read_depth_frame(depth_ref).astype(np.float32)
        mask = np.isfinite(depth) & (depth > 0)

        crop_left, crop_top, crop_right, crop_bottom = info["crop_box_xyxy"]
        depth = depth[crop_top:crop_bottom, crop_left:crop_right]
        mask = mask[crop_top:crop_bottom, crop_left:crop_right]

        resized_w, resized_h = info["resized_size_wh"]
        depth = cv2.resize(depth, (resized_w, resized_h), interpolation=cv2.INTER_NEAREST)
        mask = cv2.resize(mask.astype(np.uint8), (resized_w, resized_h), interpolation=cv2.INTER_NEAREST).astype(bool)

        pad_left, pad_top, pad_right, pad_bottom = info["pad_ltrb"]
        if pad_left or pad_top or pad_right or pad_bottom:
            depth = np.pad(
                depth,
                ((pad_top, pad_bottom), (pad_left, pad_right)),
                mode="constant",
                constant_values=0.0,
            )
            mask = np.pad(
                mask,
                ((pad_top, pad_bottom), (pad_left, pad_right)),
                mode="constant",
                constant_values=False,
            )

        depth_maps.append(depth.astype(np.float32))
        masks.append(mask)

    return depth_maps, masks


def scenefun3d_camera_to_world_to_extrinsics(camera_to_world: np.ndarray) -> np.ndarray:
    """Convert SceneFun3D camera-to-world 4x4 poses to VGGT absolute camera-from-world 3x4 extrinsics."""
    world_to_camera = np.linalg.inv(camera_to_world.astype(np.float64))
    return world_to_camera[:, :3, :4].astype(np.float32)


def relative_extrinsics_to_first(extrinsics: np.ndarray) -> np.ndarray:
    """Convert absolute camera-from-world extrinsics to frame-0-relative extrinsics."""
    count = extrinsics.shape[0]
    extrinsics_4x4 = np.tile(np.eye(4, dtype=np.float64), (count, 1, 1))
    extrinsics_4x4[:, :3, :4] = extrinsics.astype(np.float64)
    rel = extrinsics_4x4 @ np.linalg.inv(extrinsics_4x4[0])
    return rel[:, :3, :4].astype(np.float32)


def pose_enc_from_gt(extrinsics: np.ndarray, intrinsics: np.ndarray, image_size_hw: tuple[int, int]) -> torch.Tensor:
    """Convert GT extrinsics/intrinsics into VGGT-Omega 9D pose encoding."""
    E = torch.from_numpy(extrinsics).float().unsqueeze(0)
    K = torch.from_numpy(intrinsics).float().unsqueeze(0)

    num_frames = E.shape[1]
    E_4x4 = torch.zeros(1, num_frames, 4, 4)
    E_4x4[:, :, :3, :4] = E
    E_4x4[:, :, 3, 3] = 1.0
    return extri_intri_to_pose_encoding(E_4x4, K, image_size_hw)
