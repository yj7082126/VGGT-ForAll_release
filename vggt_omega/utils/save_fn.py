from __future__ import annotations

import numpy as np
from pathlib import Path
from tqdm import tqdm
import trimesh
import torch
from matplotlib import colormaps
from scipy.spatial.transform import Rotation

from .pose_enc import encoding_to_camera

AFFORDANCE_LABELS = ['foot_push', 'hook_pull', 'hook_turn',
 'key_press', 'pinch_pull', 'plug_in', 'rotate',
 'tip_push', 'unplug']

def _prediction_payload(
    *,
    image,
    depth,
    intrinsic,
    extrinsic,
    confidence,
    depth_conf=None,
):
    if confidence is None and depth_conf is None:
        raise ValueError("confidence or depth_conf must be provided")
    confidence_arr = None if confidence is None else np.asarray(confidence, dtype=np.float32)
    depth_conf_arr = confidence_arr if depth_conf is None else np.asarray(depth_conf, dtype=np.float32)
    if confidence_arr is None:
        confidence_arr = depth_conf_arr
    return {
        "images": np.asarray(image),
        "depth": np.asarray(depth, dtype=np.float32),
        "intrinsic": np.asarray(intrinsic, dtype=np.float32),
        "extrinsic": np.asarray(extrinsic, dtype=np.float32),
        "depth_conf": depth_conf_arr,
        "confidence": confidence_arr,
    }

def write_frame_npz(
    output_dir: str,
    frame_idx: int,
    *,
    image,
    depth,
    intrinsic,
    extrinsic,
    confidence,
    depth_conf=None,
    use_compression=False
) -> str:
    payload = _prediction_payload(
        image=image,
        depth=depth,
        intrinsic=intrinsic,
        extrinsic=extrinsic,
        confidence=confidence,
        depth_conf=depth_conf,
    )
    output_path = Path(output_dir) / f"frame_{frame_idx:06d}.npz"
    if use_compression:
        np.savez_compressed(output_path, **payload)
    else:
        np.savez(output_path, **payload)
    return output_path


def write_predictions_npz(
    output_path: str,
    *,
    images,
    depth,
    intrinsic,
    extrinsic,
    confidence,
    depth_conf=None,
    source: str | None = None,
    is_metric: int | None = None,
    use_compression: bool = False,
    **extra,
) -> str:
    payload = _prediction_payload(
        image=images,
        depth=depth,
        intrinsic=intrinsic,
        extrinsic=extrinsic,
        confidence=confidence,
        depth_conf=depth_conf,
    )
    if source is not None:
        payload["source"] = np.array(source)
    if is_metric is not None:
        payload["is_metric"] = np.array(is_metric, dtype=np.int32)
    for key, value in extra.items():
        payload[key] = np.asarray(value)
    if use_compression:
        np.savez_compressed(output_path, **payload)
    else:
        np.savez(output_path, **payload)
    return output_path

def write_meta(output_dir: str, *, source: str, is_metric: int = 0, **extra) -> str:
    payload = {
        "is_metric": np.array(is_metric, dtype=np.int32),
        "source": np.array(source, dtype=f"<U{max(32, len(source))}"),
    }
    for key, value in extra.items():
        payload[key] = np.asarray(value)

    output_path = Path(output_dir) / "meta.npz"
    np.savez_compressed(output_path, **payload)
    return output_path

def save_predictions_npz(
        pred: dict, output_dir: str, *, perframe_npz: bool = False, 
        source="", is_metric=0, use_compression=False) -> str:

    out = {}
    for key, value in pred.items():
        if isinstance(value, torch.Tensor):
            value = value.detach().float().cpu().numpy()
            if value.shape[0] == 1:
                value = value[0]
            out[key] = value
    pred = out

    images = np.asarray(pred["images"])
    depth = np.asarray(pred["depth"], dtype=np.float32)
    conf = np.asarray(pred.get("depth_conf", pred.get("confidence", [])), dtype=np.float32)
    intrinsic = np.asarray(pred["intrinsic"], dtype=np.float32)
    extrinsic = np.asarray(pred["extrinsic"], dtype=np.float32)
    extra_payload = {
        key: value
        for key, value in pred.items()
        if key not in {"images", "depth", "depth_conf", "confidence", "intrinsic", "extrinsic", "source", "is_metric"}
    }

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if perframe_npz:
        for i in tqdm(range(len(images)), desc="Saving NPZ"):
            write_frame_npz(output_dir, i, image=images[i], depth=depth[i], 
                            intrinsic=intrinsic[i], extrinsic=extrinsic[i], 
                            confidence=conf[i], depth_conf=conf[i], 
                            use_compression=use_compression,
                            **{k:v[i] for k,v in extra_payload.items()})
        write_meta(output_dir, source=source, is_metric=is_metric)
        print(f"Saved compatible NPZ directory to {output_dir}")
        return output_dir

    output_path = Path(output_dir) / "predictions.npz"
    write_predictions_npz(output_path, images=images, depth=depth, 
        intrinsic=intrinsic, extrinsic=extrinsic, 
        confidence=conf, depth_conf=conf, 
        source=source, is_metric=is_metric, use_compression=use_compression,
        **extra_payload)
    print(f"Saved predictions to {output_path}")
    return output_path

#%%

def transform_points(transformation: np.ndarray, points: np.ndarray, dim: int | None = None) -> np.ndarray:
    points = np.asarray(points)
    initial_shape = points.shape[:-1]
    dim = dim or points.shape[-1]
    transformation = transformation.swapaxes(-1, -2)
    points = points @ transformation[..., :-1, :] + transformation[..., -1:, :]
    return points[..., :dim].reshape(*initial_shape, dim)

def unproject_depth_map_to_point_map(depth_map: np.ndarray, extrinsic: np.ndarray, intrinsic: np.ndarray) -> np.ndarray:
    depth = depth_map[..., 0] if depth_map.shape[-1] == 1 else depth_map
    num_frames, height, width = depth.shape

    y, x = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    x = np.broadcast_to(x[None], (num_frames, height, width))
    y = np.broadcast_to(y[None], (num_frames, height, width))

    fx = intrinsic[:, 0, 0][:, None, None]
    fy = intrinsic[:, 1, 1][:, None, None]
    cx = intrinsic[:, 0, 2][:, None, None]
    cy = intrinsic[:, 1, 2][:, None, None]

    camera_points = np.stack([
            (x - cx) / fx * depth,
            (y - cy) / fy * depth,
            depth,
    ], axis=-1)

    rotation = extrinsic[:, :3, :3]
    translation = extrinsic[:, :3, 3]
    return np.einsum(
        "sij,shwj->shwi",
        np.transpose(rotation, (0, 2, 1)),
        camera_points - translation[:, None, None, :],
    )


def prediction_to_point_cloud(output: dict, pixel_values=None, confidence_percentile: float = 30, rotation=None,
                              foreground_mask=None, foreground_confidence_percentile=None, return_pixel_indices=False):
    """Lift pixels to 3D; optionally retain lower-confidence predicted foreground."""
    images = output["images"][0].detach().float().cpu().numpy()
    depth = output["depth"][0].detach().float().cpu().numpy()
    confidence = output["depth_conf"][0].detach().float().cpu().numpy()
    extrinsic, intrinsic = encoding_to_camera(output["pose_enc"].float(), images.shape[-2:])

    xyz = unproject_depth_map_to_point_map(
        depth,
        extrinsic[0].detach().float().cpu().numpy(),
        intrinsic[0].detach().float().cpu().numpy(),
    ).reshape(-1, 3)
    rgb = images.transpose(0, 2, 3, 1).reshape(-1, 3).clip(0, 1)
    depth_values = depth[..., 0] if depth.ndim == 4 else depth

    confidence = confidence.reshape(-1)
    geometric_valid = np.isfinite(xyz).all(axis=1) & np.isfinite(confidence) & (depth_values.reshape(-1) > 0)
    valid = geometric_valid & (confidence >= np.percentile(confidence[geometric_valid], confidence_percentile))
    if foreground_mask is not None and foreground_confidence_percentile is not None:
        foreground = foreground_mask.detach().cpu().numpy() if isinstance(foreground_mask, torch.Tensor) else np.asarray(foreground_mask)
        foreground = foreground.reshape(-1).astype(bool)
        threshold = np.percentile(confidence[geometric_valid], foreground_confidence_percentile)
        valid |= geometric_valid & foreground & (confidence >= threshold)
    if rotation is not None:
        center = np.median(xyz[valid], axis=0)
        xyz = (xyz - center) @ np.asarray(rotation).T + center

    pixel_indices = np.flatnonzero(valid).astype(np.int32) if return_pixel_indices else None
    if pixel_values is None:
        return (xyz[valid], rgb[valid], pixel_indices) if return_pixel_indices else (xyz[valid], rgb[valid])

    if pixel_values.ndim == 5:
        pixel_values = pixel_values[0]
    # NumPy has no native bfloat16 dtype. Model-derived pixel scores retain the
    # autocast dtype during AMP evaluation, so cross the PyTorch/NumPy boundary
    # explicitly in FP32 just as depth, confidence, and camera tensors do above.
    point_values = pixel_values.detach().float().cpu().numpy().transpose(1, 2, 3, 0).reshape(-1, pixel_values.shape[0])
    return (xyz[valid], rgb[valid], point_values[valid], pixel_indices) if return_pixel_indices else (xyz[valid], rgb[valid], point_values[valid])
