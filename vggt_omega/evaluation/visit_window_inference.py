"""Convert saved VGGT window predictions into proposal tracks and Faro instances."""

import numpy as np
import torch

from vggt_omega.datasets.scenefun3d.dataset import (
    load_and_preprocess_frame_refs, resize_depth_sequence_from_frame_infos,
    resize_intrinsics_from_frame_infos,
)
from vggt_omega.utils.pose_enc import encoding_to_camera

def camera_to_world(extrinsics):
    """Invert OpenCV camera-from-world [S,3,4] matrices to [S,4,4]."""
    matrices = torch.eye(4, dtype=torch.float32).repeat(len(extrinsics), 1, 1)
    matrices[:, :3] = extrinsics.float().cpu()
    return torch.linalg.inv(matrices)


def prediction_payload(sample, output, labels, checkpoint_metadata={}):
    """Prepare the saved window output used by scene reports and visualizations."""
    # [B, C, V, H, W] -> [V, C, H, W]; each view uses RGB in [0, 1].
    foreground_logits = output["mask_logits"][0].permute(1, 0, 2, 3)
    background_logits = torch.zeros_like(foreground_logits[:, :1])
    coarse_logits = torch.cat((background_logits, foreground_logits), dim=1)

    frame_ids = [str(value) for value in sample["frame_ids"]]
    payload = {
        "sample_id": str(sample["sample_id"]),
        "visit_id": str(sample["visit_id"]),
        "video_id": str(sample["video_id"]),
        "frame_ids": frame_ids,
        "frame_timestamps": torch.tensor([float(value) for value in frame_ids], dtype=torch.float64),
        "class_labels": ["background", *labels],
        "reference_camera_to_world": sample["camera_to_world"].float().cpu(),
        "reference_intrinsics": sample["intrinsics"].float().cpu(),
        "native_intrinsics": sample["native_intrinsics"].float().cpu(),
        "frame_infos": sample["frame_infos"],
        "image_resolution": tuple(sample["images"].shape[-2:]),
        "checkpoint": checkpoint_metadata,
    }
    depth = output["depth"][0].float().cpu()
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth.squeeze(-1)
    depth_confidence = output["depth_conf"][0].float().cpu()
    if depth_confidence.ndim == 4 and depth_confidence.shape[-1] == 1:
        depth_confidence = depth_confidence.squeeze(-1)
    pose_enc = output["pose_enc"].float()
    pred_extrinsics, pred_intrinsics = encoding_to_camera(pose_enc, sample["images"].shape[-2:])
    pred_extrinsics, pred_intrinsics = pred_extrinsics[0].cpu(), pred_intrinsics[0].cpu()
    payload.update(
        coarse_logits=coarse_logits.float().cpu().half(),
        pred_depth=depth.half(),
        depth_confidence=depth_confidence.half(),
        pred_pose_enc=pose_enc[0].cpu(),
        pred_extrinsics=pred_extrinsics,
        pred_intrinsics=pred_intrinsics,
        pred_camera_to_world=camera_to_world(pred_extrinsics),
        camera_convention={
            "pred_extrinsics": "OpenCV camera-from-world, relative VGGT reconstruction coordinates",
            "pred_camera_to_world": "inverse of pred_extrinsics in relative VGGT reconstruction coordinates",
            "reference_camera_to_world": "SceneFun3D/Faro camera-to-world; metadata only, not a model input",
        },
    )
    if "low_res_mask_logits" in output:
        payload["low_res_affordance_logits"] = output["low_res_mask_logits"][0].float().permute(1, 0, 2, 3).cpu().half()
    payload["images_uint8"] = (sample["images"].clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    return payload


def test_sample(parser, visit_id, video_id, records, resolution, image_mode="balanced"):
    """Load and resize a synchronized RGB-D window for VGGT inference."""

    # RGB is [V, 3, H, W] in [0, 1]; depth is in meters.
    refs = [row["rgb_ref"] for row in records]
    images, infos = load_and_preprocess_frame_refs(
        parser, refs, mode=image_mode, image_resolution=resolution
    )
    native_intrinsics = np.stack([row["intrinsics"] for row in records]).astype(np.float32)
    depth, depth_mask = resize_depth_sequence_from_frame_infos(parser, [row["depth_ref"] for row in records], infos)
    sample = {
        "sample_id": f"{parser.split}:{visit_id}:{video_id}:{records[0]['frame_id']}",
        "visit_id": visit_id,
        "video_id": video_id,
        "frame_ids": [row["frame_id"] for row in records],
        "images": images,
        "frame_infos": infos,
        "camera_to_world": torch.from_numpy(np.stack([row["camera_to_world"] for row in records])).float(),
        "native_intrinsics": torch.from_numpy(native_intrinsics),
        "intrinsics": torch.from_numpy(resize_intrinsics_from_frame_infos(native_intrinsics, infos)),
        "reference_depth": torch.from_numpy(np.stack(depth)).float(),
        "reference_depth_mask": torch.from_numpy(np.stack(depth_mask)),
    }
    return sample