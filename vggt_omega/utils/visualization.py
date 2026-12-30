"""Visualization helpers shared across inference scripts."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import torch
import torch.nn as nn
from matplotlib.patches import Patch
from scipy.spatial import cKDTree

from .affordance_mask import decode_affordance_masks
from .losses_and_metrics import (
    finalize_affordance_mask_metrics,
    mean_metric_dict,
    new_affordance_mask_metric_state,
    update_affordance_mask_metric_state,
    update_geometry_metrics,
)
from .pose_enc import encoding_to_camera
from .save_fn import save_predictions_npz

AFFORDANCE_LABELS = ['foot_push', 'hook_pull', 'hook_turn',
 'key_press', 'pinch_pull', 'plug_in', 'rotate',
 'tip_push', 'unplug']

AFFORDANCE_COLORS = np.asarray([
    [0.95, 0.20, 0.20],
    [0.20, 0.75, 0.25],
    [0.20, 0.45, 0.95],
    [0.95, 0.65, 0.10],
    [0.75, 0.25, 0.90],
    [0.10, 0.80, 0.85],
    [0.95, 0.45, 0.70],
    [0.60, 0.40, 0.20],
    [0.75, 0.80, 0.15],
])


def _numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def _rgb_strings(rgb):
    rgb = np.clip(rgb, 0, 1) * 255 if np.asarray(rgb).max(initial=0) <= 1 else np.clip(rgb, 0, 255)
    return [f"rgb({r},{g},{b})" for r, g, b in rgb.astype(np.uint8)]


def _sample(indices, limit, rng):
    return rng.choice(indices, limit, replace=False) if len(indices) > limit else indices


def _scene_traces(xyz, rgb, masks, labels, prefix, visible=True, seed=0, background_mask=None,
                  max_background=70_000, max_mask_points=20_000, instance_ids=None, instance_name=None):
    """Build one RGB trace and one trace per affordance class."""
    xyz, rgb, masks = _numpy(xyz), _numpy(rgb), _numpy(masks).astype(bool)
    rng = np.random.default_rng(seed)
    background = np.arange(len(xyz)) if background_mask is None else np.flatnonzero(_numpy(background_mask))
    background = _sample(background, max_background, rng)
    traces = [go.Scatter3d(
        x=xyz[background, 0], y=xyz[background, 1], z=xyz[background, 2], mode="markers",
        marker=dict(size=1, opacity=0.20, color=_rgb_strings(rgb[background])),
        name=f"{prefix}: RGB scene", legendgroup=prefix, visible=visible, hoverinfo="skip",
    )]
    instance_ids = None if instance_ids is None else _numpy(instance_ids).astype(str)
    for class_index, label in enumerate(labels):
        indices = _sample(np.flatnonzero(masks[:, class_index]), max_mask_points, rng)
        if not len(indices):
            continue
        color = (AFFORDANCE_COLORS[class_index] * 255).astype(int)
        trace = dict(
            x=xyz[indices, 0], y=xyz[indices, 1], z=xyz[indices, 2], mode="markers",
            marker=dict(size=3, opacity=0.9, color=f"rgb({color[0]},{color[1]},{color[2]})"),
            name=f"{prefix}: {label}", legendgroup=prefix, visible=visible,
        )
        if instance_ids is not None:
            trace.update(customdata=instance_ids[indices],
                         hovertemplate=f"<b>{prefix}: {label}</b><br>{instance_name or 'Instance'}: %{{customdata}}<br>x=%{{x:.3f}}<br>y=%{{y:.3f}}<br>z=%{{z:.3f}}<extra></extra>")
        traces.append(go.Scatter3d(**trace))
    return traces


def _point_mask_from_voxels(xyz, voxels, voxel_size):
    coordinates = np.floor(_numpy(xyz) / voxel_size).astype(np.int64)
    voxels = set(voxels)
    return np.asarray([tuple(coordinate) in voxels for coordinate in coordinates], dtype=bool)


def _overlay_affordance_masks(image, masks):
    overlay = image.copy()
    for class_index, color in enumerate(AFFORDANCE_COLORS[:len(masks)]):
        mask = masks[class_index]
        overlay[mask] = 0.45 * overlay[mask] + 0.55 * color
    return overlay.clip(0, 1)

def save_mask_grid(images, masks, labels=AFFORDANCE_LABELS, columns=4, path=None, title=None):
    num_frames = len(images)
    rows = int(np.ceil(num_frames / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(16, 4 * rows))
    axes = np.asarray(axes).reshape(-1)
    for frame_index, axis in enumerate(axes):
        if frame_index >= num_frames:
            axis.axis("off")
            continue
        axis.imshow(_overlay_affordance_masks(images[frame_index], masks[:, frame_index]))
        visible = [labels[i] for i in range(len(labels)) if masks[i, frame_index].any()]
        axis.set_title(f"frame {frame_index}: {', '.join(visible) if visible else 'none'}")
        axis.axis("off")
    handles = [
        Patch(facecolor=AFFORDANCE_COLORS[i], label=label)
        for i, label in enumerate(labels)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(labels))
    if title:
        fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    if path:
        fig.savefig(path, dpi=160)
    return fig


def save_render_grid(panels, key, indices, path, title):
    fig, axes = plt.subplots(2, len(indices), figsize=(4 * len(indices), 8))
    axes = np.asarray(axes).reshape(2, len(indices))
    for column, frame_index in enumerate(indices):
        axes[0, column].imshow(panels[frame_index]["input"])
        axes[0, column].set_title(f"Input frame {frame_index}")
        axes[1, column].imshow(panels[frame_index][key])
        axes[1, column].set_title(
            "Predicted-pose reconstruction"
            if key == "reconstructed"
            else "Perturbed-pose synthesis"
        )
        axes[0, column].axis("off")
        axes[1, column].axis("off")
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_affordance_visibility_matrices(
    target_masks, 
    predicted_masks, 
    probabilities, 
    labels=AFFORDANCE_LABELS,
    min_pixels=32,
    frame_ids=None,
    title=None,
    path=None,
):
    """Plot ground truth, prediction scores, and decoded frame visibility."""
    # The targets are floats for loss computation while decoded predictions are
    # booleans.  Convert both here because this routine uses boolean mask
    # operations.  Avoid in-place masking: its callers reuse these tensors for
    # the qualitative mask grids below.
    target_masks = target_masks.bool()
    predicted_masks = predicted_masks.bool()
    valid_pixels = (target_masks.sum(0) <= 1).unsqueeze(0)
    target_masks = target_masks & valid_pixels
    target_visibility = target_masks.any((-1, -2))
    predicted_masks = predicted_masks & valid_pixels
    predicted_visibility = predicted_masks.any((-1, -2))
    top_k = min(min_pixels, probabilities.shape[-1] * probabilities.shape[-2])
    visibility_score = probabilities.flatten(-2).topk(top_k, dim=-1).values.mean(-1)
    
    matrices = [target_visibility, visibility_score, predicted_visibility]
    matrices = [
        matrix.detach().float().cpu().numpy()
        if torch.is_tensor(matrix) else np.asarray(matrix)
        for matrix in matrices
    ]
    titles = [
        "Ground-truth visibility",
        "Predicted mask score",
        "Predicted visibility",
    ]
    frame_ids = range(matrices[0].shape[1]) if frame_ids is None else frame_ids

    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    for axis, matrix, panel_title in zip(axes, matrices, titles):
        image = axis.imshow(matrix, aspect="auto", vmin=0, vmax=1, cmap="viridis")
        axis.set_title(panel_title)
        axis.set_yticks(range(len(labels)), labels)
        axis.set_xticks(range(len(frame_ids)), frame_ids)
        axis.set_xlabel("frame")
    fig.colorbar(image, ax=axes, fraction=0.015, pad=0.02)
    if title:
        fig.suptitle(title)
    fig.subplots_adjust(left=0.15, right=0.92, top=0.92, hspace=0.65)
    if path:
        fig.savefig(path, dpi=160)
    return fig


def save_geometry_qualitative(output, images, args, artifact_dir, stem):
    from rgbd_render import PipelineConfig, PredictionRenderer

    pred_extrinsics, pred_intrinsics = encoding_to_camera(
        output["pose_enc"], images.shape[-2:]
    )
    with tempfile.TemporaryDirectory(prefix=f"{stem}_", dir=artifact_dir) as render_dir:
        prediction_path = save_predictions_npz(
            {
                "images": images,
                "depth": output["depth"],
                "depth_conf": output["depth_conf"],
                "intrinsic": pred_intrinsics,
                "extrinsic": pred_extrinsics,
            },
            render_dir,
            perframe_npz=False,
            source="SceneFun3DAffordanceDataset_validation",
            is_metric=0,
            use_compression=True,
        )
        config = PipelineConfig.from_yaml(
            Path(__file__).resolve().parents[2] / "rgbd_render" / "default.yaml"
        )
        config.frame_stride = 1
        config.fast_review = 0
        config.scene.downsample = 1
        config.scene.jitter = False
        config.scene.octree_level = 12
        config.scene.max_depth = args.depth_max
        config.preprocess.conf_threshold = 0.0
        config.preprocess.vis_threshold = 0.0
        config.render.width = images.shape[-1]
        config.render.height = images.shape[-2]
        config.overlay.camera_vis = ""
        renderer = PredictionRenderer(
            prediction_path=prediction_path,
            config=config,
            backend=args.render_backend,
        )
        try:
            indices = list(range(min(4, renderer.scene.num_frames)))
            result = renderer.simple_validation(
                indices=indices,
                shift_right=args.mvs_shift_right,
                shift_up=args.mvs_shift_up,
                yaw_degrees=args.mvs_yaw_degrees,
                pitch_degrees=args.mvs_pitch_degrees,
                use_final_scene=True,
            )
            save_render_grid(
                result["images"], "reconstructed", indices,
                artifact_dir / f"{stem}_reconstruction.png",
                "VGGT depth/camera reconstruction at the predicted input poses",
            )
            save_render_grid(
                result["images"], "novel", indices,
                artifact_dir / f"{stem}_mvs.png",
                "VGGT synthesis from slightly shifted and tilted predicted poses",
            )
            plt.close(result["figure"])
            return {
                "reconstruction_path": f"{stem}_reconstruction.png",
                "mvs_path": f"{stem}_mvs.png",
                "rendered_frame_indices": indices,
                "mvs_perturbation": result["shift"],
            }
        finally:
            renderer.close()


@torch.inference_mode()
def save_qualitative_validation(
    model, dataset, args, device, output_dir, epoch, sample_idx,
    render_geometry=False,
):
    sample = dataset[sample_idx]
    batch = dataset.collate_fn([sample])
    images_device = batch["images"].to(device)
    qualitative_model = model.module if isinstance(model, nn.DataParallel) else model
    qualitative_model.eval()
    output = qualitative_model(
        images_device,
        run_camera=True, run_depth=True, use_amp=args.use_amp
    )
    targets = batch["affordance_masks"].to(device).float()
    qualitative_logits = output["mask_logits"]
    prediction = decode_affordance_masks(
        qualitative_logits, min_mask_pixels=args.min_pred_mask_pixels
    )
    probabilities = prediction["affordance_probabilities"]
    predicted_masks = prediction["affordance_masks"]
    predicted_visibility = prediction["affordance_visibility"]
    target_visibility = targets.sum((-1, -2)) > 0
    top_k = min(
        args.min_pred_mask_pixels,
        probabilities.shape[-1] * probabilities.shape[-2],
    )
    visibility_score = probabilities.flatten(-2).topk(top_k, dim=-1).values.mean(-1)

    metric_state = new_affordance_mask_metric_state(len(args.affordance_labels))
    update_affordance_mask_metric_state(
        metric_state, qualitative_logits, targets, args.min_pred_mask_pixels
    )
    metrics = finalize_affordance_mask_metrics(metric_state, args.affordance_labels)
    artifact_dir = Path(output_dir) / "qualitative"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    stem = f"epoch_{epoch:03d}_sample_{sample_idx:04d}"

    payload = {
        "epoch": epoch,
        "sample_idx": sample_idx,
        "sample_id": sample["sample_id"],
        "visit_id": sample["visit_id"],
        "video_id": sample["video_id"],
        "frame_ids": sample["frame_ids"],
        "prediction": "Exclusive softmax masks decoded from RGB without ground-truth-assisted matching",
        "prediction_resolution": int(qualitative_logits.shape[-1]),
        "use_registers": args.use_registers,
        "min_pred_mask_pixels": args.min_pred_mask_pixels,
        "metrics": metrics,
        "target_visibility": target_visibility[0].int().cpu().tolist(),
        "predicted_visibility": predicted_visibility[0].int().cpu().tolist(),
        "visibility_score": visibility_score[0].cpu().tolist(),
    }
    if render_geometry and "eval_extrinsics" in batch:
        pose_results, depth_results = [], []
        update_geometry_metrics(
            pose_results, depth_results, output, batch, images_device.shape[-2:], args
        )
        payload["geometry_metrics"] = {
            **mean_metric_dict(pose_results),
            **mean_metric_dict(depth_results),
        }

    fig = plot_affordance_visibility_matrices(
        targets[0],
        predicted_masks[0],
        probabilities[0],
        args.affordance_labels,
        title=f"{sample['sample_id']} | Dice={metrics['macro_dice']:.3f}",
        path=artifact_dir / f"{stem}_visibility.png",
    )
    plt.close(fig)

    images = batch["images"][0].permute(0, 2, 3, 1).cpu().numpy()
    fig = save_mask_grid(
        images,
        predicted_masks[0].cpu().numpy(),
        args.affordance_labels,
        path=artifact_dir / f"{stem}_predicted_masks.png",
        title=f"Predicted affordance masks | {sample['sample_id']}",
    )
    plt.close(fig)
    fig = save_mask_grid(
        images,
        targets[0].bool().cpu().numpy(),
        args.affordance_labels,
        path=artifact_dir / f"{stem}_ground_truth_masks.png",
        title=f"Ground-truth affordance masks | {sample['sample_id']}",
    )
    plt.close(fig)
    
    if render_geometry:
        try:
            payload["geometry_qualitative"] = save_geometry_qualitative(
                output, images_device, args, artifact_dir, stem
            )
        except Exception as exc:
            payload["geometry_qualitative_error"] = str(exc)
            print(f"[warn] geometry qualitative failed for {sample['sample_id']}: {exc}")
    (artifact_dir / f"{stem}.json").write_text(json.dumps(payload, indent=2))
    print(
        f"[mask qualitative] {sample['sample_id']}"
        f" | dice={metrics['macro_dice']:.4f}"
        f" | visibility_f1={metrics['visibility_f1']:.4f}"
    )


