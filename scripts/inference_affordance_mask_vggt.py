#!/usr/bin/env python3
"""Reconstruct geometry and affordance masks from one set of uncalibrated RGB images."""

import argparse
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vggt_omega.utils.affordance_checkpoint import load_affordance_checkpoint
from vggt_omega.utils.affordance_mask import decode_affordance_masks
from vggt_omega.utils.image_utils import load_and_preprocess_images
from vggt_omega.utils.image_source import read_images
from vggt_omega.utils.save_fn import prediction_to_point_cloud
from vggt_omega.utils.visualization import AFFORDANCE_COLORS, _scene_traces

RELEASE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = RELEASE_ROOT / "checkpoints/vggt_forall.pt"
DEFAULT_BASE_CHECKPOINT = RELEASE_ROOT / "checkpoints/vggt_omega_1b_512.pt"


def main():
    """Load one image set, infer its geometry and masks, and save the reconstruction and overlays."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image_directory", type=Path, required=True, help="RGB folder, video, or LMDB")
    parser.add_argument("--max_samples", type=int, default=-1, help="-1 uses all images; positive values sample uniformly")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--base_checkpoint", type=Path, default=DEFAULT_BASE_CHECKPOINT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--use_amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--html_report", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--test_output_dir", type=Path, default=Path("outputs/vggt-forall/inference"))
    args = parser.parse_args()
    min_mask_pixels = 128

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if checkpoint.is_dir():
        checkpoint /= "best_affordance_mask.pt"
    model, config = load_affordance_checkpoint(
        checkpoint, device=args.device, base_checkpoint=args.base_checkpoint,
    )
    labels = list(config.affordance_labels)
    frame_ids, images = zip(*read_images(args.image_directory, args.max_samples))
    frames = torch.stack(load_and_preprocess_images(images, mode=config.image_mode,
                                                   image_resolution=config.image_resolution))
    use_amp = config.use_amp if args.use_amp is None else args.use_amp
    with torch.inference_mode():
        output = model(frames.unsqueeze(0).to(args.device), run_camera=True, run_depth=True, use_amp=use_amp)
        decoded = decode_affordance_masks(output["mask_logits"], min_mask_pixels)
        class_map = decoded["class_map"][0].byte().cpu().numpy()
        xyz, rgb, point_indices = prediction_to_point_cloud(
            output, foreground_mask=class_map > 0, return_pixel_indices=True,
        )

    root = args.test_output_dir
    root.mkdir(parents=True, exist_ok=True)
    point_classes = class_map.reshape(-1)[point_indices]
    np.savez_compressed(
        root / "reconstruction.npz", xyz=xyz.astype(np.float32), rgb=rgb.astype(np.float32),
        class_id=point_classes, labels=np.asarray(labels),
    )
    if args.html_report:
        point_masks = point_classes[:, None] == np.arange(1, len(labels) + 1)
        figure = go.Figure(_scene_traces(xyz, rgb, point_masks, labels, "VGGT"))
        figure.update_layout(
            title="VGGT reconstruction and affordances", template="plotly_white", height=850,
            scene=dict(aspectmode="data", dragmode="orbit"), uirevision="reconstruction",
            legend=dict(groupclick="toggleitem"), margin=dict(l=0, r=0, b=0, t=90),
            updatemenus=[dict(type="buttons", direction="right", x=0, y=1.08, active=1, buttons=[
                dict(label="RGB", method="restyle", args=[{
                    "visible": [True] + [False] * (len(figure.data) - 1),
                    "marker.opacity": [1.0] + [0.9] * (len(figure.data) - 1),
                }]),
                dict(label="Affordances", method="restyle", args=[{
                    "visible": [True] * len(figure.data),
                    "marker.opacity": [0.2] + [0.9] * (len(figure.data) - 1),
                }]),
            ])],
        )
        figure.write_html(
            root / "reconstruction.html", include_plotlyjs=True,
            config=dict(scrollZoom=True, displaylogo=False),
        )
    for index, frame in enumerate(frames):
        original = (frame.permute(1, 2, 0).numpy().clip(0, 1) * 255).astype(np.uint8)
        overlay = original.astype(np.float32).copy()
        for class_id, color in enumerate(AFFORDANCE_COLORS[:len(labels)], 1):
            mask = class_map[index] == class_id
            overlay[mask] = .45 * overlay[mask] + .55 * (color * 255)
        Image.fromarray(original).save(root / f"frame_{index:03d}.png")
        Image.fromarray(overlay.clip(0, 255).astype(np.uint8)).save(root / f"frame_{index:03d}_affordances.png")
    torch.save({
        "labels": labels, "image_source": str(args.image_directory), "frame_ids": list(frame_ids),
        "class_map": torch.from_numpy(class_map), "mask_logits": output["mask_logits"].half().cpu(),
        "depth": output["depth"].half().cpu(), "depth_conf": output["depth_conf"].half().cpu(),
        "pose_enc": output["pose_enc"].half().cpu(),
    }, root / "prediction.pt")
    print(f"Saved {len(frame_ids)} RGB views and {len(xyz):,} reconstructed points to {root}")


if __name__ == "__main__":
    main()
