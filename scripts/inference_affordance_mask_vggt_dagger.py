#!/usr/bin/env python3
"""Infer affordances from RGB or rendered point-cloud views, with optional reconstruction refinement."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import open3d as o3d
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Only registered RGB-D inputs use the SceneFun3D adapter.
from vggt_omega.datasets.scenefun3d.affordance_dataset import build_frame_records
from vggt_omega.datasets.scenefun3d.parser import DataParser
from vggt_omega.evaluation.dagger_scene_export import append_scene_evidence_only, scene_global_refined_instances
from vggt_omega.evaluation.scene_candidates import build_faro_spatial_index
from vggt_omega.evaluation.visit_visibility import render_point_cloud_windows, select_pose_diverse_cover_windows
from vggt_omega.evaluation.visit_scene_report import write_scene_dagger_report
from vggt_omega.evaluation.visit_window_inference import (
    camera_to_world, prediction_payload, test_sample,
)
from vggt_omega.evaluation.volt_crop_refinement import rerank_volt_narrow_instances
from vggt_omega.utils.affordance_mask import decode_affordance_masks
from vggt_omega.utils.affordance_checkpoint import load_affordance_checkpoint
from vggt_omega.utils.image_utils import load_and_preprocess_images
from vggt_omega.utils.image_source import read_images
from vggt_omega.utils.pose_enc import encoding_to_camera, extri_intri_to_pose_encoding
from vggt_omega.utils.save_fn import prediction_to_point_cloud
from vggt_omega.utils.visualization import save_mask_grid

RELEASE_ROOT = Path(__file__).resolve().parents[1]
VOLT_ROOT = RELEASE_ROOT / "Volt"
VOLT_CHECKPOINT = RELEASE_ROOT / "checkpoints/vggt_forall_dagger.pth"
BASE_CHECKPOINT = RELEASE_ROOT / "checkpoints/vggt_forall.pt"
VGGT_CHECKPOINT = RELEASE_ROOT / "checkpoints/vggt_omega_1b_512.pt"


def parse_args():
    """Read RGB, a colored scan, or both for affordance inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point_cloud", type=Path, help="Colored PLY in metric Z-up coordinates")
    parser.add_argument("--image_directory", type=Path, help="RGB folder, video, LMDB, or visit")
    parser.add_argument("--max_samples", type=int, default=-1, help="View count; -1: all RGB or 120 renders")
    parser.add_argument("--camera_center", type=float, nargs=3, help="PLY-only camera ring center: X Y Z (m)")
    parser.add_argument("--camera_radius", type=float, help="PLY-only ring radius (m); default at most 0.5")
    parser.add_argument("--use-dagger", action="store_true", help="Refine the RGB reconstruction with Dagger")
    parser.add_argument("--checkpoint", type=Path, default=BASE_CHECKPOINT)
    parser.add_argument("--volt_crop_checkpoint", type=Path, default=VOLT_CHECKPOINT)
    parser.add_argument("--base_checkpoint", type=Path, default=VGGT_CHECKPOINT)
    parser.add_argument("--volt_root", type=Path, default=VOLT_ROOT)
    parser.add_argument("--test_output_dir", type=Path, default=Path("outputs/dagger_inference"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--use_amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--submission", action="store_true", help="Write SceneFun3D submission files")
    parser.add_argument("--html_report", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--visualization_points", type=int, default=500_000, help="Cloud points in the report")
    parser.add_argument("--volt_narrow_tta", action="store_true")
    args = parser.parse_args()
    if args.image_directory is None and args.point_cloud is None:
        parser.error("provide --image_directory or --point_cloud")
    if args.max_samples != -1 and args.max_samples <= 0:
        parser.error("--max_samples must be -1 or positive")
    if args.point_cloud is None and args.volt_narrow_tta and not args.use_dagger:
        parser.error("--volt_narrow_tta requires --point_cloud or --use-dagger")
    if args.submission and (args.point_cloud is None or args.image_directory is None):
        parser.error("--submission requires a point cloud with registered SceneFun3D RGB-D inputs")
    return args


def main():
    """Predict RGB affordances and refine candidates on reconstructed, rendered, or registered geometry."""
    args = parse_args()
    if str(args.device).startswith("cuda:"):
        torch.cuda.set_device(args.device)
    # Fixed v3 proposal extraction, scan transfer, and 0.08 m crop protocol.
    vars(args).update(frames_per_window=12, min_points=10, min_mask_pixels=128,
                      transfer_distance=0.03, voxel_size=0.02, 
                      lean_scene_evidence=False,
                      pose_cover_target_fraction=0.990)
    args.test_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Input Mode
    if args.point_cloud is None:
        if not args.use_dagger:
            geometry_source = "None"
            alignment_inputs = "None"
        else:
            geometry_source = "vggt_reconstruction"
            alignment_inputs = "VGGT-predicted depth, intrinsics, and camera poses; no supplied scan"
    else:
        if args.image_directory is None:
            geometry_source = "rendered_scan"
            alignment_inputs = "Rendered scan depth, virtual camera poses and intrinsics"
        else:
            geometry_source = "supplied_scan"
            alignment_inputs = "SceneFun3D RGB-D depth and camera poses; no affordance annotations"
    
    model, config = load_affordance_checkpoint(
        args.checkpoint, device=args.device, 
        base_checkpoint=args.base_checkpoint, base_data_root=None,
    )
    labels = list(config.affordance_labels)
    use_amp = config.use_amp if args.use_amp is None else args.use_amp
    evidence = []
    prediction = None
    
    if args.point_cloud is None:
        ## Stage 1. Basic VGGT-ForAll
        frame_ids, source_images = zip(*read_images(args.image_directory, args.max_samples))
        frames = torch.stack(load_and_preprocess_images(
            source_images, mode=config.image_mode, image_resolution=config.image_resolution,
        ))
        with torch.inference_mode():
            output = model(frames.unsqueeze(0).to(args.device), run_camera=True,
                           run_depth=True, use_amp=use_amp)
            class_map = decode_affordance_masks(output["mask_logits"], min_mask_pixels=128)["class_map"][0]
            class_map = class_map.byte().cpu().numpy()
            full_xyz, full_rgb, point_indices = prediction_to_point_cloud(
                output, foreground_mask=class_map > 0, return_pixel_indices=True,
            )
            point_classes = class_map.reshape(-1)[point_indices]
            np.savez_compressed(args.test_output_dir / "reconstruction.npz",
                xyz=full_xyz.astype(np.float32), 
                rgb=full_rgb.astype(np.float32),
                class_id=point_classes, 
                labels=np.asarray(labels),
            )
                    
        sampled = np.random.default_rng().choice(len(frames), min(12, len(frames)), replace=False)
        figure = save_mask_grid(
            frames[sampled].permute(0, 2, 3, 1).numpy(),
            np.arange(1, len(labels) + 1)[:, None, None, None] == class_map[sampled],
            labels, path=args.test_output_dir / "sample.png",
        )
        plt.close(figure)
            
        if not args.use_dagger:
            prediction = {
                "image_source": str(args.image_directory),
                "class_map": torch.from_numpy(class_map), 
                "mask_logits": output["mask_logits"].half().cpu(),
                "depth": output["depth"].half().cpu(), 
                "depth_conf": output["depth_conf"].half().cpu(),
                "pose_enc": output["pose_enc"].half().cpu(),
            }
            print(f"Saved {len(frame_ids)} RGB views and {len(full_xyz):,} reconstructed points "
                f"to {args.test_output_dir}")
            
            torch.save(prediction, args.test_output_dir / "scene.pt")
            if args.html_report:
                write_scene_dagger_report(args.test_output_dir / "scene.pt")
            return

        depth_mask = torch.zeros(output["depth"].shape[1:4], dtype=torch.bool)
        depth_mask.view(-1)[point_indices.astype(np.int64)] = True
        # Share surface point IDs across views at Volt's 1 cm voxel resolution.
        _, chosen = np.unique(np.floor(full_xyz / 0.01).astype(np.int64), axis=0, return_index=True)
        chosen.sort()
        full_xyz, full_rgb, point_indices = full_xyz[chosen], full_rgb[chosen], point_indices[chosen]
        point_classes = point_classes[chosen]
    
        # Reuse the joint reconstruction and predictions; no second VGGT forward pass.
        point_ids = np.arange(len(full_xyz), dtype=np.int64)
        scan = o3d.geometry.PointCloud()
        scan.points = o3d.utility.Vector3dVector(full_xyz)
        scan.colors = o3d.utility.Vector3dVector(full_rgb)
        depth = output["depth"][0, ..., 0].float().cpu()
        extrinsics, intrinsics = encoding_to_camera(output["pose_enc"].float(), frames.shape[-2:])
        logits = output["mask_logits"][0].permute(1, 0, 2, 3).float().cpu()
        
        payload = {
            "video_id": "rgb", "frame_ids": list(frame_ids), "class_labels": ["background", *labels],
            "coarse_logits": torch.cat((torch.zeros_like(logits[:, :1]), logits), dim=1).half(),
            "reference_depth": depth, 
            "reference_depth_mask": depth_mask,
            "reference_camera_to_world": camera_to_world(extrinsics[0]),
            "reference_intrinsics": intrinsics[0].float().cpu(),
        }
        proposal_count = append_scene_evidence_only(payload, evidence)

        pose_diagnostics = {
            "selection_mode": "uniform_rgb" if args.max_samples > 0 else "all_rgb",
            "selected_frames": len(frame_ids), "selected_windows": 1}
        del output, payload, logits, extrinsics, intrinsics
    else:
        scan = o3d.io.read_point_cloud(str(args.point_cloud))
        full_xyz, full_rgb = np.asarray(scan.points), np.asarray(scan.colors)
        point_ids = np.arange(len(full_xyz), dtype=np.int64)
        preview = {}
        
        if args.image_directory is None:
            if not scan.has_colors():
                raise ValueError("Point-cloud-only inference requires a colored point cloud")

            camera_count = 120 if args.max_samples == -1 else args.max_samples
            sampled = set(map(str, np.random.default_rng().choice(camera_count, min(12, camera_count),
                                                                replace=False)))
            window_count = (camera_count + args.frames_per_window - 1) // args.frames_per_window
            intrinsics = np.eye(3, dtype=np.float32)
            intrinsics[0, 0] = intrinsics[1, 1] = config.image_resolution / (2 * np.tan(np.deg2rad(75) / 2))
            intrinsics[0, 2] = intrinsics[1, 2] = config.image_resolution / 2

            rendered_predictions = defaultdict(list)
            point_votes = np.zeros((len(full_xyz), len(labels)), dtype=np.uint32)
            coverage_fractions = []
            rendered_views = render_point_cloud_windows(
                full_xyz, full_rgb, intrinsics, (config.image_resolution,) * 2, camera_count,
                frames_per_window=args.frames_per_window, camera_center=args.camera_center,
                camera_radius=args.camera_radius, device=args.device,
            )
            
            for index, (frame_ids, renders, poses) in enumerate(rendered_views):
                images = torch.from_numpy(np.stack([view.rgb for view in renders]))
                images = images.permute(0, 3, 1, 2).float() / 255
                depth = torch.from_numpy(np.stack([view.depth for view in renders])).nan_to_num(nan=0)
                valid = torch.from_numpy(np.stack([view.coverage for view in renders]))
                point_index = np.stack([view.point_index for view in renders])
                poses = torch.from_numpy(np.stack(poses))
                cameras = torch.from_numpy(intrinsics).repeat(len(frame_ids), 1, 1)
                pose_enc = extri_intri_to_pose_encoding(
                    torch.linalg.inv(poses)[None, :, :3], cameras[None], images.shape[-2:])

                with torch.inference_mode():
                    output = model(images[None].to(args.device), run_camera=False,
                                   run_depth=False, use_amp=use_amp)
                    logits = output["mask_logits"].float().cpu().masked_fill(~valid[None, None], -20)
                    class_map = decode_affordance_masks(logits, args.min_mask_pixels)["class_map"][0].byte()

                foreground_logits = logits[0].permute(1, 0, 2, 3)
                payload = {
                    "video_id": "rendered", "frame_ids": frame_ids, "class_labels": ["background", *labels],
                    "coarse_logits": torch.cat((torch.zeros_like(foreground_logits[:, :1]),
                                                foreground_logits), dim=1).half(),
                    "reference_depth": depth, "reference_depth_mask": valid,
                    "reference_camera_to_world": poses, "reference_intrinsics": cameras,
                }
                proposal_count = append_scene_evidence_only(payload, evidence, sample_index=index)

                classes = class_map.numpy()
                foreground = (point_index >= 0) & (classes > 0)
                np.add.at(point_votes, (point_index[foreground], classes[foreground] - 1), 1)
                for local, frame_id in enumerate(frame_ids):
                    if frame_id in sampled:
                        preview[frame_id] = (images[local].permute(1, 2, 0).numpy().copy(),
                                             classes[local].copy())
                coverage_fractions.extend(valid.float().mean((1, 2)).tolist())
                for key, value in {
                    "mask_logits": logits[0].half(), "class_map": class_map, "depth": depth.half(),
                    "depth_conf": valid.half(), "pose_enc": pose_enc[0], "camera_to_world": poses,
                    "intrinsics": cameras, "point_index": torch.from_numpy(point_index),
                }.items():
                    rendered_predictions[key].append(value)
                del output, payload, images, renders
                print(f"Rendered window {index + 1}/{window_count}: {len(frame_ids)} views")
            prediction = {key: torch.cat(values, dim=1 if key == "mask_logits" else 0)
                          for key, values in rendered_predictions.items()}
            prediction["mask_logits"] = prediction["mask_logits"].unsqueeze(0)
            prediction["depth"] = prediction["depth"][None, ..., None]
            prediction["depth_conf"] = prediction["depth_conf"].unsqueeze(0)
            prediction["pose_enc"] = prediction["pose_enc"].unsqueeze(0)
            prediction.update(labels=labels, frame_ids=[str(i) for i in range(camera_count)],
                              image_source=None, point_cloud=str(args.point_cloud),
                              geometry_source="rendered_scan")
            point_classes = (point_votes.argmax(1) + 1).astype(np.uint8)
            point_classes[point_votes.max(1) == 0] = 0
            del rendered_predictions, point_votes, logits, foreground_logits
            
            point_ids = np.arange(len(full_xyz), dtype=np.int64)
            chosen = point_ids[np.linspace(0, len(point_ids) - 1,
                                         min(len(point_ids), args.visualization_points), dtype=np.int64)]
            pose_diagnostics = {"selection_mode": "central_camera_ring", "selected_frames": camera_count,
                                "selected_windows": window_count, "frames_per_window": args.frames_per_window,
                                "coverage_fractions": coverage_fractions,
                                "camera_stations": np.unique(prediction["camera_to_world"][:, :3, 3], axis=0),
                                "coordinate_system": "metric_z_up"}
        else:
            source = args.image_directory
            if source.suffix == ".lmdb":
                source = source.parent
            if (source / "hires_wide.lmdb").is_dir():
                videos, visit_directory = [source], source.parent
            else:
                videos = sorted(path.parent for path in source.glob("*/hires_wide.lmdb"))
                visit_directory = source
        
            visit_id = visit_directory.name
            crop_mask_path = args.point_cloud.with_name(f"{visit_id}_crop_mask.npy")
            if crop_mask_path.exists():
                point_ids = np.flatnonzero(np.load(crop_mask_path))
                full_xyz, full_rgb = full_xyz[point_ids], full_rgb[point_ids]
            parser = DataParser(visit_directory.parent, "val")
            available = []
            for video in videos:
                records, _ = build_frame_records(parser, visit_id, video.name, max_candidate_frames=0)
                if len(records) >= args.frames_per_window:
                    available.append((video.name, records))
            if not available:
                raise RuntimeError(f"No synchronized twelve-view RGB-D video for {visit_id}")
    
            windows, pose_diagnostics = select_pose_diverse_cover_windows(
                parser, available, full_xyz, args.frames_per_window, args.pose_cover_target_fraction,
                max_frames=12 * sum(len(rows) // 12 for _, rows in available),
            )
            frame_keys = list(dict.fromkeys((window["video_id"], str(row["frame_id"]))
                                            for window in windows for row in window["rows"]))
            sampled = {frame_keys[index] for index in np.random.default_rng().choice(
                len(frame_keys), min(12, len(frame_keys)), replace=False)}
            for index, window in enumerate(windows):
                sample = test_sample(parser, visit_id, window["video_id"], window["rows"], 512)
                images = sample["images"].unsqueeze(0).to(args.device)
                with torch.inference_mode():
                    output = model(images, run_camera=True, run_depth=True, use_amp=use_amp)
                payload = prediction_payload(sample, output, labels)
                payload.update(reference_depth=sample["reference_depth"].half(),
                               reference_depth_mask=sample["reference_depth_mask"],
                               affordance_class_map=decode_affordance_masks(
                                   output["mask_logits"], args.min_mask_pixels)["class_map"][0].byte().cpu())
                for local, frame_id in enumerate(payload["frame_ids"]):
                    key = (window["video_id"], str(frame_id))
                    if key in sampled and key not in preview:
                        preview[key] = (sample["images"][local].permute(1, 2, 0).numpy().copy(),
                                        payload["affordance_class_map"][local].numpy().copy())
                del output, images, sample
                # Candidate generation always uses v3 soft proposals, independent of visualization.
                proposal_count = append_scene_evidence_only(payload, evidence, sample_index=index)
                del payload
        figure = save_mask_grid(
            np.stack([image for image, _ in preview.values()]),
            np.arange(1, len(labels) + 1)[:, None, None, None]
            == np.stack([classes for _, classes in preview.values()]),
            labels, path=args.test_output_dir / "sample.png",
        )
        plt.close(figure)
        del preview, sampled

    # Volt reads the same cloud and point IDs used to construct candidates.
    spatial = build_faro_spatial_index(full_xyz)
    del model
    
    if str(args.device).startswith("cuda"):
        torch.cuda.empty_cache()
    cropped = scan.select_by_index(point_ids.tolist())
    if not cropped.has_normals():
        cropped.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
    instances, crop_diagnostics, candidates = scene_global_refined_instances(
        evidence, full_xyz, full_rgb, point_ids, labels, spatial, np.asarray(cropped.normals, np.float32),
        volt_root=args.volt_root, volt_checkpoint=args.volt_crop_checkpoint,
        device=args.device, volt_tta=args.volt_narrow_tta,
    )
    instances = [row for row in instances if len(row["vertex_indices"]) >= args.min_points]
    instances = rerank_volt_narrow_instances(instances, candidates, point_ids, 0.05)
        
    mask_ids = (np.concatenate([row["vertex_indices"] for row in instances])
                if instances else np.empty(0, np.int64))
    sample_ids = np.unique(np.r_[
        point_ids[np.linspace(0, len(point_ids) - 1,
                             min(len(point_ids), args.visualization_points), dtype=np.int64)],
        mask_ids,
    ])
    scene = {
        "format": "vggt_affordance_scene",
        "geometry_source": geometry_source,
        "checkpoint": str(args.checkpoint), 
        "labels": labels, 
        "instances": instances,
        "postprocessing": {"selection_mode": "v3", "refiner_backend": "volt_narrow",
                           "pose_cover": pose_diagnostics, "crop_refinement": crop_diagnostics,
                           "volt_narrow_rerank_weight": 0.05},
        "semantic_class_vertex_indices": {
            label: np.unique(np.concatenate([
                row["vertex_indices"] for row in instances if row["label"] == label]))
            if any(row["label"] == label for row in instances) else np.empty(0, dtype=np.int64)
            for label in labels
        },
        "scene_xyz": np.asarray(scan.points)[sample_ids].astype(np.float32),
        "scene_rgb": (np.asarray(scan.colors)[sample_ids] * 255).clip(0, 255).astype(np.uint8),
        "scene_point_ids": sample_ids, "num_points": len(scan.points),
        "visualization_points": args.visualization_points,
        "transfer_distance_m": args.transfer_distance,
        "alignment_inputs": alignment_inputs,
    }
    if prediction is not None:
        scene["prediction"] = prediction
        scene["reconstruction_class_ids"] = point_classes[sample_ids]
    torch.save(scene, args.test_output_dir / "scene.pt")
    if args.submission:
        from vggt_omega.evaluation.scenefun3d_submission import write_task1_visit

        write_task1_visit(args.test_output_dir / "submission", visit_id, instances, len(scan.points))
    if args.html_report:
        write_scene_dagger_report(args.test_output_dir / "scene.pt")
    print(f"Saved {len(instances)} Dagger instances: {args.test_output_dir / 'scene.pt'}")


if __name__ == "__main__":
    main()
