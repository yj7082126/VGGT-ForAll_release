"""Score complete SceneFun3D visit exports on original Faro vertex IDs."""

import json
from pathlib import Path
import gzip

import numpy as np
import torch

from vggt_omega.datasets.scenefun3d.parser import DataParser
from vggt_omega.evaluation.instance_ap import accumulate_instances, instance_iou, make_instance_accumulator, match_instances, summarize_instance_accumulator
from vggt_omega.utils.affordance_mask import decode_affordance_masks

def direct_lift_class_masks(payload, spatial, faro_ids, labels, min_mask_pixels, radius_m=0.03):
    """Place decoded class pixels on nearest cropped Faro vertices using registered RGB-D."""
    from vggt_omega.evaluation.visit_window_inference import window_output

    masks = decode_affordance_masks(window_output(payload)["mask_logits"], min_mask_pixels)["affordance_masks"][0].numpy()
    depth = payload["reference_depth"].numpy(); valid_depth = payload["reference_depth_mask"].numpy()
    cameras = payload["reference_camera_to_world"].numpy(); intrinsics = payload["reference_intrinsics"].numpy()
    tree, tree_ids = spatial
    lifted = {label: [] for label in labels}
    for class_index, label in enumerate(labels):
        for frame_index in range(len(depth)):
            valid = masks[class_index, frame_index] & valid_depth[frame_index] & np.isfinite(depth[frame_index]) & (depth[frame_index] > 0)
            y, x = np.nonzero(valid)
            if not len(x): continue
            z = depth[frame_index, y, x]
            camera_xyz = np.stack(((x - intrinsics[frame_index, 0, 2]) / intrinsics[frame_index, 0, 0] * z,
                                   (y - intrinsics[frame_index, 1, 2]) / intrinsics[frame_index, 1, 1] * z, z), axis=1)
            world_xyz = camera_xyz @ cameras[frame_index, :3, :3].T + cameras[frame_index, :3, 3]
            distance, index = tree.query(world_xyz, distance_upper_bound=radius_m, workers=-1)
            lifted[label].append(faro_ids[tree_ids[index[np.isfinite(distance)]]])
    return {label: np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64) for label, parts in lifted.items()}


def match_visit_visualization_instances(instances, targets, excluded, visit_id, threshold=0.5):
    """Return visualization TP/FP/FN labels after removing excluded points; fully excluded masks are omitted."""
    predictions = [{"index": index, "sample_id": str(visit_id), "label": row["label"],
                    "confidence": float(row["confidence"]),
                    "voxels": frozenset(set(np.asarray(row["vertex_indices"], dtype=np.int64).tolist()) - excluded)}
                   for index, row in enumerate(instances)]
    matched, decisions = set(), []
    for prediction in sorted((row for row in predictions if row["voxels"]), key=lambda row: row["confidence"], reverse=True):
        choices = [(index, instance_iou(prediction, target)) for index, target in enumerate(targets)
                   if index not in matched and target["label"] == prediction["label"]]
        best_index, best_iou = max(choices, key=lambda row: row[1]) if choices else (None, 0.0)
        positive = best_index is not None and best_iou > threshold
        if positive: matched.add(best_index)
        decisions.append({"status": "TP" if positive else "FP", "prediction_index": prediction["index"],
                          "annot_id": targets[best_index]["annot_id"] if positive else None, "iou": best_iou})
    decisions.extend({"status": "FN", "prediction_index": None, "annot_id": target["annot_id"], "iou": 0.0}
                     for index, target in enumerate(targets) if index not in matched)
    return decisions


def match_processed_crop_boxes(candidates, targets, minimum_gt_coverage=0.5):
    """Match candidate crops to same-class GT by contained GT vertices, one-to-one in confidence order."""
    target_sets = [target["voxels"] for target in targets]
    coverage = []
    for candidate in candidates:
        crop = set(np.asarray(candidate["crop_vertex_indices"], dtype=np.int64).tolist())
        coverage.append([len(crop & target_set) / len(target_set) if candidate["label"] == target["label"] else 0.0
                         for target, target_set in zip(targets, target_sets)])
    matched, decisions = set(), [None] * len(candidates)
    for index in sorted(range(len(candidates)), key=lambda i: -float(candidates[i]["confidence"])):
        best_any = max(coverage[index], default=0.0)
        available = [(target_index, fraction) for target_index, fraction in enumerate(coverage[index]) if target_index not in matched]
        best_index, best_fraction = max(available, key=lambda row: row[1]) if available else (None, 0.0)
        positive = best_index is not None and best_fraction >= minimum_gt_coverage
        if positive: matched.add(best_index)
        decisions[index] = {"status": "TP" if positive else "FP", "contains_gt": best_any >= minimum_gt_coverage,
                            "best_gt_coverage": best_any,
                            "covered_annot_ids": [targets[target_index]["annot_id"] for target_index, fraction in enumerate(coverage[index])
                                                  if fraction >= minimum_gt_coverage],
                            "annot_id": targets[best_index]["annot_id"] if positive else None}
    missed = [target["annot_id"] for index, target in enumerate(targets) if index not in matched]
    return decisions, missed


def build_visit_visualization_stages(scene_path, data_root):
    """Read saved v3 crop identities and lift source-window masks without rerunning a model."""
    from vggt_omega.datasets.scenefun3d.parser import DataParser
    from vggt_omega.evaluation.scene_candidates import build_faro_spatial_index

    scene_path = Path(scene_path)
    scene = torch.load(scene_path, map_location="cpu", weights_only=False)
    parser = DataParser(data_root, scene["split"])
    visit_id, labels = scene["visit_id"], scene["labels"]
    xyz = np.asarray(parser.get_laser_scan(visit_id).points)
    faro_ids = np.asarray(parser.get_crop_mask(visit_id, return_indices=True), dtype=np.int64)
    spatial = build_faro_spatial_index(xyz[faro_ids])
            
    candidate_path = scene_path.parents[2] / "candidates" / f"{visit_id}.pt.gz"
    with gzip.open(candidate_path, "rb") as stream:
        shard = torch.load(stream, map_location="cpu", weights_only=False)
    assert np.array_equal(faro_ids, shard["faro_vertex_indices"])
    candidates = []
    for row in shard["candidates"]:
        coarse = np.asarray(row["faro_array_indices"], dtype=np.int64)[np.asarray(row["coarse_membership"], bool)]
        crop_ids = np.asarray(row["full_crop_array_indices"], dtype=np.int64)
        candidates.append({
            "track_id": int(row["track_id"]), "label": row["label"], "confidence": row["confidence"],
            "vertex_indices": faro_ids[coarse], "crop_vertex_indices": faro_ids[crop_ids],
            "crop_low": row["crop_low"], "crop_high": row["crop_high"],
            "crop_vertices": len(crop_ids), "source": row["source"],
        })
    return {"visit_id": visit_id, "split": scene["split"], "processed_instances": candidates}


def native_visit_targets(parser, visit_id, labels):
    annotations = parser.get_annotations(visit_id, group_excluded_points=False)
    excluded = set().union(*(set(row["indices"]) for row in annotations if row["label"] == "exclude"))
    targets = [{"sample_id": str(visit_id), "annot_id": str(row["annot_id"]), "label": row["label"],
                "voxels": frozenset(set(row["indices"]) - excluded)}
               for row in annotations if row["label"] in labels]
    return [row for row in targets if row["voxels"]], excluded

def score_visit_scene(scene_path, parser, instance_key="instances"):
    scene = torch.load(scene_path, map_location="cpu", weights_only=False)
    visit_id, labels = str(scene["visit_id"]), list(scene["labels"])
    targets, excluded = native_visit_targets(parser, visit_id, labels)
    predictions = [{"sample_id": visit_id, "label": row["label"], "confidence": float(row["confidence"]),
                    "voxels": frozenset(set(np.asarray(row["vertex_indices"], dtype=np.int64).tolist()) - excluded)}
                   for row in (scene["instances"] if instance_key == "instances" else scene["ablation_instances"][instance_key])]
    predictions = [row for row in predictions if row["voxels"]]
    accumulator = make_instance_accumulator(labels, "mask3d")
    accumulate_instances(accumulator, predictions, targets, labels)
    summary = summarize_instance_accumulator(accumulator)
    summary["class_macro"] = {key: float(np.nanmean([row[key] for row in summary["per_class_diagnostic"].values()]))
                              for key in ("AP_percent", "AP50_percent", "AP25_percent", "AR_percent", "AR50_percent", "AR25_percent")}
    decisions, matched = match_instances(predictions, targets, 0.5)
    gt_trace = [{"annot_id": target["annot_id"], "label": target["label"], "vertices": len(target["voxels"]),
                 "best_same_class_iou": max((instance_iou(prediction, target) for prediction in predictions
                                             if prediction["label"] == target["label"]), default=0.0),
                 "matched_at_50": index in matched}
                for index, target in enumerate(targets)]
    coverage = scene.get("postprocessing", {}).get("pose_cover", {})
    return {"visit_id": visit_id, "scene_path": str(scene_path), 
            "predictions": len(predictions), "native_gt": len(targets), "excluded_vertices": len(excluded),
            "tp50": len(matched), "fp50": len(decisions) - len(matched), "fn50": len(targets) - len(matched),
            "coverage": coverage, "summary": summary, "gt_trace": gt_trace}


def score_exported_visits(output_dir, data_root, visit_ids=None, output_path=None, instance_key="instances"):
    output_dir = Path(output_dir)
    parser = DataParser(data_root, "val")
    ids = list(visit_ids) if visit_ids is not None else parser.get_visits()
    scenes = [output_dir / "scenes" / str(visit_id) / "scene.pt" for visit_id in ids]
    rows = [score_visit_scene(path, parser, instance_key) for path in scenes]
    labels = list(torch.load(scenes[0], map_location="cpu", weights_only=False)["labels"])
    pooled = make_instance_accumulator(labels, "mask3d")
    for path in scenes:
        scene = torch.load(path, map_location="cpu", weights_only=False)
        targets, excluded = native_visit_targets(parser, str(scene["visit_id"]), labels)
        predictions = [{"sample_id": str(scene["visit_id"]), "label": row["label"], "confidence": float(row["confidence"]),
                        "voxels": frozenset(set(np.asarray(row["vertex_indices"], dtype=np.int64).tolist()) - excluded)}
                       for row in (scene["instances"] if instance_key == "instances" else scene["ablation_instances"][instance_key])]
        accumulate_instances(pooled, [row for row in predictions if row["voxels"]], targets, labels)
    summary = summarize_instance_accumulator(pooled)
    summary["class_macro"] = {key: float(np.nanmean([row[key] for row in summary["per_class_diagnostic"].values()]))
                              for key in ("AP_percent", "AP50_percent", "AP25_percent", "AR_percent", "AR50_percent", "AR25_percent")}
    result = {"protocol": "complete visits; original Faro vertex IDs; native GT; class-macro AP/AR; AR averages strict IoU 0.50:0.05:0.90 without detection cap",
              "instance_key": instance_key, "visits": rows, "pooled": summary}
    if output_path:
        output_path = Path(output_path); output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2))
    return result


def audit_visit_identities(scene_path, data_root, minimum_gt_coverage=0.5):
    """Trace native GT multiplicity through saved scene-global crops and final masks."""

    scene = torch.load(scene_path, map_location="cpu", weights_only=False)
    parser = DataParser(str(data_root), scene["split"])
    targets, excluded = native_visit_targets(parser, str(scene["visit_id"]), scene["labels"])
    stages = build_visit_visualization_stages(scene_path, data_root)
    candidates = stages["processed_instances"]
    decisions, missed = match_processed_crop_boxes(candidates, targets, minimum_gt_coverage)
    final_decisions = match_visit_visualization_instances(scene["instances"], targets, excluded, scene["visit_id"])
    candidate_rows = []
    for index, (candidate, decision) in enumerate(zip(candidates, decisions)):
        crop = set(np.asarray(candidate["crop_vertex_indices"], dtype=np.int64).tolist())
        core = set(np.asarray(candidate["vertex_indices"], dtype=np.int64).tolist())
        covered = [{"annot_id": target["annot_id"], "crop_coverage": len(crop & target["voxels"]) / len(target["voxels"]),
                    "coarse_coverage": len(core & target["voxels"]) / len(target["voxels"]),
                    "coarse_hits": len(core & target["voxels"])}
                   for target in targets if target["label"] == candidate["label"] and
                   len(crop & target["voxels"]) / len(target["voxels"]) >= minimum_gt_coverage]
        candidate_rows.append({"crop_id": index, "track_id": candidate["track_id"],
                               "label": candidate["label"],
                               "confidence": float(candidate["confidence"]), "source_proposals": len(candidate["source"]["source_proposals"]),
                               "source_frames": int(candidate["source"]["frames"]), "crop_vertices": int(candidate["crop_vertices"]),
                               "coarse_vertices": len(core), "covered_gt": covered, "assignment": decision["status"]})
    gt_rows = [{"annot_id": target["annot_id"], "label": target["label"], "vertices": len(target["voxels"]),
                "covering_crops": [row["crop_id"] for row in candidate_rows if any(item["annot_id"] == target["annot_id"] for item in row["covered_gt"])],
                "supported_crops": [row["crop_id"] for row in candidate_rows if any(item["annot_id"] == target["annot_id"]
                                    and item["coarse_hits"] >= 3 and item["coarse_coverage"] >= 0.01 for item in row["covered_gt"])],
                "matched_final": any(row["status"] == "TP" and row["annot_id"] == target["annot_id"] for row in final_decisions)}
               for target in targets]
    return {"visit_id": str(scene["visit_id"]), "scene_path": str(scene_path), "summary": {
                "gt": len(gt_rows), "crops": len(candidate_rows), "crop_tp": sum(row["assignment"] == "TP" for row in candidate_rows),
                "crop_fp": sum(row["assignment"] == "FP" for row in candidate_rows), "crop_fn": len(missed),
                "gt_in_any_crop": sum(bool(row["covering_crops"]) for row in gt_rows),
                "gt_with_duplicate_crops": sum(len(row["covering_crops"]) > 1 for row in gt_rows),
                "gt_with_coarse_support": sum(bool(row["supported_crops"]) for row in gt_rows),
                "gt_with_duplicate_supported_crops": sum(len(row["supported_crops"]) > 1 for row in gt_rows),
                "crops_covering_multiple_gt": sum(len(row["covered_gt"]) > 1 for row in candidate_rows),
                "crops_supporting_multiple_gt": sum(sum(item["coarse_hits"] >= 3 and item["coarse_coverage"] >= 0.01
                                                   for item in row["covered_gt"]) > 1 for row in candidate_rows),
                "final_tp": sum(row["status"] == "TP" for row in final_decisions),
                "final_fp": sum(row["status"] == "FP" for row in final_decisions),
                "final_fn": sum(row["status"] == "FN" for row in final_decisions)},
            "candidates": candidate_rows, "gt": gt_rows}
