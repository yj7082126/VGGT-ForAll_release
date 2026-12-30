"""One-sample SceneFun3D lifting and affordance evaluation."""

import numpy as np
import torch

from vggt_omega.utils.losses_and_metrics import (
    compute_affordance_map,
    compute_semantic_affordance_map,
    semantic_affordance_mask_records,
)
from vggt_omega.utils.save_fn import prediction_to_point_cloud

from .instance_ap import connected_components, evaluate_instances, make_ground_truth_instances, make_predicted_instances
from .proposal_association import (
    association_config,
    association_diagnostics,
    associate_proposals,
    enrich_lifted_proposals,
    extract_frame_proposals,
    make_track_instances,
    make_track_union_predictions,
    score_proposal_edges,
)
from .voxel_fusion import voxelize_sample, voxelize_sample_with_view_support


def _apply_component_view_support(coordinates, scores, predictions, frame_support, labels, connectivity, min_views,
                                  component_radius=1):
    """Retain complete components and rerank their confidence using source-view support."""
    retained = predictions.copy()
    instance_scores = scores.copy()
    component_view_counts, component_scales, per_class = [], [], {}
    for class_index, label in enumerate(labels):
        selected = np.flatnonzero(predictions[:, class_index])
        components = connected_components(coordinates[selected], connectivity, component_radius)
        downweighted_components = 0
        for local_indices in components:
            indices = selected[local_indices]
            view_count = int(frame_support[indices, class_index].any(0).sum())
            confidence_scale = min(view_count / min_views, 1.0)
            component_view_counts.append(view_count)
            component_scales.append(confidence_scale)
            instance_scores[indices, class_index] *= confidence_scale
            downweighted_components += confidence_scale < 1
        per_class[label] = {
            "before": int(len(selected)), "after": int(retained[:, class_index].sum()),
            "removed": int(len(selected) - retained[:, class_index].sum()),
            "components_before": int(len(components)), "components_after": int(len(components)),
            "components_removed": 0,
            "components_downweighted": int(downweighted_components),
        }
    values, counts = np.unique(component_view_counts, return_counts=True)
    scales, scale_counts = np.unique(component_scales, return_counts=True)
    diagnostics = {
        "scope": "component", "mode": "rerank", "min_positive_views": int(min_views),
        "foreground_voxels_before": int(predictions.any(1).sum()),
        "foreground_voxels_after": int(retained.any(1).sum()),
        "positive_class_voxels_before": int(predictions.sum()),
        "positive_class_voxels_after": int(retained.sum()),
        "positive_class_voxels_removed": int((predictions & ~retained).sum()),
        "components_before": int(len(component_view_counts)), "components_after": int(len(component_view_counts)),
        "components_removed": 0,
        "components_downweighted": int(sum(count for scale, count in zip(scales, scale_counts) if scale < 1)),
        "component_view_histogram": {str(int(value)): int(count) for value, count in zip(values, counts)},
        "component_confidence_scale_histogram": {f"{float(scale):g}": int(count) for scale, count in zip(scales, scale_counts)},
        "per_class": per_class,
    }
    return retained, instance_scores, diagnostics


def _evaluate_voxels(sample_id, coordinates, scores, predictions, targets, metadata, labels,
                     component_connectivity, min_component_voxels, confidence_quantile, semantic_confidence_quantile,
                     ap_integration, extra=None, instance_scores=None, predicted_instances_override=None,
                     component_radius=1):
    num_classes = len(labels)
    semantic_targets = np.zeros((len(coordinates), num_classes), dtype=bool)
    for instance_index, entry in enumerate(metadata):
        semantic_targets[:, labels.index(entry["label"])] |= targets[:, instance_index]
    point_ranking = compute_affordance_map(semantic_targets, scores, labels, class_agnostic_reduce="max")
    semantic_record = semantic_affordance_mask_records(
        semantic_targets, scores, labels, predictions, confidence_quantile=semantic_confidence_quantile)
    semantic_metrics = compute_semantic_affordance_map([semantic_record], labels, ap_integration=ap_integration)
    gt_instances, dropped = make_ground_truth_instances(sample_id, coordinates, targets, metadata)
    predicted_instances = (predicted_instances_override if predicted_instances_override is not None else
        make_predicted_instances(sample_id, coordinates, scores if instance_scores is None else instance_scores,
                                 predictions, labels, component_connectivity, min_component_voxels,
                                 confidence_quantile, component_radius))
    instance_metrics = evaluate_instances(predicted_instances, gt_instances, labels, ap_integration)
    return {
        "coordinates": coordinates, "scores": scores, "predictions": predictions, "targets": targets,
        "semantic_targets": semantic_targets, "semantic_record": semantic_record,
        "semantic_metrics": semantic_metrics, "point_ranking": point_ranking,
        "ground_truth_instances": gt_instances, "predicted_instances": predicted_instances,
        "dropped_instances": dropped, "instance_metrics": instance_metrics, **(extra or {}),
    }


def evaluate_scenefun3d_sample(output, prediction_scores, predicted_masks, individual_masks, metadata, labels,
                               sample_id, confidence_percentile=30, voxel_size=0.02,
                               component_connectivity=26, min_component_voxels=1,
                               confidence_quantile=1.0, ap_integration="mask3d", component_radius=1,
                               foreground_confidence_percentile=None):
    """Lift and score one independent multiview sample using the v2 protocol."""
    target_tensor = torch.as_tensor(individual_masks, device=prediction_scores.device, dtype=prediction_scores.dtype)
    point_values = torch.cat((prediction_scores[0], predicted_masks[0].to(prediction_scores), target_tensor), dim=0)
    xyz, rgb, point_values = prediction_to_point_cloud(
        output, pixel_values=point_values, confidence_percentile=confidence_percentile,
        foreground_mask=predicted_masks[0].any(0), foreground_confidence_percentile=foreground_confidence_percentile)

    num_classes = len(labels)
    point_scores = point_values[:, :num_classes]
    point_predictions = point_values[:, num_classes:2 * num_classes] > 0.5
    point_targets = point_values[:, 2 * num_classes:] > 0.5
    coordinates, scores, predictions, targets = voxelize_sample(
        xyz, point_scores, point_predictions, point_targets, voxel_size)

    return _evaluate_voxels(
        sample_id, coordinates, scores, predictions, targets, metadata, labels,
        component_connectivity, min_component_voxels, confidence_quantile,
        None, ap_integration, {
        "reconstruction_xyz": xyz, "reconstruction_rgb": rgb,
        "point_scores": point_scores, "point_predictions": point_predictions, "point_targets": point_targets,
    }, component_radius=component_radius)


def evaluate_scenefun3d_support_sample(
    output, prediction_scores, predicted_masks, individual_masks, metadata, labels, sample_id,
    confidence_percentile=30, voxel_size=0.02, min_positive_views=2,
    component_connectivity=26, min_component_voxels=1,
    confidence_quantile=1.0, ap_integration="mask3d", component_radius=1,
    foreground_confidence_percentile=None,
):
    """Confidence-rerank complete legacy-OR components using distinct positive source views."""
    target_tensor = torch.as_tensor(individual_masks, device=prediction_scores.device, dtype=prediction_scores.dtype)
    num_frames, height, width = predicted_masks.shape[-3:]
    frame_indices = torch.arange(num_frames, device=prediction_scores.device, dtype=prediction_scores.dtype)
    frame_indices = frame_indices[:, None, None].expand(num_frames, height, width)[None]
    point_values = torch.cat((prediction_scores[0], predicted_masks[0].to(prediction_scores),
                              target_tensor, frame_indices), dim=0)
    xyz, rgb, point_values = prediction_to_point_cloud(
        output, pixel_values=point_values, confidence_percentile=confidence_percentile,
        foreground_mask=predicted_masks[0].any(0), foreground_confidence_percentile=foreground_confidence_percentile)

    num_classes = len(labels)
    point_scores = point_values[:, :num_classes]
    point_predictions = point_values[:, num_classes:2 * num_classes] > 0.5
    point_targets = point_values[:, 2 * num_classes:-1] > 0.5
    frame_indices = point_values[:, -1].astype(np.int64)
    coordinates, scores, predictions, targets, frame_support = voxelize_sample_with_view_support(
        xyz, point_scores, point_predictions, point_targets, frame_indices, voxel_size)

    predictions, instance_scores, diagnostics = _apply_component_view_support(
        coordinates, scores, predictions, frame_support, labels, component_connectivity, min_positive_views,
        component_radius)

    return _evaluate_voxels(
        sample_id, coordinates, scores, predictions, targets, metadata, labels,
        component_connectivity, min_component_voxels, confidence_quantile,
        None, ap_integration, {
        "fusion_mode": "support_or", "reconstruction_xyz": xyz, "reconstruction_rgb": rgb,
        "point_scores": point_scores, "point_predictions": point_predictions, "point_targets": point_targets,
        "support_diagnostics": diagnostics,
    }, instance_scores=instance_scores, component_radius=component_radius)


def evaluate_scenefun3d_association_sample(
    output, prediction_scores, predicted_masks, individual_masks, metadata, labels, sample_id,
    confidence_percentile=30, voxel_size=0.02, component_connectivity=26, min_component_voxels=1,
    confidence_quantile=1.0, ap_integration="mask3d", config=None, component_radius=1, track_scorer=None,
    foreground_confidence_percentile=None,
):
    """Preserve framewise proposals, associate them across views, and treat tracks as instances."""
    config = association_config(config)
    all_proposals, proposal_id_map = extract_frame_proposals(
        predicted_masks, prediction_scores, labels, confidence_quantile)
    target_tensor = torch.as_tensor(individual_masks, device=prediction_scores.device, dtype=torch.float32)
    num_classes = len(labels)
    _, num_frames, height, width = predicted_masks.shape[-4:]
    y, x = torch.meshgrid(torch.arange(height, device=prediction_scores.device, dtype=torch.float32),
                          torch.arange(width, device=prediction_scores.device, dtype=torch.float32), indexing="ij")
    x = x[None].expand(num_frames, -1, -1); y = y[None].expand(num_frames, -1, -1)
    frame_index = torch.arange(num_frames, device=prediction_scores.device, dtype=torch.float32)
    frame_index = frame_index[:, None, None].expand(-1, height, width)
    depth = output["depth"][0]
    depth_confidence = output["depth_conf"][0]
    if depth.ndim == 4: depth = depth[..., 0]
    if depth_confidence.ndim == 4: depth_confidence = depth_confidence[..., 0]
    proposal_map = torch.as_tensor(proposal_id_map + 1, device=prediction_scores.device, dtype=torch.float32)
    auxiliary = torch.stack((proposal_map, x, y, depth.float(), depth_confidence.float(), frame_index))
    point_values = torch.cat((prediction_scores[0].float(), predicted_masks[0].float(), target_tensor, auxiliary), dim=0)
    xyz, rgb, point_values = prediction_to_point_cloud(
        output, pixel_values=point_values, confidence_percentile=confidence_percentile,
        foreground_mask=predicted_masks[0].any(0), foreground_confidence_percentile=foreground_confidence_percentile)

    target_end = 2 * num_classes + len(metadata)
    point_scores = point_values[:, :num_classes]
    point_predictions = point_values[:, num_classes:2 * num_classes] > 0.5
    point_targets = point_values[:, 2 * num_classes:target_end] > 0.5
    point_proposal_ids = np.rint(point_values[:, target_end]).astype(np.int64) - 1
    point_uv = point_values[:, target_end + 1:target_end + 3]
    point_depth = point_values[:, target_end + 3]
    point_depth_confidence = point_values[:, target_end + 4]
    point_frame_indices = np.rint(point_values[:, target_end + 5]).astype(np.int64)
    coordinates, scores, predictions, targets = voxelize_sample(
        xyz, point_scores, point_predictions, point_targets, voxel_size)

    proposals, dropped = enrich_lifted_proposals(
        all_proposals, point_proposal_ids, xyz, rgb, point_uv, point_depth, point_depth_confidence,
        voxel_size, config["max_points_per_proposal"])
    edges = score_proposal_edges(proposals, proposal_id_map, output, voxel_size, config)
    tracks, seed_edges, accepted_edges = associate_proposals(proposals, edges, config)
    unscored_tracks = tracks
    track_scoring = None
    if track_scorer is not None:
        tracks, track_scoring = track_scorer.score_tracks(
            tracks, proposals, edges, accepted_edges, labels, voxel_size)
    track_instances = make_track_instances(sample_id, tracks, min_component_voxels)
    diagnostics = association_diagnostics(
        all_proposals, proposals, edges, seed_edges, accepted_edges, unscored_tracks, dropped, labels)

    result = _evaluate_voxels(
        sample_id, coordinates, scores, predictions, targets, metadata, labels,
        component_connectivity, min_component_voxels, confidence_quantile,
        None, ap_integration, {
            "fusion_mode": "proposal_association", "reconstruction_xyz": xyz, "reconstruction_rgb": rgb,
            "point_scores": point_scores, "point_predictions": point_predictions, "point_targets": point_targets,
            "point_proposal_ids": point_proposal_ids, "point_depth_confidence": point_depth_confidence,
            "point_frame_indices": point_frame_indices, "point_uv": point_uv,
            "association_diagnostics": diagnostics,
            "track_scoring_diagnostics": track_scoring,
            "association_graph": {"all_proposals": all_proposals, "proposals": proposals,
                                  "proposal_id_map": proposal_id_map, "edges": edges,
                                  "seed_edges": seed_edges, "accepted_edges": accepted_edges,
                                  "tracks": tracks, "unscored_tracks": unscored_tracks, "config": config},
        }, predicted_instances_override=track_instances, component_radius=component_radius)
    all_semantic_tracks = [track for track in unscored_tracks if len(track["voxels"]) >= min_component_voxels]
    selected_semantic_tracks = [track for track in tracks if len(track["voxels"]) >= min_component_voxels]
    all_track_union, all_missing = make_track_union_predictions(coordinates, all_semantic_tracks, num_classes)
    selected_track_union, selected_missing = make_track_union_predictions(coordinates, selected_semantic_tracks, num_classes)
    all_record = semantic_affordance_mask_records(result["semantic_targets"], scores, labels, all_track_union)
    selected_record = semantic_affordance_mask_records(result["semantic_targets"], scores, labels, selected_track_union)
    removed = all_track_union & ~selected_track_union
    removed_target = removed & result["semantic_targets"]
    result.update({
        "all_track_union_semantic_record": all_record,
        "all_track_union_semantic_metrics": compute_semantic_affordance_map([all_record], labels, ap_integration),
        "selected_track_union_semantic_record": selected_record,
        "selected_track_union_semantic_metrics": compute_semantic_affordance_map([selected_record], labels, ap_integration),
        "track_union_diagnostics": {
            "base_positive_class_voxels": int(predictions.sum()),
            "all_track_positive_class_voxels": int(all_track_union.sum()),
            "selected_track_positive_class_voxels": int(selected_track_union.sum()),
            "base_support_missing_from_all_tracks": int((predictions & ~all_track_union).sum()),
            "all_track_support_absent_from_base": int((all_track_union & ~predictions).sum()),
            "positive_class_voxels_removed_by_selection": int(removed.sum()),
            "removed_target_positive_class_voxels": int(removed_target.sum()),
            "removed_false_positive_class_voxels": int((removed & ~result["semantic_targets"]).sum()),
            "all_track_voxels_missing_from_grid": int(all_missing),
            "selected_track_voxels_missing_from_grid": int(selected_missing),
        },
    })
    return result



__all__ = [
    "evaluate_scenefun3d_association_sample", "evaluate_scenefun3d_sample", "evaluate_scenefun3d_support_sample",
]
