"""Training-free association of framewise affordance proposals into 3D instance tracks."""

from collections import defaultdict

import cv2
import numpy as np
from scipy.spatial import cKDTree

from vggt_omega.utils.pose_enc import encoding_to_camera


DEFAULT_ASSOCIATION_CONFIG = {
    "max_points_per_proposal": 512,
    "tolerant_radius_voxels": 2.0,
    "centroid_scale_voxels": 5.0,
    "depth_rel_tol": 0.05,
    "depth_abs_tol": 0.03,
    "min_reprojection_points": 4,
    "overlap_weight": 0.45,
    "reprojection_weight": 0.40,
    "centroid_weight": 0.15,
    "edge_threshold": 0.45,
    "cluster_threshold": 0.35,
    "attachment_margin": 0.08,
}


def association_config(overrides=None):
    config = dict(DEFAULT_ASSOCIATION_CONFIG)
    if overrides: config.update(overrides)
    return config


def association_spatial_scales(config, voxel_size):
    """Resolve metric gates, falling back to the original voxel-relative configuration."""
    radius = config.get("tolerant_radius_m")
    centroid_scale = config.get("centroid_scale_m")
    if radius is None: radius = config["tolerant_radius_voxels"] * voxel_size
    if centroid_scale is None: centroid_scale = config["centroid_scale_voxels"] * voxel_size
    return float(radius), float(centroid_scale)


def _remove_batch(values):
    return values[0] if values.ndim == 5 else values


def extract_frame_proposals(predicted_masks, prediction_scores, labels, confidence_quantile=1.0, min_component_pixels=1):
    """Split final framewise masks into raw 8-connected nodes for cross-view association."""
    masks = _remove_batch(predicted_masks).detach().bool().cpu().numpy()
    scores = _remove_batch(prediction_scores).detach().float().cpu().numpy()
    _, num_frames, height, width = masks.shape
    proposal_id_map = np.full((num_frames, height, width), -1, dtype=np.int32)
    proposals = []
    for class_index, label_name in enumerate(labels):
        for frame_index in range(num_frames):
            count, components = cv2.connectedComponents(masks[class_index, frame_index].astype(np.uint8), connectivity=8)
            for component_index in range(1, count):
                yx = np.argwhere(components == component_index)
                if len(yx) < min_component_pixels: continue
                proposal_id = len(proposals)
                proposal_id_map[frame_index, yx[:, 0], yx[:, 1]] = proposal_id
                values = scores[class_index, frame_index, yx[:, 0], yx[:, 1]]
                proposals.append({
                    "proposal_id": proposal_id, "frame_index": frame_index, "class_index": class_index,
                    "label": label_name, "pixels_yx": yx, "pixel_count": int(len(yx)),
                    "confidence": float(np.quantile(values, confidence_quantile)),
                    "mean_probability": float(values.mean()),
                })
    return proposals, proposal_id_map


def enrich_lifted_proposals(proposals, proposal_ids, xyz, rgb, uv, depth, depth_confidence, voxel_size,
                            max_points_per_proposal=512):
    """Attach the depth-confident lifted support needed for graph construction."""
    lifted, dropped = [], 0
    for proposal in proposals:
        indices = np.flatnonzero(proposal_ids == proposal["proposal_id"])
        if not len(indices):
            dropped += 1
            continue
        sample = indices[np.linspace(0, len(indices) - 1, min(len(indices), max_points_per_proposal), dtype=np.int64)]
        voxels = np.unique(np.floor(xyz[indices] / voxel_size).astype(np.int64), axis=0)
        lifted.append({**proposal, "xyz": xyz[indices], "rgb": rgb[indices], "uv": uv[indices],
                       "depth": depth[indices], "depth_confidence": depth_confidence[indices],
                       "sampled_xyz": xyz[sample], "sampled_uv": uv[sample], "sampled_depth": depth[sample],
                       "voxel_coordinates": voxels, "centroid_xyz": np.median(xyz[indices], axis=0),
                       "mean_depth_confidence": float(depth_confidence[indices].mean())})
    return lifted, dropped


def _harmonic(left, right):
    return 2 * left * right / (left + right) if left + right else 0.0


def _tolerant_overlap(left, right, radius):
    if not len(left) or not len(right): return 0.0
    left_to_right = np.mean(cKDTree(right).query(left, k=1)[0] <= radius)
    right_to_left = np.mean(cKDTree(left).query(right, k=1)[0] <= radius)
    return _harmonic(float(left_to_right), float(right_to_left))


def _project_world(points, extrinsic, intrinsic):
    camera = points @ extrinsic[:, :3].T + extrinsic[:, 3]
    z = camera[:, 2]
    uv = np.stack((camera[:, 0] * intrinsic[0, 0] / np.maximum(z, 1e-8) + intrinsic[0, 2],
                   camera[:, 1] * intrinsic[1, 1] / np.maximum(z, 1e-8) + intrinsic[1, 2]), axis=1)
    return uv, z


def _directional_reprojection(source, target, proposal_id_map, depth_maps, extrinsics, intrinsics, config):
    target_frame = target["frame_index"]
    uv, projected_depth = _project_world(source["sampled_xyz"], extrinsics[target_frame], intrinsics[target_frame])
    height, width = proposal_id_map.shape[-2:]
    x, y = np.rint(uv[:, 0]).astype(np.int64), np.rint(uv[:, 1]).astype(np.int64)
    inside = (projected_depth > 0) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    if int(inside.sum()) < config["min_reprojection_points"]: return np.nan, np.nan, int(inside.sum())
    x, y, projected_depth = x[inside], y[inside], projected_depth[inside]
    target_depth = depth_maps[target_frame, y, x]
    valid_depth = np.isfinite(target_depth) & (target_depth > 0)
    tolerance = np.maximum(config["depth_abs_tol"], config["depth_rel_tol"] * np.maximum(target_depth, projected_depth))
    consistent = valid_depth & (np.abs(target_depth - projected_depth) <= tolerance)
    hits = consistent & (proposal_id_map[target_frame, y, x] == target["proposal_id"])
    return float(hits.mean()), float(consistent.mean()), int(len(x))


def _reciprocal_reprojection(left, right, proposal_id_map, depth_maps, extrinsics, intrinsics, config):
    forward = _directional_reprojection(left, right, proposal_id_map, depth_maps, extrinsics, intrinsics, config)
    reverse = _directional_reprojection(right, left, proposal_id_map, depth_maps, extrinsics, intrinsics, config)
    available = [value for value in (forward[0], reverse[0]) if np.isfinite(value)]
    score = min(available) if len(available) == 2 else available[0] if available else np.nan
    depths = [value for value in (forward[1], reverse[1]) if np.isfinite(value)]
    return score, float(np.mean(depths)) if depths else np.nan, forward[2] + reverse[2]


def score_proposal_edges(proposals, proposal_id_map, output, voxel_size=0.02, config=None, reference_geometry=None):
    """Score every same-class, different-frame proposal pair with measurable geometry cues."""
    config = association_config(config)
    if reference_geometry is None:
        image_size = output["images"].shape[-2:]
        extrinsics, intrinsics = encoding_to_camera(output["pose_enc"].detach().float(), image_size)
        extrinsics = extrinsics[0].cpu().numpy(); intrinsics = intrinsics[0].cpu().numpy()
        depth_maps = output["depth"][0].detach().float().cpu().numpy()
        if depth_maps.ndim == 4: depth_maps = depth_maps[..., 0]
    else:
        depth_maps, camera_to_world, intrinsics = reference_geometry
        extrinsics = np.linalg.inv(camera_to_world)[:, :3]
    radius, centroid_scale = association_spatial_scales(config, voxel_size)
    edges = []
    for left_index, left in enumerate(proposals):
        for right in proposals[left_index + 1:]:
            if left["class_index"] != right["class_index"] or left["frame_index"] == right["frame_index"]: continue
            overlap = _tolerant_overlap(left["sampled_xyz"], right["sampled_xyz"], radius)
            reprojection, depth_agreement, projected_points = _reciprocal_reprojection(
                left, right, proposal_id_map, depth_maps, extrinsics, intrinsics, config)
            centroid_distance = float(np.linalg.norm(left["centroid_xyz"] - right["centroid_xyz"]))
            centroid = float(np.exp(-centroid_distance / max(centroid_scale, 1e-8)))
            terms = [(overlap, config["overlap_weight"]), (centroid, config["centroid_weight"])]
            if np.isfinite(reprojection): terms.append((reprojection, config["reprojection_weight"]))
            score = sum(value * weight for value, weight in terms) / sum(weight for _, weight in terms)
            edges.append({"left": left["proposal_id"], "right": right["proposal_id"],
                          "class_index": left["class_index"], "left_frame": left["frame_index"],
                          "right_frame": right["frame_index"], "score": float(score),
                          "tolerant_overlap": overlap, "reprojection": float(reprojection),
                          "depth_agreement": depth_agreement, "centroid_distance": centroid_distance,
                          "centroid_score": centroid, "projected_points": projected_points})
    return edges


def _reciprocal_frame_pair_edges(edges, threshold):
    groups = defaultdict(list)
    for edge in edges:
        key = (edge["class_index"], edge["left_frame"], edge["right_frame"])
        groups[key].append(edge)
    accepted = []
    for rows in groups.values():
        best_left, best_right = {}, {}
        for edge in rows:
            if edge["score"] > best_left.get(edge["left"], (-np.inf, None))[0]: best_left[edge["left"]] = edge["score"], edge
            if edge["score"] > best_right.get(edge["right"], (-np.inf, None))[0]: best_right[edge["right"]] = edge["score"], edge
        accepted.extend(edge for edge in rows if edge["score"] >= threshold and
                        best_left[edge["left"]][1] is edge and best_right[edge["right"]][1] is edge)
    return accepted


def associate_proposals(proposals, edges, config=None):
    """Build identity tracks with reciprocal edges, frame uniqueness, and cluster consistency."""
    config = association_config(config)
    proposal_by_id = {proposal["proposal_id"]: proposal for proposal in proposals}
    members = {proposal_id: {proposal_id} for proposal_id in proposal_by_id}
    parent = {proposal_id: proposal_id for proposal_id in proposal_by_id}
    edge_lookup = {frozenset((edge["left"], edge["right"])): edge for edge in edges}

    def root(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]; node = parent[node]
        return node

    def compatibility(left_root, right_root):
        scores = [edge_lookup.get(frozenset((left, right)), {"score": 0.0})["score"] for left in members[left_root]
                  for right in members[right_root]]
        return float(np.mean(scores)) if scores else 0.0

    def merge(left_root, right_root):
        parent[right_root] = left_root; members[left_root] |= members.pop(right_root)

    seed_edges = sorted(_reciprocal_frame_pair_edges(edges, config["edge_threshold"]), key=lambda row: row["score"], reverse=True)
    accepted_edges = []
    for edge in seed_edges:
        left_root, right_root = root(edge["left"]), root(edge["right"])
        if left_root == right_root: continue
        if (len(members[left_root]) == 1) != (len(members[right_root]) == 1): continue
        left_frames = {proposal_by_id[node]["frame_index"] for node in members[left_root]}
        right_frames = {proposal_by_id[node]["frame_index"] for node in members[right_root]}
        if left_frames & right_frames or compatibility(left_root, right_root) < config["cluster_threshold"]: continue
        merge(left_root, right_root); accepted_edges.append(edge)

    # Attach remaining singleton nodes only when one established track is clearly preferred.
    singleton_roots = [track_root for track_root, nodes in list(members.items()) if len(nodes) == 1]
    for singleton_root in singleton_roots:
        if singleton_root not in members: continue
        node = next(iter(members[singleton_root])); candidates = []
        for track_root, track_nodes in members.items():
            if track_root == singleton_root or len(track_nodes) == 1: continue
            node_frame = proposal_by_id[node]["frame_index"]
            if node_frame in {proposal_by_id[value]["frame_index"] for value in track_nodes}: continue
            candidates.append((compatibility(singleton_root, track_root), track_root))
        candidates.sort(reverse=True)
        if not candidates or candidates[0][0] < config["edge_threshold"]: continue
        runner_up = candidates[1][0] if len(candidates) > 1 else 0.0
        if candidates[0][0] - runner_up < config["attachment_margin"]: continue
        target_root = candidates[0][1]
        edge = max((edge_lookup[frozenset((node, other))] for other in members[target_root]
                    if frozenset((node, other)) in edge_lookup), key=lambda row: row["score"])
        merge(target_root, singleton_root); accepted_edges.append(edge)

    tracks = []
    for track_index, nodes in enumerate(members.values()):
        rows = [proposal_by_id[node] for node in sorted(nodes)]
        voxels = np.unique(np.concatenate([row["voxel_coordinates"] for row in rows]), axis=0)
        tracks.append({"track_id": track_index,
                       "class_index": rows[0]["class_index"],
                       "label": rows[0]["label"],
                       "proposal_ids": [row["proposal_id"] for row in rows],
                       "frame_indices": [row["frame_index"] for row in rows],
                       "voxels": voxels, "confidence": max(row["confidence"] for row in rows)})
    return tracks, seed_edges, accepted_edges


def make_track_instances(sample_id, tracks, min_voxels=1):
    return [{"sample_id": sample_id,
             "component_id": f"{sample_id}:{track['label']}:track{track['track_id']}",
             "label": track["label"], "confidence": track["confidence"],
             "voxels": frozenset(map(tuple, track["voxels"]))}
            for track in tracks if len(track["voxels"]) >= min_voxels]


def make_track_union_predictions(coordinates, tracks, num_classes):
    """Union accepted instance tracks by class on the evaluator's voxel grid."""
    predictions = np.zeros((len(coordinates), num_classes), dtype=bool)
    coordinate_indices = {tuple(coordinate): index for index, coordinate in enumerate(coordinates)}
    missing_voxels = 0
    for track in tracks:
        indices = np.asarray([coordinate_indices.get(tuple(voxel), -1) for voxel in track["voxels"]], dtype=np.int64)
        missing_voxels += int((indices < 0).sum())
        predictions[indices[indices >= 0], track["class_index"]] = True
    return predictions, missing_voxels


def association_diagnostics(all_proposals, proposals, edges, seed_edges, accepted_edges, tracks, dropped, labels):
    histogram = defaultdict(int)
    for track in tracks: histogram[str(len(track["proposal_ids"]))] += 1
    per_class = {}
    for class_index, label_name in enumerate(labels):
        class_proposals = [row for row in proposals if row["class_index"] == class_index]
        class_tracks = [row for row in tracks if row["class_index"] == class_index]
        per_class[label_name] = {"proposals": len(class_proposals), "tracks": len(class_tracks),
                                 "singleton_tracks": sum(len(row["proposal_ids"]) == 1 for row in class_tracks)}
    return {"proposals_2d": len(all_proposals), "proposals_lifted": len(proposals),
            "proposals_dropped_by_geometry": dropped, "candidate_edges": len(edges),
            "reciprocal_seed_edges": len(seed_edges), "accepted_edges": len(accepted_edges),
            "tracks": len(tracks), "singleton_tracks": sum(len(row["proposal_ids"]) == 1 for row in tracks),
            "multiview_tracks": sum(len(row["proposal_ids"]) > 1 for row in tracks),
            "track_size_histogram": dict(histogram), "per_class": per_class}


__all__ = ["DEFAULT_ASSOCIATION_CONFIG", "association_config", "association_diagnostics", "association_spatial_scales", "associate_proposals",
           "enrich_lifted_proposals", "extract_frame_proposals", "make_track_instances", "make_track_union_predictions",
           "score_proposal_edges"]
