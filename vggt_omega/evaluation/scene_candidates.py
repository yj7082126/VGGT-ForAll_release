"""Associate RGB-D proposals and place native-scan crops for the Volt refiner."""

import numpy as np
from scipy.spatial import cKDTree


def build_faro_spatial_index(xyz):
    xyz = np.asarray(xyz, dtype=np.float32)
    valid_indices = np.flatnonzero(np.isfinite(xyz).all(1))
    return cKDTree(xyz[valid_indices]), valid_indices

def _reference_arrays(depth, depth_mask, camera_to_world, intrinsics):
    values = [np.asarray(value) for value in (depth, depth_mask, camera_to_world, intrinsics)]
    depth, depth_mask, camera_to_world, intrinsics = [value[0] if value.ndim in (4, 5) and value.shape[0] == 1 else value
                                                      for value in values]
    if depth.ndim == 4: depth = depth[..., 0]
    if depth_mask.ndim == 4: depth_mask = depth_mask[..., 0]
    return depth, depth_mask.astype(bool), camera_to_world, intrinsics

def _track_pixel_maps(association_graph):
    proposal_map = np.asarray(association_graph["proposal_id_map"], dtype=np.int64)
    proposals, tracks = association_graph["all_proposals"], association_graph["tracks"]
    proposal_to_track = np.full(len(proposals), -1, dtype=np.int64)
    proposal_confidence = np.zeros(len(proposals), dtype=np.float32)
    for proposal in proposals: proposal_confidence[int(proposal["proposal_id"])] = float(proposal["confidence"])
    for track in tracks:
        proposal_to_track[np.asarray(track["proposal_ids"], dtype=np.int64)] = int(track["track_id"])
    track_map = np.full_like(proposal_map, -1); confidence_map = np.zeros_like(proposal_map, dtype=np.float32)
    foreground = proposal_map >= 0
    track_map[foreground] = proposal_to_track[proposal_map[foreground]]
    confidence_map[foreground] = proposal_confidence[proposal_map[foreground]]
    return track_map, confidence_map

def _unproject_track_seeds(track_map, depth, depth_mask, camera_to_world, intrinsics):
    seeds = {}
    for frame_index in range(len(depth)):
        valid = (track_map[frame_index] >= 0) & depth_mask[frame_index] & np.isfinite(depth[frame_index]) & (depth[frame_index] > 0)
        y, x = np.nonzero(valid)
        if not len(x): continue
        z = depth[frame_index, y, x]
        camera = np.stack(((x - intrinsics[frame_index, 0, 2]) / intrinsics[frame_index, 0, 0] * z,
                           (y - intrinsics[frame_index, 1, 2]) / intrinsics[frame_index, 1, 1] * z, z), axis=1)
        world = camera @ camera_to_world[frame_index, :3, :3].T + camera_to_world[frame_index, :3, 3]
        ids = track_map[frame_index, y, x]
        for track_id in np.unique(ids): seeds.setdefault(int(track_id), []).append(world[ids == track_id])
    return {track_id: np.concatenate(parts).astype(np.float32) for track_id, parts in seeds.items()}

def _vote_track_on_faro(track_id, xyz, track_map, confidence_map, depth, depth_mask, camera_to_world,
                        intrinsics, depth_rel_tol, depth_abs_tol):
    support_weight = np.zeros(len(xyz), dtype=np.float32); visible_weight = np.zeros(len(xyz), dtype=np.float32)
    support_views = np.zeros(len(xyz), dtype=np.uint16); visible_views = np.zeros(len(xyz), dtype=np.uint16)
    height, width = depth.shape[-2:]
    for frame_index in range(len(depth)):
        world_to_camera = np.linalg.inv(camera_to_world[frame_index])
        camera = xyz @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]; z = camera[:, 2]
        u = np.rint(camera[:, 0] * intrinsics[frame_index, 0, 0] / np.maximum(z, 1e-8)
                    + intrinsics[frame_index, 0, 2]).astype(np.int64)
        v = np.rint(camera[:, 1] * intrinsics[frame_index, 1, 1] / np.maximum(z, 1e-8)
                    + intrinsics[frame_index, 1, 2]).astype(np.int64)
        inside = np.isfinite(camera).all(1) & (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        indices = np.flatnonzero(inside)
        if not len(indices): continue
        observed = depth[frame_index, v[indices], u[indices]]
        tolerance = np.maximum(depth_abs_tol, depth_rel_tol * np.maximum(observed, z[indices]))
        residual = np.abs(observed - z[indices])
        visible = depth_mask[frame_index, v[indices], u[indices]] & np.isfinite(observed) & (observed > 0) & (residual <= tolerance)
        indices = indices[visible]
        if not len(indices): continue
        weight = np.exp(-0.5 * (residual[visible] / np.maximum(tolerance[visible], 1e-6)) ** 2).astype(np.float32)
        visible_weight[indices] += weight; visible_views[indices] += 1
        hit = track_map[frame_index, v[indices], u[indices]] == track_id
        hit_indices = indices[hit]
        support_weight[hit_indices] += weight[hit] * confidence_map[frame_index, v[hit_indices], u[hit_indices]]
        support_views[hit_indices] += 1
    score = support_weight / np.maximum(visible_weight, 1e-6)
    return score, support_views, visible_views

def make_pixel_vote_candidates(sample_index, sample_id, result, labels, reference_depth, reference_depth_mask,
                               camera_to_world, intrinsics, padding_m=0.08, crop_quantile=0.01,
                               depth_rel_tol=0.02, depth_abs_tol=0.03, vote_threshold=0.25, min_views=1,
                               faro_spatial_index=None,
                               seed_trim_radius_m=0.0):
    """Construct Faro crops and masks directly from associated RGB-D proposal pixels."""
    xyz = np.asarray(result["faro_xyz"], dtype=np.float32)
    faro_ids = np.asarray(result["faro_ids"], dtype=np.int64)
    depth, depth_mask, camera_to_world, intrinsics = _reference_arrays(
        reference_depth, reference_depth_mask, camera_to_world, intrinsics)
    track_map, confidence_map = _track_pixel_maps(result["association_graph"])
    seeds = _unproject_track_seeds(track_map, depth, depth_mask, camera_to_world, intrinsics)
    spatial = faro_spatial_index or build_faro_spatial_index(xyz); tree, tree_indices = spatial
    candidates = []
    for track in result["association_graph"]["tracks"]:
        track_id = int(track["track_id"]); points = seeds.get(track_id)
        if points is None or not len(points): continue
        if seed_trim_radius_m:
            center = np.median(points, axis=0)
            core = points[np.linalg.norm(points - center, axis=1) <= seed_trim_radius_m]
            if len(core) >= 16: points = core
        low, high = np.quantile(points, [crop_quantile, 1 - crop_quantile], axis=0)
        low, high = low - padding_m, high + padding_m; center, half_extent = (low + high) / 2, (high - low) / 2
        full_crop = tree_indices[np.asarray(tree.query_ball_point(center, half_extent.max() + 1e-6, p=np.inf), dtype=np.int64)]
        full_crop = full_crop[((xyz[full_crop] >= low) & (xyz[full_crop] <= high)).all(1)]; full_crop.sort()
        if not len(full_crop): continue
        crop = full_crop
        local_xyz = xyz[crop]
        vote_score, support_views, visible_views = _vote_track_on_faro(
            track_id, local_xyz, track_map, confidence_map, depth, depth_mask, camera_to_world, intrinsics,
            depth_rel_tol, depth_abs_tol)
        coarse = (vote_score >= vote_threshold) & (support_views >= min_views)
        candidates.append({
            "sample_id": sample_id, "track_id": track_id, "label": track["label"],
            "class_index": labels.index(track["label"]), "confidence": float(track["confidence"]),
            "crop_low": low.astype(np.float32), "crop_high": high.astype(np.float32),
            "faro_vertex_indices": faro_ids[crop], "faro_array_indices": crop, "full_crop_array_indices": full_crop,
            "coarse_membership": coarse,
            "vote_score": vote_score, "support_views": support_views, "visible_views": visible_views,
            "transfer_mode": "pixel_vote",
        })
    return candidates


def assemble_scene_proposals(windows, labels, center_m=0.12, gap_m=0.05,
                             faro_spatial_index=None, min_common_faro_vertices=0, vertex_match_radius_m=0.03,
                             min_support_overlap=0.0, selection_mode="v1"):
    """Associate unique RGB-D frame proposals; v2 does not require window track anchors."""
    proposals, seeds, frames, seen_frames, vertex_support = [], {}, [], set(), {}
    for window in windows:
        selected = {int(pid): (int(track["track_id"]), float(track["confidence"]))
                    for track in window["selected_tracks"] for pid in track["proposal_ids"]}
        by_frame = {index: [row for row in window["proposals"] if int(row["frame_index"]) == index]
                    for index in range(len(window["frame_ids"]))}
        for local_frame, frame_id in enumerate(window["frame_ids"]):
            key = (window["video_id"], frame_id)
            if key in seen_frames: continue
            seen_frames.add(key); frame_index = len(frames)
            depth = window["reference_depth"][local_frame]; valid_depth = window["reference_depth_mask"][local_frame]
            camera = window["reference_camera_to_world"][local_frame]; intrinsic = window["reference_intrinsics"][local_frame]
            remap = np.full(int(window["proposal_map"].max()) + 2, -1, dtype=np.int32)
            for row in by_frame[local_frame]:
                local_id = int(row["proposal_id"]); global_id = len(proposals)
                remap[local_id + 1] = global_id
                source = selected.get(local_id)
                proposals.append({"proposal_id": global_id, "frame_index": frame_index, "class_index": int(row["class_index"]),
                                  "label": row["label"], "confidence": float(row["confidence"]),
                                  "pixel_count": int(row["pixel_count"]),
                                  "window_index": window["window_index"], "local_frame_index": local_frame,
                                  "frame_id": frame_id, "local_proposal_id": local_id,
                                  "source_track_id": source[0] if source else None,
                                  "selected_confidence": source[1] if source else None})
                pixels = np.asarray(row["pixels_yx"]); y, x = pixels[:, 0], pixels[:, 1]
                valid = valid_depth[y, x] & np.isfinite(depth[y, x]) & (depth[y, x] > 0)
                y, x, z = y[valid], x[valid], depth[y[valid], x[valid]].astype(np.float32)
                proposals[-1]["valid_depth_pixels"] = len(z)
                if len(z) < 16: continue
                points = np.stack(((x - intrinsic[0, 2]) / intrinsic[0, 0] * z,
                                   (y - intrinsic[1, 2]) / intrinsic[1, 1] * z, z), axis=1)
                points = (points @ camera[:3, :3].T + camera[:3, 3]).astype(np.float32)
                center = np.median(points, axis=0)
                core = points[np.linalg.norm(points - center, axis=1) <= 0.30]
                if len(core) < 16: core = points
                seeds[global_id] = core[np.linspace(0, len(core) - 1, min(len(core), 512), dtype=np.int64)]
                if min_common_faro_vertices or min_support_overlap:
                    tree, tree_indices = faro_spatial_index
                    distances, nearest = tree.query(core, distance_upper_bound=vertex_match_radius_m)
                    vertex_support[global_id] = set(tree_indices[nearest[np.isfinite(distances)]].tolist())
            frames.append({"proposal_map": remap[window["proposal_map"][local_frame] + 1], "depth": depth,
                           "depth_mask": valid_depth, "camera_to_world": camera, "intrinsics": intrinsic})

    centers = {index: np.median(points, axis=0) for index, points in seeds.items()}
    trees = {index: cKDTree(points) for index, points in seeds.items()}

    def compatible(left, right):
        if proposals[left]["label"] != proposals[right]["label"]: return False
        if selection_mode in ("v2", "v3") and proposals[left]["frame_index"] == proposals[right]["frame_index"]: return False
        if np.linalg.norm(centers[left] - centers[right]) > center_m: return False
        if min_common_faro_vertices or min_support_overlap:
            common = len(vertex_support[left] & vertex_support[right])
            if common < min_common_faro_vertices: return False
            if common / max(1, min(len(vertex_support[left]), len(vertex_support[right]))) < min_support_overlap: return False
        small, large = (left, right) if len(seeds[left]) <= len(seeds[right]) else (right, left)
        return float(np.quantile(trees[large].query(seeds[small])[0], 0.1)) <= gap_m

    groups = []
    order = sorted(seeds, key=lambda index: (proposals[index]["selected_confidence"] is None,
                                               -float(proposals[index]["selected_confidence"] or proposals[index]["confidence"])))
    for index in order:
        destination = next((group for group in groups if all(compatible(index, member) for member in group)), None)
        if destination is None: groups.append([index])
        else: destination.append(index)

    tracks, sources = [], []
    for group in groups:
        members = [proposals[index] for index in group]
        anchors = [row for row in members if row["selected_confidence"] is not None]
        distinct_frames = {row["frame_index"] for row in members}
        distinct_windows = {row["window_index"] for row in members}
        if selection_mode == "v1" and not anchors and (len(distinct_frames) < 3 or len(distinct_windows) < 2): continue
        track_id = len(tracks)
        confidence = (max(row["confidence"] for row in members) * min(1.0, len(distinct_frames) / 2)
                      if selection_mode in ("v2", "v3") else
                      max(row["selected_confidence"] for row in anchors) if anchors else 0.1 * max(row["confidence"] for row in members))
        group_points = np.concatenate([seeds[index] for index in group])
        center = np.median(group_points, axis=0)
        seed_radius_m = float(np.quantile(np.linalg.norm(group_points - center, axis=1), 0.9))
        faro_support_vertices = len(set().union(*(vertex_support.get(index, set()) for index in group)))
        tracks.append({"track_id": track_id, "label": members[0]["label"], "class_index": labels.index(members[0]["label"]),
                       "proposal_ids": group, "confidence": float(confidence)})
        sources.append({"track_id": track_id, "label": members[0]["label"], "frames": len(distinct_frames),
                        "valid_depth_pixels": sum(row["valid_depth_pixels"] for row in members),
                        "faro_support_vertices": faro_support_vertices, "seed_radius_m": seed_radius_m,
                        "confidence": float(confidence),
                        "windows": sorted(distinct_windows),
                        "source_groups": [{"window_index": window_index,
                                           "track_ids": sorted({int(row["source_track_id"]) for row in members
                                                                if row["window_index"] == window_index and row["source_track_id"] is not None})}
                                          for window_index in sorted(distinct_windows)],
                        "source_proposals": [{"window_index": row["window_index"], "frame_index": row["local_frame_index"],
                                              "frame_id": row["frame_id"], "proposal_id": row["local_proposal_id"],
                                              "pixel_count": row.get("pixel_count"), "confidence": row["confidence"],
                                              "valid_depth_pixels": row["valid_depth_pixels"]}
                                             for row in members]})
    graph = {"all_proposals": proposals, "proposal_id_map": np.stack([row["proposal_map"] for row in frames]), "tracks": tracks}
    reference = {name: np.stack([row[name] for row in frames]) for name in ("depth", "depth_mask", "camera_to_world", "intrinsics")}
    return graph, reference, sources, {"unique_frames": len(frames), "proposals": len(proposals),
                                       "seeded_proposals": len(seeds), "spatial_groups": len(groups), "selected_groups": len(tracks),
                                       "selection_mode": selection_mode,
                                       "min_common_faro_vertices": min_common_faro_vertices,
                                       "min_support_overlap": min_support_overlap,
                                       "vertex_match_radius_m": vertex_match_radius_m if min_common_faro_vertices else None}

def select_scene_tracks(graph, sources, min_views=2, selection_mode="v1", single_min_pixels=0,
                        v2_single_min_pixels=96, v2_single_min_vertices=12, v2_single_max_radius_m=0.12):
    """Apply the scene candidate gate and retain contiguous crop track IDs."""
    def singleton(source):
        if source["frames"] != 1: return False
        if selection_mode == "v1": return single_min_pixels > 0 and source["valid_depth_pixels"] >= single_min_pixels
        return (source["valid_depth_pixels"] >= v2_single_min_pixels and
                source.get("faro_support_vertices", 0) >= v2_single_min_vertices and
                source.get("seed_radius_m", np.inf) <= v2_single_max_radius_m)
    kept = [(track, source) for track, source in zip(graph["tracks"], sources)
            if not min_views or source["frames"] >= min_views or singleton(source)]
    graph["tracks"] = [{**track, "track_id": index} for index, (track, _) in enumerate(kept)]
    sources = [{**source, "track_id": index, "single_view_admitted": singleton(source)} for index, (_, source) in enumerate(kept)]
    return graph, sources, len(kept)
