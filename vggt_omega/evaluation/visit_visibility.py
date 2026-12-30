"""Select registered RGB-D views and render camera-ring windows from point clouds."""

import numpy as np

from vggt_omega.evaluation.scene_candidates import build_faro_spatial_index
from vggt_omega.utils.faro_surfel_renderer import FaroSurfelRenderer


def render_point_cloud_windows(
    xyz, rgb, intrinsics, image_shape, camera_count, frames_per_window=12,
    camera_center=None, camera_radius=None, device=None,
):
    """Yield frame IDs, RGB-D renders, and camera-to-world poses one camera-ring window at a time."""
    window_count = (camera_count + frames_per_window - 1) // frames_per_window
    _, render_ids = np.unique(np.floor(xyz / 0.01).astype(np.int64), axis=0, return_index=True)
    render_ids.sort()
    low, high = np.quantile(xyz, [0.02, 0.98], axis=0)
    center = (low + high) / 2
    center[2] = low[2] + min(1.4, 0.6 * (high[2] - low[2]))
    if camera_center is not None:
        center = np.asarray(camera_center)
    radius = min(0.5, 0.1 * min(high[:2] - low[:2])) if camera_radius is None else camera_radius
    angles = np.linspace(0, 2 * np.pi, max(24, window_count), endpoint=False)
    positions = center + radius * np.c_[np.cos(angles), np.sin(angles), np.zeros(len(angles))]
    xyz, rgb = xyz[render_ids], rgb[render_ids]
    clearance = build_faro_spatial_index(xyz)[0].query(positions)[0]
    positions = positions[clearance >= 0.15]
    if not len(positions):
        raise RuntimeError("No clear camera ring stations; adjust --camera_center or --camera_radius")
    station_ids = np.linspace(0, len(positions), window_count, endpoint=False, dtype=int)
    print(f"Camera ring: center={center.round(3).tolist()}, radius={radius:.3f} m")
    renderer = FaroSurfelRenderer(device=device)
    for index, start in enumerate(range(0, camera_count, frames_per_window)):
        renders, poses = [], []
        frame_ids = [str(i) for i in range(start, min(start + frames_per_window, camera_count))]
        for frame_id in frame_ids:
            for attempt in range(len(positions)):
                yaw = 2 * np.pi * (int(frame_id) % frames_per_window) / frames_per_window
                yaw += (index + attempt) * np.pi * (3 - np.sqrt(5))
                pitch = np.deg2rad(-10 if index % 2 == 0 else 10)
                forward = np.array([np.cos(yaw) * np.cos(pitch),
                                    np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
                right = np.cross(forward, [0, 0, 1])
                right /= np.linalg.norm(right)
                pose = np.eye(4, dtype=np.float32)
                pose[:3, :3] = np.stack((right, np.cross(forward, right), forward), axis=1)
                pose[:3, 3] = positions[(station_ids[index] + attempt) % len(positions)]
                view = renderer(xyz, rgb, pose, intrinsics, image_shape, point_ids=render_ids)
                if view.coverage.mean() >= 0.50:
                    renders.append(view)
                    poses.append(pose)
                    break
            else:
                raise RuntimeError(f"No camera ring view with 50% coverage for frame {frame_id}; "
                                   "adjust --camera_center or --camera_radius")
        yield frame_ids, renders, poses

def pose_visible_faro(points, depth, camera_to_world, intrinsics, abs_tol=0.10, rel_tol=0.05):
    """Depth-consistent scan visibility for one registered camera, independent of affordance predictions."""
    camera = (points - camera_to_world[:3, 3]) @ camera_to_world[:3, :3]
    z = camera[:, 2]
    u = np.rint(camera[:, 0] * intrinsics[0, 0] / np.maximum(z, 1e-8) + intrinsics[0, 2]).astype(np.int64)
    v = np.rint(camera[:, 1] * intrinsics[1, 1] / np.maximum(z, 1e-8) + intrinsics[1, 2]).astype(np.int64)
    inside = np.isfinite(camera).all(1) & (z > 0) & (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
    indices = np.flatnonzero(inside)
    observed = depth[v[indices], u[indices]]
    tolerance = np.maximum(abs_tol, rel_tol * np.maximum(observed, z[indices]))
    valid = np.isfinite(observed) & (observed > 0) & (np.abs(observed - z[indices]) <= tolerance)
    visible = np.zeros(len(points), dtype=bool)
    visible[indices[valid]] = True
    return visible


def select_pose_diverse_cover_windows(
    parser,
    available,
    faro_xyz,
    size,
    target_fraction,
    voxel_size=0.05,
    min_view_overlap=0.20,
    min_frame_gap_s=0.75,
    max_frames=96,
):
    """Build each twelve-view group across a video, then cover observable scan cells greedily."""
    _, indices = np.unique(np.floor(faro_xyz / voxel_size).astype(np.int32), axis=0, return_index=True)
    indices.sort()
    points = np.asarray(faro_xyz[indices], dtype=np.float32)
    videos = []
    for video_id, records in available:
        if len(records) < size:
            continue
        views = np.stack(
            [
                pose_visible_faro(
                    points,
                    parser.read_depth_frame(row["depth_ref"]),
                    row["camera_to_world"],
                    row["intrinsics"],
                )
                for row in records
            ]
        )
        videos.append(
            {
                "video_id": video_id,
                "records": records,
                "views": views,
                "counts": views.sum(1),
                "times": np.array([float(row["frame_id"]) for row in records]),
                "used": np.zeros(len(records), dtype=bool),
            }
        )
    coverable = np.logical_or.reduce([video["views"].any(0) for video in videos])
    attempts = list(dict.fromkeys(((min_frame_gap_s, min_view_overlap), (0.0, min_view_overlap), (0.0, 0.0))))
    best_attempt = None
    for active_gap, active_overlap in attempts:
        for video in videos:
            video["used"][:] = False
        selected, covered, coverage_at_five_windows = [], np.zeros(len(points), dtype=bool), None
        while covered.sum() / coverable.sum() <= target_fraction and len(selected) < max_frames // size:
            options = []
            for video in videos:
                allowed = np.flatnonzero(~video["used"])
                if len(allowed) < size:
                    continue
                views, counts = video["views"], video["counts"]
                picked, gains, local, overlap_fallbacks, gap_fallbacks = (
                    [],
                    [],
                    covered.copy(),
                    0,
                    0,
                )
                for _ in range(size):
                    scores = np.count_nonzero(views[allowed] & ~local, axis=1)
                    if picked and active_gap:
                        spaced = np.abs(video["times"][allowed, None] - video["times"][picked]).min(1) >= active_gap
                        if spaced.any():
                            scores = np.where(spaced, scores, -1)
                        else:
                            gap_fallbacks += 1
                    if picked and active_overlap:
                        coherent = np.zeros(len(allowed), dtype=bool)
                        for previous in picked:
                            intersections = np.count_nonzero(views[allowed] & views[previous], axis=1)
                            coherent |= (
                                intersections / np.maximum(counts[allowed] + counts[previous] - intersections, 1)
                                >= active_overlap
                            )
                        if (coherent & (scores >= 0)).any():
                            scores = np.where(coherent, scores, -1)
                        else:
                            overlap_fallbacks += 1
                    best = int(np.argmax(scores))
                    frame_index = int(allowed[best])
                    picked.append(frame_index)
                    gains.append(int(np.count_nonzero(views[frame_index] & ~local)))
                    local |= views[frame_index]
                    allowed = np.delete(allowed, best)
                order = np.argsort([float(video["records"][index]["frame_id"]) for index in picked])
                chronological = [picked[index] for index in order]
                adjacent = [
                    np.count_nonzero(views[left] & views[right]) / max(np.count_nonzero(views[left] | views[right]), 1)
                    for left, right in zip(chronological[:-1], chronological[1:])
                ]
                options.append(
                    {
                        "video": video,
                        "picked": picked,
                        "rows": [video["records"][index] for index in chronological],
                        "coverage": local,
                        "visible_points": int(np.logical_or.reduce(views[picked]).sum()),
                        "novel_points": int((local & ~covered).sum()),
                        "frame_novel_points": [gains[index] for index in order],
                        "overlap_fallbacks": overlap_fallbacks,
                        "gap_fallbacks": gap_fallbacks,
                        "coherence": float(np.median(adjacent)),
                    }
                )
            if not options:
                break
            choice = max(options, key=lambda row: (row["novel_points"], row["coherence"]))
            if not choice["novel_points"]:
                break
            video = choice["video"]
            video["used"][choice["picked"]] = True
            choice["video_id"] = video["video_id"]
            choice["local_index"] = sum(row["video_id"] == video["video_id"] for row in selected)
            selected.append(choice)
            covered = choice["coverage"]
            if len(selected) == 5:
                coverage_at_five_windows = float(covered.sum() / coverable.sum())
        fraction = float(covered.sum() / coverable.sum())
        if best_attempt is None or fraction > best_attempt[0]:
            best_attempt = (
                fraction,
                selected,
                covered,
                coverage_at_five_windows,
                active_gap,
                active_overlap,
            )
        if fraction > target_fraction:
            break
    fraction, selected, covered, coverage_at_five_windows, active_gap, active_overlap = best_attempt
    target_met = fraction > target_fraction
    if not target_met:
        print(
            f"Warning: pose cover reached {fraction:.2%} within {max_frames} frames; target is >{target_fraction:.2%}. Continuing."
        )
    diagnostics = {
        "selection_strategy": "pose_diverse_frame_cover",
        "candidate_frames": sum(len(video["records"]) for video in videos),
        "candidate_windows": None,
        "selected_windows": len(selected),
        "selected_frames": size * len(selected),
        "sampled_faro_points": len(points),
        "coverable_faro_points": int(coverable.sum()),
        "covered_faro_points": int(covered.sum()),
        "candidate_visible_coverage_fraction": fraction,
        "full_scan_coverage_fraction": float(covered.sum() / len(points)),
        "maximum_full_scan_coverage_fraction": float(coverable.sum() / len(points)),
        "coverage_at_five_windows": coverage_at_five_windows,
        "target_fraction": target_fraction,
        "target_met": target_met,
        "target_met_within_60_frame_inputs": target_met and len(selected) <= 5,
        "unobservable_faro_points": int((~coverable).sum()),
        "complete": False,
        "voxel_size_m": voxel_size,
        "min_view_overlap": active_overlap,
        "min_frame_gap_s": active_gap,
        "requested_min_view_overlap": min_view_overlap,
        "requested_min_frame_gap_s": min_frame_gap_s,
        "max_frame_inputs": max_frames,
        "overlap_fallbacks": sum(row["overlap_fallbacks"] for row in selected),
        "gap_fallbacks": sum(row["gap_fallbacks"] for row in selected),
        "depth_abs_tol_m": 0.10,
        "depth_rel_tol": 0.05,
        "windows": [
            {
                "video_id": row["video_id"],
                "local_index": row["local_index"],
                "frame_ids": [frame["frame_id"] for frame in row["rows"]],
                "first_frame_id": row["rows"][0]["frame_id"],
                "frame_novel_points": row["frame_novel_points"],
                "time_span_s": float(row["rows"][-1]["frame_id"]) - float(row["rows"][0]["frame_id"]),
                "median_frame_gap_s": float(np.median(np.diff([float(frame["frame_id"]) for frame in row["rows"]]))),
                "min_frame_gap_s": float(np.min(np.diff([float(frame["frame_id"]) for frame in row["rows"]]))),
                "coherence": row["coherence"],
                "visible_points": row["visible_points"],
                "novel_points": row["novel_points"],
                "overlap_fallbacks": row["overlap_fallbacks"],
                "gap_fallbacks": row["gap_fallbacks"],
            }
            for row in selected
        ],
    }
    return selected, diagnostics
