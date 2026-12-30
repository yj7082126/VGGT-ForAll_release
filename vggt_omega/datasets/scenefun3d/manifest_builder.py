#!/usr/bin/env python3
"""Build SceneFun3D manifests for framewise affordance-mask training."""

import os
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from vggt_omega.datasets.scenefun3d.affordance_manifest_utils import mask_area_bin
from vggt_omega.datasets.scenefun3d import (
    DataParser, audit_functional_annotations, build_frame_records, project_region_depth_aware,
    project_surface_indices_depth_aware, resize_binary_mask_from_frame_info, resize_surface_index_map,
    resolve_downloaded_video, build_affordance_groups, save_packed_masks, stable_seed,
)
from vggt_omega.datasets.scenefun3d.dataset import frame_info_from_image_size



CHECKPOINT_VERSION = 3
CHECKPOINT_CONTROL_ARGS = {"checkpoint_path", "checkpoint_every", "resume", "workers"}

#%% Save Functions
def atomic_torch_save(value, path):
    """Replace a torch artifact only after its complete contents reach disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("wb") as handle:
            torch.save(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_text(text, path):
    """Atomically replace a text artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

#%% Progress Checker for resuming progress
def _checkpoint_value(value):
    """Convert paths and containers into values that can be compared after resume."""
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, dict):
        return {str(key): _checkpoint_value(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_checkpoint_value(item) for item in value]
    return value


def checkpoint_signature(args):
    """Record every setting that changes the generated dataset."""
    return {
        key: _checkpoint_value(value)
        for key, value in sorted(vars(args).items())
        if key not in CHECKPOINT_CONTROL_ARGS
    }


def save_progress(args, visit_ids, samples, video_status):
    """Save completed video results so a long build can continue later."""
    checkpoint = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "build_signature": checkpoint_signature(args),
        "visit_ids": list(visit_ids),
        "samples": samples,
        "video_status": video_status,
    }
    atomic_torch_save(checkpoint, args.checkpoint_path)
    print(
        f"  checkpoint: {args.checkpoint_path} "
        f"({len(video_status)} videos, {len(samples)} samples)"
    )


def load_progress(args, visit_ids):
    """Load a compatible partial build, or start with no completed videos."""
    if not args.resume or not args.checkpoint_path.exists():
        if not args.resume and args.checkpoint_path.exists():
            print(f"starting fresh; existing checkpoint will be replaced: {args.checkpoint_path}")
        return [], {}

    checkpoint = torch.load(args.checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError(
            f"unsupported checkpoint version in {args.checkpoint_path}: "
            f"{checkpoint.get('checkpoint_version')}"
        )
    current_signature = checkpoint_signature(args)
    saved_signature = checkpoint.get("build_signature", {})
    if saved_signature != current_signature:
        changed = sorted({*saved_signature, *current_signature} - {
            key for key in saved_signature.keys() & current_signature.keys()
            if saved_signature[key] == current_signature[key]
        })
        raise ValueError(
            f"checkpoint arguments differ for {changed}; use the original arguments, "
            f"a different --checkpoint_path, or --no-resume to start fresh"
        )
    if checkpoint.get("visit_ids") != list(visit_ids):
        raise ValueError(
            "the available/requested visit list changed since the checkpoint was written; "
            "use a different --checkpoint_path or --no-resume to start fresh"
        )

    samples = checkpoint.get("samples", [])
    video_status = checkpoint.get("video_status", {})
    print(
        f"resumed {args.checkpoint_path}: "
        f"{len(video_status)} videos, {len(samples)} samples"
    )
    return samples, video_status

#%%


def _jaccard_distance(left, right):
    """Measure how different two sets of affordances or frames are."""
    left, right = set(left), set(right)
    return 1.0 - len(left & right) / len(left | right)


def _has_transition(visibility):
    """Check whether any affordance appears or disappears across the views."""
    return bool(np.any(visibility[:, 1:] != visibility[:, :-1]))


def build_surface_correspondence(args, parser, scene_index, frame_records, frame_infos, instances, frame_cache, seed):
    """Associate resized pixels across views with the same labeled scan surface."""
    scan_points = scene_index["scan_points"]
    crop_mask = scene_index["crop_mask"]
    crop_indices = np.flatnonzero(crop_mask)

    surface_labels = np.zeros(len(scan_points), dtype=np.int16)
    surface_labels[~crop_mask] = -100
    for indices in scene_index["annotation_indices"].values():
        surface_labels[indices] = -100

    assigned = np.full(len(scan_points), -1, dtype=np.int16)
    conflict = np.zeros(len(scan_points), dtype=bool)
    for instance in instances:
        class_index = args.affordance_to_index[instance["affordance_label"]]
        for annot_id in instance["contributing_annot_ids"]:
            indices = scene_index["annotation_indices"][annot_id]
            previous = assigned[indices]
            conflict[indices] |= (previous >= 0) & (previous != class_index)
            assigned[indices[previous < 0]] = class_index
    surface_labels[assigned >= 0] = assigned[assigned >= 0] + 1
    surface_labels[conflict] = -100

    all_pixels, all_scan_indices, all_frame_indices = [], [], []
    height, width = frame_infos[0]["final_size_wh"][1], frame_infos[0]["final_size_wh"][0]
    for frame_index, (record, frame_info) in enumerate(zip(frame_records, frame_infos)):
        frame_id = str(record["frame_id"])
        if frame_id not in frame_cache:
            depth = parser.read_depth_frame(record["depth_ref"]).astype(np.float32)
            native_map = project_surface_indices_depth_aware(
                scan_points[crop_indices], crop_indices, record["camera_to_world"], depth, record["intrinsics"],
                depth_rel_tol=args.surface_depth_rel_tol, depth_abs_tol=args.surface_depth_abs_tol,
            )
            frame_cache[frame_id] = resize_surface_index_map(native_map, frame_info)
        index_map = frame_cache[frame_id].reshape(-1)
        pixels = np.flatnonzero(index_map >= 0)
        all_pixels.append(frame_index * height * width + pixels)
        all_scan_indices.append(index_map[pixels])
        all_frame_indices.append(np.full(len(pixels), frame_index, dtype=np.int16))

    if not any(len(values) for values in all_pixels):
        return None
    pixel_indices = np.concatenate(all_pixels)
    scan_indices = np.concatenate(all_scan_indices)
    frame_indices = np.concatenate(all_frame_indices)
    voxel_coordinates = np.floor(scan_points[scan_indices] / args.surface_voxel_size).astype(np.int32)
    _, local_surface_indices = np.unique(voxel_coordinates, axis=0, return_inverse=True)
    num_surfaces = local_surface_indices.max() + 1

    point_labels = surface_labels[scan_indices]
    label_min = np.full(num_surfaces, np.iinfo(np.int16).max, dtype=np.int16)
    label_max = np.full(num_surfaces, np.iinfo(np.int16).min, dtype=np.int16)
    np.minimum.at(label_min, local_surface_indices, point_labels)
    np.maximum.at(label_max, local_surface_indices, point_labels)
    labels = np.where(label_min == label_max, label_min, -100).astype(np.int16)
    _, representative = np.unique(local_surface_indices, return_index=True)
    representative_scan_indices = scan_indices[representative]

    # One semantic observation per surface voxel and frame.
    _, first = np.unique(frame_indices.astype(np.int64) * num_surfaces + local_surface_indices, return_index=True)
    pixel_indices = pixel_indices[first]
    local_surface_indices = local_surface_indices[first]
    observations = np.bincount(local_surface_indices, minlength=num_surfaces)
    usable = (labels != -100) & (observations >= args.min_surface_views)
    foreground = np.flatnonzero(usable & (labels > 0))
    background = np.flatnonzero(usable & (labels == 0))
    if not len(foreground):
        return None

    max_background = int(np.ceil(len(foreground) * args.surface_background_ratio))
    if args.max_surface_points:
        max_background = min(max_background, max(args.max_surface_points - len(foreground), 0))
    rng = np.random.default_rng(seed)
    if len(background) > max_background:
        background = rng.choice(background, max_background, replace=False)
    kept_surfaces = np.sort(np.r_[foreground, background])
    remap = np.full(num_surfaces, -1, dtype=np.int32)
    remap[kept_surfaces] = np.arange(len(kept_surfaces), dtype=np.int32)
    kept_observations = remap[local_surface_indices] >= 0

    return {
        "pixel_shape": np.asarray((len(frame_records), height, width), dtype=np.int16),
        "pixel_indices": pixel_indices[kept_observations].astype(np.int32),
        "surface_indices": remap[local_surface_indices[kept_observations]],
        "surface_labels": labels[kept_surfaces].astype(np.int16),
        "surface_valid": np.ones(len(kept_surfaces), dtype=bool),
        "scan_point_indices": representative_scan_indices[kept_surfaces].astype(np.int32),
    }


def save_surface_correspondence(path, correspondence):
    """Save pixels that observe the same 3D surface points across frames."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **correspondence)


def build_processed_mask_index(args, parser, annot_ids, region_points, frame_records, groups):
    """Project each annot_id once, then derive class unions without discarding instance masks."""
    num_types, num_frames = len(groups), len(frame_records)
    areas = np.zeros((num_types, num_frames), dtype=np.int32)
    point_counts = np.zeros_like(areas)
    instance_areas = np.zeros((len(annot_ids), num_frames), dtype=np.int32)
    instance_point_counts = np.zeros_like(instance_areas)
    mask_bank, frame_infos, mask_shape = {}, [], None
    instance_mask_bank = {}
    region_to_type = {region_index: type_index for type_index, group in enumerate(groups) for region_index in group}

    for frame_index, record in enumerate(frame_records):
        depth = parser.read_depth_frame(record["depth_ref"]).astype(np.float32)
        mask_shape = depth.shape
        frame_info = frame_info_from_image_size(depth.shape[1], depth.shape[0], args.image_mode, args.image_resolution)
        frame_infos.append(frame_info)
        frame_group_masks = [np.zeros(depth.shape, dtype=bool) for _ in groups]
        for region_index in sorted(region_to_type):
            annot_id = annot_ids[region_index]
            mask, num_points, _ = project_region_depth_aware(
                region_points[annot_id], record["camera_to_world"], depth, record["intrinsics"],
                depth_rel_tol=args.depth_rel_tol, depth_abs_tol=args.depth_abs_tol,
                dilation_radius=args.mask_dilation_radius,
            )
            processed = resize_binary_mask_from_frame_info(mask, frame_info)
            instance_areas[region_index, frame_index] = int(processed.sum())
            instance_point_counts[region_index, frame_index] = num_points
            frame_group_masks[region_to_type[region_index]] |= mask
            if mask.any():
                instance_mask_bank[region_index, frame_index] = np.packbits(mask.reshape(-1))
        for type_index, group in enumerate(groups):
            group_mask = frame_group_masks[type_index]
            point_counts[type_index, frame_index] = instance_point_counts[group, frame_index].sum()
            processed = resize_binary_mask_from_frame_info(group_mask, frame_info)
            areas[type_index, frame_index] = int(processed.sum())
            if areas[type_index, frame_index] >= args.min_mask_pixels and point_counts[type_index, frame_index] >= args.min_visible_points:
                mask_bank[type_index, frame_index] = np.packbits(group_mask.reshape(-1))

    visibility = (
        (areas >= args.min_mask_pixels)
        & (point_counts >= args.min_visible_points)
    )
    instance_visibility = ((instance_areas >= args.min_mask_pixels)
                           & (instance_point_counts >= args.min_visible_points))
    return (visibility, areas, point_counts, mask_bank, mask_shape, frame_infos,
            instance_visibility, instance_areas, instance_point_counts, instance_mask_bank)


def _pose_score(camera_centers, frame_index, selected):
    """Reward a frame whose camera differs from the already selected views."""
    if not selected:
        return 0.0
    scale = max(float(np.linalg.norm(np.ptp(camera_centers, axis=0))), 1e-6)
    distance = np.linalg.norm(camera_centers[selected] - camera_centers[frame_index], axis=1)
    return float(distance.min() / scale)


def _random_top(options, rng, top_k):
    """Randomly choose among the best candidates to create varied samples."""
    options.sort(key=lambda row: row[0], reverse=True)
    return options[int(rng.integers(min(top_k, len(options))))][1]


def choose_views(args, visibility, areas, combo, camera_centers, frame_ids, rng, prefer_transition):
    """Choose one multi-view window that observes a proposed affordance set."""
    matrix = visibility[np.asarray(combo)]
    combo_areas = areas[np.asarray(combo)]
    selected = []
    positives = np.zeros(len(combo), dtype=np.int32)

    while np.any(positives < args.min_visible_views) and len(selected) < args.num_views:
        deficit = positives < args.min_visible_views
        options = []
        for frame_index in range(matrix.shape[1]):
            if frame_index in selected:
                continue
            gain = int(np.sum(matrix[:, frame_index] & deficit))
            if not gain:
                continue
            area_score = np.log1p(combo_areas[:, frame_index]).sum()
            score = 100 * gain + 2 * matrix[:, frame_index].sum() + 0.05 * area_score
            score += args.pose_diversity_weight * _pose_score(
                camera_centers, frame_index, selected
            )
            options.append((score, frame_index))
        if not options:
            return None
        frame_index = _random_top(options, rng, args.frame_random_top_k)
        selected.append(frame_index)
        positives += matrix[:, frame_index]

    while len(selected) < args.num_views:
        current = matrix[:, selected] if selected else np.empty((len(combo), 0), bool)
        currently_has_transition = _has_transition(current) if current.shape[1] > 1 else False
        current_bins = {
            mask_area_bin(combo_areas[type_index, frame_index])
            for type_index in range(len(combo))
            for frame_index in selected
            if matrix[type_index, frame_index]
        }
        options = []
        for frame_index in range(matrix.shape[1]):
            if frame_index in selected:
                continue
            new_bins = {
                mask_area_bin(combo_areas[type_index, frame_index])
                for type_index in range(len(combo))
                if matrix[type_index, frame_index]
            } - current_bins
            transition_gain = (
                prefer_transition
                and not currently_has_transition
                and bool(np.any(~matrix[:, frame_index]))
            )
            score = 2 * matrix[:, frame_index].sum() + len(new_bins)
            score += 5 * transition_gain
            score += args.pose_diversity_weight * _pose_score(
                camera_centers, frame_index, selected
            )
            score += float(rng.random()) * 1e-4
            options.append((score, frame_index))
        if not options:
            return None
        selected.append(_random_top(options, rng, args.frame_random_top_k))

    selected = tuple(sorted(selected, key=lambda index: float(frame_ids[index])))
    chosen_visibility = matrix[:, selected]
    if np.any(chosen_visibility.sum(1) < args.min_visible_views):
        return None
    return {
        "object_indices": tuple(combo),
        "frame_indices": selected,
        "has_invisible_transition": _has_transition(chosen_visibility),
        "area_bins": tuple(sorted({
            mask_area_bin(combo_areas[type_index, frame_index])
            for type_index in range(len(combo))
            for frame_index in selected
            if matrix[type_index, frame_index]
        })),
    }


def include_all_visible_affordances(args, choice, visibility, areas):
    """Replace the proposal subset with every affordance visible in its frames."""
    frame_indices = np.asarray(choice["frame_indices"], dtype=np.int64)
    selected_visibility = visibility[:, frame_indices]
    active = np.flatnonzero(selected_visibility.any(axis=1))
    if not args.min_affordance_types <= len(active) <= args.max_affordance_types:
        return None
    if np.any(selected_visibility[active].sum(axis=1) < args.min_visible_views):
        return None

    choice = dict(choice)
    choice["object_indices"] = tuple(active.tolist())
    choice["has_invisible_transition"] = _has_transition(selected_visibility[active])
    choice["area_bins"] = tuple(sorted({
        mask_area_bin(areas[type_index, frame_index])
        for type_index in active
        for frame_index in frame_indices
        if visibility[type_index, frame_index]
    }))
    return choice


def enumerate_choices(args, visibility, areas, camera_centers, frame_ids, seed):
    """Generate acceptable affordance-and-view combinations for one video."""
    rng = np.random.default_rng(seed)
    available = np.flatnonzero(visibility.sum(1) >= args.min_visible_views)
    if len(available) < args.min_affordance_types:
        return []
    if len(available) > args.max_affordance_pool:
        available = rng.choice(
            available, size=args.max_affordance_pool, replace=False
        )

    choices = []
    seen = set()
    for count in range(args.min_affordance_types, args.max_affordance_types + 1):
        if count > len(available):
            continue
        combos = list(combinations(available.tolist(), count))
        rng.shuffle(combos)
        count_choices = 0
        for combo in combos:
            for trial in range(args.view_trials_per_combo):
                choice = choose_views(
                    args, visibility, areas, combo, camera_centers, frame_ids, rng,
                    prefer_transition=trial % 2 == 0,
                )
                if choice is None:
                    continue
                choice = include_all_visible_affordances(
                    args, choice, visibility, areas
                )
                if choice is None:
                    continue
                key = (choice["object_indices"], choice["frame_indices"])
                if key in seen:
                    continue
                seen.add(key)
                choices.append(choice)
                count_choices += 1
                if count_choices >= args.max_approved_per_count:
                    break
            if count_choices >= args.max_approved_per_count:
                break
    return choices


def select_samples(choices, min_samples, max_samples, transition_ratio, seed):
    """Select diverse windows while preferring enough transition examples."""
    if len(choices) < min_samples:
        return []
    rng = np.random.default_rng(seed)
    remaining = list(choices)
    rng.shuffle(remaining)
    target = min(max_samples, len(remaining))
    selected = []

    while remaining and len(selected) < target:
        transitions_needed = max(
            0, int(np.ceil(target * transition_ratio))
            - sum(row["has_invisible_transition"] for row in selected)
        )
        slots_left = target - len(selected)
        pool = remaining
        if transitions_needed >= slots_left:
            transition_pool = [row for row in remaining if row["has_invisible_transition"]]
            if transition_pool:
                pool = transition_pool

        scores = []
        for choice in pool:
            if not selected:
                diversity = len(choice["area_bins"])
            else:
                diversity = min(
                    2 * _jaccard_distance(choice["object_indices"], other["object_indices"])
                    + _jaccard_distance(choice["frame_indices"], other["frame_indices"])
                    for other in selected
                )
                diversity += 0.25 * len(
                    set(choice["area_bins"])
                    - {value for other in selected for value in other["area_bins"]}
                )
            scores.append(diversity + float(rng.random()) * 1e-6)
        chosen = pool[int(np.argmax(scores))]
        selected.append(chosen)
        remaining.remove(chosen)
    return selected


def materialize_sample(
    args, parser, visit_id, video_id, sample_index, frame_records,
    annot_ids, region_points, labels, region_groups, audit_by_id, choice, mask_dir,
    surface_dir, scene_index, surface_frame_cache, visibility, areas, point_counts,
    mask_bank, native_mask_shape, all_frame_infos, instance_visibility, instance_areas,
    instance_point_counts, instance_mask_bank,
):
    """Write one selected window's masks and return its manifest row."""
    type_indices = np.asarray(choice["object_indices"], dtype=np.int64)
    frame_indices = np.asarray(choice["frame_indices"], dtype=np.int64)
    selected_labels = [labels[index] for index in type_indices]
    selected_groups = [region_groups[index] for index in type_indices]
    selected_records = [frame_records[index] for index in frame_indices]
    selected_visibility = visibility[np.ix_(type_indices, frame_indices)]
    selected_points = point_counts[np.ix_(type_indices, frame_indices)]
    processed_pixels = areas[np.ix_(type_indices, frame_indices)]
    if np.any(selected_visibility.sum(1) < args.min_visible_views):
        return None
    grouped_masks = np.zeros((len(type_indices), len(frame_indices), *native_mask_shape), dtype=bool)
    for output_type, type_index in enumerate(type_indices):
        for output_frame, frame_index in enumerate(frame_indices):
            packed = mask_bank.get((type_index, frame_index))
            if packed is not None:
                grouped_masks[output_type, output_frame] = np.unpackbits(packed, count=np.prod(native_mask_shape)).reshape(native_mask_shape)
    frame_infos = [all_frame_infos[index] for index in frame_indices]

    selected_region_indices = [region_index for group in selected_groups for region_index in group]
    output_group_indices = [group_index for group_index, group in enumerate(selected_groups) for _ in group]
    instance_masks = np.zeros((len(selected_region_indices), len(frame_indices), *native_mask_shape), dtype=bool)
    for output_instance, region_index in enumerate(selected_region_indices):
        for output_frame, frame_index in enumerate(frame_indices):
            packed = instance_mask_bank.get((region_index, frame_index))
            if packed is not None:
                instance_masks[output_instance, output_frame] = np.unpackbits(
                    packed, count=np.prod(native_mask_shape)).reshape(native_mask_shape)
    selected_instance_visibility = instance_visibility[np.ix_(selected_region_indices, frame_indices)]
    selected_instance_points = instance_point_counts[np.ix_(selected_region_indices, frame_indices)]
    selected_instance_pixels = instance_areas[np.ix_(selected_region_indices, frame_indices)]

    sample_id = f"{visit_id}:{video_id}:{sample_index:03d}"
    mask_path = mask_dir / str(visit_id) / str(video_id) / f"sample_{sample_index:03d}.npz"
    save_packed_masks(
        mask_path, grouped_masks, selected_visibility, selected_points, processed_pixels,
        instance_masks=instance_masks, instance_visibility=selected_instance_visibility,
        instance_point_counts=selected_instance_points, instance_pixel_counts=selected_instance_pixels,
    )

    instances = []
    for type_index, (label, group) in enumerate(zip(selected_labels, selected_groups)):
        annotations = [audit_by_id[annot_ids[index]] for index in group]
        text = args.affordance_text[label]
        instances.append({
            "annot_id": f"affordance:{label}",
            "desc_id": f"affordance:{label}",
            "affordance_label": label,
            "affordance_index": args.affordance_to_index[label],
            "source_affordance_labels": sorted({row["affordance_label"] for row in annotations}),
            "description": text,
            "text_prompt": text,
            "qwen_key": f"affordance:{label}",
            "contributing_annot_ids": [row["annot_id"] for row in annotations],
            "contributing_desc_ids": [row["desc_id"] for row in annotations],
            "original_descriptions": [row["description"].strip() for row in annotations],
            "num_regions": len(annotations),
            "visible": selected_visibility[type_index].tolist(),
            "visible_point_counts": selected_points[type_index].tolist(),
            "visible_pixel_counts": processed_pixels[type_index].tolist(),
            "processed_mask_pixels": processed_pixels[type_index].tolist(),
            "processed_mask_fraction": (
                processed_pixels[type_index] / float(args.image_resolution ** 2)
            ).tolist(),
            "mask_area_bins": [mask_area_bin(value) for value in processed_pixels[type_index]],
        })

    native_instances = []
    for mask_index, (region_index, group_index) in enumerate(zip(selected_region_indices, output_group_indices)):
        annotation = audit_by_id[annot_ids[region_index]]
        label = selected_labels[group_index]
        pixels = selected_instance_pixels[mask_index]
        native_instances.append({
            "mask_index": mask_index, "group_index": group_index,
            "annot_id": str(annotation["annot_id"]), "desc_id": str(annotation["desc_id"]),
            "affordance_label": label, "affordance_index": args.affordance_to_index[label],
            "source_affordance_label": annotation["affordance_label"],
            "description": annotation["description"].strip(),
            "visible": selected_instance_visibility[mask_index].tolist(),
            "mask_present": instance_masks[mask_index].reshape(len(frame_indices), -1).any(1).tolist(),
            "visible_point_counts": selected_instance_points[mask_index].tolist(),
            "visible_pixel_counts": pixels.tolist(),
            "processed_mask_pixels": pixels.tolist(),
            "processed_mask_fraction": (pixels / float(args.image_resolution ** 2)).tolist(),
            "mask_area_bins": [mask_area_bin(value) for value in pixels],
        })

    sample = {
        "sample_id": sample_id,
        "visit_id": str(visit_id),
        "video_id": str(video_id),
        "frame_ids": [record["frame_id"] for record in selected_records],
        "camera_to_world": np.stack([
            record["camera_to_world"] for record in selected_records
        ]).astype(np.float32),
        "intrinsics": np.stack([
            record["intrinsics"] for record in selected_records
        ]).astype(np.float32),
        "instances": instances,
        "num_instances": len(instances),
        "native_instances": native_instances,
        "num_native_instances": len(native_instances),
        "num_affordance_types": len(instances),
        "has_invisible_transition": _has_transition(selected_visibility),
        "mask_cache_path": str(mask_path),
        "mask_encoding": "numpy.packbits",
        "mask_space": "native",
        "mask_training_resolution": args.image_resolution,
        "mask_shape": list(grouped_masks.shape),
        "instance_mask_shape": list(instance_masks.shape),
        "instance_mask_order": "native_instances[mask_index]",
    }
    if args.surface_correspondence:
        correspondence = build_surface_correspondence(
            args, parser, scene_index, selected_records, frame_infos, instances,
            surface_frame_cache, stable_seed(args.seed + sample_index, visit_id, video_id),
        )
        if correspondence is None:
            return None
        surface_path = surface_dir / str(visit_id) / str(video_id) / f"sample_{sample_index:03d}.npz"
        save_surface_correspondence(surface_path, correspondence)
        sample["surface_cache_path"] = str(surface_path)
        sample["num_surface_points"] = len(correspondence["surface_labels"])
        sample["num_surface_observations"] = len(correspondence["pixel_indices"])
    return sample


def build_video_samples(args, parser, visit_id, video_id, scene_index, mask_dir):
    """Main video-level selector that builds all manifest rows for one video."""
    frame_records, _ = build_frame_records(
        parser, visit_id, video_id,
        max_candidate_frames=args.max_candidate_frames,
        time_d_thresh=args.time_d_thresh,
    )
    if len(frame_records) < args.num_views:
        return [], "insufficient_frames"

    annot_ids = scene_index["eligible_annot_ids"]
    region_points = scene_index["region_points"]
    dummy_visibility = np.ones((len(annot_ids), 1), dtype=bool)
    audit_by_id = {row["annot_id"]: row for row in scene_index["audit_rows"]}
    labels, region_groups, _ = build_affordance_groups(
        annot_ids, audit_by_id, dummy_visibility,
        args.affordance_mapping, args.affordance_labels,
    )
    if len(labels) < args.min_affordance_types:
        return [], "insufficient_affordance_types"

    (visibility, areas, point_counts, mask_bank, native_mask_shape, frame_infos,
     instance_visibility, instance_areas, instance_point_counts,
     instance_mask_bank) = build_processed_mask_index(args, parser, annot_ids, region_points, frame_records, region_groups)
    if np.sum(visibility.sum(1) >= args.min_visible_views) < args.min_affordance_types:
        return [], "insufficient_processed_masks"

    camera_centers = np.stack([
        record["camera_to_world"][:3, 3] for record in frame_records
    ])
    video_seed = stable_seed(args.seed, visit_id, video_id)
    choices = enumerate_choices(
        args, visibility, areas, camera_centers,
        [record["frame_id"] for record in frame_records], video_seed,
    )
    choices = select_samples(
        choices, args.min_samples_per_video, args.max_samples_per_video,
        args.min_transition_ratio, video_seed + 1,
    )
    if len(choices) < args.min_samples_per_video:
        return [], "insufficient_approved_samples"

    rows, surface_frame_cache = [], {}
    for sample_index, choice in enumerate(choices):
        row = materialize_sample(
            args, parser, visit_id, video_id, sample_index, frame_records,
            annot_ids, region_points, labels, region_groups, audit_by_id,
            choice, mask_dir, args.surface_dir, scene_index, surface_frame_cache,
            visibility, areas, point_counts, mask_bank, native_mask_shape, frame_infos,
            instance_visibility, instance_areas, instance_point_counts, instance_mask_bank,
        )
        if row is not None:
            rows.append(row)
    return rows, "complete" if rows else "materialization_failed"


def build_video_worker(task):
    """Build one video in an independent process with its own dataset reader."""
    args, visit_id, video_id = task
    parser = DataParser(args.data_root, args.split)
    scene_index = audit_functional_annotations(parser, visit_id)
    rows, status = build_video_samples(args, parser, visit_id, video_id, scene_index, args.mask_dir)
    return visit_id, video_id, rows, status, len(scene_index["eligible_annot_ids"])


def collect_video_tasks(args, parser, visit_ids, video_status):
    """List unfinished downloaded videos in stable visit/video order."""
    tasks = []
    for visit_index, visit_id in enumerate(visit_ids):
        try:
            _, official_videos, downloaded_videos = resolve_downloaded_video(parser, visit_id)
        except RuntimeError:
            print(f"[{visit_index + 1}/{len(visit_ids)}] {visit_id}: no complete video")
            continue
        pending = [video_id for video_id in downloaded_videos if f"{visit_id}:{video_id}" not in video_status]
        print(f"[{visit_index + 1}/{len(visit_ids)}] {visit_id}: {len(downloaded_videos)}/{len(official_videos)} videos, {len(pending)} pending")
        tasks.extend((args, visit_id, video_id) for video_id in pending)
    remaining = args.max_videos - len(video_status) if args.max_videos else len(tasks)
    return tasks[:max(remaining, 0)]


def record_video_result(args, visit_ids, samples, video_status, processed_videos, result):
    """Merge one finished worker result and checkpoint it in the parent process."""
    visit_id, video_id, rows, status, num_annotations = result
    video_status[f"{visit_id}:{video_id}"] = status
    samples.extend(rows)
    processed_videos += 1
    print(f"  {visit_id}/{video_id}: {len(rows)} samples, {num_annotations} eligible annotations ({status})")
    if processed_videos % args.checkpoint_every == 0:
        save_progress(args, visit_ids, samples, video_status)
    return processed_videos


def resample_transition_ratio(samples, min_ratio, seed):
    """Downsample non-transition windows if the final ratio falls below the target."""
    transition = [row for row in samples if row["has_invisible_transition"]]
    non_transition = [row for row in samples if not row["has_invisible_transition"]]
    if not samples or len(transition) / len(samples) >= min_ratio:
        return samples
    if not transition:
        raise RuntimeError("No transition samples were found; the requested ratio is impossible")
    max_non_transition = int(np.floor(len(transition) * (1 - min_ratio) / min_ratio))
    rng = np.random.default_rng(seed)
    rng.shuffle(non_transition)
    output = transition + non_transition[:max_non_transition]
    rng.shuffle(output)
    return output


