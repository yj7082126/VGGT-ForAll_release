import zlib
import numpy as np
from collections import Counter


AFFORDANCE_TEXT = {
    "foot_push": "Push with the foot",
    "hook_pull": "Hook and pull",
    "hook_turn": "Hook and turn",
    "key_press": "Press a key or button",
    "pinch_pull": "Pinch and pull",
    "plug_in": "Plug in",
    "rotate": "Rotate",
    "tip_push": "Push with the fingertip",
    "unplug": "Unplug",
}
COMPACT_AFFORDANCE_MAPPING = {
    "foot_push": "push", "tip_push": "push",
    "hook_pull": "pull", "pinch_pull": "pull",
    "hook_turn": "turn", "rotate": "turn",
    "plug_in": "plug", "unplug": "plug",
    "key_press": "press",
}
COMPACT_AFFORDANCE_TEXT = {
    "push": "Push",
    "pull": "Pull",
    "turn": "Turn",
    "plug": "Plug or unplug",
    "press": "Press",
}

def stable_seed(seed, visit_id, video_id):
    """Generate a stable seed based on the visit and video IDs."""
    return (seed + zlib.crc32(f"{visit_id}:{video_id}".encode())) % (2**32)

def build_affordance_groups(annot_ids, audit_by_id, visibility, label_mapping, affordance_labels):
    """Group all video-covered annot_ids under the selected affordance labels."""
    grouped_indices = {label: [] for label in affordance_labels}
    for region_index, annot_id in enumerate(annot_ids):
        source_label = audit_by_id[annot_id]["affordance_label"]
        label = label_mapping.get(source_label, source_label)
        if label not in grouped_indices:
            raise ValueError(f"Unknown SceneFun3D affordance label: {label}")
        if visibility[region_index].any():
            grouped_indices[label].append(region_index)

    labels = [label for label in affordance_labels if grouped_indices[label]]
    if not labels:
        return [], [], np.empty((0, visibility.shape[1]), dtype=bool)
    groups = [grouped_indices[label] for label in labels]
    grouped_visibility = np.stack([visibility[indices].any(axis=0) for indices in groups])
    return labels, groups, grouped_visibility

def affordance_text_rows(affordance_text, affordance_to_index):
    rows = []
    for label, text in affordance_text.items():
        qwen_key = f"affordance:{label}"
        rows.append({
            "sample_id": qwen_key, "qwen_key": qwen_key,
            "affordance_label": label,
            "affordance_index": affordance_to_index[label],
            "object_name": text, "description": text,
            "text_prompt": text, "prompt": text,
        })
    return rows

def class_counts(samples, affordance_labels):
    counts = Counter(
        instance["affordance_label"]
        for sample in samples
        for instance in sample["instances"]
    )
    return {label: counts[label] for label in affordance_labels}


def balance_samples_by_class(samples, affordance_labels, seed):
    """Globally down-select samples so multi-label class counts are comparable."""
    if not samples:
        return []
    original_counts = class_counts(samples, affordance_labels)
    present_counts = [count for count in original_counts.values() if count]
    target_count = min(present_counts)
    mean_count = sum(present_counts) / len(present_counts)
    keep_count = max(1, round(len(samples) * target_count / mean_count))

    rng = np.random.default_rng(seed)
    remaining = list(samples)
    rng.shuffle(remaining)
    selected, selected_counts, video_usage = [], Counter(), Counter()
    while remaining and len(selected) < keep_count:
        scores = []
        for sample in remaining:
            labels = sorted({row["affordance_label"] for row in sample["instances"]})
            class_score = sum(
                (target_count - selected_counts[label]) / target_count
                for label in labels
            ) / len(labels)
            video_key = (sample["visit_id"], sample["video_id"])
            scores.append(class_score + 0.02 / (1 + video_usage[video_key]))
        best_index = int(np.argmax(scores))
        sample = remaining.pop(best_index)
        selected.append(sample)
        video_usage[(sample["visit_id"], sample["video_id"])] += 1
        selected_counts.update(sorted({row["affordance_label"] for row in sample["instances"]}))

    return selected

def save_packed_masks(path, masks, visibility, point_counts, pixel_counts, supervision_valid=None,
                      instance_masks=None, instance_visibility=None, instance_point_counts=None,
                      instance_pixel_counts=None):
    masks = np.asarray(masks, dtype=bool)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        masks_packed=np.packbits(masks.reshape(-1)),
        mask_shape=np.asarray(masks.shape, dtype=np.int32),
        visibility=np.asarray(visibility, dtype=bool),
        visible_point_counts=np.asarray(point_counts, dtype=np.int32),
        visible_pixel_counts=np.asarray(pixel_counts, dtype=np.int32),
    )
    if supervision_valid is not None:
        supervision_valid = np.asarray(supervision_valid, dtype=bool)
        payload.update(supervision_valid_packed=np.packbits(supervision_valid.reshape(-1)), supervision_valid_shape=np.asarray(supervision_valid.shape, dtype=np.int32))
    if instance_masks is not None:
        instance_masks = np.asarray(instance_masks, dtype=bool)
        payload.update(
            instance_masks_packed=np.packbits(instance_masks.reshape(-1)),
            instance_mask_shape=np.asarray(instance_masks.shape, dtype=np.int32),
            instance_visibility=np.asarray(instance_visibility, dtype=bool),
            instance_mask_present=instance_masks.reshape(*instance_masks.shape[:2], -1).any(-1),
            instance_visible_point_counts=np.asarray(instance_point_counts, dtype=np.int32),
            instance_visible_pixel_counts=np.asarray(instance_pixel_counts, dtype=np.int32),
        )
    np.savez_compressed(path, **payload)


AREA_BINS = (
    ("micro", 1, 32),
    ("small", 32, 64),
    ("medium", 64, 128),
    ("large", 128, 256),
    ("very_large", 256, None),
)


def mask_area_bin(pixels):
    """Give a readable size name to a processed 2D affordance mask."""
    if pixels <= 0:
        return "invisible"
    for name, lower, upper in AREA_BINS:
        if pixels >= lower and (upper is None or pixels < upper):
            return name

def mask_statistics(samples, affordance_labels):
    """Summarize unique mask sizes and class/frame supervision."""
    unique, native_unique, native_by_class_frame = {}, {}, {}
    for sample in samples:
        for instance in sample["instances"]:
            for frame_id, visible, pixels in zip(
                sample["frame_ids"], instance["visible"], instance["processed_mask_pixels"]
            ):
                key = (
                    sample["visit_id"], sample["video_id"], str(frame_id),
                    instance["affordance_label"],
                )
                unique[key] = int(pixels) if visible else 0
        for instance in sample.get("native_instances", []):
            for frame_id, present, pixels in zip(
                sample["frame_ids"], instance["mask_present"], instance["processed_mask_pixels"]
            ):
                key = sample["visit_id"], sample["video_id"], str(frame_id), instance["annot_id"]
                native_unique[key] = int(pixels) if present else 0
                if present:
                    class_key = sample["visit_id"], sample["video_id"], str(frame_id), instance["affordance_label"]
                    native_by_class_frame.setdefault(class_key, set()).add(instance["annot_id"])

    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]

    def summarize(values):
        """Summarize positive mask areas with percentiles and size bins."""
        positive = np.asarray([value for value in values if value > 0])
        if not len(positive):
            return {"num_positive": 0}
        return {
            "num_positive": len(positive),
            "percentiles_pixels": {
                f"p{p}": float(np.percentile(positive, p)) for p in percentiles
            },
            "area_bin_counts": dict(sorted(Counter(mask_area_bin(value) for value in positive).items())),
        }

    return {
        "unique_class_frame_targets": len(unique),
        "positive_class_frame_targets": sum(value > 0 for value in unique.values()),
        "positive_mask_area": summarize(unique.values()),
        "positive_mask_area_by_class": {
            label: summarize([
                value for key, value in unique.items() if key[-1] == label
            ])
            for label in affordance_labels
        },
        "unique_native_instance_frame_targets": len(native_unique),
        "positive_native_instance_frame_targets": sum(value > 0 for value in native_unique.values()),
        "positive_native_instance_mask_area": summarize(native_unique.values()),
        "multi_instance_class_frames": sum(len(annot_ids) > 1 for annot_ids in native_by_class_frame.values()),
        "max_same_class_instances_in_frame": max((len(annot_ids) for annot_ids in native_by_class_frame.values()), default=0),
    }

def payload(args, samples, video_status, statistics):
    """Assemble the final manifest and its reproducibility settings."""
    return {
        "dataset": "scenefun3d_affordance_mask_v1",
        "manifest_version": 2,
        "split": args.split,
        "num_samples": len(samples),
        "samples": samples,
        "affordance_labels": list(args.affordance_labels),
        "affordance_to_index": args.affordance_to_index,
        "affordance_text": args.affordance_text,
        "mask_statistics": statistics,
        "config": {
            "data_root": str(args.data_root),
            "num_views": args.num_views,
            "min_affordance_types": args.min_affordance_types,
            "max_affordance_types": args.max_affordance_types,
            "min_visible_views": args.min_visible_views,
            "min_invisible_views": 0,
            "min_transition_ratio": args.min_transition_ratio,
            "image_resolution": args.image_resolution,
            "image_mode": args.image_mode,
            "min_mask_pixels": args.min_mask_pixels,
            "area_bins": [list(row) for row in AREA_BINS],
            "min_visible_points": args.min_visible_points,
            "depth_rel_tol": args.depth_rel_tol,
            "depth_abs_tol": args.depth_abs_tol,
            "pose_diversity_weight": args.pose_diversity_weight,
            "mask_dilation_radius": args.mask_dilation_radius,
            "compact_mapping": args.compact_mapping,
            "balance_by_class": args.balance_by_class,
            "merge_same_affordance_regions": True,
            "per_instance_masks": True,
            "per_instance_mask_scope": "one packed native mask per selected annot_id and frame before class union",
            "per_instance_visibility": "same min_mask_pixels and min_visible_points thresholds as class unions; mask_present preserves weaker nonempty projections",
            "affordance_selection": "all_reliably_visible_types_in_selected_frames",
            "surface_correspondence": args.surface_correspondence,
            "surface_depth_rel_tol": args.surface_depth_rel_tol,
            "surface_depth_abs_tol": args.surface_depth_abs_tol,
            "surface_voxel_size": args.surface_voxel_size,
            "min_surface_views": args.min_surface_views,
            "surface_background_ratio": args.surface_background_ratio,
            "max_surface_points": args.max_surface_points,
            "excluded_visit_ids": args.excluded_visit_ids,
        },
        "video_status": video_status,
    }
