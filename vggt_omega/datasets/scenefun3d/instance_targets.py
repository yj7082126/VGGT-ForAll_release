"""Recover native SceneFun3D affordance instances for local evaluation."""

import numpy as np

from .affordance_dataset import project_region_depth_aware, resize_binary_mask_from_frame_info


def _scene_annotations(dataset, visit_id, cache):
    if visit_id not in cache:
        scan_xyz = np.asarray(dataset.parser.get_laser_scan(visit_id).points)
        crop_mask = dataset.parser.get_crop_mask(visit_id).astype(bool)
        annotations = dataset.parser.get_annotations(visit_id, group_excluded_points=False)
        annotation_map = {str(row["annot_id"]): row for row in annotations if row["label"] != "exclude"}
        cache[visit_id] = scan_xyz, crop_mask, annotation_map
    return cache[visit_id]


def recover_native_instance_targets(dataset, item, spec, depth_rel_tol, depth_abs_tol, dilation_radius,
                                    scene_cache={}, projection_cache={}):
    """Reproject each native ``annot_id`` and constrain it to its cached class union."""
    visit_id, video_id = str(item["visit_id"]), str(item["video_id"])
    scan_xyz, crop_mask, annotations = _scene_annotations(dataset, visit_id, scene_cache)
    group_masks = item["instances"]["masks"].numpy().astype(bool)
    frame_infos = item["frame_infos"]
    camera_to_world = item["camera_to_world"].numpy()
    entries, seen = [], {}
    for group_index, group in enumerate(spec["instances"]):
        label = group["affordance_label"]
        for annot_id in group.get("contributing_annot_ids", [group["annot_id"]]):
            annot_id = str(annot_id)
            if annot_id in seen and seen[annot_id] != label:
                raise ValueError(f"Conflicting labels for {visit_id}/{annot_id}: {seen[annot_id]} and {label}")
            if annot_id not in seen:
                entries.append({"annot_id": annot_id, "label": label, "group_index": group_index})
                seen[annot_id] = label

    masks = np.zeros((len(entries), len(item["frame_ids"]), *group_masks.shape[-2:]), dtype=bool)
    depth_map = dataset._depth_map(visit_id, video_id)
    native_intrinsics = item["native_intrinsics"].numpy()
    for frame_index, (frame_id, frame_info) in enumerate(zip(item["frame_ids"], frame_infos)):
        depth = None
        for instance_index, entry in enumerate(entries):
            annot_id, group_index = entry["annot_id"], entry["group_index"]
            key = (visit_id, video_id, str(frame_id), annot_id, group_masks.shape[-2], group_masks.shape[-1])
            if key not in projection_cache:
                if annot_id not in annotations:
                    raise KeyError(f"Manifest annot_id {visit_id}/{annot_id} is absent from native annotations")
                annotation = annotations[annot_id]
                if annotation["label"] != entry["label"]:
                    raise ValueError(f"Manifest/native label mismatch for {visit_id}/{annot_id}: {entry['label']} != {annotation['label']}")
                indices = np.asarray(annotation["indices"], dtype=np.int64)
                indices = indices[(indices >= 0) & (indices < len(scan_xyz))]
                indices = indices[crop_mask[indices]]
                if depth is None:
                    depth = dataset.parser.read_depth_frame(depth_map[str(frame_id)]).astype(np.float32)
                native, _, _ = project_region_depth_aware(
                    scan_xyz[indices], camera_to_world[frame_index], depth, native_intrinsics[frame_index],
                    depth_rel_tol=depth_rel_tol, depth_abs_tol=depth_abs_tol, dilation_radius=dilation_radius)
                resized = resize_binary_mask_from_frame_info(native, frame_info)
                projection_cache[key] = np.packbits(resized.reshape(-1)), resized.shape
            packed, shape = projection_cache[key]
            projected = np.unpackbits(packed, count=int(np.prod(shape))).reshape(shape).astype(bool)
            masks[instance_index, frame_index] = projected & group_masks[group_index, frame_index]

    attributed_pixels, group_pixels = 0, int(group_masks.sum())
    for group_index in range(len(group_masks)):
        indices = [index for index, entry in enumerate(entries) if entry["group_index"] == group_index]
        if indices:
            attributed_pixels += int(masks[indices].any(0).sum())
    overlap_pixels = int((masks.sum(0) > 1).sum())
    return masks, entries, {
        "cached_group_target_pixels": group_pixels,
        "attributed_instance_target_pixels": attributed_pixels,
        "target_attribution_recall": attributed_pixels / group_pixels if group_pixels else 1.0,
        "overlapping_instance_target_pixels": overlap_pixels,
    }


# Transitional alias for old notebooks. New code should use the explicit name above.
native_instance_masks = recover_native_instance_targets


__all__ = ["recover_native_instance_targets", "native_instance_masks"]
