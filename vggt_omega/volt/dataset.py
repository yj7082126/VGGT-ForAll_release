"""Build prediction-defined, scene-aligned Volt columns from saved training shards."""

import gzip
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree


LABELS = ("background", "rotate", "key_press", "tip_push", "hook_pull", "pinch_pull", "hook_turn", "foot_push", "plug_in", "unplug")
DEFAULT_POINTS = Path("/data/datasets/scenefun3d/downloads_pointcept/train")
DEFAULT_NATIVE = Path("/data/datasets/scenefun3d/downloads")


def voxelize(xyz):
    """Match the probe's full-scene 1 cm FNV representative selection."""
    minimum, maximum = xyz.min(0), xyz.max(0)
    origin = np.array([(minimum[0] + maximum[0]) / 2, (minimum[1] + maximum[1]) / 2, minimum[2]], np.float32)
    raw_grid = np.floor((xyz - origin) / 0.01).astype(np.int32)
    grid_min = raw_grid.min(0); raw_grid -= grid_min
    key = np.full(len(raw_grid), 14695981039346656037, np.uint64)
    for axis in range(3):
        key *= np.uint64(1099511628211); key ^= raw_grid[:, axis].astype(np.uint64)
    order = np.argsort(key)
    _, count = np.unique(key[order], return_counts=True)
    representatives = order[np.cumsum(np.r_[0, count[:-1]])]
    return origin, grid_min, raw_grid, raw_grid[representatives], representatives


def patch_bounds(low, high, origin, grid_min):
    low_grid = np.floor((low - origin) / 0.01).astype(np.int32) - grid_min
    high_grid = np.floor((high - origin) / 0.01).astype(np.int32) - grid_min
    return low_grid // 5, high_grid // 5


def load_visit(visit_id, points_root, native_root, shard=None, with_labels=True):
    folder = points_root / visit_id
    xyz = np.load(folder / "coord.npy", mmap_mode="r")
    color = np.load(folder / "color.npy", mmap_mode="r")
    normal = np.load(folder / "normal.npy", mmap_mode="r")
    segment = np.asarray(np.load(folder / "segment.npy", mmap_mode="r")).copy() if with_labels else None
    instance = np.load(folder / "instance.npy", mmap_mode="r") if with_labels else None
    faro_ids = (np.flatnonzero(np.load(folder / "crop_mask.npy", mmap_mode="r")) if (folder / "crop_mask.npy").exists()
                else np.arange(len(xyz), dtype=np.int64))
    if shard is not None: assert np.array_equal(faro_ids, shard["faro_vertex_indices"]), f"Faro mapping differs: {visit_id}"
    if with_labels and native_root is not None:
        annotations = json.loads((native_root / visit_id / f"{visit_id}_annotations.json").read_text())["annotations"]
        excluded = np.concatenate([np.asarray(row["indices"], np.int64) for row in annotations if row["label"] == "exclude"]) if any(row["label"] == "exclude" for row in annotations) else np.empty(0, np.int64)
        segment[np.isin(faro_ids, excluded)] = -1
    origin, grid_min, raw_grid, scene_grid, representatives = voxelize(xyz)
    target_indices = {class_id: np.flatnonzero((segment == class_id) & (instance >= 0)) for class_id in range(1, len(LABELS))} if with_labels else {}
    return dict(xyz=xyz, color=color, normal=normal, segment=segment, instance=instance,
                faro_ids=faro_ids, origin=origin, grid_min=grid_min, scene_grid=scene_grid,
                representatives=representatives, scene_patch=scene_grid // 5, raw_patch=raw_grid // 5,
                target_indices=target_indices,
                minimum=np.asarray(xyz.min(0)), maximum=np.asarray(xyz.max(0)))


def candidate_column(scene, candidate, padding_m=0.08, anchor_radius_m=0.03, labels=True, require_core=True):
    """Select complete original patches; only the grid origin changes for crop RoPE."""
    crop_ids = np.asarray(candidate["full_crop_array_indices"], np.int64)
    source_ids = np.asarray(candidate["faro_array_indices"], np.int64)
    coarse_ids = source_ids[np.asarray(candidate["coarse_membership"], bool)]
    if not len(crop_ids) or (require_core and not len(coarse_ids)): return None
    xyz = scene["xyz"]
    low = np.asarray(candidate["crop_low"], np.float32).copy() if "crop_low" in candidate else np.asarray(xyz[crop_ids].min(0))
    high = np.asarray(candidate["crop_high"], np.float32).copy() if "crop_high" in candidate else np.asarray(xyz[crop_ids].max(0))
    extra = padding_m - 0.08
    assert extra >= 0, "Saved candidate crops already have 0.08 m padding"
    low[:2] -= extra; high[:2] += extra
    low[2], high[2] = scene["minimum"][2], scene["maximum"][2]
    patch_low, patch_high = patch_bounds(low, high, scene["origin"], scene["grid_min"])
    keep = np.all((scene["scene_patch"] >= patch_low) & (scene["scene_patch"] <= patch_high), axis=1)
    selected = scene["representatives"][keep]
    if not len(selected): return None
    grid = scene["scene_grid"][keep] - 5 * patch_low
    assert np.array_equal(grid % 5, scene["scene_grid"][keep] % 5)
    coarse_xyz = np.asarray(xyz[coarse_ids])
    target_class = LABELS.index(candidate["label"])
    distances = cKDTree(coarse_xyz).query(np.asarray(xyz[selected]), workers=-1)[0] if len(coarse_xyz) else np.full(len(selected), np.inf)
    anchor = distances <= anchor_radius_m
    if require_core and not anchor.any(): return None
    segment = scene["segment"][selected].astype(np.int16) if labels else np.full(len(selected), -1, np.int16)
    instance = np.asarray(scene["instance"][selected], np.int16).copy() if labels else np.full(len(selected), -1, np.int16)
    instance[segment <= 0] = -1
    associated, associated_ids, target = -1, np.empty(0, np.int16), np.zeros(len(selected), bool)
    if labels:
        # Association is based on the prediction's coarse support, never on another
        # same-class instance merely present elsewhere in the full-height column.
        class_targets = scene["target_indices"][target_class]
        raw_xy = np.all((xyz[class_targets, :2] >= low[:2]) & (xyz[class_targets, :2] <= high[:2]), axis=1)
        raw_target = class_targets[raw_xy]
        if len(raw_target) and len(coarse_xyz):
            nearest = cKDTree(coarse_xyz).query(np.asarray(xyz[raw_target]), workers=-1)[0]
            ids, counts = np.unique(scene["instance"][raw_target[nearest <= anchor_radius_m]], return_counts=True)
            if len(ids):
                associated = int(ids[counts.argmax()])
                associated_ids = ids.astype(np.int16)
        target = (segment == target_class) & np.isin(instance, associated_ids) if len(associated_ids) else target
        # A positive native instance erased by voxel representative sampling cannot
        # be trained as an empty candidate; retain it as a reported skipped case.
        if associated >= 0 and not target.any(): return None
    positive = associated >= 0
    feat = np.concatenate((scene["color"][selected].astype(np.float32) / 255,
                           scene["normal"][selected].astype(np.float32)), axis=1)
    return dict(coord=np.asarray(xyz[selected], np.float32), grid_coord=np.asarray(grid, np.int32), feat=feat,
                segment=segment, instance=instance, anchor=anchor, target=target,
                candidate_class=np.int16(target_class), positive=np.bool_(positive),
                associated_instance=np.int16(associated), associated_instances=associated_ids,
                selected=selected.astype(np.int32),
                patch_low=patch_low, patch_high=patch_high,
                crop_low=low, crop_high=high, coarse_count=np.int32(len(coarse_ids)))


def read_shard(path):
    with gzip.open(path, "rb") as stream: return torch.load(stream, map_location="cpu", weights_only=False)


