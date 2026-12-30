"""SceneFun3D Task 1 mask export and native instance overlap filtering."""

from pathlib import Path

import numpy as np


TASK1_CLASS_IDS = {
    "rotate": 1, "key_press": 2, "tip_push": 3, "hook_pull": 4, "pinch_pull": 5,
    "hook_turn": 6, "foot_push": 7, "plug_in": 8, "unplug": 9,
}


def rle_vertex_indices(indices):
    """SceneFun3D/ScanNet++ RLE: 1-indexed start, run length, original scan order."""
    indices = np.unique(np.asarray(indices, dtype=np.int64))
    if not len(indices): return ""
    breaks = np.r_[0, np.flatnonzero(np.diff(indices) != 1) + 1, len(indices)]
    return " ".join(f"{indices[a] + 1} {b - a}" for a, b in zip(breaks[:-1], breaks[1:]))


def suppress_faro_instance_overlaps(instances, threshold=0.5, class_agnostic=False):
    """Rank masks by confidence and reject later masks covering the same Faro vertices."""
    kept, rejected = [], []
    for original_index, candidate in sorted(enumerate(instances), key=lambda item: (-float(item[1]["confidence"]), item[0])):
        duplicate = None
        for kept_index, prior in kept:
            if not class_agnostic and prior["label"] != candidate["label"]: continue
            common = len(np.intersect1d(prior["vertex_indices"], candidate["vertex_indices"], assume_unique=True))
            overlap = common / min(len(prior["vertex_indices"]), len(candidate["vertex_indices"]))
            if overlap >= threshold:
                duplicate = {"rejected_index": original_index, "kept_index": kept_index,
                             "label": candidate["label"], "kept_label": prior["label"], "overlap_of_smaller": overlap}
                break
        if duplicate is None: kept.append((original_index, candidate))
        else: rejected.append(duplicate)
    return [row for _, row in kept], rejected


def write_task1_visit(submission_dir, visit_id, instances, num_vertices):
    """Write only files accepted by the official Task 1 submission directory."""
    submission_dir = Path(submission_dir)
    mask_dir = submission_dir / "predicted_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    for old in mask_dir.glob(f"{visit_id}_*.txt"): old.unlink()
    rows = []
    for index, instance in enumerate(instances):
        vertices = np.asarray(instance["vertex_indices"], dtype=np.int64)
        if not len(vertices): continue
        if vertices.min() < 0 or vertices.max() >= num_vertices: raise ValueError("Predicted vertex index exceeds original Faro scan")
        name = f"{visit_id}_{index:03d}.txt"
        (mask_dir / name).write_text(rle_vertex_indices(vertices) + "\n")
        rows.append(f"predicted_masks/{name} {TASK1_CLASS_IDS[instance['label']]} {instance['confidence']:.6f}")
    (submission_dir / f"{visit_id}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
