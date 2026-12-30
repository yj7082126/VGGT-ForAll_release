"""Candidate-placed, full-height Volt crops on the native Faro surface."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from vggt_omega.volt.dataset import LABELS, candidate_column, voxelize
from vggt_omega.volt.semantic_inference import infer_tta
from vggt_omega.volt.validity import load_volt_state

def _components(xyz, active, link_m, min_points):
    if not len(active): return {}
    k = min(33, len(active))
    distance, neighbor = cKDTree(xyz[active]).query(xyz[active], k=k, workers=-1)
    src = np.repeat(np.arange(len(active)), k)
    dst = np.asarray(neighbor).reshape(-1)
    edge = (src != dst) & (np.asarray(distance).reshape(-1) <= link_m)
    graph = coo_matrix((np.ones(edge.sum(), np.uint8), (src[edge], dst[edge])), shape=(len(active), len(active)))
    _, assignment = connected_components(graph, directed=False)
    return {int(i): active[assignment == i] for i in np.unique(assignment) if (assignment == i).sum() >= min_points}


def _merge_duplicates(rows, threshold=None, containment_threshold=None):
    rows = sorted(rows, key=lambda r: -r["confidence"])
    merges = 0
    while True:
        pair = None
        for i, left in enumerate(rows):
            for j in range(i + 1, len(rows)):
                right = rows[j]
                if left["label"] != right["label"]: continue
                common = len(np.intersect1d(left["vertex_indices"], right["vertex_indices"]))
                union = len(left["vertex_indices"]) + len(right["vertex_indices"]) - common
                if common and ((threshold is not None and common / union >= threshold) or
                               (containment_threshold is not None and common / min(len(left["vertex_indices"]), len(right["vertex_indices"])) >= containment_threshold)):
                    pair = i, j
                    break
            if pair is not None: break
        if pair is None: break
        i, j = pair
        rows[i]["vertex_indices"] = np.union1d(rows[i]["vertex_indices"], rows[j]["vertex_indices"])
        rows[i]["confidence"] = max(rows[i]["confidence"], rows[j]["confidence"])
        for key in ("source_crop_ids", "source_track_ids"):
            rows[i][key] = sorted(set(rows[i][key] + rows[j][key]))
        rows.pop(j)
        merges += 1
    return rows, merges


def fuse_volt_fragments(rows, xyz, faro_ids, overlap_iou=0.38, min_size_ratio=0.55, gap_m=0.03, max_extent_m=0.15):
    """Join one same-class fragment pair per mask using overlap or nearby identical crop provenance."""
    faro_ids = np.asarray(faro_ids)
    xyz = np.asarray(xyz)
    proposals = []
    for i, left in enumerate(rows):
        a = np.asarray(left["vertex_indices"], np.int64)
        for j in range(i + 1, len(rows)):
            right = rows[j]
            if left["label"] != right["label"]: continue
            b = np.asarray(right["vertex_indices"], np.int64)
            ratio = min(len(a), len(b)) / max(len(a), len(b))
            if ratio < min_size_ratio: continue
            common = np.intersect1d(a, b).size
            iou = common / (len(a) + len(b) - common)
            same_crops = bool(left["source_crop_ids"]) and set(left["source_crop_ids"]) == set(right["source_crop_ids"])
            if iou < overlap_iou and (common or not same_crops): continue
            vertices = np.union1d(a, b)
            loc = np.searchsorted(faro_ids, vertices)
            assert (loc < len(faro_ids)).all() and np.array_equal(faro_ids[loc], vertices)
            points = xyz[loc]
            if np.max(np.ptp(points, axis=0)) > max_extent_m: continue
            if not common:
                a_xyz, b_xyz = xyz[np.searchsorted(faro_ids, a)], xyz[np.searchsorted(faro_ids, b)]
                if cKDTree(a_xyz).query(b_xyz, k=1)[0].min() > gap_m: continue
            proposals.append((max(left["confidence"], right["confidence"]), min(left["confidence"], right["confidence"]), iou, i, j))
    used, pairs = set(), []
    for _, _, _, i, j in sorted(proposals, reverse=True):
        if i in used or j in used: continue
        used.update((i, j)); pairs.append((i, j))
    absorbed = {j for _, j in pairs}
    merged = [{**row, "vertex_indices": np.asarray(row["vertex_indices"], np.int64).copy(),
               "source_crop_ids": list(row["source_crop_ids"]), "source_track_ids": list(row["source_track_ids"])}
              for row in rows]
    for i, j in pairs:
        merged[i]["vertex_indices"] = np.union1d(merged[i]["vertex_indices"], merged[j]["vertex_indices"])
        merged[i]["confidence"] = max(merged[i]["confidence"], merged[j]["confidence"])
        for key in ("source_crop_ids", "source_track_ids"):
            merged[i][key] = sorted(set(merged[i][key] + merged[j][key]))
    return [row for k, row in enumerate(merged) if k not in absorbed], pairs


def rerank_volt_narrow_instances(rows, candidates, faro_ids, weight=0.05):
    """Rank final masks by Volt confidence, source-crop agreement, VGGT support, and cross-class conflict."""
    if not weight: return rows
    by_id = {int(row["track_id"]): row for row in candidates}
    cores = {key: np.asarray(faro_ids[np.asarray(row["faro_array_indices"])[np.asarray(row["coarse_membership"], bool)]], np.int64)
             for key, row in by_id.items()}
    masks = [np.asarray(row["vertex_indices"], np.int64) for row in rows]
    original = [float(row.get("volt_pre_rerank_confidence", row["confidence"])) for row in rows]
    ranked = []
    for i, row in enumerate(rows):
        sources = [by_id[int(key)] for key in row["source_crop_ids"]]
        same = [source for source in sources if source["label"] == row["label"]]
        core_hit = any(np.intersect1d(masks[i], cores[int(source["track_id"])], assume_unique=True).size for source in same)
        agreement = min(np.log2(max(len(sources), 1)) / 2, 1.0)
        support = 1.0 if core_hit else 0.5 if same else 0.0
        conflict = max((np.intersect1d(masks[i], masks[j], assume_unique=True).size / min(len(masks[i]), len(masks[j]))
                        for j, other in enumerate(rows) if other["label"] != row["label"] and original[j] > original[i]), default=0.0)
        score = (original[i] + weight * (agreement + support - conflict) + weight) / (1 + 3 * weight)
        ranked.append({**row, "confidence": float(score), "volt_pre_rerank_confidence": original[i],
                       "volt_rerank_agreement": float(agreement), "volt_rerank_vggt_support": float(support),
                       "volt_rerank_cross_class_conflict": float(conflict)})
    return ranked


def infer_candidate(
    model, scene, item, core, track_id, confidence, link_m, min_points, anchor_radius_m, cfg=None, tta=False,
):
    """Segment all affordance classes within one scene-aligned candidate column."""
    device = next(model.parameters()).device
    keep = np.all((scene["raw_patch"] >= item["patch_low"])
                  & (scene["raw_patch"] <= item["patch_high"]), axis=1)
    main = np.flatnonzero(keep)
    xyz = np.asarray(scene["xyz"][main])
    if tta:
        probability, _, forward_voxels, fragments, transforms = infer_tta(
            model, cfg, xyz, np.asarray(scene["color"][main], np.float32),
            np.asarray(scene["normal"][main], np.float32),
        )
    else:
        inputs = {key: torch.from_numpy(np.ascontiguousarray(item[key])).to(device)
                  for key in ("coord", "grid_coord", "feat")}
        inputs["offset"] = torch.tensor([len(item["coord"])], dtype=torch.int32, device=device)
        with torch.inference_mode(), torch.autocast(
            device.type, enabled=device.type == "cuda", dtype=torch.float16,
        ):
            output = model(inputs)
        nearest = cKDTree(item["coord"]).query(xyz, workers=-1)[1]
        probability = output["seg_logits"].float().softmax(-1).cpu().numpy()[nearest]
        forward_voxels, fragments, transforms = len(item["coord"]), 1, 1
    anchor_distance = (cKDTree(np.asarray(scene["xyz"][core])).query(xyz, workers=-1)[0]
                       if len(core) else np.full(len(xyz), np.inf))
    predicted = probability.argmax(1)
    proposed = [
        (class_id, indices, float(probability[indices, class_id].mean()))
        for class_id in range(1, len(LABELS))
        for indices in _components(xyz, np.flatnonzero(predicted == class_id), link_m, min_points).values()
    ]
    rows, open_rows = [], []
    for class_id, indices, score in proposed:
        row = dict(label=LABELS[class_id], confidence=score,
                   vertex_indices=np.asarray(scene["faro_ids"][main[indices]], np.int64),
                   source_crop_ids=[int(track_id)], source_track_ids=[])
        open_rows.append(row.copy())
        if class_id == int(item["candidate_class"]) and (anchor_distance[indices] <= anchor_radius_m).any():
            rows.append({**row, "source_track_ids": [int(track_id)]})
    anchor_target_points = int(((predicted == int(item["candidate_class"]))
                                & (anchor_distance <= anchor_radius_m)).sum())
    diagnostic = dict(
        track_id=int(track_id), label=LABELS[int(item["candidate_class"])],
        coarse_count=int(item["coarse_count"]), input_voxels=len(item["coord"]), raw_points=len(main),
        forward_voxels=int(forward_voxels), fragments=int(fragments), transforms=int(transforms),
        anchor_target_points=anchor_target_points, associated_components=len(rows),
        open_components=len(open_rows), source_confidence=float(confidence), model_family="semantic",
    )
    return rows, open_rows, diagnostic


def refine_volt_narrow(
    scene, candidates, volt_root, checkpoint, device="cuda", tta=False, padding_m=0.08,
    link_m=0.02, min_points=10, duplicate_iou=0.50, duplicate_containment=0.94,
    fragment_fusion=True, capture_timing=False,
):
    """Refine in-memory scene candidates with one Volt model in the current Python process."""
    started = perf_counter()
    volt_root = Path(volt_root).resolve()
    sys.path.insert(0, str(volt_root))
    from pointcept.models import build_model
    from pointcept.utils.config import Config

    config = Config.fromfile(str(
        volt_root / "experiments/Volt_experiments/instance_segmentation/scenefun3d_volt_base/config.py",
    ))
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    state = saved["ema_state_dict"] if "ema_state_dict" in saved else saved["state_dict"]
    model = build_model(config.model).to(device).eval()
    load_volt_state(model, state)
    if capture_timing:
        torch.cuda.synchronize(device)
    model_ready = perf_counter()
    origin, grid_min, raw_grid, scene_grid, representatives = voxelize(scene["xyz"])
    scene = {**scene, "origin": origin, "grid_min": grid_min, "scene_grid": scene_grid,
             "representatives": representatives, "scene_patch": scene_grid // 5,
             "raw_patch": raw_grid // 5, "minimum": np.asarray(scene["xyz"].min(0)),
             "maximum": np.asarray(scene["xyz"].max(0))}
    scene_loading_s = perf_counter() - model_ready
    if capture_timing:
        torch.cuda.reset_peak_memory_stats(device)
    strict, open_discovery, tracks = [], [], []
    for row in candidates:
        core = np.asarray(row["faro_array_indices"])[np.asarray(row["coarse_membership"], bool)]
        item = candidate_column(scene, row, padding_m, 0.03, labels=False, require_core=False)
        accepted, discovered, report = infer_candidate(
            model, scene, item, core, row["track_id"], row["confidence"], link_m, min_points,
            0.03, cfg=config, tta=tta,
        )
        strict.extend(accepted)
        open_discovery.extend(discovered)
        tracks.append(report)
    refined = {}
    for name, instances in (("strict", strict), ("open", open_discovery)):
        merged, duplicates = _merge_duplicates(instances, duplicate_iou)
        merged, contained = (_merge_duplicates(merged, containment_threshold=duplicate_containment)
                             if duplicate_containment else (merged, 0))
        merged, fragment_pairs = (fuse_volt_fragments(merged, scene["xyz"], scene["faro_ids"])
                                  if fragment_fusion else (merged, []))
        refined[name] = dict(
            instances=merged, diagnostic=dict(
                candidates=len(candidates), processed_candidates=len(tracks), raw_masks=len(instances),
                duplicates=duplicates, tracks=tracks, containment_merges=contained,
                duplicate_containment=duplicate_containment, fragment_fusions=len(fragment_pairs),
                fragment_fusion=fragment_fusion, tta=tta, model_family="semantic",
            ),
        )
    diagnostic = {
        **refined["open"]["diagnostic"], "strict_masks": len(refined["strict"]["instances"]),
        "empty_core_tracks": [row["track_id"] for row in tracks if not row["coarse_count"]],
        "refined_instances": len(refined["open"]["instances"]), "output_policy": "open_all_classes",
    }
    if capture_timing:
        diagnostic.update(
            volt_model_setup_s=model_ready - started, volt_scan_loading_s=scene_loading_s,
            volt_peak_allocated_mb=torch.cuda.max_memory_allocated(device) / 2**20,
            volt_peak_reserved_mb=torch.cuda.max_memory_reserved(device) / 2**20,
        )
    return refined["open"]["instances"], diagnostic
