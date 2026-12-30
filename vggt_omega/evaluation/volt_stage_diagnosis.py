"""Audit saved SceneFun3D scene-global predictions against Volt on identical visits."""

import json
import csv
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from vggt_omega.datasets.scenefun3d.parser import DataParser
from vggt_omega.evaluation.instance_ap import accumulate_instances, instance_iou, make_instance_accumulator, match_instances, summarize_instance_accumulator
from vggt_omega.evaluation.visit_scene_evaluation import native_visit_targets, build_visit_visualization_stages, match_processed_crop_boxes

ROOT = Path("outputs/scenefun3d/visit_identity_stage2/validation/pose_cover_target_0p990_max_000/scene_global")
VOLT = Path("../Volt/outputs/scenefun3d_tta/ba3d9b1dea61f40b")
POINTCEPT = Path("/data/datasets/scenefun3d/downloads_pointcept/val")
DATA = Path("/data/datasets/scenefun3d/downloads")
VOLT_LABELS = ["rotate", "key_press", "tip_push", "hook_pull", "pinch_pull", "hook_turn", "foot_push", "plug_in", "unplug"]


def predicted(rows, visit, excluded):
    return [{"sample_id": visit, "label": row["label"], "confidence": float(row["confidence"]),
             "voxels": frozenset(np.asarray(row["vertex_indices"], dtype=np.int64).tolist())}
            for row in rows if len(row["vertex_indices"])]


def count(predictions, targets):
    decisions, matched = match_instances(predictions, targets, 0.5)
    return {"pred": len(predictions), "tp": len(matched), "fp": len(decisions) - len(matched),
            "fn": len(targets) - len(matched)}, matched


def volt_predictions(visit, mode, volt_root, pointcept_root):
    with np.load(volt_root / mode / f"{visit}.npz") as saved:
        ids = saved["point_instance"]
        classes, scores = saved["classes"], saved["scores"]
    raw_ids = np.flatnonzero(np.load(pointcept_root / visit / "crop_mask.npy"))
    assert len(ids) == len(raw_ids)
    order = np.argsort(ids, kind="stable"); sorted_ids = ids[order]
    starts = np.searchsorted(sorted_ids, np.arange(len(classes)), side="left")
    ends = np.searchsorted(sorted_ids, np.arange(len(classes)), side="right")
    return [{"sample_id": visit, "label": VOLT_LABELS[int(classes[i]) - 1], "confidence": float(scores[i]),
             "voxels": frozenset(raw_ids[order[starts[i]:ends[i]]].tolist())}
            for i in range(len(classes))]


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--root", type=Path, help="Scene-global export directory containing scenes/")
    source.add_argument("--analysis_index", type=Path, help="Validation analysis index; use its parent as the export directory and its visit list")
    cli.add_argument("visits", nargs="*", help="Optional visit IDs; default is the index visits or all validation visits")
    cli.add_argument("--volt_root", type=Path, default=VOLT)
    cli.add_argument("--pointcept_root", type=Path, default=POINTCEPT)
    cli.add_argument("--data_root", type=Path, default=DATA)
    args = cli.parse_args(argv)
    root = args.analysis_index.parent if args.analysis_index else args.root or ROOT
    parser = DataParser(str(args.data_root), "val")
    visits = args.visits or ([str(row["visit_id"]) for row in json.loads(args.analysis_index.read_text())["visits"]]
                             if args.analysis_index else sorted(parser.get_visits()))
    output = root / (f"all30_stage_diagnosis_{visits[0]}_{visits[-1]}.json" if args.visits else "all30_stage_diagnosis.json")
    first = torch.load(root / "scenes" / visits[0] / "scene.pt", map_location="cpu", weights_only=False)
    labels = first["labels"]
    has_unsplit = "unsplit" in first.get("ablation_instances", {})
    stages_to_score = ("coarse", "unsplit", "final", "volt_base", "volt_tta") if has_unsplit else ("coarse", "final", "volt_base", "volt_tta")
    pools = {name: make_instance_accumulator(labels, "mask3d") for name in stages_to_score}
    oracle_matches, gt_counts = Counter(), Counter()
    results = []
    for index, visit in enumerate(visits, 1):
        path = root / "scenes" / visit / "scene.pt"
        scene = torch.load(path, map_location="cpu", weights_only=False)
        if ("unsplit" in scene.get("ablation_instances", {})) != has_unsplit:
            raise ValueError(f"Mixed unsplit-stage availability in {root}: {visit}")
        targets, excluded = native_visit_targets(parser, visit, labels)
        stages = build_visit_visualization_stages(path, args.data_root)
        crops = stages["processed_instances"]
        crop_decisions, crop_missed = match_processed_crop_boxes(crops, targets, 0.5)
        row = {"visit": visit, "gt": len(targets), 
               "frames": scene["postprocessing"]["scene_global_diagnostic"]["unique_frames"],
               "proposals": scene["postprocessing"]["scene_global_diagnostic"]["proposals"],
               "spatial_groups": scene["postprocessing"]["scene_global_diagnostic"]["spatial_groups"],
               "selected_groups": scene["postprocessing"]["scene_global_diagnostic"]["selected_groups"],
               "crop": {"pred": len(crops), "tp": len(crops) - sum(x["status"] == "FP" for x in crop_decisions),
                        "fp": sum(x["status"] == "FP" for x in crop_decisions), "fn": len(crop_missed)}}
        branch = {"coarse": predicted(crops, visit, excluded),
                  "final": predicted(scene["instances"], visit, excluded),
                  "volt_base": volt_predictions(visit, "base", args.volt_root, args.pointcept_root),
                  "volt_tta": volt_predictions(visit, "tta", args.volt_root, args.pointcept_root)}
        if has_unsplit: branch["unsplit"] = predicted(scene["ablation_instances"]["unsplit"], visit, excluded)
        for name, predictions in branch.items():
            row[name], _ = count(predictions, targets)
            accumulate_instances(pools[name], predictions, targets, labels)
        for label in labels:
            target_class = [t for t in targets if t["label"] == label]
            prediction_class = [p for p in branch["final"] if p["label"] == label]
            gt_counts[label] += len(target_class)
            edges = [(i, j) for i, p in enumerate(prediction_class) for j, t in enumerate(target_class) if instance_iou(p, t) > 0.5]
            if edges:
                rows, cols = zip(*edges)
                adjacency = csr_matrix((np.ones(len(edges), dtype=np.int8), (rows, cols)), shape=(len(prediction_class), len(target_class)))
                oracle_matches[label] += int(np.count_nonzero(maximum_bipartite_matching(adjacency, perm_type="column") != -1))
        gt_rows = []
        for target in targets:
            cls = target["label"]
            direct = set(stages["initial_class_vertex_indices"][cls].tolist())
            crop_coverage = max((len(target["voxels"] & set(c["crop_vertex_indices"].tolist())) / len(target["voxels"])
                                 for c in crops if c["label"] == cls), default=0.0)
            best = {name: max((instance_iou(p, target) for p in predictions if p["label"] == cls), default=0.0)
                    for name, predictions in branch.items()}
            gt_rows.append({"annot_id": target["annot_id"], "label": cls,
                            "direct_fraction": len(direct & target["voxels"]) / len(target["voxels"]),
                            "best_crop_coverage": crop_coverage, "best_iou": best})
        row["gt_trace"] = gt_rows
        results.append(row)
        output.write_text(json.dumps({"visits": results}, indent=2))
        print(f"{index}/{len(visits)} {visit}: GT {len(targets)}, crop {row['crop']}, final {row['final']}, Volt-TTA {row['volt_tta']}", flush=True)
    pooled = {name: summarize_instance_accumulator(pool) for name, pool in pools.items()}
    for value in pooled.values():
        value["class_macro"] = {key: float(np.nanmean([c[key] for c in value["per_class_diagnostic"].values()]))
                                for key in ("AP_percent", "AP50_percent", "AP25_percent", "AR_percent", "AR50_percent", "AR25_percent")}
    oracle = {label: {"gt": gt_counts[label], "matchable": oracle_matches[label],
                      "max_AP50_percent": 100 * oracle_matches[label] / gt_counts[label] if gt_counts[label] else 0.0} for label in labels}
    output.write_text(json.dumps({"protocol": "native-Faro visits; strict IoU>threshold, crop=50% GT coverage; AR averages 0.50:0.05:0.90 without detection cap",
                               "visits": results, "pooled": pooled, "fixed_mask_oracle": oracle,
                               "fixed_mask_macro_AP50_ceiling": float(np.mean([x["max_AP50_percent"] for x in oracle.values()]))}, indent=2))
    with output.with_suffix(".csv").open("w", newline="") as handle:
        fields = ["visit", "gt", "windows", "frames", "proposals", "spatial_groups", "selected_groups"]
        fields += [f"{stage}_{metric}" for stage in ("crop", *stages_to_score) for metric in ("pred", "tp", "fp", "fn")]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for row in results:
            writer.writerow({**{key: row[key] for key in fields[:7]}, **{f"{stage}_{metric}": row[stage][metric]
                             for stage in ("crop", *stages_to_score) for metric in ("pred", "tp", "fp", "fn")}})
    print("Saved", output, flush=True)


