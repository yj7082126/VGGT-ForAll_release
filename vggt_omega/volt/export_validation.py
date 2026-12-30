"""Export Type-2 Volt masks on a supplied scene or prepared validation scan."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .dataset import candidate_column, load_visit, read_shard, voxelize
from .train import DEFAULT_CHECKPOINT, DEFAULT_VOLT
from .validity import load_volt_state
from vggt_omega.evaluation.volt_crop_refinement import _merge_duplicates, fuse_volt_fragments, infer_candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-shard", type=Path, required=True, help="Saved v3 scene-global candidate shard")
    parser.add_argument("--scene-points", type=Path, help="Scene arrays: coord, color, normal, point_ids")
    parser.add_argument("--points-root", type=Path, default=Path("/data/datasets/scenefun3d/downloads_pointcept/val"))
    parser.add_argument("--volt-root", type=Path, default=DEFAULT_VOLT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, required=True, help="Writes strict/ and open/ scene roots")
    parser.add_argument("--timing-json", type=Path, help="Write model-ready timestamp and Pointcept scan-load time for pipeline timing")
    parser.add_argument("--padding-m", type=float, default=0.08)
    parser.add_argument("--anchor-radius-m", type=float, default=0.03)
    parser.add_argument("--link-m", type=float, default=0.02)
    parser.add_argument("--min-points", type=int, default=10)
    parser.add_argument("--duplicate-iou", type=float, default=0.5)
    parser.add_argument("--duplicate-containment", type=float, default=0.94,
                        help="After IoU merging, also union same-class masks covering this fraction of the smaller mask; 0 disables")
    parser.add_argument("--fragment-fusion", action=argparse.BooleanOptionalAction, default=True,
                        help="Fuse balanced overlapping or short-gap same-crop fragments after duplicate cleanup")
    parser.add_argument("--tta", action="store_true", help="Volt 13-transform voxel voting")
    args = parser.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("Volt inference requires a CUDA device")
    sys.path.insert(0, str(args.volt_root.resolve()))
    from pointcept.models import build_model
    from pointcept.utils.config import Config
    
    cfg = Config.fromfile(str(args.volt_root / "experiments/Volt_experiments/instance_segmentation/scenefun3d_volt_base/config.py"))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    state = checkpoint["ema_state_dict"] if "ema_state_dict" in checkpoint else checkpoint["state_dict"]
    if any(key.removeprefix("module.").startswith("instances.") for key in state):
        raise ValueError("This release supports semantic Volt checkpoints only")
    model = build_model(cfg.model).cuda().eval()
    load_volt_state(model, state)
    
    if args.timing_json: 
        torch.cuda.synchronize()
    model_ready = perf_counter()
    shard = read_shard(args.candidate_shard)
    rows = shard["candidates"]
    
    scene_load_start = perf_counter()
    if args.scene_points is not None:
        xyz = np.load(args.scene_points / "coord.npy", mmap_mode="r")
        color = np.load(args.scene_points / "color.npy", mmap_mode="r")
        normal = np.load(args.scene_points / "normal.npy", mmap_mode="r")
        point_ids = np.load(args.scene_points / "point_ids.npy", mmap_mode="r")
        assert np.array_equal(point_ids, shard["point_ids"])
        origin, grid_min, raw_grid, scene_grid, representatives = voxelize(xyz)
        scene = dict(xyz=xyz, color=color, normal=normal, faro_ids=point_ids,
                     origin=origin, grid_min=grid_min, scene_grid=scene_grid, representatives=representatives,
                     scene_patch=scene_grid // 5, raw_patch=raw_grid // 5,
                     minimum=np.asarray(xyz.min(0)), maximum=np.asarray(xyz.max(0)))
        scene_folder = Path()
    else:
        visit = str(shard["visit_id"])
        scene = load_visit(visit, args.points_root, None, shard, with_labels=False)
        scene_folder = Path("scenes") / visit
        
    scene_loading_s = perf_counter() - scene_load_start
    if args.timing_json: 
        torch.cuda.reset_peak_memory_stats()
    
    strict, open_discovery, diagnostics = [], [], []
    for row in rows:
        core = np.asarray(row["faro_array_indices"])[np.asarray(row["coarse_membership"], bool)]
        item = candidate_column(scene, row, args.padding_m, args.anchor_radius_m, labels=False, require_core=False)
        if item is None: 
            raise RuntimeError(f"No scene-aligned column for track {row['track_id']}")
        accepted, discovered, report = infer_candidate(model, scene, item, core, row["track_id"],
            row["confidence"], args.link_m, args.min_points, args.anchor_radius_m, cfg=cfg, tta=args.tta)
        strict.extend(accepted)
        open_discovery.extend(discovered)
        diagnostics.append(report)
        
    for name, instances in (("strict", strict), ("open", open_discovery)):
        merged, duplicates = _merge_duplicates(instances, args.duplicate_iou)
        
        if args.duplicate_containment:
            merged, contained = _merge_duplicates(merged, containment_threshold=args.duplicate_containment)
        else:
            contained = 0
        if args.fragment_fusion:
            merged, fragment_pairs = fuse_volt_fragments(merged, scene["xyz"], scene["faro_ids"])
        else:
            fragment_pairs = []
            
            
        folder = args.output / name / scene_folder
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(instances=merged,
                 diagnostic=dict(
                    candidates=len(rows), processed_candidates=len(diagnostics),
                    raw_masks=len(instances), duplicates=duplicates, tracks=diagnostics,
                    containment_merges=contained, duplicate_containment=args.duplicate_containment,
                    fragment_fusions=len(fragment_pairs), fragment_fusion=args.fragment_fusion,
                    tta=args.tta,
                    model_family="semantic",
                )
            ), 
            folder / "scene.pt")
    print(json.dumps(dict(candidates=len(diagnostics), strict_masks=len(strict), open_masks=len(open_discovery))), flush=True)
    if args.timing_json:
        torch.cuda.synchronize()
        args.timing_json.write_text(json.dumps(dict(model_ready_perf_counter=model_ready, scene_loading_s=scene_loading_s,
                                                   volt_peak_allocated_mb=torch.cuda.max_memory_allocated() / 2**20,
                                                   volt_peak_reserved_mb=torch.cuda.max_memory_reserved() / 2**20)))
    print(f"Saved scene export under {args.output}")


if __name__ == "__main__": main()
