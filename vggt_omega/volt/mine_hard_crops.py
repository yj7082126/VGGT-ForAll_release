"""Mine exact-v3 training crops with a saved semantic Volt checkpoint.

Uses one semantic pass and the same 2 cm, ten-point open components as crop
development evaluation. The result is a training subset, not a scene AP score.
Run with torchrun in the shared vggt-forall environment for multi-GPU mining.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .validity import components, load_volt_state
from .train import DEFAULT_VOLT, LABELS, load_example


def score_crop(model, folder, row, device, min_gt_points=10, fp_confidence=0.5):
    sample = load_example(folder, row, device, need_anchor=False, need_instance=True)
    inputs = {key: sample[key] for key in ("coord", "grid_coord", "feat", "offset")}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        logits = model(inputs)["seg_logits"]
    probabilities = logits.float().softmax(-1).cpu().numpy()
    prediction = probabilities.argmax(-1)
    xyz = sample["coord"].cpu().numpy()
    segment = sample["segment"].cpu().numpy()
    instance = sample["instance"].cpu().numpy()
    gt_records, pred_records = [], []
    for class_id in range(1, len(LABELS)):
        target = (segment == class_id) & (instance >= 0)
        ids, sizes = np.unique(instance[target], return_counts=True)
        kept = sizes >= min_gt_points
        ids, sizes = ids[kept], sizes[kept]
        found = components(xyz, prediction, class_id)
        best = np.zeros(len(ids), np.float32)
        for points in found:
            overlap = np.array([np.count_nonzero(target[points] & (instance[points] == target_id)) for target_id in ids])
            ious = overlap / np.maximum(len(points) + sizes - overlap, 1)
            best = np.maximum(best, ious)
            valid = segment[points] >= 0
            confidence = float(probabilities[points[valid], class_id].mean()) if valid.any() else 0.0
            pred_records.append(dict(class_id=class_id, points=len(points), confidence=round(confidence, 4),
                                     best_iou=round(float(ious.max()), 4) if len(ious) else 0.0,
                                     valid_points=int(valid.sum()), ignored_points=int((~valid).sum())))
        gt_records.extend(dict(class_id=class_id, instance_id=int(target_id), points=int(size), best_iou=round(float(iou), 4))
                          for target_id, size, iou in zip(ids, sizes, best))
    near = sum(0.25 <= gt["best_iou"] < 0.5 for gt in gt_records)
    missed = sum(gt["best_iou"] < 0.25 for gt in gt_records)
    hard_fp = sum(pred["best_iou"] < 0.25 and pred["confidence"] >= fp_confidence and
                  pred["valid_points"] >= 10 and pred["valid_points"] >= pred["ignored_points"]
                  for pred in pred_records)
    return dict(file=row["file"], visit_id=row["visit_id"], track_id=row["track_id"],
                near_miss=near, missed_gt=missed, hard_fp=hard_fp,
                gt=gt_records, predictions=pred_records)


def select_subset(rows, details, replay_positive=0.25, replay_negative=0.10, seed=42):
    by_file = {row["file"]: row for row in details}
    rng = random.Random(seed)
    selected, reasons = [], {}
    for row in rows:
        detail = by_file[row["file"]]
        reason = [name for name in ("near_miss", "missed_gt", "hard_fp") if detail[name]]
        if any(gt["class_id"] == LABELS.index("foot_push") for gt in detail["gt"]): reason.append("foot_push_replay")
        if not reason and rng.random() < (replay_positive if detail["gt"] else replay_negative): reason.append("easy_replay")
        if reason:
            selected.append(row)
            for name in reason: reasons[name] = reasons.get(name, 0) + 1
    return selected, reasons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--volt-root", type=Path, default=DEFAULT_VOLT)
    parser.add_argument("--replay-positive", type=float, default=0.25)
    parser.add_argument("--replay-negative", type=float, default=0.10)
    parser.add_argument("--fp-confidence", type=float, default=0.5)
    parser.add_argument("--min-gt-points", type=int, default=10)
    args = parser.parse_args()
    rank, world_size = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    if world_size > 1: dist.init_process_group("nccl")
    source = json.loads((args.data / "manifest.json").read_text())
    assert source["selection_mode"] == "v3" and source["padding_m"] == 0.08
    rows = [row for row in source["rows"] if row.get("variant") == 0]
    sys.path.insert(0, str(args.volt_root.resolve()))
    from pointcept.models import build_model
    from pointcept.utils.config import Config
    cfg = Config.fromfile(str(args.volt_root / "experiments/Volt_experiments/instance_segmentation/scenefun3d_volt_base/config.py"))
    model = build_model(cfg.model).cuda().eval()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    checkpoint_step = int(saved["step"])
    state = saved["ema_state_dict"] if "ema_state_dict" in saved else saved["state_dict"]
    load_volt_state(model, state)
    del saved, state
    details = []
    for i, row in enumerate(rows[rank::world_size]):
        details.append(score_crop(model, args.data, row, torch.device("cuda", local_rank), args.min_gt_points, args.fp_confidence))
        if (i + 1) % 250 == 0: print(f"rank {rank}: {i + 1}/{len(rows[rank::world_size])} crops", flush=True)
    if world_size > 1:
        gathered = [None] * world_size if rank == 0 else None
        dist.gather_object(details, gathered, dst=0)
        if rank == 0: details = [item for part in gathered for item in part]
    if rank == 0:
        selected, reasons = select_subset(rows, details, args.replay_positive, args.replay_negative)
        args.output.mkdir(parents=True, exist_ok=True)
        source_prefix = os.path.relpath(args.data.resolve(), args.output.resolve())
        by_file = {item["file"]: item for item in details}
        output_rows = [{**row, "file": f"{source_prefix}/{row['file']}", "source_file": row["file"],
                        "mining": {key: by_file[row["file"]][key] for key in ("near_miss", "missed_gt", "hard_fp")}}
                       for row in selected]
        metadata = {key: value for key, value in source.items() if key not in ("rows", "skipped")}
        metadata.update(rows=output_rows, source_manifest=str((args.data / "manifest.json").resolve()),
                        source_builder_skipped=source.get("skipped", {}),
                        source_bounds={"saved_exact": len(output_rows), "crop_point_extrema": 0},
                        translation_xy_m=0.0, translation_variants=0,
                        mining_checkpoint=str(args.checkpoint.resolve()), mining_model_step=checkpoint_step,
                        mining_protocol="one_pass_open_components_2cm_10points_voxel_iou",
                        mining_replay_positive=args.replay_positive, mining_replay_negative=args.replay_negative,
                        mining_fp_confidence=args.fp_confidence, mining_min_gt_points=args.min_gt_points,
                        mining_counts={"source_exact_rows": len(rows), "selected_rows": len(selected), **reasons})
        (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2))
        (args.output / "mining_details.json").write_text(json.dumps(dict(checkpoint=str(args.checkpoint), rows=details), indent=2))
        print(json.dumps(metadata["mining_counts"]), flush=True)
    if world_size > 1: dist.destroy_process_group()


if __name__ == "__main__": main()
