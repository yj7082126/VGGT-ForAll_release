"""Time released full-scene Volt and merged-LoRA crop Volt on one Faro visit.

Only the Volt stages are timed. The scene and prediction-defined candidates are
loaded first; model loading, VGGT, matching, and report generation are excluded.
"""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
from .dataset import candidate_column, load_visit, read_shard
from .semantic_inference import infer_tta
from .validity import load_volt_state
from .train import DEFAULT_CHECKPOINT


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visit", default="421393")
    parser.add_argument("--shards", type=Path, default=ROOT / "outputs/vggt-forall_dagger/evaluation/validation-20k/candidates")
    parser.add_argument("--points-root", type=Path, default=Path("/data/datasets/scenefun3d/downloads_pointcept/val"))
    parser.add_argument("--volt-root", type=Path, default=ROOT / "Volt")
    parser.add_argument("--crop-checkpoint", type=Path, default=ROOT / "checkpoints/vggt_forall_dagger.pth")
    parser.add_argument("--full-checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Original Volt")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/scenefun3d/volt_efficiency/421393.json")
    parser.add_argument("--repeats", type=int, default=1)
    return parser.parse_args()


class ForwardMeter(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model, self.calls = model, []

    def forward(self, inputs):
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        output = self.model(inputs)
        end.record()
        torch.cuda.synchronize()
        self.calls.append(dict(voxels=len(inputs["coord"]), gpu_ms=start.elapsed_time(end),
                               before_mb=before / 2**20, peak_mb=torch.cuda.max_memory_allocated() / 2**20,
                               extra_peak_mb=(torch.cuda.max_memory_allocated() - before) / 2**20,
                               reserved_peak_mb=torch.cuda.max_memory_reserved() / 2**20))
        return output


def load_model(cfg, checkpoint_path, crop=False):
    from pointcept.models import build_model
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    use_ema = "ema_state_dict" in checkpoint and (crop or cfg.use_ema)
    state = checkpoint["ema_state_dict" if use_ema else "state_dict"]
    model = build_model(cfg.model).cuda().eval()
    load_volt_state(model, state)
    del checkpoint, state
    return ForwardMeter(model)


def direct_crop(model, item):
    inputs = {key: torch.from_numpy(np.ascontiguousarray(item[key])).cuda() for key in ("coord", "grid_coord", "feat")}
    inputs["offset"] = torch.tensor([len(item["coord"])], dtype=torch.int32, device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        probability = model(inputs)["seg_logits"].float().softmax(-1).cpu().numpy()
    return probability


def measure(name, model, run):
    model.calls.clear()
    torch.cuda.synchronize()
    start = perf_counter()
    crop_rows = run()
    torch.cuda.synchronize()
    wall_s = perf_counter() - start
    calls = model.calls
    result = dict(wall_s=wall_s, gpu_forward_s=sum(row["gpu_ms"] for row in calls) / 1000,
                  forwards=len(calls), forward_voxel_exposures=sum(row["voxels"] for row in calls),
                  max_forward_voxels=max(row["voxels"] for row in calls),
                  peak_allocated_mb=max(row["peak_mb"] for row in calls),
                  peak_reserved_mb=max(row["reserved_peak_mb"] for row in calls),
                  peak_extra_forward_mb=max(row["extra_peak_mb"] for row in calls),
                  per_crop=crop_rows)
    print(json.dumps({"stage": name, **{key: value for key, value in result.items() if key != "per_crop"}}), flush=True)
    return result


def main():
    args = parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required for time and VRAM measurements")
    sys.path.insert(0, str(args.volt_root.resolve()))
    from pointcept.utils.config import Config
    cfg = Config.fromfile(str(args.volt_root / "experiments/Volt_experiments/instance_segmentation/scenefun3d_volt_base/config.py"))
    shard = read_shard(args.shards / f"{args.visit}.pt.gz")
    scene = load_visit(args.visit, args.points_root, None, shard=shard, with_labels=False)
    items = [(row, candidate_column(scene, row, labels=False, require_core=False)) for row in shard["candidates"]]
    items = [(row, item) for row, item in items if item is not None]
    full_xyz = np.asarray(scene["xyz"], np.float32)
    full_rgb = np.asarray(scene["color"], np.float32)
    full_normal = np.asarray(scene["normal"], np.float32)
    config_path = args.volt_root / "experiments/Volt_experiments/instance_segmentation/scenefun3d_volt_base/config.py"
    one_aug = Config.fromfile(str(config_path))
    one_aug.data.test.test_cfg.aug_transform = one_aug.data.test.test_cfg.aug_transform[:1]
    full_tta_cfg = Config.fromfile(str(config_path))
    result = dict(visit=args.visit, raw_full_points=len(full_xyz), candidates=len(items), repeats=args.repeats,
                  full_checkpoint=str(args.full_checkpoint), crop_checkpoint=str(args.crop_checkpoint),
                  measurement="Volt stage only; model loading and VGGT excluded; sequential TTA fragments",
                  trials=[])

    def crop_run(model, tta):
        rows = []
        for row, item in items:
            before, start = len(model.calls), perf_counter()
            if tta:
                keep = np.flatnonzero(np.all((scene["raw_patch"] >= item["patch_low"]) & (scene["raw_patch"] <= item["patch_high"]), axis=1))
                probability, _, _, _, _ = infer_tta(model, full_tta_cfg, np.asarray(scene["xyz"][keep]),
                                                     np.asarray(scene["color"][keep], np.float32), np.asarray(scene["normal"][keep], np.float32))
                raw_points = len(keep)
            else:
                probability = direct_crop(model, item)
                raw_points = int(np.count_nonzero(np.all((scene["raw_patch"] >= item["patch_low"]) & (scene["raw_patch"] <= item["patch_high"]), axis=1)))
            torch.cuda.synchronize()
            calls = model.calls[before:]
            rows.append(dict(track_id=int(row["track_id"]), raw_points=raw_points, wall_s=perf_counter() - start,
                             gpu_forward_s=sum(call["gpu_ms"] for call in calls) / 1000, forwards=len(calls),
                             forward_voxel_exposures=sum(call["voxels"] for call in calls),
                             peak_allocated_mb=max(call["peak_mb"] for call in calls)))
            del probability
        return rows

    for repeat in range(args.repeats):
        for kind, checkpoint in (("full", args.full_checkpoint),
                                 ("crop", args.crop_checkpoint)):
            model = load_model(cfg, checkpoint, crop=kind == "crop")
            direct_crop(model, items[len(items) // 2][1])  # compile kernels before timed passes
            for tta in (False, True):
                if kind == "full":
                    selected_cfg = full_tta_cfg if tta else one_aug
                    run = lambda config=selected_cfg, network=model: (infer_tta(network, config, full_xyz, full_rgb, full_normal), [])[1]
                else:
                    run = lambda use_tta=tta, network=model: crop_run(network, use_tta)
                result["trials"].append(dict(repeat=repeat, method=kind, mode="tta" if tta else "base",
                                              **measure(f"{kind}_{'tta' if tta else 'base'}", model, run)))
            del model
            torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__": main()
