"""Fixed Type-2 candidate gallery for the Volt crop pilot and dev diagnostics."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .validity import load_volt_state


def choose_cases(rows, details, count=8):
    by_file = {row["file"]: row for row in rows}
    scored = [dict(by_file[entry["file"]], **entry) for entry in details]
    groups = [
        ("positive_low_iou", sorted((r for r in scored if r["positive"]), key=lambda r: (r["iou"], r["file"]))),
        ("positive_high_iou", sorted((r for r in scored if r["positive"]), key=lambda r: (-r["iou"], r["file"]))),
        ("negative_claimed", sorted((r for r in scored if not r["positive"] and r["candidate_claim"]), key=lambda r: (-r["anchor_activation"], r["file"]))),
        ("negative_rejected", sorted((r for r in scored if not r["positive"] and not r["candidate_claim"]), key=lambda r: (-r["anchor_activation"], r["file"]))),
    ]
    chosen, used = [], set()
    seen = {category: (set(), set()) for category, _ in groups}
    while len(chosen) < count and any(group for _, group in groups):
        for category, group in groups:
            if not group: continue
            available = [(i, row) for i, row in enumerate(group) if row["file"] not in used]
            if not available:
                group.clear(); continue
            visits, labels = seen[category]
            index, row = min(available, key=lambda pair: (pair[1]["visit_id"] in visits, pair[1]["label"] in labels, pair[0]))
            group.pop(index)
            chosen.append(dict(file=row["file"], visit_id=row["visit_id"], track_id=row["track_id"],
                               label=row["label"], positive=bool(row["positive"]), category=category,
                               baseline_iou=row["iou"] if row["positive"] else None,
                               baseline_claim=bool(row["candidate_claim"])))
            used.add(row["file"]); visits.add(row["visit_id"]); labels.add(row["label"])
            if len(chosen) == count: break
    return chosen


def render_case(path, xyz, rgb, target, anchor, raw, claim, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = float(np.median(xyz[anchor, 2])) if anchor.any() else float(np.median(xyz[:, 2]))
    close = np.abs(xyz[:, 2] - z) <= 0.18
    panels = [("RGB", None, None), ("Associated GT", target, "#e83f4e"),
              ("VGGT coarse support", anchor, "#ffae00"), ("Volt candidate class", raw, "#a358ee"),
              ("Anchor-linked claim", claim, "#22bfe3")]
    fig = plt.figure(figsize=(20, 8.7))
    for row_index, region in enumerate((np.ones(len(xyz), bool), close)):
        indices = np.flatnonzero(region)
        backdrop = indices[np.linspace(0, len(indices) - 1, min(len(indices), 4000)).round().astype(int)] if len(indices) else indices
        low, high = xyz[indices].min(0), xyz[indices].max(0)
        for panel_index, (name, mask, color) in enumerate(panels):
            ax = fig.add_subplot(2, len(panels), row_index * len(panels) + panel_index + 1, projection="3d")
            ax.scatter(*xyz[backdrop].T, s=1, c=rgb[backdrop] if mask is None else "#8d949c", alpha=0.65 if mask is None else 0.12)
            active = np.flatnonzero(region & mask) if mask is not None else np.empty(0, int)
            if len(active): ax.scatter(*xyz[active].T, s=5, c=color, alpha=0.9)
            ax.set_xlim(low[0], high[0]); ax.set_ylim(low[1], high[1]); ax.set_zlim(low[2], high[2])
            ax.set_title(("Full height" if row_index == 0 else "Anchor height ±18 cm" if anchor.any() else "Median height ±18 cm") + " · " + name)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=20, azim=-65)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


@torch.inference_mode()
def save_gallery(model, cases, data, output, device, load_example, candidate_component):
    output.mkdir(parents=True, exist_ok=True); model.eval(); metrics = []
    for case in cases:
        sample = load_example(data, case, device)
        inputs = {key: sample[key] for key in ("coord", "grid_coord", "feat", "offset")}
        with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
            logits = model(inputs)["seg_logits"]
        probabilities = logits.float().softmax(-1).cpu().numpy()
        prediction = probabilities.argmax(1)
        xyz = sample["coord"].cpu().numpy(); rgb = np.clip(sample["feat"][:, :3].cpu().numpy(), 0, 1)
        target = sample["target"].cpu().numpy(); anchor = sample["anchor"].cpu().numpy()
        label = sample["candidate_class"]; raw = prediction == label
        claim = candidate_component(xyz, prediction, probabilities, anchor, label)
        union = int((claim | target).sum()); iou = int((claim & target).sum()) / union if union else 1.0
        entry = dict(**case, iou=iou if case["positive"] else None, candidate_claim=bool(claim.any()), target_voxels=int(target.sum()),
                     raw_class_voxels=int(raw.sum()), claim_voxels=int(claim.sum()),
                     anchor_activation=int((raw & anchor).sum()),
                     mean_anchor_probability=float(probabilities[anchor, label].mean()) if anchor.any() else None)
        metrics.append(entry)
        result = f"IoU {iou:.3f}" if case["positive"] else f"rejected {not claim.any()}"
        anchor_p = f"{entry['mean_anchor_probability']:.3f}" if anchor.any() else "n/a"
        title = (f"{case['category']} · {case['visit_id']}/{case['track_id']} {case['label']} · "
                 f"GT {entry['target_voxels']} · claim {entry['claim_voxels']} · {result} · "
                 f"anchor P {anchor_p}")
        render_case(output / f"{case['visit_id']}_{int(case['track_id']):04d}.png", xyz, rgb, target, anchor, raw, claim, title)
    (output / "case_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Qualitative gallery: {len(metrics)} cases in {output}", flush=True)


def main():
    from .train import DEFAULT_CHECKPOINT, candidate_component, evaluate, load_example

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--selection", type=Path, help="Training selection.json; uses its fixed evaluation rows")
    parser.add_argument("--baseline", type=Path, help="Initial candidate metrics used to fix diagnostic cases")
    parser.add_argument("--baseline-checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Original Volt")
    parser.add_argument("--cases", type=Path, help="Previously saved qualitative/cases.json")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--volt-root", type=Path, default=Path(__file__).resolve().parents[2] / "Volt")
    args = parser.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("Volt qualitative inference requires CUDA")
    rows = json.loads(args.selection.read_text())["eval_rows"] if args.selection else json.loads((args.data / "manifest.json").read_text())["rows"]
    sys.path.insert(0, str(args.volt_root.resolve()))
    from pointcept.models import build_model
    from pointcept.utils.config import Config
    cfg = Config.fromfile(str(args.volt_root / "experiments/Volt_experiments/instance_segmentation/scenefun3d_volt_base/config.py"))
    model = build_model(cfg.model).cuda().eval()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    state = saved["ema_state_dict"] if "ema_state_dict" in saved else saved["state_dict"]
    load_volt_state(model, state)
    if args.cases: cases = json.loads(args.cases.read_text())
    else:
        if args.baseline: details = json.loads(args.baseline.read_text())["rows"]
        else:
            baseline = build_model(cfg.model).cuda().eval()
            released = torch.load(args.baseline_checkpoint, map_location="cpu", weights_only=False, mmap=True)
            initial = released["ema_state_dict"] if "ema_state_dict" in released else released["state_dict"]
            load_volt_state(baseline, initial)
            _, details = evaluate(baseline, rows, args.data, torch.device("cuda"))
        cases = choose_cases(rows, details, args.count)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "cases.json").write_text(json.dumps(cases, indent=2))
    save_gallery(model, cases, args.data, args.output, torch.device("cuda"), load_example, candidate_component)
    print(f"Saved {len(cases)} fixed cases to {args.output}", flush=True)


if __name__ == "__main__": main()
