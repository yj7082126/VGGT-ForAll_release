"""Build exact-bound v3 Volt columns and optional translated training windows."""

import argparse
import json
from pathlib import Path

import numpy as np

from .dataset import DEFAULT_NATIVE, DEFAULT_POINTS, candidate_column, load_visit, patch_bounds, read_shard


def build(args):
    split_rows = json.loads(args.split_manifest.read_text())["rows"]
    visits = sorted({str(row["visit_id"]) for row in split_rows if row["split"] == args.split})
    if args.visit_ids: visits = [visit for visit in visits if visit in args.visit_ids]
    visits = visits[:args.max_visits or None]
    if args.split == "dev" and args.translation_variants: raise ValueError("Development columns must use unshifted inference bounds")
    if args.translation_variants and args.translation_xy_m <= 0: raise ValueError("Translation variants require a positive XY shift")
    if not visits: raise ValueError("No visits selected")
    args.output.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], {"empty_crop": 0, "unusable": 0, "no_distinct_patch": 0}
    for visit_id in visits:
        path = args.shards / f"{visit_id}.pt.gz"
        if not path.is_file(): raise FileNotFoundError(path)
        shard = read_shard(path)
        if shard.get("selection_mode") != "v3": raise ValueError(f"Expected a v3 candidate shard: {path}")
        settings = shard.get("settings", {})
        if settings.get("v3_min_component_pixels") != 16 or abs(float(settings.get("v3_foreground_probability_threshold", -1)) - 0.20) > 1e-6:
            raise ValueError(f"Expected v3 with 16 pixels and 0.20 soft foreground: {path}")
        if abs(float(settings.get("padding_m", -1)) - 0.08) > 1e-6: raise ValueError(f"Expected 0.08 m candidate padding: {path}")
        scene = load_visit(visit_id, args.points_root, args.native_root, shard)
        for candidate in shard["candidates"]:
            if "crop_low" not in candidate or "crop_high" not in candidate: raise ValueError(f"Missing exact crop bounds: {path}")
            if not len(candidate["full_crop_array_indices"]): skipped["empty_crop"] += 1; continue
            seen_patches = set()
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, int(visit_id), int(candidate["track_id"])]))
            for variant in range(args.translation_variants + 1):
                choices = [np.zeros(2)] if variant == 0 else [rng.uniform(-args.translation_xy_m, args.translation_xy_m, 2) for _ in range(32)]
                for shift in choices:
                    moved = dict(candidate)
                    moved["crop_low"] = np.asarray(candidate["crop_low"], np.float32).copy()
                    moved["crop_high"] = np.asarray(candidate["crop_high"], np.float32).copy()
                    moved["crop_low"][:2] += shift; moved["crop_high"][:2] += shift
                    low, high = moved["crop_low"].copy(), moved["crop_high"].copy()
                    low[2], high[2] = scene["minimum"][2], scene["maximum"][2]
                    patch_low, patch_high = patch_bounds(low, high, scene["origin"], scene["grid_min"])
                    patch_key = (*patch_low.tolist(), *patch_high.tolist())
                    if patch_key not in seen_patches: break
                else:
                    skipped["no_distinct_patch"] += 1
                    continue
                item = candidate_column(scene, moved, padding_m=0.08, anchor_radius_m=args.anchor_radius_m, require_core=False)
                if item is None: skipped["unusable"] += 1; continue
                seen_patches.add(patch_key)
                name = f"{visit_id}_{int(candidate['track_id']):04d}_t{variant}.npz"
                np.savez_compressed(args.output / name, **item)
                instance_ids = np.unique(item["instance"][item["instance"] >= 0]).astype(int).tolist()
                rows.append(dict(file=name, visit_id=visit_id, track_id=int(candidate["track_id"]), variant=variant,
                                 translation_xy_m=shift.tolist(), label=candidate["label"], confidence=float(candidate["confidence"]),
                                 positive=bool(item["positive"]), associated_instance=int(item["associated_instance"]),
                                 associated_instances=item["associated_instances"].astype(int).tolist(),
                                 voxels=len(item["segment"]), target_voxels=int(item["target"].sum()),
                                 anchor_voxels=int(item["anchor"].sum()), padding_m=0.08,
                                 empty_core=not np.asarray(candidate["coarse_membership"]).any(),
                                 instance_ids=instance_ids, has_instance=bool(instance_ids), bounds_source="saved_exact"))
        print(f"{visit_id}: {len(shard['candidates'])} v3 candidates; {len(rows)} columns saved", flush=True)
    metadata = dict(protocol="scene_aligned_type2_full_height", selection_mode="v3", split=args.split,
                    source_shards=str(args.shards), source_bounds={"saved_exact": len(rows), "crop_point_extrema": 0},
                    padding_m=0.08, anchor_radius_m=args.anchor_radius_m, includes_empty_core=True, instance_supervision=True,
                    translation_xy_m=args.translation_xy_m if args.translation_variants else 0.0,
                    translation_variants=args.translation_variants,
                    skipped=skipped, rows=rows)
    (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2))
    print(f"Saved {len(rows)} exact-bound columns to {args.output / 'manifest.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, required=True, help="selection_v3/candidates containing saved exact crop bounds")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    parser.add_argument("--split-manifest", type=Path, required=True, help="Train/dev visit split manifest")
    parser.add_argument("--points-root", type=Path, default=DEFAULT_POINTS)
    parser.add_argument("--native-root", type=Path, default=DEFAULT_NATIVE)
    parser.add_argument("--anchor-radius-m", type=float, default=0.03)
    parser.add_argument("--translation-xy-m", type=float, default=0.02)
    parser.add_argument("--translation-variants", type=int, default=0, help="Additional shifted windows per training candidate; zero for exact-only control")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-visits", type=int, default=0)
    parser.add_argument("--visit-ids", nargs="*")
    args = parser.parse_args()
    if args.translation_variants < 0 or args.translation_xy_m < 0: raise ValueError("Translation settings must be nonnegative")
    build(args)
