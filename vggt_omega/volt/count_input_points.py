"""Count unique Faro points in saved crops, full-height columns, and Volt patches.

Run with the same candidate shards and --padding-m used for narrow Volt inference.
Counts are geometric input diagnostics; this script does not run Volt or use GT.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .dataset import load_visit, patch_bounds, read_shard


def summarize_visit(shard_path, points_root, padding_m):
    shard = read_shard(shard_path)
    visit = str(shard["visit_id"])
    scene = load_visit(visit, points_root, None, shard, with_labels=False)
    xyz, raw_patch = scene["xyz"], scene["raw_patch"]
    assert np.array_equal(scene["faro_ids"], shard["faro_vertex_indices"])

    # Every inference column spans the scan height. Grouping raw points by XY
    # patch gives the exact raw_main() counts without rescanning millions of
    # points for every candidate.
    x_min, y_min = raw_patch[:, :2].min(axis=0)
    y_span = int(raw_patch[:, 1].max() - y_min + 1)
    key = (raw_patch[:, 0].astype(np.int64) - x_min) * y_span + raw_patch[:, 1] - y_min
    cells, cell_points = np.unique(key, return_counts=True)
    cell_x, cell_y = cells // y_span + x_min, cells % y_span + y_min
    x_order = np.argsort(xyz[:, 0]); x_sorted = np.asarray(xyz[:, 0])[x_order]
    y = xyz[:, 1]
    def column_indices(low, high, extra):
        lo = np.searchsorted(x_sorted, low[0] - extra, side="left")
        hi = np.searchsorted(x_sorted, high[0] + extra, side="right")
        ids = x_order[lo:hi]
        return ids[(y[ids] >= low[1] - extra) & (y[ids] <= high[1] + extra)]

    box_seen = np.zeros(len(xyz), bool)
    column08_seen = np.zeros(len(xyz), bool)
    column10_seen = np.zeros(len(xyz), bool)
    patch_seen = np.zeros(len(cells), bool)
    crops = []

    for candidate in shard["candidates"]:
        box_ids = np.asarray(candidate["full_crop_array_indices"], np.int64)
        assert len(box_ids) and np.all((box_ids >= 0) & (box_ids < len(xyz)))
        box_seen[box_ids] = True

        low = np.asarray(candidate["crop_low"], np.float32).copy()
        high = np.asarray(candidate["crop_high"], np.float32).copy()
        column08 = column_indices(low, high, 0.0)
        column10 = column_indices(low, high, 0.02)
        column08_seen[column08] = True; column10_seen[column10] = True
        extra = padding_m - 0.08
        assert extra >= 0, "Saved boxes already include 0.08 m padding"
        low[:2] -= extra; high[:2] += extra
        low[2], high[2] = scene["minimum"][2], scene["maximum"][2]
        patch_low, patch_high = patch_bounds(low, high, scene["origin"], scene["grid_min"])
        assert patch_low[2] <= raw_patch[:, 2].min() and patch_high[2] >= raw_patch[:, 2].max()
        inside = ((cell_x >= patch_low[0]) & (cell_x <= patch_high[0]) &
                  (cell_y >= patch_low[1]) & (cell_y <= patch_high[1]))
        patch_seen |= inside
        crops.append(dict(visit_id=visit, track_id=int(candidate["track_id"]), label=candidate["label"],
                          saved_3d_crop_points=len(box_ids), column08_points=len(column08),
                          column10_points=len(column10), patch_points=int(cell_points[inside].sum())))

    full, box, column08, column10, patch = (len(xyz), int(box_seen.sum()), int(column08_seen.sum()),
                                            int(column10_seen.sum()), int(cell_points[patch_seen].sum()))
    assert box <= column08 <= patch <= full and column08 <= column10 <= full, f"Crop/column/patch counts disagree for {visit}"
    patch_counts = np.array([row["patch_points"] for row in crops], np.int64)
    visit_row = dict(visit_id=visit, candidates=len(crops), full_points=full,
                     saved_3d_crop_unique_points=box, column08_unique_points=column08,
                     column10_unique_points=column10, patch_unique_points=patch,
                     saved_3d_crop_point_exposures=sum(row["saved_3d_crop_points"] for row in crops),
                     column08_point_exposures=sum(row["column08_points"] for row in crops),
                     column10_point_exposures=sum(row["column10_points"] for row in crops),
                     patch_point_exposures=int(patch_counts.sum()),
                     saved_3d_crop_fraction=box / full, column08_fraction=column08 / full,
                     column10_fraction=column10 / full, patch_fraction=patch / full,
                     patch_median_points=int(np.median(patch_counts)),
                     patch_p90_points=int(np.percentile(patch_counts, 90)),
                     patch_max_points=int(patch_counts.max()))
    return visit_row, crops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, required=True, help="Directory containing <visit>.pt.gz candidate shards")
    parser.add_argument("--points-root", type=Path, default=Path("/data/datasets/scenefun3d/downloads_pointcept/val"))
    parser.add_argument("--padding-m", type=float, default=0.08)
    parser.add_argument("--visits", nargs="*", help="Optional visit IDs; default is every shard")
    parser.add_argument("--output", type=Path, help="Write summary JSON and per-visit/per-crop CSVs with this filename stem")
    args = parser.parse_args()
    paths = [args.shards / f"{visit}.pt.gz" for visit in args.visits] if args.visits else sorted(args.shards.glob("*.pt.gz"))
    if not paths: raise ValueError(f"No candidate shards under {args.shards}")
    rows, crops = [], []
    for path in paths:
        row, visit_crops = summarize_visit(path, args.points_root, args.padding_m)
        rows.append(row); crops.extend(visit_crops)
        print(f"{row['visit_id']}: {row['candidates']} crops, "
              f"saved 3D {row['saved_3d_crop_fraction']:.1%}, "
              f"full-height 0.08 {row['column08_fraction']:.1%}, 0.10 {row['column10_fraction']:.1%}, "
              f"Volt patches {row['patch_unique_points']:,}/{row['full_points']:,} ({row['patch_fraction']:.1%}), "
              f"patch exposures {row['patch_point_exposures']:,}", flush=True)

    totals = {key: sum(row[key] for row in rows) for key in
              ("candidates", "full_points", "saved_3d_crop_unique_points", "column08_unique_points",
               "column10_unique_points", "patch_unique_points", "saved_3d_crop_point_exposures",
               "column08_point_exposures", "column10_point_exposures", "patch_point_exposures")}
    totals.update(visits=len(rows), saved_3d_crop_fraction=totals["saved_3d_crop_unique_points"] / totals["full_points"],
                  column08_fraction=totals["column08_unique_points"] / totals["full_points"],
                  column10_fraction=totals["column10_unique_points"] / totals["full_points"],
                  patch_fraction=totals["patch_unique_points"] / totals["full_points"],
                  patch_repeat_factor=totals["patch_point_exposures"] / totals["patch_unique_points"])
    print("TOTAL", json.dumps(totals, indent=2))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(protocol="saved_3d_crop_vs_full_height_0.08_0.10_columns_vs_aligned_volt_patches",
                                              padding_m=args.padding_m, totals=totals, visits=rows), indent=2) + "\n")
        for suffix, records in (("visits", rows), ("crops", crops)):
            with args.output.with_name(f"{args.output.stem}_{suffix}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=records[0].keys())
                writer.writeheader(); writer.writerows(records)


if __name__ == "__main__": main()
