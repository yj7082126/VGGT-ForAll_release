"""Benchmark all 30 validation visits with one independent worker per GPU.

Each worker runs benchmark_inference.py on its assigned CUDA device. Visits are
queued by estimated input work, so idle GPUs take the next available visit.
No distributed model synchronization is needed for independent inference.
"""

import argparse
import json
import os
import subprocess
import sys
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from .train import DEFAULT_CHECKPOINT


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT / "outputs/vggt-forall_dagger/evaluation/validation-20k"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, default=DEFAULT_RUN / "candidates")
    parser.add_argument("--coverage", type=Path, default=DEFAULT_RUN / "input_point_coverage.json")
    parser.add_argument("--points-root", type=Path, default=Path("/data/datasets/scenefun3d/downloads_pointcept/val"))
    parser.add_argument("--volt-root", type=Path, default=ROOT / "Volt")
    parser.add_argument("--crop-checkpoint", type=Path, default=ROOT / "checkpoints/vggt_forall_dagger.pth")
    parser.add_argument("--full-checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Original Volt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/scenefun3d/volt_efficiency/all30")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def completed(path, repeats):
    if not path.exists(): return False
    result = json.loads(path.read_text())
    return result["repeats"] == repeats and len(result["trials"]) == 4 * repeats and "physical_gpu" in result


def worker(gpu, queue, args):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = str(args.cpu_threads)
    env["OPENBLAS_NUM_THREADS"] = str(args.cpu_threads)
    module = "vggt_omega.volt.benchmark_inference"
    while (visit := queue.get()) is not None:
        output = args.output_dir / f"{visit}.json"
        log = args.output_dir / f"{visit}.log"
        command = [sys.executable, "-m", module, "--visit", visit, "--shards", str(args.shards),
                   "--points-root", str(args.points_root), "--volt-root", str(args.volt_root),
                   "--crop-checkpoint", str(args.crop_checkpoint), "--repeats", str(args.repeats),
                   "--full-checkpoint", str(args.full_checkpoint),
                   "--output", str(output)]
        print(f"GPU {gpu}: starting visit {visit}", flush=True)
        with log.open("w") as stream:
            subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        result = json.loads(output.read_text())
        result["physical_gpu"] = gpu
        output.write_text(json.dumps(result, indent=2))
        print(f"GPU {gpu}: finished visit {visit}", flush=True)


def summarize(visits, args, coverage, invocation_wall_s, new_visits):
    runs = [json.loads((args.output_dir / f"{visit}.json").read_text()) for visit in visits]
    keys = ("wall_s", "gpu_forward_s", "peak_allocated_mb", "peak_reserved_mb",
            "peak_extra_forward_mb", "forwards", "forward_voxel_exposures", "max_forward_voxels")
    by_visit, aggregate = {}, {}
    for run in runs:
        rows = {}
        for method in ("crop", "full"):
            for mode in ("base", "tta"):
                trials = [t for t in run["trials"] if t["method"] == method and t["mode"] == mode]
                assert len(trials) == args.repeats, (run["visit"], method, mode)
                rows[f"{method}_{mode}"] = {key: median(t[key] for t in trials) for key in keys}
        by_visit[run["visit"]] = dict(raw_full_points=run["raw_full_points"], candidates=run["candidates"],
                                     physical_gpu=run["physical_gpu"], metrics=rows)

    for method in ("crop", "full"):
        for mode in ("base", "tta"):
            name = f"{method}_{mode}"
            rows = [by_visit[visit]["metrics"][name] for visit in visits]
            aggregate[name] = dict(mean_visit_wall_s=mean(r["wall_s"] for r in rows),
                                   total_30_visit_wall_s=sum(r["wall_s"] for r in rows),
                                   total_gpu_forward_s=sum(r["gpu_forward_s"] for r in rows),
                                   median_visit_peak_allocated_gib=median(r["peak_allocated_mb"] for r in rows) / 1024,
                                   max_visit_peak_allocated_gib=max(r["peak_allocated_mb"] for r in rows) / 1024,
                                   total_forwards=sum(r["forwards"] for r in rows),
                                   total_voxel_exposures=sum(r["forward_voxel_exposures"] for r in rows),
                                   max_forward_voxels=max(r["max_forward_voxels"] for r in rows))
    for mode in ("base", "tta"):
        aggregate[f"{mode}_full_over_crop_wall_ratio"] = (aggregate[f"full_{mode}"]["total_30_visit_wall_s"] /
                                                         aggregate[f"crop_{mode}"]["total_30_visit_wall_s"])
    peak_by_gpu = {}
    for gpu in sorted({row["physical_gpu"] for row in by_visit.values()}):
        assigned = [row for row in by_visit.values() if row["physical_gpu"] == gpu]
        peak_by_gpu[str(gpu)] = {f"{method}_{mode}": max(row["metrics"][f"{method}_{mode}"]["peak_allocated_mb"]
                                                      for row in assigned) / 1024
                                 for method in ("crop", "full") for mode in ("base", "tta")}
    summary = dict(visits=len(visits), repeats=args.repeats, gpus=args.gpus,
                   newly_benchmarked_visits=new_visits, parallel_invocation_wall_s=invocation_wall_s,
                   measurement=runs[0]["measurement"], point_coverage=coverage["totals"],
                   peak_forward_allocated_gib_by_gpu=peak_by_gpu, aggregate=aggregate, by_visit=by_visit)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"visits": len(visits), "point_coverage": coverage["totals"]["patch_fraction"],
                      "aggregate": aggregate}, indent=2), flush=True)


def main():
    args = parse_args()
    assert args.repeats > 0 and args.cpu_threads > 0 and len(args.gpus) == len(set(args.gpus))
    for name in ("shards", "coverage", "points_root", "volt_root",
                 "crop_checkpoint", "full_checkpoint", "output_dir"):
        setattr(args, name, getattr(args, name).resolve())
    coverage = json.loads(args.coverage.read_text())
    visit_rows = {row["visit_id"]: row for row in coverage["visits"]}
    visits = [path.name.removesuffix(".pt.gz") for path in args.shards.glob("*.pt.gz")]
    assert len(visits) == coverage["totals"]["visits"] == 30
    assert set(visits) == set(visit_rows)
    visits.sort(key=lambda visit: visit_rows[visit]["full_points"] + visit_rows[visit]["patch_point_exposures"], reverse=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pending = [visit for visit in visits if args.overwrite or not completed(args.output_dir / f"{visit}.json", args.repeats)]
    print(f"{len(pending)} visits to benchmark on GPUs {args.gpus}; {len(visits) - len(pending)} already complete", flush=True)
    if args.dry_run:
        print("Queue order:", ", ".join(pending))
        return

    start = perf_counter()
    context = get_context("spawn")
    queue = context.Queue()
    for visit in pending: queue.put(visit)
    for _ in args.gpus: queue.put(None)
    processes = [context.Process(target=worker, args=(gpu, queue, args)) for gpu in args.gpus]
    for process in processes: process.start()
    for process in processes: process.join()
    failed = [process.exitcode for process in processes if process.exitcode != 0]
    assert not failed, f"GPU worker failed (exit codes {failed}); inspect {args.output_dir}/*.log"
    assert all(completed(args.output_dir / f"{visit}.json", args.repeats) for visit in visits)
    summarize(visits, args, coverage, perf_counter() - start, len(pending))


if __name__ == "__main__": main()
