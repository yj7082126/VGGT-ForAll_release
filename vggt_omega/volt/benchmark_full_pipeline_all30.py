"""Run the fresh single-video pipeline timing and peak-VRAM probe on all 30 validation visits.

Visits run independently on assigned GPUs; each visit keeps separate fresh trial outputs.
The aggregate uses the per-visit trial median, so it does not pool fast visits more heavily.
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from queue import SimpleQueue
from statistics import mean, median
from time import perf_counter


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COVERAGE = ROOT / "outputs/vggt-forall_dagger/evaluation/validation-20k/input_point_coverage.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", type=Path, default=DEFAULT_COVERAGE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--video-id", default="first")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--lean-scene-evidence", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/vggt_forall.pt")
    parser.add_argument("--volt-checkpoint", type=Path, default=ROOT / "checkpoints/vggt_forall_dagger.pth")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true", help="Require all visit summaries and rebuild only the aggregate JSON")
    args = parser.parse_args()
    if args.trials < 1 or args.cpu_threads < 1 or len(args.gpus) != len(set(args.gpus)): parser.error("Require positive trials/threads and distinct GPUs")
    coverage = json.loads(args.coverage.read_text())
    visits = sorted(coverage["visits"], key=lambda row: row["full_points"] + row["patch_point_exposures"], reverse=True)
    if len(visits) != 30 or len({row["visit_id"] for row in visits}) != 30: raise ValueError("Expected 30 distinct validation visits")
    output = args.output_dir.expanduser().resolve()
    configuration = dict(requested_video_id=args.video_id, lean_scene_evidence=args.lean_scene_evidence,
                         window_cache_saved=True,
                         checkpoint=str(args.checkpoint.resolve()), volt_checkpoint=str(args.volt_checkpoint.resolve()))
    pending = []
    for row in visits:
        visit = str(row["visit_id"])
        summary_path = output / "visits" / visit / "summary.json"
        if summary_path.exists():
            saved = json.loads(summary_path.read_text())
            if saved["trials"] != args.trials or saved.get("configuration") != configuration or not saved["workload_consistent"]:
                raise ValueError(f"Existing visit uses different settings or workload: {summary_path}")
        else:
            if (output / "visits" / visit).exists():
                raise FileExistsError(f"Incomplete visit directory; inspect or remove it before retrying: {output / 'visits' / visit}")
            pending.append(visit)
    print(f"{len(pending)}/30 visits pending on GPUs {args.gpus}; {args.trials} fresh trials per visit", flush=True)
    if args.dry_run:
        print("Queue:", ", ".join(pending))
        return
    if args.aggregate_only and pending: raise FileNotFoundError(f"Cannot aggregate: missing {len(pending)} visit summaries: {', '.join(pending)}")
    output.mkdir(parents=True, exist_ok=True)
    parallel_wall_s = None
    if pending:
        start = perf_counter()
        work = SimpleQueue()
        for visit in pending: work.put(visit)
        for _ in args.gpus: work.put(None)
        module = "vggt_omega.volt.benchmark_full_pipeline_visit"

        def run_gpu(gpu):
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS=str(args.cpu_threads),
                       MKL_NUM_THREADS=str(args.cpu_threads), OPENBLAS_NUM_THREADS=str(args.cpu_threads))
            while (visit := work.get()) is not None:
                visit_dir = output / "visits" / visit
                command = [sys.executable, "-m", module, "--visit", visit, "--video-id", args.video_id,
                           "--trials", str(args.trials), "--output-dir", str(visit_dir),
                           "--checkpoint", configuration["checkpoint"], "--volt-checkpoint", configuration["volt_checkpoint"]]
                if args.lean_scene_evidence: command.append("--lean-scene-evidence")
                log_path = output / f"{visit}.log"
                print(f"GPU {gpu}: starting {visit}", flush=True)
                with log_path.open("w") as log:
                    subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                saved = json.loads((visit_dir / "summary.json").read_text())
                saved["physical_gpu"] = gpu
                (visit_dir / "summary.json").write_text(json.dumps(saved, indent=2))
                print(f"GPU {gpu}: finished {visit}", flush=True)

        with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            futures = [pool.submit(run_gpu, gpu) for gpu in args.gpus]
            for future in as_completed(futures): future.result()
        parallel_wall_s = perf_counter() - start
    by_visit = {str(row["visit_id"]): json.loads((output / "visits" / str(row["visit_id"]) / "summary.json").read_text()) for row in visits}
    first = next(iter(by_visit.values()))
    keys = tuple(first["metrics_s"]) + tuple(key.removesuffix("_mb") if key.endswith("_mb_mb") else key
                                             for key in first["metrics_gpu_mb"])
    def metric(run, key):
        group = run["metrics_s" if key.endswith("_s") else "metrics_gpu_mb"]
        return group[key if key in group else f"{key}_mb"]["median"]
    aggregate = {key: dict(mean_visit=mean(metric(run, key) for run in by_visit.values()),
                           median_visit=median(metric(run, key) for run in by_visit.values()),
                           max_visit=max(metric(run, key) for run in by_visit.values()),
                           **({"total_visit_medians": sum(metric(run, key) for run in by_visit.values())}
                              if key.endswith("_s") else {}))
                 for key in keys}
    report = dict(visits=30, trials=args.trials, video_id=args.video_id, gpus=args.gpus, configuration=configuration,
                  parallel_invocation_wall_s=parallel_wall_s, newly_benchmarked_visits=len(pending),
                  gpu_scope=next(iter(by_visit.values()))["gpu_scope"],
                  timing_scope=next(iter(by_visit.values()))["comparison_scope"],
                  aggregate=aggregate,
                  by_visit={
                      visit: dict(
                          video_ids=run["video_ids"], physical_gpu=run.get("physical_gpu"),
                          candidates=run["candidates"],
                          workload_consistent=run["workload_consistent"],
                                       metrics={key: metric(run, key) for key in keys})
                            for visit, run in by_visit.items()})
    (output / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(visits=30, parallel_invocation_wall_s=parallel_wall_s, aggregate=aggregate), indent=2), flush=True)


if __name__ == "__main__": main()
