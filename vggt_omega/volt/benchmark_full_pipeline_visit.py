"""Measure fresh-process wall time for the released scan-assisted pipeline, including output writes."""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[2]


def main():
    """Run independent inference trials and summarize complete-process elapsed time."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visit", default="421393")
    parser.add_argument("--video-id", default="first")
    parser.add_argument("--lean-scene-evidence", action="store_true")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/vggt_forall.pt")
    parser.add_argument("--volt-checkpoint", type=Path, default=ROOT / "checkpoints/vggt_forall_dagger.pth")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    command = [sys.executable, str(ROOT / "scripts/inference_affordance_mask_vggt_dagger.py"),
               "--checkpoint", str(args.checkpoint), "--volt_crop_checkpoint", str(args.volt_checkpoint),
               "--visit_id", args.visit, "--video_id", args.video_id, "--volt_narrow_tta", "--no-html_report"]
    if args.lean_scene_evidence:
        command.append("--lean_scene_evidence")
    results = []
    for trial in range(args.trials):
        trial_dir = output / f"trial_{trial + 1:02d}"
        start = perf_counter()
        subprocess.run(command + ["--test_output_dir", str(trial_dir)], cwd=ROOT, check=True)
        elapsed = perf_counter() - start
        scene_path, = trial_dir.rglob("scene.pt")
        scene = torch.load(scene_path, map_location="cpu", weights_only=False)
        diagnostic = scene["postprocessing"]["crop_refinement"]
        results.append(dict(wall_s=elapsed, candidates=diagnostic["candidates"]))
    values = [row["wall_s"] for row in results]
    report = dict(visit_id=args.visit, trials=args.trials, video_ids=results[0]["video_ids"],
                  candidates=[row["candidates"] for row in results],
                  metrics_s={"process_wall_s": dict(values=values, mean=statistics.mean(values),
                                                     median=statistics.median(values), std=statistics.pstdev(values),
                                                     min=min(values), max=max(values))}, metrics_gpu_mb={},
                  gpu_scope="GPU memory is not measured by this subprocess wall-time benchmark.",
                  comparison_scope="Complete fresh process: model setup, scan loading, selection, inference, and writes.",
                  configuration=dict(requested_video_id=args.video_id, lean_scene_evidence=args.lean_scene_evidence,
                                     window_cache_saved=True, checkpoint=str(args.checkpoint.resolve()),
                                     volt_checkpoint=str(args.volt_checkpoint.resolve())))
    (output / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["metrics_s"], indent=2))


if __name__ == "__main__":
    main()
