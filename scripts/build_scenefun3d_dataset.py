#!/usr/bin/env python3
"""Build SceneFun3D annotated/uniform manifests or frozen validation review filters."""

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vggt_omega.datasets.scenefun3d import manifest_builder as annotated
from vggt_omega.datasets.scenefun3d import uniform_temporal_manifest as uniform
from vggt_omega.datasets.scenefun3d import review_filter_builder as review
from vggt_omega.datasets.scenefun3d.affordance_manifest_utils import (
    AFFORDANCE_TEXT, affordance_text_rows, balance_samples_by_class, class_counts, mask_statistics, payload,
)
from vggt_omega.datasets.scenefun3d.evaluation_review import REVIEW_FILTER_DATASET, build_ignored_samples


def parse_annotated_args(argv=None):
    """Read paths and controls for the released nine-class manifest build."""
    parser = argparse.ArgumentParser(description="Build annotated SceneFun3D manifests")
    parser.add_argument("--data_root", type=Path, default=Path("/data/datasets/scenefun3d/downloads"))
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--output_path", type=Path)
    parser.add_argument("--mask_dir", type=Path)
    parser.add_argument("--surface_dir", type=Path)
    parser.add_argument("--visits", type=str, default="")
    parser.add_argument("--excluded_visit_ids", nargs="*", default=["421254", "437294", "467115", "468282"])
    parser.add_argument("--max_visits", type=int, default=0)
    parser.add_argument("--max_videos", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    # Released selection, projection, and shared-surface settings.
    args.text_manifest_path = None
    args.checkpoint_path = None
    args.checkpoint_every = 1
    args.compact_mapping = False
    args.balance_by_class = False
    args.min_samples_per_video = 4
    args.max_samples_per_video = 12
    args.num_views = 12
    args.min_affordance_types = 1
    args.max_affordance_types = 5
    args.min_visible_views = 4
    args.min_transition_ratio = 0.5
    args.image_resolution = 512
    args.image_mode = 'balanced'
    args.min_mask_pixels = 32
    args.min_visible_points = 50
    args.depth_rel_tol = 0.02
    args.depth_abs_tol = 0.08
    args.mask_dilation_radius = 5
    args.surface_correspondence = True
    args.surface_depth_rel_tol = 0.01
    args.surface_depth_abs_tol = 0.03
    args.surface_voxel_size = 0.02
    args.min_surface_views = 2
    args.surface_background_ratio = 4.0
    args.max_surface_points = 16384
    args.pose_diversity_weight = 0.1
    args.max_candidate_frames = 180
    args.time_d_thresh = 0.25
    args.max_affordance_pool = 9
    args.max_approved_per_count = 100
    args.view_trials_per_combo = 8
    args.frame_random_top_k = 8
    return args


def build_annotated(argv=None):
    """Build video samples, combine them, optionally balance them, and save manifests."""
    args = parse_annotated_args(argv)
    if not 0 < args.min_transition_ratio < 1:
        raise ValueError("min_transition_ratio must be between 0 and 1")
    if args.surface_voxel_size <= 0 or args.min_surface_views < 1 or args.surface_background_ratio < 0:
        raise ValueError("surface voxel size/views must be positive and background ratio nonnegative")
    if args.checkpoint_every < 1:
        raise ValueError("checkpoint_every must be at least 1")
    if args.workers < 1:
        raise ValueError("workers must be at least 1")
    args.affordance_mapping = {}
    args.affordance_text = AFFORDANCE_TEXT
    args.affordance_labels = tuple(args.affordance_text)
    args.affordance_to_index = {
        label: index for index, label in enumerate(args.affordance_labels)
    }
    if args.output_path is None:
        args.output_path = Path(
            f"datasets_cache/scenefun3d/affordance_masks/manifests/{args.split}.pt"
        )
    if args.mask_dir is None:
        args.mask_dir = Path(
            f"datasets_cache/scenefun3d/affordance_masks/masks/{args.split}"
        )
    if args.surface_dir is None:
        args.surface_dir = args.output_path.parent.parent / "surfaces" / args.split
    if args.text_manifest_path is None:
        args.text_manifest_path = args.output_path.parent.parent / "affordance_dictionary.pt"
    if args.checkpoint_path is None:
        args.checkpoint_path = args.output_path.with_name(
            f"{args.output_path.stem}.progress{args.output_path.suffix}"
        )
    output_paths = {
        args.output_path.resolve(),
        args.output_path.with_suffix(".json").resolve(),
        args.text_manifest_path.resolve(),
    }
    if args.checkpoint_path.resolve() in output_paths:
        raise ValueError("checkpoint_path must differ from the final manifest paths")

    parser = annotated.DataParser(args.data_root, args.split)
    requested_visits = {value.strip() for value in args.visits.split(",") if value.strip()}
    excluded_visits = {str(value).strip() for value in args.excluded_visit_ids}
    visit_ids = [
        visit_id for visit_id in parser.get_visits()
        if (not requested_visits or visit_id in requested_visits) and visit_id not in excluded_visits
    ]
    excluded_available = sorted(excluded_visits & set(parser.get_visits()))
    if excluded_available:
        print(f"excluded visits ({len(excluded_available)}): {', '.join(excluded_available)}")
    if args.max_visits:
        visit_ids = visit_ids[:args.max_visits]

    samples, video_status = annotated.load_progress(args, visit_ids)
    processed_videos = len(video_status)
    tasks = annotated.collect_video_tasks(args, parser, visit_ids, video_status)
    if args.workers == 1:
        scene_cache = {}
        for _, visit_id, video_id in tasks:
            if visit_id not in scene_cache:
                scene_cache[visit_id] = annotated.audit_functional_annotations(parser, visit_id)
            rows, status = annotated.build_video_samples(args, parser, visit_id, video_id, scene_cache[visit_id], args.mask_dir)
            result = visit_id, video_id, rows, status, len(scene_cache[visit_id]["eligible_annot_ids"])
            processed_videos = annotated.record_video_result(args, visit_ids, samples, video_status, processed_videos, result)
    else:
        print(f"building {len(tasks)} videos with {args.workers} worker processes")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as executor:
            for result in executor.map(annotated.build_video_worker, tasks, chunksize=1):
                processed_videos = annotated.record_video_result(args, visit_ids, samples, video_status, processed_videos, result)

    # Preserve the last partial checkpoint interval before final post-processing.
    annotated.save_progress(args, visit_ids, samples, video_status)

    before_balance = class_counts(samples, args.affordance_labels)
    if args.balance_by_class:
        samples = balance_samples_by_class(samples, args.affordance_labels, args.seed)
    before_transition_resampling = len(samples)
    samples = annotated.resample_transition_ratio(samples, args.min_transition_ratio, args.seed + 1)
    transition_count = sum(row["has_invisible_transition"] for row in samples)
    transition_ratio = transition_count / max(len(samples), 1)
    statistics = mask_statistics(samples, args.affordance_labels)
    statistics.update({
        "num_transition_samples": transition_count,
        "transition_sample_ratio": transition_ratio,
        "samples_before_transition_resampling": before_transition_resampling,
        "samples_after_transition_resampling": len(samples),
    })
    manifest = payload(args, samples, video_status, statistics)
    annotated.atomic_torch_save(manifest, args.output_path)

    ##
    text_samples = affordance_text_rows(args.affordance_text, args.affordance_to_index)
    text_manifest = {
        "dataset": "scenefun3d_affordance_mask_v1_text",
        "manifest_version": 1,
        "split": "shared",
        "num_samples": len(text_samples),
        "samples": text_samples,
    }
    annotated.atomic_torch_save(text_manifest, args.text_manifest_path)

    annotated.atomic_write_text(
        json.dumps({
            "dataset": manifest["dataset"],
            "split": args.split,
            "num_samples": len(samples),
            "class_counts_before_balance": before_balance,
            "class_counts": class_counts(samples, args.affordance_labels),
            "mask_statistics": statistics,
            "video_status": dict(sorted(Counter(video_status.values()).items())),
            "config": manifest["config"],
        }, indent=2), args.output_path.with_suffix(".json"),
    )
    args.checkpoint_path.unlink(missing_ok=True)

    print("=" * 60)
    print("SceneFun3D affordance-mask manifest build complete")
    print(f"manifest: {args.output_path} ({len(samples)} samples)")
    print(f"masks:    {args.mask_dir}")
    print(f"class counts: {class_counts(samples, args.affordance_labels)}")
    print(f"transition samples: {transition_count}/{len(samples)} ({transition_ratio:.1%})")
    print(f"positive mask percentiles: {statistics['positive_mask_area'].get('percentiles_pixels', {})}")
    print(f"mask-area bins: {statistics['positive_mask_area'].get('area_bin_counts', {})}")
    print("=" * 60)


def parse_uniform_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_root', type=Path, default=Path('/data/datasets/scenefun3d/downloads'))
    parser.add_argument('--split', choices=['train', 'val'], default='val')
    parser.add_argument('--source_manifest', type=Path, help='Use only its visit/video identities; former frames and targets are never read')
    parser.add_argument('--output_path', type=Path, required=True)
    parser.add_argument('--mask_dir', type=Path, required=True)
    parser.add_argument('--surface_dir', type=Path)
    parser.add_argument('--text_manifest_path', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max_videos', type=int, default=0)
    parser.add_argument('--windows_per_video', type=int, default=12)
    parser.add_argument('--num_views', type=int, default=12)
    parser.add_argument('--frame_gap_s', type=float, default=.50)
    parser.add_argument('--max_frame_gap_s', type=float, default=1.0)
    parser.add_argument('--snap_tolerance_s', type=float, default=.25)
    parser.add_argument('--center_trials', type=int, default=5)
    parser.add_argument('--quality_probe_frames', type=int, default=180)
    parser.add_argument('--sharpness_quantile', type=float, default=.15)
    parser.add_argument('--min_sharpness', type=float, default=5e-4)
    parser.add_argument('--min_contrast', type=float, default=.04)
    parser.add_argument('--min_exposure', type=float, default=.80)
    parser.add_argument('--quality_run_probes', type=int, default=5)
    parser.add_argument('--time_d_thresh', type=float, default=.25)
    parser.add_argument('--image_resolution', type=int, default=512)
    parser.add_argument('--image_mode', choices=['balanced', 'max_size'], default='balanced')
    parser.add_argument('--min_mask_pixels', type=int, default=32)
    parser.add_argument('--min_visible_points', type=int, default=50)
    parser.add_argument('--depth_rel_tol', type=float, default=.02)
    parser.add_argument('--depth_abs_tol', type=float, default=.08)
    parser.add_argument('--mask_dilation_radius', type=int, default=5)
    parser.set_defaults(compact_mapping=False)
    parser.add_argument('--surface_correspondence', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--surface_depth_rel_tol', type=float, default=.01)
    parser.add_argument('--surface_depth_abs_tol', type=float, default=.03)
    parser.add_argument('--surface_voxel_size', type=float, default=.02)
    parser.add_argument('--min_surface_views', type=int, default=2)
    parser.add_argument('--surface_background_ratio', type=float, default=4.0)
    parser.add_argument('--max_surface_points', type=int, default=16384)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args(argv)


def build_uniform(argv=None):
    args = parse_uniform_args(argv)
    assert args.windows_per_video > 0 and args.num_views > 1 and args.workers > 0
    args.affordance_mapping = {}
    args.affordance_text = AFFORDANCE_TEXT
    args.affordance_labels = tuple(args.affordance_text)
    args.affordance_to_index = {label: index for index, label in enumerate(args.affordance_labels)}
    args.surface_dir = args.surface_dir or args.output_path.parent.parent / 'surfaces' / args.split
    args.text_manifest_path = args.text_manifest_path or args.output_path.parent.parent / 'affordance_dictionary.pt'
    parser = uniform.DataParser(args.data_root, args.split)
    pairs = uniform.video_pairs(args, parser)[:args.max_videos or None]
    tasks = [(args, visit_id, video_id) for visit_id, video_id in pairs]
    samples, status, audits = [], {}, {}
    if args.workers == 1:
        results = map(uniform.worker, tasks)
        for visit_id, video_id, rows, state, audit in results:
            samples.extend(rows); status[f'{visit_id}:{video_id}'] = state; audits[f'{visit_id}:{video_id}'] = audit
            print(f'{visit_id}/{video_id}: {len(rows)} windows ({state})')
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn')) as executor:
            for visit_id, video_id, rows, state, audit in executor.map(uniform.worker, tasks, chunksize=1):
                samples.extend(rows); status[f'{visit_id}:{video_id}'] = state; audits[f'{visit_id}:{video_id}'] = audit
                print(f'{visit_id}/{video_id}: {len(rows)} windows ({state})')
    samples.sort(key=lambda row: (row['visit_id'], row['video_id'], row['sample_id']))
    failed = {key: value for key, value in status.items() if value != 'complete'}
    if failed: raise RuntimeError(f'Target-blind generation failed for {len(failed)} videos: {failed}')
    statistics = mask_statistics(samples, args.affordance_labels)
    config = dict(data_root=str(args.data_root), num_views=args.num_views, image_resolution=args.image_resolution,
        image_mode=args.image_mode, min_mask_pixels=args.min_mask_pixels, min_visible_points=args.min_visible_points,
        depth_rel_tol=args.depth_rel_tol, depth_abs_tol=args.depth_abs_tol, mask_dilation_radius=args.mask_dilation_radius,
        compact_mapping=args.compact_mapping, merge_same_affordance_regions=True, per_instance_masks=True,
        affordance_selection='none_during_frame_selection; all_visit_classes_projected_after_windows_frozen',
        frame_selection='rgb_quality_trimmed_uniform_temporal', windows_per_video=args.windows_per_video,
        frame_gap_s=args.frame_gap_s, max_frame_gap_s=args.max_frame_gap_s, snap_tolerance_s=args.snap_tolerance_s,
        quality_probe_frames=args.quality_probe_frames, sharpness_quantile=args.sharpness_quantile,
        min_sharpness=args.min_sharpness, min_contrast=args.min_contrast, min_exposure=args.min_exposure,
        surface_correspondence=args.surface_correspondence, source_manifest=str(args.source_manifest) if args.source_manifest else None)
    manifest = dict(dataset='scenefun3d_affordance_mask_v1', manifest_version=2, split=args.split,
        num_samples=len(samples), samples=samples, affordance_labels=list(args.affordance_labels),
        affordance_to_index=args.affordance_to_index, affordance_text=args.affordance_text,
        mask_statistics=statistics, config=config, video_status=status, selection_audit=audits)
    annotated.atomic_torch_save(manifest, args.output_path)
    annotated.atomic_torch_save(dict(dataset='scenefun3d_affordance_mask_v1_text', manifest_version=1, split='shared',
        num_samples=len(args.affordance_labels), samples=affordance_text_rows(args.affordance_text, args.affordance_to_index)), args.text_manifest_path)
    annotated.atomic_write_text(json.dumps(dict(num_samples=len(samples), videos=len(pairs), status=dict(Counter(status.values())),
        mask_statistics=statistics, config=config, selection_audit=audits), indent=2), args.output_path.with_suffix('.json'))
    print(f'wrote {len(samples)} target-blind windows to {args.output_path}')


def parse_review_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_path", required=True, help="Unmodified SceneFun3D affordance-mask validation manifest")
    parser.add_argument("--output_path", required=True, help="Output review-ignore sidecar (.pt)")
    parser.add_argument("--data_root", default="/data/datasets/scenefun3d/downloads")
    parser.add_argument("--reject_decisions", nargs="+", default=["no"], choices=("no", "not_sure"))
    parser.add_argument("--allow_missing_metadata", action="store_true")
    return parser.parse_args(argv)


def build_review(argv=None):
    args = parse_review_args(argv)
    input_path, output_path = Path(args.input_path).expanduser().resolve(), Path(args.output_path).expanduser().resolve()
    if input_path == output_path: raise ValueError("--output_path must not overwrite --input_path")
    manifest = torch.load(input_path, map_location="cpu", weights_only=False)
    if manifest.get("dataset") != "scenefun3d_affordance_mask_v1":
        raise ValueError(f"Unsupported source manifest: {manifest.get('dataset')!r}")
    if manifest.get("split") != "val": raise ValueError("Review-ignore filters are validation-only")
    samples, labels = manifest["samples"], list(manifest["affordance_labels"])
    rejected, missing = review.load_rejected_keys(samples, args.data_root, set(args.reject_decisions))
    if missing and not args.allow_missing_metadata:
        raise FileNotFoundError(f"Missing review metadata for {len(missing)} manifest videos; first: {missing[0]}")
    ignored_samples, matched_pairs, class_frame_hits = build_ignored_samples(samples, rejected)
    matched_unique = set(matched_pairs)
    output = {
        "dataset": REVIEW_FILTER_DATASET, "version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
        "source_manifest_path": str(input_path),
        "data_root": str(Path(args.data_root).expanduser().resolve()), "reject_decisions": list(args.reject_decisions),
        "matching_unit": list(review.KEY_FIELDS), "ignore_unit": ["sample_id", "frame_id", "affordance_label"],
        "policy": "rejected native pair voids both target and prediction for its same-class sample frame",
        "affordance_labels": labels, "ignored_samples": ignored_samples,
        "statistics": {
            "manifest_samples": len(samples), "review_rejected_pairs_loaded": len(rejected),
            "review_rejected_pairs_matched": len(matched_unique), "review_rejected_pairs_unmatched": len(rejected - matched_unique),
            "affected_samples": len(ignored_samples),
            "ignored_sample_class_frames": sum(len(row["class_frames"]) for row in ignored_samples.values()),
            "ignored_class_frames_by_class": dict(class_frame_hits), "missing_metadata_files": missing,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True); torch.save(output, output_path)
    stats = output["statistics"]
    print(f"Saved review filter to {output_path}")
    print(f"Affected {stats['affected_samples']:,}/{len(samples):,} samples and voided {stats['ignored_sample_class_frames']:,} sample class-frames")
    print(f"Matched {stats['review_rejected_pairs_matched']:,}/{stats['review_rejected_pairs_loaded']:,} rejected review pairs")


def main():
    """Select the manifest-building or validation-review workflow."""
    modes = {"annotated": build_annotated, "uniform": build_uniform, "review-filter": build_review}
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        print("Usage: python scripts/build_scenefun3d_dataset.py annotated|uniform|review-filter --help")
        return
    modes[sys.argv[1]](sys.argv[2:])


if __name__ == "__main__":
    main()
