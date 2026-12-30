#!/usr/bin/env python3
"""Build target-blind SceneFun3D manifests with RGB-quality temporal sampling.

Window selection is completed before annotations are opened. Native annotations are
projected only afterward to create evaluation targets on the frozen frame sets.
"""


import numpy as np
import torch

from vggt_omega.datasets.scenefun3d.manifest_builder import (
    build_processed_mask_index, build_surface_correspondence, mask_area_bin, save_surface_correspondence,
)
from vggt_omega.datasets.scenefun3d import (
    DataParser, audit_functional_annotations, build_affordance_groups, build_frame_records,
    resolve_downloaded_video, save_packed_masks, stable_seed,
)


def rgb_metrics(image):
    """Return target-agnostic sharpness, contrast, exposure, and quality."""
    image = np.asarray(image, np.float32)
    if image.max(initial=0) > 1: image /= 255.0
    gray = .299 * image[..., 0] + .587 * image[..., 1] + .114 * image[..., 2]
    stride = max(1, max(gray.shape) // 256)
    gray = gray[::stride, ::stride]
    sharpness = .5 * ((np.diff(gray, axis=0) ** 2).mean() + (np.diff(gray, axis=1) ** 2).mean())
    contrast = float(gray.std())
    exposure = float(((gray > .03) & (gray < .97)).mean())
    quality = float(np.log(max(sharpness, 1e-8)) + 3 * contrast + 2 * exposure)
    return dict(sharpness=float(sharpness), contrast=contrast, exposure=exposure, quality=quality)


def frame_metrics(parser, record, cache):
    frame_id = str(record['frame_id'])
    if frame_id not in cache: cache[frame_id] = rgb_metrics(parser.read_rgb_frame(record['rgb_ref']))
    return cache[frame_id]


def quality_range(args, parser, records, cache):
    count = min(len(records), args.quality_probe_frames or len(records))
    indices = np.unique(np.linspace(0, len(records) - 1, count).round().astype(np.int64))
    metrics = [frame_metrics(parser, records[index], cache) for index in indices]
    sharpness = np.asarray([row['sharpness'] for row in metrics])
    threshold = max(args.min_sharpness, float(np.quantile(sharpness, args.sharpness_quantile)))
    usable = np.asarray([row['sharpness'] >= threshold and row['contrast'] >= args.min_contrast
                         and row['exposure'] >= args.min_exposure for row in metrics])
    support = np.convolve(usable.astype(np.int8), np.ones(args.quality_run_probes, np.int8), mode='same')
    stable = np.flatnonzero(support >= (args.quality_run_probes + 1) // 2)
    if not len(stable): return None, dict(sharpness_threshold=threshold, usable_probe_frames=int(usable.sum()))
    start, end = float(records[indices[stable[0]]]['frame_id']), float(records[indices[stable[-1]]]['frame_id'])
    return (start, end), dict(sharpness_threshold=threshold, usable_probe_frames=int(usable.sum()),
                              probe_frames=len(indices), start=start, end=end, duration=end - start)


def select_at_times(args, parser, records, target_times, cache):
    timestamps = np.asarray([float(row['frame_id']) for row in records])
    selected = []
    for target in target_times:
        candidates = np.flatnonzero(np.abs(timestamps - target) <= args.snap_tolerance_s)
        candidates = [int(index) for index in candidates if index not in selected]
        rows = []
        for index in candidates:
            metric = frame_metrics(parser, records[index], cache)
            usable = metric['sharpness'] >= args.min_sharpness and metric['contrast'] >= args.min_contrast and metric['exposure'] >= args.min_exposure
            if usable: rows.append((-abs(timestamps[index] - target), metric['quality'], index))
        if not rows: return None
        selected.append(max(rows)[2])
    selected.sort(key=lambda index: timestamps[index])
    gaps = np.diff(timestamps[selected])
    if len(selected) != args.num_views or np.any(gaps <= 0) or np.any(gaps > args.max_frame_gap_s): return None
    metrics = [frame_metrics(parser, records[index], cache) for index in selected]
    return dict(indices=selected, score=float(np.mean([row['quality'] for row in metrics])),
                start=float(timestamps[selected[0]]), end=float(timestamps[selected[-1]]),
                gaps=gaps.tolist(), sharpness=[row['sharpness'] for row in metrics],
                contrast=[row['contrast'] for row in metrics], exposure=[row['exposure'] for row in metrics])


def select_blind_windows(args, parser, records):
    """Freeze windows using only RGB pixels and timestamps."""
    cache = {}
    bounds, audit = quality_range(args, parser, records, cache)
    if bounds is None: return [], audit
    start, end = bounds
    span = args.frame_gap_s * (args.num_views - 1)
    if end - start < span: return [], {**audit, 'failure': 'usable_range_shorter_than_window'}
    center_low, center_high = start + span / 2, end - span / 2
    candidates, seen = [], set()
    center_count = max(100, args.windows_per_video * args.center_trials * 4)
    for center in np.linspace(center_low, center_high, center_count):
        targets = center + (np.arange(args.num_views) - (args.num_views - 1) / 2) * args.frame_gap_s
        row = select_at_times(args, parser, records, targets, cache)
        if row is None: continue
        key = tuple(str(records[index]['frame_id']) for index in row['indices'])
        if key in seen: continue
        seen.add(key); candidates.append(row)
    candidates.sort(key=lambda row: (row['start'], row['end']))
    chosen = np.linspace(0, len(candidates) - 1, args.windows_per_video).round().astype(np.int64) if candidates else []
    windows = ([dict(candidates[index], window_index=window_index) for window_index, index in enumerate(chosen)]
               if len(candidates) >= args.windows_per_video else [])
    audit.update(valid_candidate_windows=len(candidates), selected_windows=len(windows), metric_frames=len(cache), frame_gap_s=args.frame_gap_s,
                 max_frame_gap_s=args.max_frame_gap_s, snap_tolerance_s=args.snap_tolerance_s)
    return windows, audit


def materialize(args, parser, visit_id, video_id, sample_index, records, window_indices, labels, groups,
                annot_ids, audit_by_id, arrays, mask_dir, surface_dir, scene_index, surface_cache, selection):
    visibility, areas, point_counts, mask_bank, native_shape, frame_infos, instance_visibility, instance_areas, instance_points, instance_bank = arrays
    frame_indices = np.asarray(window_indices, np.int64)
    selected_records = [records[index] for index in frame_indices]
    grouped_masks = np.zeros((len(groups), len(frame_indices), *native_shape), bool)
    for group_index in range(len(groups)):
        for output_frame, frame_index in enumerate(frame_indices):
            packed = mask_bank.get((group_index, frame_index))
            if packed is not None: grouped_masks[group_index, output_frame] = np.unpackbits(packed, count=np.prod(native_shape)).reshape(native_shape)
    selected_regions = [region for group in groups for region in group]
    region_groups = [group_index for group_index, group in enumerate(groups) for _ in group]
    instance_masks = np.zeros((len(selected_regions), len(frame_indices), *native_shape), bool)
    for output_instance, region_index in enumerate(selected_regions):
        for output_frame, frame_index in enumerate(frame_indices):
            packed = instance_bank.get((region_index, frame_index))
            if packed is not None: instance_masks[output_instance, output_frame] = np.unpackbits(packed, count=np.prod(native_shape)).reshape(native_shape)
    selected_visibility = visibility[:, frame_indices]
    selected_points, selected_pixels = point_counts[:, frame_indices], areas[:, frame_indices]
    selected_instance_visibility = instance_visibility[np.ix_(selected_regions, frame_indices)]
    selected_instance_points = instance_points[np.ix_(selected_regions, frame_indices)]
    selected_instance_pixels = instance_areas[np.ix_(selected_regions, frame_indices)]
    sample_id = f'{visit_id}:{video_id}:{sample_index:03d}'
    mask_path = mask_dir / str(visit_id) / str(video_id) / f'sample_{sample_index:03d}.npz'
    save_packed_masks(mask_path, grouped_masks, selected_visibility, selected_points, selected_pixels,
                      instance_masks=instance_masks, instance_visibility=selected_instance_visibility,
                      instance_point_counts=selected_instance_points, instance_pixel_counts=selected_instance_pixels)
    instances = []
    for group_index, (label, group) in enumerate(zip(labels, groups)):
        annotations, pixels = [audit_by_id[annot_ids[index]] for index in group], selected_pixels[group_index]
        instances.append(dict(annot_id=f'affordance:{label}', desc_id=f'affordance:{label}', affordance_label=label,
            affordance_index=args.affordance_to_index[label], source_affordance_labels=sorted({row['affordance_label'] for row in annotations}),
            description=args.affordance_text[label], text_prompt=args.affordance_text[label], qwen_key=f'affordance:{label}',
            contributing_annot_ids=[row['annot_id'] for row in annotations], contributing_desc_ids=[row['desc_id'] for row in annotations],
            original_descriptions=[row['description'].strip() for row in annotations], num_regions=len(annotations),
            visible=selected_visibility[group_index].tolist(), visible_point_counts=selected_points[group_index].tolist(),
            visible_pixel_counts=pixels.tolist(), processed_mask_pixels=pixels.tolist(),
            processed_mask_fraction=(pixels / float(args.image_resolution ** 2)).tolist(),
            mask_area_bins=[mask_area_bin(value) for value in pixels]))
    native_instances = []
    for mask_index, (region_index, group_index) in enumerate(zip(selected_regions, region_groups)):
        annotation, pixels = audit_by_id[annot_ids[region_index]], selected_instance_pixels[mask_index]
        native_instances.append(dict(mask_index=mask_index, group_index=group_index, annot_id=str(annotation['annot_id']),
            desc_id=str(annotation['desc_id']), affordance_label=labels[group_index],
            affordance_index=args.affordance_to_index[labels[group_index]], source_affordance_label=annotation['affordance_label'],
            description=annotation['description'].strip(), visible=selected_instance_visibility[mask_index].tolist(),
            mask_present=instance_masks[mask_index].reshape(len(frame_indices), -1).any(1).tolist(),
            visible_point_counts=selected_instance_points[mask_index].tolist(), visible_pixel_counts=pixels.tolist(),
            processed_mask_pixels=pixels.tolist(), processed_mask_fraction=(pixels / float(args.image_resolution ** 2)).tolist(),
            mask_area_bins=[mask_area_bin(value) for value in pixels]))
    sample = dict(sample_id=sample_id, visit_id=str(visit_id), video_id=str(video_id),
        frame_ids=[record['frame_id'] for record in selected_records],
        camera_to_world=np.stack([record['camera_to_world'] for record in selected_records]).astype(np.float32),
        intrinsics=np.stack([record['intrinsics'] for record in selected_records]).astype(np.float32),
        instances=instances, num_instances=len(instances), native_instances=native_instances,
        num_native_instances=len(native_instances), num_affordance_types=int(selected_visibility.any(1).sum()),
        has_invisible_transition=bool(np.any(selected_visibility[:, 1:] != selected_visibility[:, :-1])),
        mask_cache_path=str(mask_path), mask_encoding='numpy.packbits', mask_space='native',
        mask_training_resolution=args.image_resolution, mask_shape=list(grouped_masks.shape),
        instance_mask_shape=list(instance_masks.shape), instance_mask_order='native_instances[mask_index]',
        selection={key: value for key, value in selection.items() if key != 'indices'})
    if args.surface_correspondence:
        correspondence = build_surface_correspondence(args, parser, scene_index, selected_records,
            [frame_infos[index] for index in frame_indices], instances, surface_cache,
            stable_seed(args.seed + sample_index, visit_id, video_id))
        if correspondence is not None:
            path = surface_dir / str(visit_id) / str(video_id) / f'sample_{sample_index:03d}.npz'
            save_surface_correspondence(path, correspondence); sample['surface_cache_path'] = str(path)
            sample['num_surface_points'] = len(correspondence['surface_labels'])
            sample['num_surface_observations'] = len(correspondence['pixel_indices'])
    return sample


def build_video(args, visit_id, video_id):
    parser = DataParser(args.data_root, args.split)
    records, _ = build_frame_records(parser, visit_id, video_id, max_candidate_frames=0, time_d_thresh=args.time_d_thresh)
    if len(records) < args.num_views: return visit_id, video_id, [], 'insufficient_frames', {}
    windows, selection_audit = select_blind_windows(args, parser, records)
    if len(windows) != args.windows_per_video:
        return visit_id, video_id, [], f'only_{len(windows)}_quality_windows', selection_audit

    # Annotation access begins only after every frame window has been frozen.
    selected_ids = sorted({str(records[index]['frame_id']) for window in windows for index in window['indices']}, key=float)
    record_map = {str(record['frame_id']): record for record in records}
    frozen_records = [record_map[frame_id] for frame_id in selected_ids]
    frozen_index = {str(record['frame_id']): index for index, record in enumerate(frozen_records)}
    scene_index = audit_functional_annotations(parser, visit_id)
    annot_ids, region_points = scene_index['eligible_annot_ids'], scene_index['region_points']
    audit_by_id = {row['annot_id']: row for row in scene_index['audit_rows']}
    dummy = np.ones((len(annot_ids), 1), bool)
    labels, groups, _ = build_affordance_groups(annot_ids, audit_by_id, dummy, args.affordance_mapping, args.affordance_labels)
    arrays = build_processed_mask_index(args, parser, annot_ids, region_points, frozen_records, groups)
    rows, surface_cache = [], {}
    for sample_index, window in enumerate(windows):
        indices = [frozen_index[str(records[index]['frame_id'])] for index in window['indices']]
        rows.append(materialize(args, parser, visit_id, video_id, sample_index, frozen_records, indices, labels, groups,
                                annot_ids, audit_by_id, arrays, args.mask_dir, args.surface_dir, scene_index,
                                surface_cache, window))
    return visit_id, video_id, rows, 'complete', selection_audit


def worker(task):
    args, visit_id, video_id = task
    return build_video(args, visit_id, video_id)


def video_pairs(args, parser):
    if args.source_manifest:
        source = torch.load(args.source_manifest, map_location='cpu', weights_only=False)
        return sorted({(str(row['visit_id']), str(row['video_id'])) for row in source['samples']})
    pairs = []
    for visit_id in parser.get_visits():
        _, _, downloaded = resolve_downloaded_video(parser, visit_id)
        pairs.extend((str(visit_id), str(video_id)) for video_id in downloaded)
    return pairs


