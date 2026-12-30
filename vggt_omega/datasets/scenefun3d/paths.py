"""
Helpers for parsing the data

SceneFun3D Toolkit
"""

from pathlib import Path

data_asset_to_path = {
    "lowres_wide": "<data_dir>/<visit_id>/<video_id>/lowres_wide/",
    "lowres_wide_intrinsics": "<data_dir>/<visit_id>/<video_id>/lowres_wide_intrinsics/",
    "lowres_depth": "<data_dir>/<visit_id>/<video_id>/lowres_depth/",
    "confidence": "<data_dir>/<visit_id>/<video_id>/confidence/",
    "hires_wide": "<data_dir>/<visit_id>/<video_id>/hires_wide/",
    "hires_wide_intrinsics": "<data_dir>/<visit_id>/<video_id>/hires_wide_intrinsics/",
    "hires_depth": "<data_dir>/<visit_id>/<video_id>/hires_depth/",
    "faro_render_lmdb": "<data_dir>/<visit_id>/<video_id>/render_wide.lmdb",
    "lowres_poses": "<data_dir>/<visit_id>/<video_id>/lowres_poses.traj",
    "hires_poses": "<data_dir>/<visit_id>/<video_id>/hires_poses.traj",
    "vid_mov": "<data_dir>/<visit_id>/<video_id>/<video_id>.mov",
    "vid_mp4": "<data_dir>/<visit_id>/<video_id>/<video_id>.mp4",
    "arkit_mesh": "<data_dir>/<visit_id>/<video_id>/<video_id>_arkit_mesh.ply",
    "laser_scan_5mm": "<data_dir>/<visit_id>/<visit_id>_laser_scan.ply",
    "crop_mask": "<data_dir>/<visit_id>/<visit_id>_crop_mask.npy",
    "transform": "<data_dir>/<visit_id>/<video_id>/<video_id>_transform.npy",
    "annotations": "<data_dir>/<visit_id>/<visit_id>_annotations.json",
    "descriptions": "<data_dir>/<visit_id>/<visit_id>_descriptions.json",
    "motions": "<data_dir>/<visit_id>/<visit_id>_motions.json",
    "owl_mask_dir": "<data_dir>/<visit_id>/<video_id>/<mask_type>",
    "owl_mask_lmdb": "<data_dir>/<visit_id>/<video_id>/<mask_type>.lmdb",
    "mask_index": "<data_dir>/<visit_id>/<visit_id>_<mask_type>_masks.json",
    "llm_cot": "<data_dir>/<visit_id>/<visit_id>_<llm_type>_cot.json",
    "gdino_boxes": "<data_dir>/<visit_id>/<visit_id>_gdino.json",
    "gt_points": "<data_dir>/<visit_id>/<visit_id>_gt_points.json",
    "pred_points": "<data_dir>/<visit_id>/<visit_id>_<pred_type>_points.json",
}

def resolve_cache_path(
    path, manifest_path, source_data_root=None, active_data_root=None, source_cache_roots=(),
):
    """Resolve cache paths while allowing the downloaded dataset root to move."""
    path = Path(path).expanduser()
    manifest_path = Path(manifest_path)
    source_data_root = Path(source_data_root).expanduser() if source_data_root else None
    active_data_root = Path(active_data_root).expanduser() if active_data_root else None
    candidates = [path]
    if path.is_absolute():
        if source_data_root and active_data_root and path.is_relative_to(source_data_root):
            candidates.append(active_data_root / path.relative_to(source_data_root))
        for source_cache_root in map(Path, source_cache_roots):
            if path.is_relative_to(source_cache_root):
                candidates.append(manifest_path.parent / path.relative_to(source_cache_root))
        if "datasets_cache" in path.parts:
            cache_suffix = Path(*path.parts[path.parts.index("datasets_cache"):])
            candidates.append(Path(__file__).resolve().parents[3] / cache_suffix)
    else:
        candidates.extend(parent / path for parent in manifest_path.parents)
        if active_data_root:
            candidates.append(active_data_root / path)
    for candidate in dict.fromkeys(candidates):
        if candidate.exists():
            return candidate
    attempted = "\n  ".join(str(candidate) for candidate in dict.fromkeys(candidates))
    raise FileNotFoundError(f"Could not resolve cached refiner asset {path}; tried:\n  {attempted}")
