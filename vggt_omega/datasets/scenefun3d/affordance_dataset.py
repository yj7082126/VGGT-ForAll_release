"""Reusable processing for multi-object SceneFun3D affordance samples."""

from copy import copy
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as TF

from .dataset import (
    load_and_preprocess_frame_refs,
    lookup_pose,
    pose_enc_from_gt,
    relative_extrinsics_to_first,
    resize_depth_sequence_from_frame_infos,
    resize_intrinsics_from_frame_infos,
    scenefun3d_camera_to_world_to_extrinsics,
)


def resolve_downloaded_video(
    parser,
    visit_id,
    video_id=None,
    rgb_asset="hires_wide",
    depth_asset="hires_depth",
    intrinsics_asset="hires_wide_intrinsics",
):
    """Select a video with all RGB, depth, and intrinsics assets present."""
    official_videos = parser.get_videos(visit_id)
    downloaded_videos = []
    for candidate in official_videos:
        try:
            parser.get_rgb_frames(visit_id, candidate, rgb_asset)
            parser.get_depth_frames(visit_id, candidate, depth_asset)
            parser.get_camera_intrinsics(visit_id, candidate, intrinsics_asset)
            downloaded_videos.append(candidate)
        except FileNotFoundError:
            pass

    if video_id is None:
        if not downloaded_videos:
            raise RuntimeError(f"No complete downloaded video for visit {visit_id}")
        video_id = downloaded_videos[0]
    if video_id not in downloaded_videos:
        raise RuntimeError(f"Incomplete video {video_id}; available: {downloaded_videos}")
    return video_id, official_videos, downloaded_videos


def build_frame_records(
    parser,
    visit_id,
    video_id,
    max_candidate_frames=180,
    time_d_thresh=0.25,
    rgb_asset="hires_wide",
    depth_asset="hires_depth",
    intrinsics_asset="hires_wide_intrinsics",
    pose_source="colmap",
):
    """Index synchronized RGB/depth/intrinsics frames that have a valid pose."""
    rgb_map = parser.get_rgb_frames(visit_id, video_id, rgb_asset)
    depth_map = parser.get_depth_frames(visit_id, video_id, depth_asset)
    intrinsics_map = parser.get_camera_intrinsics(visit_id, video_id, intrinsics_asset)
    pose_cache = parser.get_camera_trajectory(visit_id, video_id, pose_source=pose_source)
    common_ids = sorted(set(rgb_map) & set(depth_map) & set(intrinsics_map), key=float)

    candidate_ids = common_ids
    if max_candidate_frames and len(common_ids) > max_candidate_frames:
        indices = np.unique(
            np.linspace(0, len(common_ids) - 1, max_candidate_frames).round().astype(np.int64)
        )
        candidate_ids = [common_ids[i] for i in indices]

    records = []
    for frame_id in candidate_ids:
        camera_to_world = lookup_pose(
            parser, frame_id, pose_cache, time_d_thresh=time_d_thresh
        )
        if camera_to_world is None:
            continue
        records.append({
            "frame_id": frame_id,
            "rgb_ref": rgb_map[frame_id],
            "depth_ref": depth_map[frame_id],
            "camera_to_world": camera_to_world.astype(np.float64),
            "intrinsics": parser.read_camera_intrinsics(
                intrinsics_map[frame_id], format="matrix"
            ).astype(np.float64),
        })
    return records, common_ids


def audit_functional_annotations(parser, visit_id, require_linked_description=True):
    """Audit native regions; require a unique text link only for text-grounded tasks."""
    scan_points = np.asarray(parser.get_laser_scan(visit_id).points)
    crop_mask = parser.get_crop_mask(visit_id).astype(bool)
    cropped_points = scan_points[crop_mask]
    descriptions = parser.get_descriptions(visit_id)

    descriptions_by_annot = defaultdict(list)
    for description in descriptions:
        for annot_id in description.get("annot_id", []):
            descriptions_by_annot[str(annot_id)].append(description)

    region_points, annotation_indices = {}, {}
    rows = []
    annotations = parser.get_annotations(visit_id, group_excluded_points=False)
    for annotation in annotations:
        annot_id = str(annotation["annot_id"])
        linked = descriptions_by_annot.get(annot_id, [])
        indices = np.asarray(annotation.get("indices", []), dtype=np.int64)
        indices = indices[(indices >= 0) & (indices < len(scan_points))]
        indices = indices[crop_mask[indices]] if len(indices) else indices
        annotation_indices[annot_id] = indices
        points = scan_points[indices]

        if annotation.get("label") == "exclude":
            status = "exclude_label"
        elif require_linked_description and len(linked) != 1:
            status = f"linked_descriptions={len(linked)}"
        elif len(points) == 0:
            status = "no_valid_points"
        else:
            status = "eligible"
            region_points[annot_id] = points.astype(np.float64)

        centroid = points.mean(0) if len(points) else np.full(3, np.nan)
        rows.append({
            "annot_id": annot_id,
            "affordance_label": annotation.get("label", ""),
            "num_points": len(points),
            "num_linked_descriptions": len(linked),
            "desc_id": str(linked[0]["desc_id"]) if len(linked) == 1 else "",
            "description": linked[0]["description"] if len(linked) == 1 else " | ".join(
                item["description"] for item in linked
            ),
            "centroid_x": centroid[0],
            "centroid_y": centroid[1],
            "centroid_z": centroid[2],
            "status": status,
        })

    eligible_ids = [row["annot_id"] for row in rows if row["status"] == "eligible"]
    multi_annot_descriptions = [
        description for description in descriptions if len(description.get("annot_id", [])) > 1
    ]
    return {
        "scan_points": scan_points,
        "crop_mask": crop_mask,
        "cropped_points": cropped_points,
        "descriptions": descriptions,
        "audit_rows": rows,
        "region_points": region_points,
        "annotation_indices": annotation_indices,
        "eligible_annot_ids": eligible_ids,
        "multi_annot_descriptions": multi_annot_descriptions,
    }


def project_region_depth_aware(
    points_world,
    camera_to_world,
    depth,
    intrinsics,
    depth_rel_tol=0.25,
    depth_abs_tol=0.03,
    dilation_radius=0,
):
    """Project a fixed 3D region and reject points occluded by measured depth."""
    height, width = depth.shape
    points_h = np.c_[points_world, np.ones(len(points_world))]
    points_camera = (np.linalg.inv(camera_to_world) @ points_h.T).T[:, :3]
    z = points_camera[:, 2]
    front = np.isfinite(points_camera).all(1) & (z > 1e-6)
    u = np.rint(
        points_camera[:, 0] * intrinsics[0, 0] / np.maximum(z, 1e-6) + intrinsics[0, 2]
    ).astype(np.int64)
    v = np.rint(
        points_camera[:, 1] * intrinsics[1, 1] / np.maximum(z, 1e-6) + intrinsics[1, 2]
    ).astype(np.int64)
    inside = front & (u >= 0) & (u < width) & (v >= 0) & (v < height)

    visible = np.zeros(len(points_world), dtype=bool)
    candidates = np.flatnonzero(inside)
    if len(candidates):
        measured = depth[v[candidates], u[candidates]]
        tolerance = np.maximum(depth_abs_tol, depth_rel_tol * measured)
        accepted = (
            np.isfinite(measured)
            & (measured > 0)
            & (np.abs(measured - z[candidates]) <= tolerance)
        )
        visible[candidates[accepted]] = True

    visible_indices = np.flatnonzero(visible)
    mask = np.zeros((height, width), np.uint8)
    if len(visible_indices):
        linear = v[visible_indices] * width + u[visible_indices]
        depth_order = np.argsort(z[visible_indices])
        _, first = np.unique(linear[depth_order], return_index=True)
        keep = visible_indices[depth_order[first]]
        mask[v[keep], u[keep]] = 1

    raw_pixels = int(mask.sum())
    if dilation_radius and raw_pixels:
        size = 2 * dilation_radius + 1
        mask = cv2.dilate(mask, np.ones((size, size), np.uint8))
    return mask.astype(bool), int(visible.sum()), raw_pixels


def build_projected_masks(
    parser,
    annot_ids,
    region_points,
    frame_records,
    min_visible_points=50,
    min_visible_pixels=50,
    depth_rel_tol=0.25,
    depth_abs_tol=0.03,
    dilation_radius=1,
):
    """Create native-resolution masks and visibility for one selected sample."""
    masks = [[None] * len(frame_records) for _ in annot_ids]
    visible = np.zeros((len(annot_ids), len(frame_records)), dtype=bool)
    point_counts = np.zeros_like(visible, dtype=np.int32)
    pixel_counts = np.zeros_like(visible, dtype=np.int32)
    for frame_index, record in enumerate(frame_records):
        depth = parser.read_depth_frame(record["depth_ref"]).astype(np.float32)
        for object_index, annot_id in enumerate(annot_ids):
            mask, num_points, num_pixels = project_region_depth_aware(
                region_points[annot_id],
                record["camera_to_world"],
                depth,
                record["intrinsics"],
                depth_rel_tol=depth_rel_tol,
                depth_abs_tol=depth_abs_tol,
                dilation_radius=dilation_radius,
            )
            masks[object_index][frame_index] = mask
            point_counts[object_index, frame_index] = num_points
            pixel_counts[object_index, frame_index] = num_pixels
            visible[object_index, frame_index] = (
                num_points >= min_visible_points and num_pixels >= min_visible_pixels
            )
    return masks, visible, point_counts, pixel_counts


def resize_binary_mask_from_frame_info(mask, frame_info):
    """Apply the same crop, resize, and padding recorded for a VGGT RGB frame."""
    left, top, right, bottom = frame_info["crop_box_xyxy"]
    mask = mask[top:bottom, left:right]
    resized_width, resized_height = frame_info["resized_size_wh"]
    mask = cv2.resize(
        mask.astype(np.uint8),
        (resized_width, resized_height),
        interpolation=cv2.INTER_NEAREST,
    )
    pad_left, pad_top, pad_right, pad_bottom = frame_info["pad_ltrb"]
    return np.pad(
        mask,
        ((pad_top, pad_bottom), (pad_left, pad_right)),
        constant_values=0,
    ).astype(bool)


def project_surface_indices_depth_aware(
    points_world, point_indices, camera_to_world, depth, intrinsics,
    depth_rel_tol=0.01, depth_abs_tol=0.03,
):
    """Return a native-resolution map from pixels to original scan-point indices."""
    height, width = depth.shape
    points_h = np.c_[points_world, np.ones(len(points_world))]
    points_camera = (np.linalg.inv(camera_to_world) @ points_h.T).T[:, :3]
    z = points_camera[:, 2]
    front = np.isfinite(points_camera).all(1) & (z > 1e-6)
    u = np.rint(points_camera[:, 0] * intrinsics[0, 0] / np.maximum(z, 1e-6) + intrinsics[0, 2]).astype(np.int64)
    v = np.rint(points_camera[:, 1] * intrinsics[1, 1] / np.maximum(z, 1e-6) + intrinsics[1, 2]).astype(np.int64)
    inside = front & (u >= 0) & (u < width) & (v >= 0) & (v < height)

    candidates = np.flatnonzero(inside)
    if len(candidates):
        measured = depth[v[candidates], u[candidates]]
        tolerance = np.maximum(depth_abs_tol, depth_rel_tol * measured)
        candidates = candidates[np.isfinite(measured) & (measured > 0) & (np.abs(measured - z[candidates]) <= tolerance)]

    index_map = np.full((height, width), -1, dtype=np.int32)
    if len(candidates):
        linear = v[candidates] * width + u[candidates]
        depth_order = np.argsort(z[candidates])
        _, first = np.unique(linear[depth_order], return_index=True)
        keep = candidates[depth_order[first]]
        index_map[v[keep], u[keep]] = np.asarray(point_indices, dtype=np.int32)[keep]
    return index_map


def resize_surface_index_map(index_map, frame_info):
    """Forward-splat visible scan indices through the RGB crop/resize/padding transform."""
    left, top, right, bottom = frame_info["crop_box_xyxy"]
    resized_width, resized_height = frame_info["resized_size_wh"]
    pad_left, pad_top, pad_right, pad_bottom = frame_info["pad_ltrb"]
    output = np.full((resized_height + pad_top + pad_bottom, resized_width + pad_left + pad_right), -1, dtype=np.int64)
    v, u = np.where(index_map >= 0)
    inside = (u >= left) & (u < right) & (v >= top) & (v < bottom)
    u, v = u[inside], v[inside]
    out_u = np.floor((u - left + 0.5) * resized_width / (right - left)).astype(np.int64).clip(0, resized_width - 1) + pad_left
    out_v = np.floor((v - top + 0.5) * resized_height / (bottom - top)).astype(np.int64).clip(0, resized_height - 1) + pad_top
    output[out_v, out_u] = index_map[v, u]
    return output


def load_surface_correspondence(path):
    with np.load(path) as cache:
        return {
            "pixel_shape": torch.from_numpy(cache["pixel_shape"].astype(np.int64)),
            "pixel_indices": torch.from_numpy(cache["pixel_indices"].astype(np.int64)),
            "surface_indices": torch.from_numpy(cache["surface_indices"].astype(np.int64)),
            "surface_labels": torch.from_numpy(cache["surface_labels"].astype(np.int64)),
            "surface_valid": torch.from_numpy(cache["surface_valid"].astype(bool)),
            "scan_point_indices": torch.from_numpy(cache["scan_point_indices"].astype(np.int64)),
        }


def load_packed_masks(path):
    """Load a mask cache written by build_scenefun3d_affordance_manifest.py."""
    with np.load(path) as cache:
        shape = tuple(int(value) for value in cache["mask_shape"])
        if "mask_slots" in cache:
            masks = np.zeros(shape, dtype=bool)
            for packed, (object_index, frame_index) in zip(cache["masks_packed"], cache["mask_slots"]):
                masks[object_index, frame_index] = np.unpackbits(
                    packed, count=shape[-2] * shape[-1]
                ).reshape(shape[-2:])
        else:
            masks = np.unpackbits(cache["masks_packed"])
            masks = masks[:np.prod(shape)].reshape(shape).astype(bool)
        result = {
            "masks": masks,
            "visibility": cache["visibility"].astype(bool),
            "visible_point_counts": cache["visible_point_counts"].astype(np.int32),
            "visible_pixel_counts": cache["visible_pixel_counts"].astype(np.int32),
        }
        if "supervision_valid_packed" in cache:
            valid_shape = tuple(int(value) for value in cache["supervision_valid_shape"])
            result["supervision_valid"] = np.unpackbits(cache["supervision_valid_packed"], count=np.prod(valid_shape)).reshape(valid_shape).astype(bool)
        if "instance_masks_packed" in cache:
            instance_shape = tuple(int(value) for value in cache["instance_mask_shape"])
            result.update(
                instance_masks=np.unpackbits(cache["instance_masks_packed"], count=np.prod(instance_shape)).reshape(instance_shape).astype(bool),
                instance_visibility=cache["instance_visibility"].astype(bool),
                instance_mask_present=cache["instance_mask_present"].astype(bool),
                instance_visible_point_counts=cache["instance_visible_point_counts"].astype(np.int32),
                instance_visible_pixel_counts=cache["instance_visible_pixel_counts"].astype(np.int32),
            )
        return result


def unpack_packed_mask(packed, shape, object_index, frame_index):
    """Decode one native-resolution mask without expanding the full cache."""
    _, num_frames, height, width = shape
    pixels_per_mask = height * width
    flat_index = object_index * num_frames + frame_index
    bit_start = flat_index * pixels_per_mask
    bit_end = bit_start + pixels_per_mask
    byte_start = bit_start // 8
    byte_end = (bit_end + 7) // 8
    bits = np.unpackbits(packed[byte_start:byte_end])
    offset = bit_start - byte_start * 8
    return bits[offset:offset + pixels_per_mask].reshape(height, width).astype(bool)


def load_and_resize_packed_masks(path, frame_infos, visibility, zero_invisible=True, frame_indices=None):
    """Incrementally decode masks and apply the RGB crop/resize/padding transform."""
    with np.load(path) as cache:
        shape = tuple(int(value) for value in cache["mask_shape"])
        packed = cache["masks_packed"]
        frame_indices = np.arange(shape[1]) if frame_indices is None else np.asarray(frame_indices)
        frame_lookup = {int(source): output for output, source in enumerate(frame_indices)}
        masks = np.zeros(
            (shape[0], len(frame_indices), frame_infos[0]["final_size_wh"][1], frame_infos[0]["final_size_wh"][0]),
            dtype=bool,
        )
        if "mask_slots" in cache:
            rows = zip(packed, cache["mask_slots"])
            for packed_mask, (object_index, source_frame) in rows:
                if int(source_frame) not in frame_lookup:
                    continue
                frame_index = frame_lookup[int(source_frame)]
                if zero_invisible and not visibility[object_index, frame_index]:
                    continue
                native_mask = np.unpackbits(
                    packed_mask, count=shape[-2] * shape[-1]
                ).reshape(shape[-2:]).astype(bool)
                masks[object_index, frame_index] = resize_binary_mask_from_frame_info(native_mask, frame_infos[frame_index])
        else:
            for object_index in range(shape[0]):
                for frame_index, source_frame in enumerate(frame_indices):
                    if zero_invisible and not visibility[object_index, frame_index]:
                        continue
                    native_mask = unpack_packed_mask(packed, shape, object_index, int(source_frame))
                    masks[object_index, frame_index] = resize_binary_mask_from_frame_info(native_mask, frame_infos[frame_index])
    return masks


def _resolve_manifest_cache_path(path, manifest_path):
    path = Path(path)
    if path.is_absolute() or path.exists():
        return path
    for parent in manifest_path.parents:
        candidate = parent / path
        if candidate.exists():
            return candidate
    return path


class SceneFun3DAffordanceDataset(Dataset):
    """Manifest-backed multi-region, multi-view SceneFun3D dataset."""

    def __init__(
        self,
        parser,
        manifest_path,
        image_resolution=256,
        image_mode="balanced",
        rgb_asset_identifier="hires_wide",
        depth_asset_identifier="hires_depth",
        return_masks=False,
        return_geometry=False,
        return_surface_correspondence=False,
        zero_invisible_masks=True,
        verbose=True,
        split=None,
        photometric_augmentation=False,
        aug_color_prob=0.8,
        aug_brightness=0.15,
        aug_contrast=0.15,
        aug_saturation=0.10,
        aug_hue=0.02,
        aug_blur_prob=0.15,
        aug_blur_sigma_min=0.2,
        aug_blur_sigma_max=0.6,
        max_frames=0,
        **kwargs,
    ):
        if photometric_augmentation and split != "train":
            raise ValueError("Photometric augmentation requires split='train'")
        for probability in (aug_color_prob, aug_blur_prob):
            if not 0 <= probability <= 1:
                raise ValueError("Augmentation probabilities must be in [0, 1]")
        if not ((aug_blur_sigma_min == aug_blur_sigma_max == 0)
                or 0 < aug_blur_sigma_min <= aug_blur_sigma_max):
            raise ValueError("Blur sigma must be (0, 0) to disable blur or satisfy 0 < min <= max")
        self.photometric_augmentation = photometric_augmentation
        self.color_jitter = ColorJitter(
            brightness=aug_brightness, contrast=aug_contrast,
            saturation=aug_saturation, hue=aug_hue,
        )
        self.aug_color_prob = aug_color_prob
        self.aug_blur_prob = aug_blur_prob
        self.aug_blur_sigma = (aug_blur_sigma_min, aug_blur_sigma_max)
        self.parser = parser
        self.manifest_path = Path(manifest_path).resolve()
        self.image_resolution = image_resolution
        self.image_mode = image_mode
        self.rgb_asset_identifier = rgb_asset_identifier
        self.depth_asset_identifier = depth_asset_identifier
        self.return_masks = return_masks
        self.return_geometry = return_geometry
        self.return_surface_correspondence = return_surface_correspondence
        self.zero_invisible_masks = zero_invisible_masks
        self.max_frames = max_frames
        if max_frames and return_surface_correspondence:
            raise ValueError("max_frames does not remap surface-correspondence indices")
        manifest = torch.load(
            self.manifest_path, map_location="cpu", weights_only=False
        )
        self.manifest_config = manifest.get("config", {})
        self.samples = manifest["samples"]
        self.affordance_labels = manifest["affordance_labels"]
        self.affordance_to_index = {
            label: index for index, label in enumerate(self.affordance_labels)
        }
        self._rgb_maps = {}
        self._depth_maps = {}
        if verbose:
            print(f"SceneFun3DAffordanceDataset loaded {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def collate_fn(batch):
        return collate_scenefun3d_affordance(batch)

    def _rgb_map(self, visit_id, video_id):
        key = (visit_id, video_id)
        if key not in self._rgb_maps:
            self._rgb_maps[key] = self.parser.get_rgb_frames(
                visit_id, video_id, self.rgb_asset_identifier
            )
        return self._rgb_maps[key]

    def _depth_map(self, visit_id, video_id):
        key = (visit_id, video_id)
        if key not in self._depth_maps:
            self._depth_maps[key] = self.parser.get_depth_frames(
                visit_id, video_id, self.depth_asset_identifier
            )
        return self._depth_maps[key]

    def _sample_augmentation(self):
        if not self.photometric_augmentation:
            return None
        jitter = torch.rand(()).item() < self.aug_color_prob
        blur = torch.rand(()).item() < self.aug_blur_prob and self.aug_blur_sigma[1] > 0
        params = ColorJitter.get_params(
            self.color_jitter.brightness, self.color_jitter.contrast,
            self.color_jitter.saturation, self.color_jitter.hue,
        ) if jitter else None
        sigma = torch.empty(()).uniform_(*self.aug_blur_sigma).item() if blur else None
        return params, sigma

    def _augment_images(self, images, frame_infos, augmentation=None):
        """Resample shared window-level photometric parameters; preserve padding."""
        if not self.photometric_augmentation:
            return images
        augmentation = self._sample_augmentation() if augmentation is None else augmentation
        params, sigma = augmentation
        if params is None and sigma is None:
            return images
        result = images.clone()
        adjustments = (TF.adjust_brightness, TF.adjust_contrast,
                       TF.adjust_saturation, TF.adjust_hue)
        for frame, info in enumerate(frame_infos):
            left, top, _, _ = info["pad_ltrb"]
            width, height = info["resized_size_wh"]
            crop = images[frame, :, top:top + height, left:left + width]
            if params is not None:
                order, *factors = params
                for operation in order.tolist():
                    if factors[operation] is not None:
                        crop = adjustments[operation](crop, factors[operation])
            if sigma is not None and min(height, width) > 1:
                crop = TF.gaussian_blur(crop, kernel_size=3, sigma=sigma)
            result[frame, :, top:top + height, left:left + width] = crop.clamp(0, 1)
        return result

    def augmentation_preview(self, index, seed=42):
        """Diagnostic copies only: clean, randomly augmented, and forced transforms.

        Uses configured training strengths even on a clean validation dataset.
        Does not mutate this dataset or advance the caller's CPU RNG state.
        """
        preview = copy(self)
        preview.photometric_augmentation = False
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            sample = preview[index]
            preview.photometric_augmentation = True
            sampled = preview._augment_images(sample["images"], sample["frame_infos"])
            preview.aug_color_prob = preview.aug_blur_prob = 1.0
            forced = preview._augment_images(sample["images"], sample["frame_infos"])
        return sample, sampled, forced

    def __getitem__(self, index):
        spec = self.samples[index]
        visit_id = str(spec["visit_id"])
        video_id = str(spec["video_id"])
        source_frame_ids = [str(frame_id) for frame_id in spec["frame_ids"]]
        frame_indices = (np.linspace(0, len(source_frame_ids) - 1, self.max_frames).round().astype(np.int64)
                         if self.max_frames and len(source_frame_ids) > self.max_frames
                         else np.arange(len(source_frame_ids)))
        frame_ids = [source_frame_ids[index] for index in frame_indices]
        rgb_map = self._rgb_map(visit_id, video_id)
        images, frame_infos = load_and_preprocess_frame_refs(
            self.parser,
            [rgb_map[frame_id] for frame_id in frame_ids],
            mode=self.image_mode,
            image_resolution=self.image_resolution,
        )
        augmentation = self._sample_augmentation()
        images = self._augment_images(images, frame_infos, augmentation)

        instance_specs = spec["instances"]
        visibility = np.asarray(
            [instance["visible"] for instance in instance_specs], dtype=bool
        )[:, frame_indices]
        point_counts = np.asarray(
            [instance["visible_point_counts"] for instance in instance_specs],
            dtype=np.int32,
        )[:, frame_indices]
        pixel_counts = np.asarray(
            [instance["visible_pixel_counts"] for instance in instance_specs],
            dtype=np.int32,
        )[:, frame_indices]
        native_intrinsics = np.asarray(spec["intrinsics"], dtype=np.float32)[frame_indices]
        resized_intrinsics = resize_intrinsics_from_frame_infos(
            native_intrinsics, frame_infos
        )
        instances = {
            "annot_ids": [instance["annot_id"] for instance in instance_specs],
            "desc_ids": [instance["desc_id"] for instance in instance_specs],
            "affordance_labels": [
                instance["affordance_label"] for instance in instance_specs
            ],
            "descriptions": [instance["description"] for instance in instance_specs],
            "text_prompts": [instance["text_prompt"] for instance in instance_specs],
            "qwen_keys": [instance["qwen_key"] for instance in instance_specs],
            "visible": torch.from_numpy(visibility),
            "visible_point_counts": torch.from_numpy(point_counts),
            "visible_pixel_counts": torch.from_numpy(pixel_counts),
            "instance_valid": torch.ones(len(instance_specs), dtype=torch.bool),
        }
        affordance_presence = torch.zeros(len(self.affordance_labels), dtype=torch.bool)
        affordance_visibility = torch.zeros(
            len(self.affordance_labels), len(frame_ids), dtype=torch.bool
        )
        for instance_index, label in enumerate(instances["affordance_labels"]):
            class_index = self.affordance_to_index[label]
            affordance_presence[class_index] |= instances["visible"][instance_index].any()
            affordance_visibility[class_index] |= instances["visible"][instance_index]
        if self.return_masks:
            mask_path = _resolve_manifest_cache_path(
                spec["mask_cache_path"], self.manifest_path
            )
            masks = load_and_resize_packed_masks(
                mask_path,
                frame_infos,
                visibility,
                zero_invisible=self.zero_invisible_masks,
                frame_indices=frame_indices,
            )
            instances["masks"] = torch.from_numpy(masks)
            affordance_masks = torch.zeros(
                len(self.affordance_labels), *instances["masks"].shape[1:],
                dtype=torch.bool,
            )
            for instance_index, label in enumerate(instances["affordance_labels"]):
                affordance_masks[self.affordance_to_index[label]] |= instances["masks"][instance_index]

        sample = {
            "sample_id": spec["sample_id"],
            "visit_id": visit_id,
            "video_id": video_id,
            "frame_ids": frame_ids,
            "source_num_frames": len(source_frame_ids),
            "images": images,
            "frame_infos": frame_infos,
            "affordance_presence": affordance_presence,
            "affordance_visibility": affordance_visibility,
            "camera_to_world": torch.from_numpy(
                np.asarray(spec["camera_to_world"], dtype=np.float32)[frame_indices]
            ),
            "intrinsics": torch.from_numpy(
                resized_intrinsics
            ),
            "native_intrinsics": torch.from_numpy(native_intrinsics),
            "num_instances": len(instance_specs),
            "instances": instances,
        }
        if self.return_masks:
            sample["affordance_masks"] = affordance_masks
        if self.return_surface_correspondence:
            surface_path = _resolve_manifest_cache_path(spec["surface_cache_path"], self.manifest_path)
            sample["surface_correspondence"] = load_surface_correspondence(surface_path)
        if self.return_geometry:
            camera_to_world = np.asarray(spec["camera_to_world"], dtype=np.float32)[frame_indices]
            extrinsics = scenefun3d_camera_to_world_to_extrinsics(camera_to_world)
            relative_extrinsics = relative_extrinsics_to_first(extrinsics)
            depth_map = self._depth_map(visit_id, video_id)
            depth_maps, depth_masks = resize_depth_sequence_from_frame_infos(
                self.parser,
                [depth_map[frame_id] for frame_id in frame_ids],
                frame_infos,
            )
            sample.update({
                "gt_pose_enc": pose_enc_from_gt(
                    relative_extrinsics, resized_intrinsics, images.shape[-2:]
                )[0],
                "gt_depth": torch.from_numpy(np.stack(depth_maps)).float(),
                "gt_depth_mask": torch.from_numpy(np.stack(depth_masks)),
                "eval_extrinsics": torch.from_numpy(extrinsics).float(),
                "eval_depth": torch.from_numpy(np.stack(depth_maps)).float(),
                "eval_depth_mask": torch.from_numpy(np.stack(depth_masks)),
            })
        return sample


def _pad_instance_tensors(values, max_instances):
    shape = (len(values), max_instances, *values[0].shape[1:])
    padded = torch.zeros(shape, dtype=values[0].dtype)
    for batch_index, value in enumerate(values):
        padded[batch_index, :len(value)] = value
    return padded


def collate_scenefun3d_affordance(batch):
    """Pad the instance dimension while preserving per-sample string metadata."""
    max_instances = max(item["num_instances"] for item in batch)
    output = {
        "sample_id": [item["sample_id"] for item in batch],
        "visit_id": [item["visit_id"] for item in batch],
        "video_id": [item["video_id"] for item in batch],
        "frame_ids": [item["frame_ids"] for item in batch],
        "source_num_frames": torch.tensor([item["source_num_frames"] for item in batch]),
        "images": torch.stack([item["images"] for item in batch]),
        "affordance_presence": torch.stack([
            item["affordance_presence"] for item in batch
        ]),
        "affordance_visibility": torch.stack([
            item["affordance_visibility"] for item in batch
        ]),
        "camera_to_world": torch.stack([item["camera_to_world"] for item in batch]),
        "intrinsics": torch.stack([item["intrinsics"] for item in batch]),
        "native_intrinsics": torch.stack([item["native_intrinsics"] for item in batch]),
        "num_instances": torch.tensor(
            [item["num_instances"] for item in batch], dtype=torch.long
        ),
    }
    instance_keys = [
        "annot_ids", "desc_ids", "affordance_labels", "descriptions",
        "text_prompts", "qwen_keys",
    ]
    output["instances"] = {
        key: [item["instances"][key] for item in batch] for key in instance_keys
    }
    tensor_keys = [
        "visible", "visible_point_counts", "visible_pixel_counts", "instance_valid"
    ]
    if "qwen_targets" in batch[0]["instances"]:
        tensor_keys.append("qwen_targets")
    for key in ("masks", "masks_detail"):
        if key in batch[0]["instances"]:
            tensor_keys.append(key)
    for key in tensor_keys:
        output["instances"][key] = _pad_instance_tensors(
            [item["instances"][key] for item in batch], max_instances
        )
    if "affordance_masks" in batch[0]:
        output["affordance_masks"] = torch.stack([
            item["affordance_masks"] for item in batch
        ])
    if "affordance_masks_detail" in batch[0]:
        output["affordance_masks_detail"] = torch.stack([item["affordance_masks_detail"] for item in batch])
    if "surface_correspondence" in batch[0]:
        output["surface_correspondence"] = [item["surface_correspondence"] for item in batch]
    for key in (
        "gt_pose_enc", "gt_depth", "gt_depth_mask",
        "eval_extrinsics", "eval_depth", "eval_depth_mask",
    ):
        if key in batch[0]:
            output[key] = torch.stack([item[key] for item in batch])
    return output


