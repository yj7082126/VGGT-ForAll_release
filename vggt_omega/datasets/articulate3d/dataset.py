"""Manifest-backed Articulate3D affordance crops compatible with the VGGT trainer."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from vggt_omega.datasets.scenefun3d.affordance_dataset import collate_scenefun3d_affordance, load_packed_masks, load_surface_correspondence


def resolve_path(path, manifest_path):
    path = Path(path)
    if path.is_absolute() or path.exists(): return path
    for parent in manifest_path.parents:
        candidate = parent / path
        if candidate.exists(): return candidate
    return path


class Articulate3DAffordanceDataset(Dataset):
    def __init__(self, manifest_path, split=None, image_resolution=512, return_masks=False, return_geometry=False, return_surface_correspondence=False, max_frames=0, **kwargs):
        if image_resolution != 512: raise ValueError("Articulate3D V1 manifests contain native-source 512 crops; use --image_resolution 512")
        if return_geometry: raise ValueError("Articulate3D V1 does not yet cache metric depth for pose/depth supervision")
        if max_frames and return_surface_correspondence: raise ValueError("max_frames cannot remap cached Articulate3D surface correspondences")
        self.manifest_path = Path(manifest_path).resolve(); manifest = torch.load(self.manifest_path, map_location="cpu", weights_only=False)
        if split and manifest["split"] != split: raise ValueError(f"Manifest split {manifest['split']} != requested {split}")
        self.samples, self.affordance_labels = manifest["samples"], manifest["affordance_labels"]
        self.affordance_to_index = {label: index for index, label in enumerate(self.affordance_labels)}
        self.return_masks, self.return_surface_correspondence, self.max_frames = return_masks, return_surface_correspondence, max_frames

    def __len__(self): return len(self.samples)

    @staticmethod
    def collate_fn(batch):
        output = collate_scenefun3d_affordance(batch)
        max_instances = output["instances"]["instance_valid"].shape[1]
        weights = torch.zeros(len(batch), max_instances, batch[0]["images"].shape[0])
        for batch_index, item in enumerate(batch): weights[batch_index, :item["num_instances"]] = item["instances"]["loss_weights"]
        output["instances"]["loss_weights"] = weights
        if "supervision_valid" in batch[0]: output["supervision_valid"] = torch.stack([item["supervision_valid"] for item in batch])
        return output

    def __getitem__(self, index):
        spec = self.samples[index]
        source_indices = np.linspace(0, len(spec["frame_ids"]) - 1, self.max_frames).round().astype(int) if self.max_frames and len(spec["frame_ids"]) > self.max_frames else np.arange(len(spec["frame_ids"]))
        images = torch.stack([TF.to_tensor(Image.open(resolve_path(spec["image_paths"][i], self.manifest_path)).convert("RGB")) for i in source_indices])
        instance_specs = spec["instances"]; visibility = np.asarray([row["visible"] for row in instance_specs], dtype=bool)[:, source_indices]
        pixel_counts = np.asarray([row["visible_pixel_counts"] for row in instance_specs], dtype=np.int32)[:, source_indices]
        loss_weights = np.asarray([row["loss_weights"] for row in instance_specs], dtype=np.float32)[:, source_indices]
        instances = {
            "annot_ids": [row["annot_id"] for row in instance_specs], "desc_ids": [row["desc_id"] for row in instance_specs],
            "affordance_labels": [row["affordance_label"] for row in instance_specs], "descriptions": [row["description"] for row in instance_specs],
            "text_prompts": [row["text_prompt"] for row in instance_specs], "qwen_keys": [row["qwen_key"] for row in instance_specs],
            "visible": torch.from_numpy(visibility), "visible_point_counts": torch.from_numpy(pixel_counts), "visible_pixel_counts": torch.from_numpy(pixel_counts),
            "loss_weights": torch.from_numpy(loss_weights), "instance_valid": torch.ones(len(instance_specs), dtype=torch.bool),
        }
        affordance_visibility = torch.zeros(len(self.affordance_labels), len(source_indices), dtype=torch.bool)
        if self.return_masks:
            cache = load_packed_masks(resolve_path(spec["mask_cache_path"], self.manifest_path)); masks = cache["masks"][:, source_indices]
            instances["masks"] = torch.from_numpy(masks)
            affordance_masks = torch.zeros(len(self.affordance_labels), len(source_indices), 512, 512, dtype=torch.bool)
            for object_index, label in enumerate(instances["affordance_labels"]):
                class_index = self.affordance_to_index[label]; affordance_masks[class_index] |= instances["masks"][object_index]; affordance_visibility[class_index] |= instances["visible"][object_index]
        presence = affordance_visibility.any(1)
        intrinsics = torch.from_numpy(np.asarray(spec["intrinsics"], dtype=np.float32)[source_indices])
        sample = {
            "sample_id": spec["sample_id"], "visit_id": spec["scene_id"], "video_id": "dslr", "frame_ids": [spec["frame_ids"][i] for i in source_indices],
            "source_num_frames": len(spec["frame_ids"]), "images": images, "frame_infos": [dict(final_size_wh=(512, 512)) for _ in source_indices],
            "affordance_presence": presence, "affordance_visibility": affordance_visibility,
            "camera_to_world": torch.from_numpy(np.asarray(spec["camera_to_world"], dtype=np.float32)[source_indices]),
            "intrinsics": intrinsics, "native_intrinsics": intrinsics.clone(), "num_instances": len(instance_specs), "instances": instances,
        }
        if self.return_masks: sample["affordance_masks"] = affordance_masks
        if self.return_masks and "supervision_valid" in cache: sample["supervision_valid"] = torch.from_numpy(cache["supervision_valid"][source_indices])
        if self.return_surface_correspondence: sample["surface_correspondence"] = load_surface_correspondence(resolve_path(spec["surface_cache_path"], self.manifest_path))
        return sample
