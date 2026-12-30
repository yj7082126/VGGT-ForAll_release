"""Checkpoint-local VGGT prediction cache shared by affordance evaluation tools."""

import json
import os
import zlib
from pathlib import Path

import torch


CACHE_VERSION = 1
CACHE_OUTPUT_KEYS = ("mask_logits", "depth", "depth_conf", "pose_enc")


def _cache_digest(value):
    encoded = json.dumps(value, sort_keys=True).encode()
    return f"{zlib.crc32(encoded):08x}{zlib.adler32(encoded):08x}"


def prediction_cache_directory(checkpoint_path, image_resolution, use_amp, base_checkpoint):
    stat = checkpoint_path.stat()
    identity = {
        "version": CACHE_VERSION, "checkpoint": checkpoint_path.name,
        "checkpoint_size": stat.st_size, "checkpoint_mtime_ns": stat.st_mtime_ns,
        "image_resolution": image_resolution, "use_amp": use_amp,
        "base_checkpoint": str(Path(base_checkpoint).expanduser().resolve()) if base_checkpoint else None,
    }
    return checkpoint_path.parent / "cache" / f"scenefun3d_mapeval_{_cache_digest(identity)}"


def prediction_cache_path(cache_directory, item):
    identity = {
        "sample_id": str(item["sample_id"]), "visit_id": str(item["visit_id"]),
        "video_id": str(item["video_id"]), "frame_ids": [str(value) for value in item["frame_ids"]],
    }
    return cache_directory / f"{_cache_digest(identity)}.pt"


def save_prediction_cache(path, output):
    payload = {key: output[key].detach().cpu() for key in CACHE_OUTPUT_KEYS}
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_prediction_cache(path, images):
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    output = {key: payload[key].to(images.device, non_blocking=True) for key in CACHE_OUTPUT_KEYS}
    output["images"] = images
    return output
