from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_rgb_image(image):
    if isinstance(image, (str, Path)):
        with Image.open(image) as img:
            if img.mode == "RGBA":
                background = Image.new("RGBA", img.size, (255, 255, 255, 255))
                img = Image.alpha_composite(background, img)
            return img.convert("RGB")

    if isinstance(image, Image.Image):
        if image.mode == "RGBA":
            background = Image.new("RGBA", image.size, (255, 255, 255, 255))
            image = Image.alpha_composite(background, image)
        return image.convert("RGB")

    if isinstance(image, np.ndarray):
        if image.ndim != 3:
            raise ValueError("Expected an HWC image array")
        if image.shape[-1] == 4:
            return Image.fromarray(image.astype(np.uint8), mode="RGBA").convert("RGB")
        if image.shape[-1] == 3:
            return Image.fromarray(image.astype(np.uint8), mode="RGB")
        raise ValueError("Expected image array with 3 or 4 channels in the last dimension")

    raise TypeError(f"Unsupported image input type: {type(image)!r}")


def crop_to_supported_aspect_ratio(image, min_aspect_ratio=0.5, max_aspect_ratio=2.0):
    width, height = image.size
    aspect_ratio = height / max(width, 1)

    if aspect_ratio < min_aspect_ratio:
        crop_width = min(width, max(1, int(round(height / min_aspect_ratio))))
        left = max((width - crop_width) // 2, 0)
        return image.crop((left, 0, left + crop_width, height))

    if aspect_ratio > max_aspect_ratio:
        crop_height = min(height, max(1, int(round(width * max_aspect_ratio))))
        top = max((height - crop_height) // 2, 0)
        return image.crop((0, top, width, top + crop_height))

    return image


def balanced_target_shape(aspect_ratio, image_resolution, patch_size):
    token_number = (image_resolution // patch_size) ** 2
    w_patches = np.sqrt(token_number / aspect_ratio)
    h_patches = token_number / w_patches
    w_patches = max(1, int(np.round(w_patches)))
    h_patches = max(1, int(np.round(h_patches)))
    return h_patches * patch_size, w_patches * patch_size


def max_size_target_shape(aspect_ratio, image_resolution, patch_size):
    if aspect_ratio >= 1.0:
        height = image_resolution
        width = round_to_patch_multiple(image_resolution / aspect_ratio, patch_size)
    else:
        width = image_resolution
        height = round_to_patch_multiple(image_resolution * aspect_ratio, patch_size)
    return height, width


def round_to_patch_multiple(value, patch_size):
    return max(patch_size, int(np.round(float(value) / patch_size)) * patch_size)