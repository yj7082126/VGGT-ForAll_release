from __future__ import annotations

import warnings

import torch
from PIL import Image
from torchvision import transforms as TF

from .resize import (
    balanced_target_shape,
    crop_to_supported_aspect_ratio,
    load_rgb_image,
    max_size_target_shape,
)


def load_and_preprocess_images(image_path_list, mode="balanced", image_resolution=512, patch_size=16):
    """Load images for VGGT-Omega inference.

    `balanced` keeps the total token count close to image_resolution**2.
    `max_size` resizes the longest side to image_resolution.
    Both modes first center-crop extreme aspect ratios into [0.5, 2.0].
    """
    if len(image_path_list) == 0:
        raise ValueError("At least 1 image is required")
    if mode not in ["balanced", "max_size"]:
        raise ValueError("Mode must be either 'balanced' or 'max_size'")
    if image_resolution <= 0:
        raise ValueError("image_resolution must be positive")
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if image_resolution % patch_size != 0:
        raise ValueError("image_resolution must be divisible by patch_size")

    images = []
    shapes = set()
    to_tensor = TF.ToTensor()

    for image_path in image_path_list:
        image = crop_to_supported_aspect_ratio(load_rgb_image(image_path))
        width, height = image.size
        aspect_ratio = height / max(width, 1)

        if mode == "balanced":
            target_h, target_w = balanced_target_shape(aspect_ratio, image_resolution, patch_size)
        else:
            target_h, target_w = max_size_target_shape(aspect_ratio, image_resolution, patch_size)

        image = image.resize((target_w, target_h), Image.Resampling.BICUBIC)
        image = to_tensor(image)

        shapes.add((image.shape[1], image.shape[2]))
        images.append(image)

    if len(shapes) > 1:
        warnings.warn(f"Found images with different shapes: {shapes}; padding to a common size.", stacklevel=2)
        images = pad_images_to_common_size(images, shapes)

    # return torch.stack(images)
    return images


def pad_images_to_common_size(images, shapes):
    max_height = max(shape[0] for shape in shapes)
    max_width = max(shape[1] for shape in shapes)

    padded_images = []
    for image in images:
        h_padding = max_height - image.shape[1]
        w_padding = max_width - image.shape[2]
        if h_padding > 0 or w_padding > 0:
            pad_top = h_padding // 2
            pad_bottom = h_padding - pad_top
            pad_left = w_padding // 2
            pad_right = w_padding - pad_left
            image = torch.nn.functional.pad(
                image,
                (pad_left, pad_right, pad_top, pad_bottom),
                mode="constant",
                value=1.0,
            )
        padded_images.append(image)

    return padded_images