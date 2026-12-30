# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import warnings

import torch
import torch.nn as nn
from vggt_omega.models.aggregator import Aggregator
from vggt_omega.models.heads import CameraHead, DenseHead, TextAlignmentHead


class VGGTOmega(nn.Module):
    """Minimal VGGT-Omega inference model for camera and depth prediction."""

    def __init__(
        self,
        patch_size: int = 16,
        embed_dim: int = 1024,
        enable_camera: bool = True,
        enable_depth: bool = True,
        enable_alignment: bool = False,
    ) -> None:
        super().__init__()

        self.aggregator = Aggregator(patch_size=patch_size, embed_dim=embed_dim)
        _warn_if_rope_not_max(self.aggregator)
        self.camera_head = CameraHead(dim_in=2 * embed_dim) if enable_camera else None
        self.dense_head = DenseHead(dim_in=2 * embed_dim, patch_size=patch_size) if enable_depth else None
        self.text_alignment_head = TextAlignmentHead(dim_in=2 * embed_dim) if enable_alignment else None

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        if len(images.shape) == 4:
            images = images.unsqueeze(0)

        amp_dtype = torch.bfloat16 if images.is_cuda and torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            aggregated_tokens_list, patch_token_start = self.aggregator(images)

        final_tokens = aggregated_tokens_list[-1]
        if final_tokens is None:
            raise ValueError("Aggregator did not cache the final layer, which VGGTOmega needs.")

        predictions = {
            "camera_and_register_tokens": final_tokens[:, :, :patch_token_start].contiguous(),
        }

        with torch.autocast(device_type="cuda", enabled=False):
            if self.camera_head is not None:
                predictions["pose_enc"] = self.camera_head(
                    aggregated_tokens_list,
                    patch_token_start=patch_token_start,
                )

            if self.dense_head is not None:
                depth, depth_conf = self.dense_head(
                    aggregated_tokens_list,
                    images=images,
                    patch_token_start=patch_token_start,
                )
                predictions["depth"] = depth
                predictions["depth_conf"] = depth_conf

            if self.text_alignment_head is not None:
                predictions.update(
                    self.text_alignment_head(
                        aggregated_tokens_list,
                        patch_token_start=patch_token_start,
                    )
                )

        if not self.training:
            predictions["images"] = images
        return predictions


class AffordanceMaskFineTuneVGGT(nn.Module):
    def __init__(self, vggt, mask_head):
        super().__init__()
        self.vggt = vggt
        self.multi_affordance_mask_head = mask_head

    def train(self, mode=True):
        """Train the decoder while keeping the frozen reconstruction backbone in evaluation mode."""
        super().train(mode)
        self.vggt.eval()
        return self

    def forward(self, images, run_camera=True, run_depth=True, use_amp=True):
        amp_dtype = torch.bfloat16 if images.is_cuda and torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast(
            device_type="cuda", dtype=amp_dtype,
            enabled=images.is_cuda and use_amp,
        ):
            aggregated_tokens, patch_token_start = self.vggt.aggregator(images)
        with torch.autocast(
            device_type="cuda", dtype=amp_dtype,
            enabled=images.is_cuda and use_amp,
        ):
            output = self.multi_affordance_mask_head(
                aggregated_tokens, patch_token_start=patch_token_start,
                image_size=images.shape[-2:], source_images=images,
            )
        if self.training and "low_res_mask_logits" in output:
            # This output is diagnostic-only. Detaching it lets DDP correctly
            # classify its dedicated projection as unused instead of waiting for
            # a gradient from a loss that intentionally does not supervise it.
            output["low_res_mask_logits"] = output["low_res_mask_logits"].detach()
        output["images"] = images
        with torch.autocast(device_type="cuda", enabled=False):
            if run_camera:
                output["pose_enc"] = self.vggt.camera_head(
                    aggregated_tokens, patch_token_start=patch_token_start,
                )
            if run_depth:
                depth, depth_conf = self.vggt.dense_head(
                    aggregated_tokens, images=images,
                    patch_token_start=patch_token_start,
                )
                output.update(depth=depth, depth_conf=depth_conf)
        return output

    def set_trainable_scope(self, scope):
        """Freeze VGGT and train only the released affordance decoder."""
        if scope != "mask_head":
            raise ValueError("The release trains only the frozen-backbone mask head")
        self.train_scope = scope
        self.vggt.requires_grad_(False)
        self.multi_affordance_mask_head.requires_grad_(True)




def _warn_if_rope_not_max(aggregator: nn.Module) -> None:
    for name, module in (("aggregator.patch_embed", aggregator.patch_embed), ("aggregator", aggregator)):
        rope_embed = getattr(module, "rope_embed", None)
        normalize_coords = getattr(rope_embed, "normalize_coords", None)
        if normalize_coords != "max":
            warnings.warn(
                f"{name} RoPE normalize_coords is {normalize_coords!r}; "
                "the released VGGT-Omega checkpoint was trained with 'max'.",
                stacklevel=2,
            )
