# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared utilities for VGGT-Omega."""

from .affordance_mask import (
    affordance_mask_logit_margins,
    affordance_mask_probabilities,
    decode_affordance_masks,
)
from .faro_surfel_renderer import FaroSurfelRender, FaroSurfelRenderer, annotation_mask_from_point_index, render_faro_surfels
from .alignment import (
    infer_alignment_output_dim_from_state_dict,
    load_vggt_alignment_checkpoint,
    maybe_resize_alignment_projector,
    unwrap_state_dict,
)
from .losses_and_metrics import (
    align_predictions_to_gt,
    affordance_mask_targets,
    compute_affordance_mask_loss_v2,
    compute_affordance_map,
    compute_depth_metrics,
    compute_depth_metrics_batch,
    compute_pose_metrics,
    print_metrics_table,
    rotation_angle_error,
)


__all__ = [
    "align_predictions_to_gt",
    "affordance_mask_logit_margins",
    "affordance_mask_probabilities",
    "affordance_mask_targets",
    "compute_affordance_mask_loss_v2",
    "compute_affordance_map",
    "FaroSurfelRender",
    "FaroSurfelRenderer",
    "annotation_mask_from_point_index",
    "render_faro_surfels",
    "compute_depth_metrics",
    "compute_depth_metrics_batch",
    "decode_affordance_masks",
    "infer_alignment_output_dim_from_state_dict",
    "compute_pose_metrics",
    "load_vggt_alignment_checkpoint",
    "maybe_resize_alignment_projector",
    "print_metrics_table",
    "rotation_angle_error",
    "unwrap_state_dict",
]
