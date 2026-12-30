"""Reusable evaluation primitives; CLI scripts should only orchestrate them."""

from .instance_ap import (
    accumulate_instances,
    connected_components,
    evaluate_instances,
    make_ground_truth_instances,
    make_instance_accumulator,
    make_predicted_instances,
    summarize_instance_accumulator,
)

from .scenefun3d_sample import (
    evaluate_scenefun3d_association_sample,
    evaluate_scenefun3d_sample,
    evaluate_scenefun3d_support_sample,
)
from .voxel_fusion import voxelize_sample, voxelize_sample_with_view_support

__all__ = [
    "accumulate_instances",  "connected_components",
    "evaluate_instances", "evaluate_scenefun3d_association_sample", "evaluate_scenefun3d_sample", "evaluate_scenefun3d_support_sample",
    "make_ground_truth_instances", "make_instance_accumulator", "make_predicted_instances",
    "summarize_instance_accumulator", "voxelize_sample",
    "voxelize_sample_with_view_support",
]
