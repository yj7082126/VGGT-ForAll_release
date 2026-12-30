"""Voxel fusion shared by affordance evaluation entry points."""

import numpy as np


def voxelize_sample(xyz, scores, predictions, targets, voxel_size):
    """Max-fuse scores and logical-OR hard predictions/targets into 3D voxels."""
    coordinates = np.floor(xyz / voxel_size).astype(np.int64)
    unique, inverse = np.unique(coordinates, axis=0, return_inverse=True)
    voxel_scores = np.full((len(unique), scores.shape[1]), -np.inf, dtype=np.float32)
    voxel_predictions = np.zeros((len(unique), predictions.shape[1]), dtype=bool)
    voxel_targets = np.zeros((len(unique), targets.shape[1]), dtype=bool)
    for class_index in range(scores.shape[1]):
        np.maximum.at(voxel_scores[:, class_index], inverse, scores[:, class_index])
        np.logical_or.at(voxel_predictions[:, class_index], inverse, predictions[:, class_index])
    for instance_index in range(targets.shape[1]):
        np.logical_or.at(voxel_targets[:, instance_index], inverse, targets[:, instance_index])
    return unique, voxel_scores, voxel_predictions, voxel_targets


def voxelize_sample_with_view_support(xyz, scores, predictions, targets, frame_indices, voxel_size):
    """Legacy voxel fusion plus the source-frame membership of each positive class-voxel."""
    coordinates = np.floor(xyz / voxel_size).astype(np.int64)
    unique, inverse = np.unique(coordinates, axis=0, return_inverse=True)
    voxel_scores = np.full((len(unique), scores.shape[1]), -np.inf, dtype=np.float32)
    voxel_predictions = np.zeros((len(unique), predictions.shape[1]), dtype=bool)
    voxel_targets = np.zeros((len(unique), targets.shape[1]), dtype=bool)
    frame_support = np.zeros((len(unique), predictions.shape[1], int(frame_indices.max()) + 1), dtype=bool)

    for class_index in range(scores.shape[1]):
        np.maximum.at(voxel_scores[:, class_index], inverse, scores[:, class_index])
        positive = predictions[:, class_index]
        if positive.any():
            pairs = np.unique(np.stack((inverse[positive], frame_indices[positive]), axis=1), axis=0)
            voxel_predictions[pairs[:, 0], class_index] = True
            frame_support[pairs[:, 0], class_index, pairs[:, 1]] = True
    for instance_index in range(targets.shape[1]):
        np.logical_or.at(voxel_targets[:, instance_index], inverse, targets[:, instance_index])
    return unique, voxel_scores, voxel_predictions, voxel_targets, frame_support


__all__ = ["voxelize_sample", "voxelize_sample_with_view_support"]
