"""Sample-isolated, class-constrained 3D instance AP."""

import itertools
from collections import defaultdict, deque

import numpy as np


def connectivity_offsets(connectivity, radius=1):
    offsets = []
    for offset in itertools.product(range(-radius, radius + 1), repeat=3):
        if offset == (0, 0, 0):
            continue
        active_axes = sum(value != 0 for value in offset)
        if connectivity == 6 and active_axes != 1:
            continue
        if connectivity == 18 and active_axes == 3:
            continue
        offsets.append(offset)
    return offsets


def connected_components(coordinates, connectivity=26, radius=1):
    coordinates = np.asarray(coordinates, dtype=np.int64)
    if not len(coordinates):
        return []
    lookup = {tuple(coordinate): index for index, coordinate in enumerate(coordinates)}
    unseen, offsets, components = set(lookup), connectivity_offsets(connectivity, radius), []
    while unseen:
        start = unseen.pop()
        queue, component = deque([start]), []
        while queue:
            coordinate = queue.popleft()
            component.append(lookup[coordinate])
            for offset in offsets:
                neighbor = tuple(coordinate[axis] + offset[axis] for axis in range(3))
                if neighbor in unseen:
                    unseen.remove(neighbor); queue.append(neighbor)
        components.append(np.asarray(component, dtype=np.int64))
    return components


def make_ground_truth_instances(sample_id, coordinates, targets, metadata):
    instances, dropped = [], 0
    for instance_index, entry in enumerate(metadata):
        selected = np.flatnonzero(targets[:, instance_index])
        if not len(selected):
            dropped += 1
            continue
        instances.append({
            "sample_id": sample_id, "annot_id": entry["annot_id"], "label": entry["label"],
            "voxels": frozenset(tuple(coordinate) for coordinate in coordinates[selected]),
        })
    return instances, dropped


def make_predicted_instances(sample_id, coordinates, scores, predictions, labels, connectivity, min_voxels,
                             confidence_quantile, component_radius=1):
    instances = []
    for class_index, label in enumerate(labels):
        selected = np.flatnonzero(predictions[:, class_index])
        for component_index, local_indices in enumerate(
                connected_components(coordinates[selected], connectivity, component_radius)):
            indices = selected[local_indices]
            if len(indices) < min_voxels:
                continue
            instances.append({
                "sample_id": sample_id, "component_id": f"{sample_id}:{label}:{component_index}",
                "label": label, "confidence": float(np.quantile(scores[indices, class_index], confidence_quantile)),
                "voxels": frozenset(tuple(coordinate) for coordinate in coordinates[indices]),
            })
    return instances


def instance_iou(prediction, target):
    intersection = len(prediction["voxels"] & target["voxels"])
    union = len(prediction["voxels"]) + len(target["voxels"]) - intersection
    return intersection / union if union else 0.0


def match_instances(predictions, targets, threshold, strict=True):
    target_groups = defaultdict(list)
    for target_index, target in enumerate(targets):
        target_groups[(target["sample_id"], target["label"])].append((target_index, target))
    matched, decisions = set(), []
    for prediction in sorted(predictions, key=lambda row: row["confidence"], reverse=True):
        best_index, best_iou = None, -1.0
        for target_index, target in target_groups[(prediction["sample_id"], prediction["label"])]:
            if target_index in matched:
                continue
            iou = instance_iou(prediction, target)
            if iou > best_iou:
                best_index, best_iou = target_index, iou
        is_match = best_index is not None and (best_iou > threshold if strict else best_iou >= threshold)
        if is_match:
            matched.add(best_index)
        decisions.append({"confidence": prediction["confidence"], "true_positive": is_match, "iou": max(best_iou, 0.0)})
    return decisions, matched


def integrate_ap(decisions, num_targets, mode):
    if not num_targets:
        return float("nan")
    if not decisions:
        return 0.0
    scores = np.asarray([row["confidence"] for row in decisions], dtype=np.float64)
    true = np.asarray([row["true_positive"] for row in decisions], dtype=np.float64)
    if mode == "envelope":
        true = true[np.argsort(-scores, kind="stable")]
        recall = np.cumsum(true) / num_targets
        precision = np.cumsum(true) / np.arange(1, len(true) + 1)
        recall, precision = np.r_[0.0, recall, 1.0], np.r_[0.0, precision, 0.0]
        precision = np.maximum.accumulate(precision[::-1])[::-1]
        changes = np.flatnonzero(recall[1:] != recall[:-1])
        return float(np.sum((recall[changes + 1] - recall[changes]) * precision[changes + 1]))

    order = np.argsort(scores)
    true_sorted, score_sorted = true[order], scores[order]
    cumulative_true = np.cumsum(true_sorted)
    _, unique_indices = np.unique(score_sorted, return_index=True)
    precision, recall = np.zeros(len(unique_indices) + 1), np.zeros(len(unique_indices) + 1)
    num_true = cumulative_true[-1]
    hard_false_negatives = num_targets - int(num_true)
    cumulative_true = np.append(cumulative_true, 0)
    for result_index, score_index in enumerate(unique_indices):
        cumulative = cumulative_true[score_index - 1]
        true_positive = num_true - cumulative
        false_positive = len(score_sorted) - score_index - true_positive
        false_negative = cumulative + hard_false_negatives
        precision[result_index] = true_positive / max(true_positive + false_positive, 1)
        recall[result_index] = true_positive / max(true_positive + false_negative, 1)
    precision[-1], recall[-1] = 1.0, 0.0
    return float(np.dot(precision, np.convolve(np.r_[recall[0], recall, 0.0], [-0.5, 0.0, 0.5], "valid")))


def _empty_summary(num_predictions):
    return {
        "AP_percent": float("nan"), "AP25_percent": float("nan"), "AP50_percent": float("nan"),
        "AR_percent": float("nan"), "AR25_percent": float("nan"), "AR50_percent": float("nan"),
        "precision50_percent": float("nan"), "recall50_percent": float("nan"),
        "num_gt_instances": 0, "num_pred_instances": num_predictions,
        "tp50": 0, "fp50": num_predictions, "fn50": 0, "mean_matched_iou50": float("nan"),
    }


def evaluate_instances(predictions, targets, labels, ap_integration="mask3d"):
    strict = ap_integration == "mask3d"
    thresholds = np.arange(0.50, 0.95, 0.05) if strict else np.arange(0.50, 0.96, 0.05)

    def summarize(selected_predictions, selected_targets):
        if not selected_targets:
            return _empty_summary(len(selected_predictions))
        values, matches = {}, {}
        for threshold in np.r_[0.25, thresholds]:
            decisions, matched = match_instances(selected_predictions, selected_targets, float(threshold), strict)
            values[float(threshold)] = integrate_ap(decisions, len(selected_targets), ap_integration)
            matches[float(threshold)] = decisions, matched
        decisions50, matched50 = matches[0.5]
        true_positive = len(matched50)
        recall = {threshold: 100 * len(matches[float(threshold)][1]) / len(selected_targets) for threshold in np.r_[0.25, thresholds]}
        return {
            "AP_percent": 100 * float(np.mean([values[float(threshold)] for threshold in thresholds])),
            "AP25_percent": 100 * values[0.25], "AP50_percent": 100 * values[0.5],
            "AR_percent": float(np.mean([recall[threshold] for threshold in thresholds])),
            "AR25_percent": recall[0.25], "AR50_percent": recall[0.5],
            "precision50_percent": 100 * true_positive / max(len(selected_predictions), 1),
            "recall50_percent": 100 * true_positive / len(selected_targets),
            "num_gt_instances": len(selected_targets), "num_pred_instances": len(selected_predictions),
            "tp50": true_positive, "fp50": len(selected_predictions) - true_positive,
            "fn50": len(selected_targets) - true_positive,
            "mean_matched_iou50": float(np.mean([row["iou"] for row in decisions50 if row["true_positive"]])) if true_positive else float("nan"),
        }

    return {
        "instance_micro": summarize(predictions, targets),
        "per_class_diagnostic": {
            label: summarize([row for row in predictions if row["label"] == label],
                             [row for row in targets if row["label"] == label]) for label in labels},
    }


def make_instance_accumulator(labels, ap_integration):
    thresholds = [float(value) for value in np.r_[0.25, np.arange(0.50, 0.95 if ap_integration == "mask3d" else 0.96, 0.05)]]
    def bucket():
        return {"num_targets": 0, "num_predictions": 0, "decisions": {threshold: [] for threshold in thresholds}}
    return {"ap_integration": ap_integration, "thresholds": thresholds,
            "instance_micro": bucket(), "per_class_diagnostic": {label: bucket() for label in labels}}


def accumulate_instances(accumulator, predictions, targets, labels):
    strict = accumulator["ap_integration"] == "mask3d"
    selections = {"instance_micro": (predictions, targets)}
    selections.update({label: ([row for row in predictions if row["label"] == label],
                               [row for row in targets if row["label"] == label]) for label in labels})
    for name, (selected_predictions, selected_targets) in selections.items():
        bucket = accumulator["instance_micro"] if name == "instance_micro" else accumulator["per_class_diagnostic"][name]
        bucket["num_targets"] += len(selected_targets)
        bucket["num_predictions"] += len(selected_predictions)
        for threshold in accumulator["thresholds"]:
            decisions, _ = match_instances(selected_predictions, selected_targets, threshold, strict)
            bucket["decisions"][threshold].extend(decisions)


def summarize_instance_accumulator(accumulator):
    mode = accumulator["ap_integration"]
    average_thresholds = [threshold for threshold in accumulator["thresholds"] if threshold >= 0.5]
    def summarize(bucket):
        targets, predictions = bucket["num_targets"], bucket["num_predictions"]
        if not targets:
            return _empty_summary(predictions)
        values = {threshold: integrate_ap(bucket["decisions"][threshold], targets, mode)
                  for threshold in accumulator["thresholds"]}
        recall = {threshold: 100 * sum(row["true_positive"] for row in bucket["decisions"][threshold]) / targets
                  for threshold in accumulator["thresholds"]}
        decisions50 = bucket["decisions"][0.5]
        true_positive = sum(row["true_positive"] for row in decisions50)
        return {
            "AP_percent": 100 * float(np.mean([values[threshold] for threshold in average_thresholds])),
            "AP25_percent": 100 * values[0.25], "AP50_percent": 100 * values[0.5],
            "AR_percent": float(np.mean([recall[threshold] for threshold in average_thresholds])),
            "AR25_percent": recall[0.25], "AR50_percent": recall[0.5],
            "precision50_percent": 100 * true_positive / max(predictions, 1),
            "recall50_percent": 100 * true_positive / targets,
            "num_gt_instances": targets, "num_pred_instances": predictions,
            "tp50": true_positive, "fp50": predictions - true_positive, "fn50": targets - true_positive,
            "mean_matched_iou50": float(np.mean([row["iou"] for row in decisions50 if row["true_positive"]])) if true_positive else float("nan"),
        }
    return {
        "instance_micro": summarize(accumulator["instance_micro"]),
        "per_class_diagnostic": {label: summarize(bucket) for label, bucket in accumulator["per_class_diagnostic"].items()},
    }


__all__ = [
    "accumulate_instances", "connected_components", "evaluate_instances", "instance_iou", "integrate_ap",
    "make_ground_truth_instances", "make_instance_accumulator", "make_predicted_instances", "match_instances",
    "summarize_instance_accumulator",
]
