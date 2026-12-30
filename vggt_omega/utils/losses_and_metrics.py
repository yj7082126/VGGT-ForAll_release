import numpy as np
import torch
import torch.nn.functional as F

from vggt_omega.utils.affordance_mask import decode_affordance_masks
from vggt_omega.utils.pose_enc import encoding_to_camera

AFFORDANCE_LABELS = ['foot_push', 'hook_pull', 'hook_turn',
 'key_press', 'pinch_pull', 'plug_in', 'rotate',
 'tip_push', 'unplug']


def rotation_angle_error(R_pred: np.ndarray, R_gt: np.ndarray) -> float:
    R_rel = R_pred @ R_gt.T
    trace = np.clip(np.trace(R_rel), -1.0, 3.0)
    angle = np.degrees(np.arccos((trace - 1.0) / 2.0))
    return float(angle)


def translation_error(t_pred: np.ndarray, t_gt: np.ndarray) -> float:
    return float(np.linalg.norm(t_pred - t_gt))


def compute_pose_auc(rot_errors, trans_errors, thresholds=None):
    if thresholds is None:
        thresholds_deg = [5, 15, 45]
        thresholds_m = [0.5, 1.5, 4.5]
    else:
        thresholds_deg = [t[0] for t in thresholds]
        thresholds_m = [t[1] for t in thresholds]

    rot_errors = np.array(rot_errors, dtype=np.float64)
    trans_errors = np.array(trans_errors, dtype=np.float64)
    if rot_errors.size == 0:
        return {
            "AUC@5": float("nan"),
            "AUC@15": float("nan"),
            "AUC@45": float("nan"),
            "Rot_Error_Mean": float("nan"),
            "Rot_Error_Median": float("nan"),
            "Trans_Error_Mean": float("nan"),
            "Trans_Error_Median": float("nan"),
        }

    results = {}
    for deg, meters in zip(thresholds_deg, thresholds_m):
        correct = (rot_errors < deg) & (trans_errors < meters)
        results[f"AUC@{deg}"] = float(correct.mean() * 100.0)

    results["Rot_Error_Mean"] = float(rot_errors.mean())
    results["Rot_Error_Median"] = float(np.median(rot_errors))
    results["Trans_Error_Mean"] = float(trans_errors.mean())
    results["Trans_Error_Median"] = float(np.median(trans_errors))
    return results


def align_predictions_to_gt(
    pred_extrinsics: np.ndarray,
    gt_extrinsics: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    def to_4x4(E):
        batch = E.shape[0]
        E4 = np.zeros((batch, 4, 4), dtype=np.float64)
        E4[:, :3, :4] = E
        E4[:, 3, 3] = 1.0
        return E4

    def to_3x4(E4):
        return E4[:, :3, :4]

    pred_4x4 = to_4x4(pred_extrinsics.astype(np.float64))
    gt_4x4 = to_4x4(gt_extrinsics.astype(np.float64))

    pred_0_inv = np.linalg.inv(pred_4x4[0:1])
    gt_0_inv = np.linalg.inv(gt_4x4[0:1])

    pred_rel = pred_4x4 @ pred_0_inv
    gt_rel = gt_4x4 @ gt_0_inv
    return to_3x4(pred_rel), to_3x4(gt_rel)


def compute_pose_metrics(
    pred_extrinsics: np.ndarray,
    gt_extrinsics: np.ndarray,
    scale_align: bool = True,
) -> dict[str, float]:
    num_frames = pred_extrinsics.shape[0]
    pred_rel, gt_rel = align_predictions_to_gt(pred_extrinsics, gt_extrinsics)

    pred_R = pred_rel[:, :3, :3]
    pred_t = pred_rel[:, :3, 3]
    gt_R = gt_rel[:, :3, :3]
    gt_t = gt_rel[:, :3, 3]

    if scale_align and num_frames > 1:
        pred_scale = np.linalg.norm(pred_t[1:], axis=1).mean() + 1e-8
        gt_scale = np.linalg.norm(gt_t[1:], axis=1).mean() + 1e-8
        scale_factor = gt_scale / pred_scale
        pred_t = pred_t * scale_factor
    else:
        scale_factor = 1.0

    rot_errors = []
    trans_errors = []
    for i in range(1, num_frames):
        rot_errors.append(rotation_angle_error(pred_R[i], gt_R[i]))
        trans_errors.append(translation_error(pred_t[i], gt_t[i]))

    metrics = compute_pose_auc(rot_errors, trans_errors)
    metrics["scale_factor"] = float(scale_factor)
    metrics["num_frames"] = num_frames
    return metrics


def compute_depth_metrics(pred_depth, gt_depth, valid_mask=None, min_depth=0.5, max_depth=80.0,
    scale_align=True):
    pred = pred_depth.copy().astype(np.float64)
    gt = gt_depth.copy().astype(np.float64)

    mask = (gt > min_depth) & (gt < max_depth) & np.isfinite(gt) & np.isfinite(pred) & (pred > 0)
    if valid_mask is not None:
        mask = mask & valid_mask.astype(bool)

    if mask.sum() == 0:
        return {
            k: float("nan")
            for k in ["AbsRel", "SqRel", "RMSE", "RMSE_log", "d1", "d2", "d3", "num_valid_points"]
        }

    pred_valid = pred[mask]
    gt_valid = gt[mask]

    if scale_align:
        scale = np.median(gt_valid) / (np.median(pred_valid) + 1e-8)
        pred_valid = pred_valid * scale

    thresh = np.maximum(gt_valid / pred_valid, pred_valid / gt_valid)
    d1 = float((thresh < 1.25).mean())
    d2 = float((thresh < 1.25**2).mean())
    d3 = float((thresh < 1.25**3).mean())
    abs_rel = float(np.mean(np.abs(gt_valid - pred_valid) / gt_valid))
    sq_rel = float(np.mean((gt_valid - pred_valid) ** 2 / gt_valid))
    rmse = float(np.sqrt(np.mean((gt_valid - pred_valid) ** 2)))
    rmse_log = float(np.sqrt(np.mean((np.log(gt_valid) - np.log(pred_valid)) ** 2)))

    return {
        "AbsRel": abs_rel,
        "SqRel": sq_rel,
        "RMSE": rmse,
        "RMSE_log": rmse_log,
        "d1": d1,
        "d2": d2,
        "d3": d3,
        "num_valid_points": int(mask.sum()),
    }


def compute_depth_metrics_batch(pred_depth_list, gt_depth_list, valid_mask_list=None, min_depth=0.5,
    max_depth=80.0, scale_align=True):
    if valid_mask_list is None:
        valid_mask_list = [None] * len(pred_depth_list)

    all_metrics = []
    for pred_depth, gt_depth, valid_mask in zip(pred_depth_list, gt_depth_list, valid_mask_list):
        metrics = compute_depth_metrics(
            pred_depth,
            gt_depth,
            valid_mask=valid_mask,
            min_depth=min_depth,
            max_depth=max_depth,
            scale_align=scale_align,
        )
        all_metrics.append(metrics)

    keys = all_metrics[0].keys()
    out = {}
    for key in keys:
        values = [m[key] for m in all_metrics if not np.isnan(m[key])]
        out[key] = float(np.mean(values)) if values else float("nan")
    return out


def print_metrics_table(metrics: dict, title: str = "Evaluation Results"):
    print(f"\n{title}")
    print("=" * len(title))
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:20s}: {value:.4f}")
        else:
            print(f"{key:20s}: {value}")


#%%


def affordance_mask_targets(target_masks, ignore_index=-100):
    """Convert [B,K,S,H,W] binary masks into one exclusive class per pixel."""
    target_masks = target_masks.bool()
    count = target_masks.sum(dim=1)
    targets = target_masks.float().argmax(dim=1).long() + 1
    targets[count == 0] = 0
    targets[count > 1] = ignore_index
    return targets


def compute_affordance_mask_loss_v2(
    mask_logits,
    target_masks,
    ce_weight=1.0,
    dice_weight=1.0,
    foreground_ce_weight=20.0,
    ignore_index=-100,
    valid_pixel_mask=None,
    active_class_mask=None,
):
    """Exclusive background-plus-affordance CE plus foreground Dice objective."""
    class_logits = torch.cat((torch.zeros_like(mask_logits[:, :1]), mask_logits), dim=1)
    if active_class_mask is not None:
        active_class_mask = active_class_mask.to(mask_logits.device, dtype=torch.bool)
        if active_class_mask.shape != mask_logits.shape[:2]:
            raise ValueError(f"active class mask {tuple(active_class_mask.shape)} != {tuple(mask_logits.shape[:2])}")
        inactive_targets = target_masks.bool().flatten(2).any(2) & ~active_class_mask
        if inactive_targets.any():
            raise ValueError("Target masks contain foreground for a class marked inactive")
        active_with_background = torch.cat((torch.ones_like(active_class_mask[:, :1]), active_class_mask), dim=1)
        class_logits.masked_fill_(~active_with_background[:, :, None, None, None], -torch.finfo(class_logits.dtype).max)
    probabilities = class_logits.softmax(dim=1)
    target_classes = affordance_mask_targets(target_masks, ignore_index)
    if valid_pixel_mask is not None:
        valid_pixel_mask = valid_pixel_mask.to(mask_logits.device, dtype=torch.bool)
        if valid_pixel_mask.shape != target_classes.shape:
            raise ValueError(f"valid pixel mask {tuple(valid_pixel_mask.shape)} != {tuple(target_classes.shape)}")
        target_classes = target_classes.masked_fill(~valid_pixel_mask, ignore_index)
    class_weights = mask_logits.new_ones(mask_logits.shape[1] + 1)
    class_weights[1:] = foreground_ce_weight
    ce_loss = F.cross_entropy(
        class_logits,
        target_classes,
        weight=class_weights,
        ignore_index=ignore_index,
    )

    valid = (target_classes != ignore_index)[:, None]
    target_masks = target_masks.float() * valid
    foreground_probabilities = probabilities[:, 1:] * valid
    intersection = (foreground_probabilities * target_masks).sum((-1, -2))
    denominator = (
        foreground_probabilities.sum((-1, -2))
        + target_masks.sum((-1, -2))
    )
    dice = (2 * intersection + 1) / (denominator + 1)
    positive = target_masks.sum((-1, -2)) > 0
    dice_loss = (1 - dice)[positive].mean() if positive.any() else ce_loss * 0

    total_loss = ce_weight * ce_loss + dice_weight * dice_loss
    return total_loss, {
        "mask_loss": total_loss.detach(),
        "ce_loss": ce_loss.detach(),
        "dice_loss": dice_loss.detach(),
    }


#%%
def mean_metric_dict(items):
    if not items:
        return {}
    return {
        key: float(np.mean([item[key] for item in items if not np.isnan(item[key])]))
        for key in items[0]
    }


def update_geometry_metrics(pose_results, depth_results, output, batch, image_size, args):
    pred_extrinsics, _ = encoding_to_camera(output["pose_enc"], image_size)
    pred_extrinsics = pred_extrinsics.detach().float().cpu().numpy()
    pred_depth = output["depth"].detach().float().cpu().numpy()
    gt_extrinsics = batch["eval_extrinsics"].cpu().numpy()
    gt_depth = batch["eval_depth"].cpu().numpy()
    gt_depth_mask = batch["eval_depth_mask"].cpu().numpy()
    for batch_index in range(len(pred_extrinsics)):
        pose_results.append(compute_pose_metrics(
            pred_extrinsics[batch_index], gt_extrinsics[batch_index], scale_align=True,
        ))
        depth_results.append(compute_depth_metrics_batch(
            [pred_depth[batch_index, frame, :, :, 0] for frame in range(pred_depth.shape[1])],
            [gt_depth[batch_index, frame] for frame in range(gt_depth.shape[1])],
            [gt_depth_mask[batch_index, frame] for frame in range(gt_depth_mask.shape[1])],
            min_depth=args.depth_min, max_depth=args.depth_max, scale_align=True,
        ))


#%%


def new_affordance_mask_metric_state(num_classes):
    return {
        "intersection": torch.zeros(num_classes, dtype=torch.float64),
        "prediction": torch.zeros(num_classes, dtype=torch.float64),
        "target": torch.zeros(num_classes, dtype=torch.float64),
        "union": torch.zeros(num_classes, dtype=torch.float64),
        "visibility_tp": 0.0,
        "visibility_fp": 0.0,
        "visibility_fn": 0.0,
    }


@torch.no_grad()
def update_affordance_mask_metric_state(
    state, logits, target_masks, min_pred_mask_pixels=32,
    valid_pixel_mask=None, active_class_mask=None,
):
    prediction = decode_affordance_masks(
        logits, min_mask_pixels=min_pred_mask_pixels
    )["affordance_masks"]
    target = target_masks.bool()
    valid = target.sum(dim=1, keepdim=True) <= 1
    if valid_pixel_mask is not None:
        valid &= valid_pixel_mask.to(target.device, dtype=torch.bool)[:, None]
    prediction &= valid
    target = target & valid
    if active_class_mask is not None:
        active = active_class_mask.to(target.device, dtype=torch.bool)[:, :, None, None, None]
        prediction &= active
        target &= active
    reduce_dims = (0, 2, 3, 4)
    intersection = (prediction & target).sum(reduce_dims).double().cpu()
    pred_sum = prediction.sum(reduce_dims).double().cpu()
    target_sum = target.sum(reduce_dims).double().cpu()
    state["intersection"] += intersection
    state["prediction"] += pred_sum
    state["target"] += target_sum
    state["union"] += pred_sum + target_sum - intersection

    predicted_visible = prediction.any((-1, -2))
    target_visible = target.sum((-1, -2)) > 0
    state["visibility_tp"] += float((predicted_visible & target_visible).sum())
    state["visibility_fp"] += float((predicted_visible & ~target_visible).sum())
    state["visibility_fn"] += float((~predicted_visible & target_visible).sum())


def finalize_affordance_mask_metrics(state, labels):
    dice = 2 * state["intersection"] / (
        state["prediction"] + state["target"]
    ).clamp_min(1)
    iou = state["intersection"] / state["union"].clamp_min(1)
    tp = float(state["intersection"].sum())
    fp = float((state["prediction"] - state["intersection"]).sum())
    fn = float((state["target"] - state["intersection"]).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    vtp, vfp, vfn = (
        state["visibility_tp"], state["visibility_fp"], state["visibility_fn"]
    )
    metrics = {
        "macro_dice": float(dice.mean()),
        "macro_iou": float(iou.mean()),
        "pixel_precision": precision,
        "pixel_recall": recall,
        "pixel_f1": 2 * precision * recall / max(precision + recall, 1e-8),
        "visibility_precision": vtp / max(vtp + vfp, 1),
        "visibility_recall": vtp / max(vtp + vfn, 1),
        "visibility_f1": 2 * vtp / max(2 * vtp + vfp + vfn, 1),
    }
    for class_index, label in enumerate(labels):
        metrics[f"dice_{label}"] = float(dice[class_index])
        metrics[f"iou_{label}"] = float(iou[class_index])
    return metrics


def compute_affordance_map(target_labels, prediction_scores, labels=AFFORDANCE_LABELS, valid_mask=None, class_agnostic_reduce="sum"):
    """Compute point-wise AP per affordance class and their macro mean."""
    def _average_precision(target, score):
        if not target.any():
            return float("nan")
        score = np.nan_to_num(score, nan=-1e30, posinf=1e30, neginf=-1e30)
        order = np.argsort(-score, kind="stable")
        target, score = target[order], score[order]
        threshold_ends = np.r_[np.flatnonzero(np.diff(score)), len(score) - 1]
        true_positives = np.cumsum(target)[threshold_ends]
        precision = true_positives / (threshold_ends + 1)
        recall = true_positives / target.sum()
        return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))

    if torch.is_tensor(target_labels):
        target_labels = target_labels.detach().cpu().numpy()
    if torch.is_tensor(prediction_scores):
        prediction_scores = prediction_scores.detach().float().cpu().numpy()

    target_labels = np.asarray(target_labels)
    prediction_scores = np.asarray(prediction_scores)
    target_labels = target_labels.reshape(-1, target_labels.shape[-1]).astype(bool)
    prediction_scores = prediction_scores.reshape(-1, prediction_scores.shape[-1])
    if valid_mask is not None:
        if torch.is_tensor(valid_mask):
            valid_mask = valid_mask.detach().cpu().numpy()
        valid_mask = np.asarray(valid_mask).reshape(-1).astype(bool)
        target_labels = target_labels[valid_mask]
        prediction_scores = prediction_scores[valid_mask]

    if labels is None:
        labels = [str(index) for index in range(target_labels.shape[1])]
    metrics = {}
    average_precisions = []
    for class_index, label in enumerate(labels):
        target = target_labels[:, class_index]
        class_ap = _average_precision(target, prediction_scores[:, class_index])
        if np.isfinite(class_ap):
            average_precisions.append(class_ap)
        metrics[f"AP_{label}"] = class_ap

    metrics["mAP"] = float(np.mean(average_precisions)) if average_precisions else float("nan")
    agnostic_scores = prediction_scores.max(axis=1) if class_agnostic_reduce == "max" else prediction_scores.sum(axis=1)
    metrics["mAP (class agnostic)"] = _average_precision(target_labels.any(axis=1), agnostic_scores)
    return metrics


def semantic_affordance_mask_records(target_labels, prediction_scores, labels=AFFORDANCE_LABELS, predicted_labels=None, confidence_quantile=None):
    """Describe one scene using one union mask per semantic class.

    Use supplied decoded masks when available; otherwise decode scores against a
    background class. Regions sharing a label remain one semantic mask.
    """
    if torch.is_tensor(target_labels):
        target_labels = target_labels.detach().cpu().numpy()
    if torch.is_tensor(prediction_scores):
        prediction_scores = prediction_scores.detach().float().cpu().numpy()
    targets = np.asarray(target_labels).reshape(-1, len(labels)).astype(bool)
    scores = np.asarray(prediction_scores).reshape(-1, len(labels))
    if predicted_labels is None:
        foreground_score = scores.sum(1).clip(0, 1)
        class_map = np.concatenate(((1 - foreground_score)[:, None], scores), axis=1).argmax(1)
        predictions = np.stack([class_map == index + 1 for index in range(len(labels))], axis=1)
    else:
        if torch.is_tensor(predicted_labels):
            predicted_labels = predicted_labels.detach().cpu().numpy()
        predictions = np.asarray(predicted_labels).reshape(-1, len(labels)).astype(bool)
        foreground_score = scores.max(1)

    def record(target, predicted, confidence):
        intersection = np.logical_and(target, predicted).sum()
        union = np.logical_or(target, predicted).sum()
        target_points, predicted_points = int(target.sum()), int(predicted.sum())
        false_positive, false_negative = predicted_points - intersection, target_points - intersection
        return {
            "target_present": bool(target.any()), "predicted_present": bool(predicted.any()),
            "target_points": target_points, "predicted_points": predicted_points,
            "intersection_points": int(intersection),
            "false_positive_points": int(false_positive), "false_negative_points": int(false_negative),
            "precision": float(intersection / predicted_points) if predicted_points else float("nan"),
            "recall": float(intersection / target_points) if target_points else float("nan"),
            "dice": float(2 * intersection / (target_points + predicted_points)) if target_points + predicted_points else 1.0,
            "iou": float(intersection / union) if union else 1.0,
            "area_ratio": float(predicted_points / target_points) if target_points else float("nan"),
            "confidence": float(confidence),
        }

    def mask_confidence(values):
        if not len(values):
            return 0.0
        return float(values.max() if confidence_quantile is None else np.quantile(values, confidence_quantile))

    classes = {}
    for class_index, label in enumerate(labels):
        predicted = predictions[:, class_index]
        confidence = mask_confidence(scores[predicted, class_index])
        classes[label] = record(targets[:, class_index], predicted, confidence)
    predicted = predictions.any(1)
    confidence = mask_confidence(foreground_score[predicted])
    return {
        "classes": classes,
        "class_aware": record(targets.reshape(-1), predictions.reshape(-1), confidence),
        "class_agnostic": record(targets.any(1), predicted, confidence),
    }


def compute_semantic_affordance_map(sample_records, labels=AFFORDANCE_LABELS, ap_integration="envelope"):
    """Semantic-mask AP in percent over independent evaluation samples.

    Each sample contributes at most one union mask for each semantic action. `mAP`
    averages AP over the selected IoU range; AP25 and AP50 use fixed IoU
    thresholds. Mask3D mode uses strict matching, its ScanNet-style integration,
    and IoUs 0.50:0.05:0.90. Weighted values use positive-sample counts.
    """
    thresholds = np.arange(0.50, 0.95, 0.05) if ap_integration == "mask3d" else np.arange(0.50, 0.96, 0.05)

    def envelope_ap(records, threshold):
        support = sum(row["target_present"] for row in records)
        if not support:
            return float("nan")
        predictions = sorted((row for row in records if row["predicted_present"]),
                             key=lambda row: row["confidence"], reverse=True)
        if not predictions:
            return 0.0
        tp = np.asarray([row["target_present"] and row["iou"] >= threshold for row in predictions])
        fp = ~tp
        recall = np.cumsum(tp) / support
        precision = np.cumsum(tp) / np.maximum(np.cumsum(tp) + np.cumsum(fp), 1)
        recall = np.r_[0.0, recall, 1.0]
        precision = np.r_[0.0, precision, 0.0]
        precision = np.maximum.accumulate(precision[::-1])[::-1]
        changes = np.flatnonzero(recall[1:] != recall[:-1])
        return float(np.sum((recall[changes + 1] - recall[changes]) * precision[changes + 1]))

    def mask3d_ap(records, threshold):
        support = sum(row["target_present"] for row in records)
        if not support:
            return float("nan")
        y_true, y_score, hard_false_negatives = [], [], 0
        for row in records:
            matched = row["target_present"] and row["predicted_present"] and row["iou"] > threshold
            if matched:
                y_true.append(1.0); y_score.append(row["confidence"])
            else:
                hard_false_negatives += int(row["target_present"])
                if row["predicted_present"]:
                    y_true.append(0.0); y_score.append(row["confidence"])
        if not y_score:
            return 0.0
        order = np.argsort(y_score)
        true_sorted, score_sorted = np.asarray(y_true)[order], np.asarray(y_score)[order]
        cumulative_true = np.cumsum(true_sorted)
        _, unique_indices = np.unique(score_sorted, return_index=True)
        precision, recall = np.zeros(len(unique_indices) + 1), np.zeros(len(unique_indices) + 1)
        num_true = cumulative_true[-1]
        cumulative_true = np.append(cumulative_true, 0)
        for result_index, score_index in enumerate(unique_indices):
            cumulative = cumulative_true[score_index - 1]
            true_positive = num_true - cumulative
            false_positive = len(score_sorted) - score_index - true_positive
            false_negative = cumulative + hard_false_negatives
            precision[result_index] = true_positive / max(true_positive + false_positive, 1)
            recall[result_index] = true_positive / max(true_positive + false_negative, 1)
        precision[-1], recall[-1] = 1.0, 0.0
        recall_for_convolution = np.r_[recall[0], recall, 0.0]
        return float(np.dot(precision, np.convolve(recall_for_convolution, [-0.5, 0.0, 0.5], "valid")))

    ap = mask3d_ap if ap_integration == "mask3d" else envelope_ap

    def summarize(records):
        support = int(sum(row["target_present"] for row in records))
        if not support:
            return {"AP_percent": float("nan"), "AP25_percent": float("nan"),
                    "AP50_percent": float("nan"), "mask_precision25_percent": float("nan"),
                    "mask_recall25_percent": float("nan"), "mask_precision50_percent": float("nan"),
                    "mask_recall50_percent": float("nan"), "support": 0}
        values = {float(threshold): ap(records, threshold) for threshold in thresholds}
        def precision_recall(threshold):
            predicted = [row for row in records if row["predicted_present"]]
            true_positive = sum(row["target_present"] and
                                (row["iou"] > threshold if ap_integration == "mask3d" else row["iou"] >= threshold)
                                for row in predicted)
            return 100 * true_positive / max(len(predicted), 1), 100 * true_positive / support
        precision25, recall25 = precision_recall(0.25)
        precision50, recall50 = precision_recall(0.50)
        return {
            "AP_percent": 100 * float(np.nanmean(list(values.values()))),
            "AP25_percent": 100 * ap(records, 0.25),
            "AP50_percent": 100 * values[0.5],
            "mask_precision25_percent": precision25, "mask_recall25_percent": recall25,
            "mask_precision50_percent": precision50, "mask_recall50_percent": recall50,
            "support": support,
        }

    def point_summary(records):
        target = sum(row["target_points"] for row in records)
        predicted = sum(row["predicted_points"] for row in records)
        intersection = sum(row["intersection_points"] for row in records)
        union = target + predicted - intersection
        return {
            "point_precision_percent": 100 * intersection / max(predicted, 1),
            "point_recall_percent": 100 * intersection / max(target, 1),
            "point_dice_percent": 100 * 2 * intersection / max(target + predicted, 1),
            "point_IoU_percent": 100 * intersection / max(union, 1),
            "point_area_ratio": predicted / max(target, 1),
            "target_points": int(target), "predicted_points": int(predicted),
            "intersection_points": int(intersection),
            "false_positive_points": int(predicted - intersection),
            "false_negative_points": int(target - intersection),
        }

    per_class = {}
    for label in labels:
        records = [sample["classes"][label] for sample in sample_records]
        per_class[label] = {**summarize(records), **point_summary(records)}
    valid = [row for row in per_class.values() if row["support"]]
    weights = np.asarray([row["support"] for row in valid], dtype=np.float64)
    result = {"num_samples": len(sample_records), "per_class": per_class}
    for metric in ("AP_percent", "AP25_percent", "AP50_percent"):
        values = np.asarray([row[metric] for row in valid])
        result[f"m{metric}"] = float(values.mean()) if len(values) else float("nan")
        result[f"weighted_m{metric}"] = float(np.average(values, weights=weights)) if len(values) else float("nan")
    point_weights = np.asarray([row["target_points"] for row in valid], dtype=np.float64)
    for metric in ("point_precision_percent", "point_recall_percent", "point_dice_percent", "point_IoU_percent", "point_area_ratio"):
        values = np.asarray([row[metric] for row in valid])
        result[f"macro_{metric}"] = float(values.mean()) if len(values) else float("nan")
        result[f"weighted_{metric}"] = float(np.average(values, weights=point_weights)) if len(values) else float("nan")
    class_aware_records = [sample["class_aware"] for sample in sample_records]
    agnostic_records = [sample["class_agnostic"] for sample in sample_records]
    class_aware, agnostic = summarize(class_aware_records), summarize(agnostic_records)
    result.update({
        "micro_mAP_percent": class_aware["AP_percent"],
        "micro_mAP25_percent": class_aware["AP25_percent"],
        "micro_mAP50_percent": class_aware["AP50_percent"],
        "class_agnostic_mAP_percent": agnostic["AP_percent"],
        "class_agnostic_mAP25_percent": agnostic["AP25_percent"],
        "class_agnostic_mAP50_percent": agnostic["AP50_percent"],
        "class_agnostic_support": agnostic["support"],
    })
    result.update({f"micro_{key}": value for key, value in point_summary(class_aware_records).items()})
    result.update({f"class_agnostic_{key}": value for key, value in point_summary(agnostic_records).items()})
    for key in ("mask_precision25_percent", "mask_recall25_percent", "mask_precision50_percent", "mask_recall50_percent"):
        result[f"micro_{key}"] = class_aware[key]
        result[f"class_agnostic_{key}"] = agnostic[key]
    return result


#%%
def compute_shared_surface_semantic_loss(
    mask_logits, correspondences, class_weights=None,
    ce_weight=1.0, dice_weight=1.0, ignore_index=-100,
    active_class_mask=None,
):
    """
    mask_logits: [B, K, S, H, W]
    correspondences: list of B sparse pixel-to-surface dictionaries

    Surface labels:
        0       background
        1...K   affordance classes
        -100    ignored/uncertain
    """
    B, n_affordances, N, H, W = mask_logits.shape
    n_classes = n_affordances + 1
    if active_class_mask is not None:
        active_class_mask = active_class_mask.to(mask_logits.device, dtype=torch.bool)
        if active_class_mask.shape != mask_logits.shape[:2]:
            raise ValueError(f"active class mask {tuple(active_class_mask.shape)} != {tuple(mask_logits.shape[:2])}")
        active_with_background = torch.cat((torch.ones_like(active_class_mask[:, :1]), active_class_mask), dim=1)
    else:
        active_with_background = None

    pred_surfaces, target_surfaces = [], []
    for b_i, corr in enumerate(correspondences):
        surface_shape = tuple(corr["pixel_shape"].tolist())
        if surface_shape[0] != N:
            raise ValueError(f"surface cache frames {surface_shape[0]} != mask frames {N}")
        sample_logits = mask_logits[b_i:b_i + 1]
        if surface_shape[1:] != (H, W):
            sample_logits = F.interpolate(
                sample_logits.permute(0, 2, 1, 3, 4).reshape(N, n_affordances, H, W),
                size=surface_shape[1:], mode="bilinear", align_corners=False,
            ).reshape(1, N, n_affordances, *surface_shape[1:]).permute(0, 2, 1, 3, 4).contiguous()
        class_logits = torch.cat([torch.zeros_like(sample_logits[:, :1]), sample_logits], dim=1)
        if active_with_background is not None:
            class_logits = class_logits.masked_fill(~active_with_background[b_i:b_i + 1, :, None, None, None], -torch.finfo(class_logits.dtype).max)
        pixel_probs = class_logits.softmax(dim=1).permute(0, 2, 3, 4, 1).reshape(-1, n_classes)
        pixel_indices = corr["pixel_indices"].to(mask_logits.device)
        surface_indices = corr["surface_indices"].to(mask_logits.device)
        surface_labels = corr["surface_labels"].to(mask_logits.device)
        surface_valid = corr["surface_valid"].to(mask_logits.device)
        votes = pixel_probs[pixel_indices]
        n_surface_points = len(surface_labels)

        prob_sum = votes.new_zeros(n_surface_points, n_classes)
        prob_sum = prob_sum.index_add(0, surface_indices, votes)

        obs_count = votes.new_zeros(n_surface_points, 1)
        obs_count = obs_count.index_add(0, surface_indices, torch.ones_like(votes[:, :1]))

        valid = (obs_count[:, 0] > 0) & surface_valid & (surface_labels != ignore_index)
        if active_with_background is not None:
            safe_labels = surface_labels.clamp(min=0, max=n_classes - 1)
            valid &= active_with_background[b_i, safe_labels]
        surface_probabilities = (prob_sum[valid] / obs_count[valid].clamp_min(1))
        pred_surfaces.append(surface_probabilities)
        target_surfaces.append(surface_labels[valid])

    pred_surfaces = torch.cat(pred_surfaces)
    target_surfaces = torch.cat(target_surfaces)
    if class_weights is not None:
        class_weights = torch.as_tensor(class_weights, device=mask_logits.device,  dtype=mask_logits.dtype)
    ce_loss = F.nll_loss(pred_surfaces.clamp_min(1e-8).log(), target_surfaces, weight=class_weights)

    fg_probs = pred_surfaces[:, 1:]
    fg_targets = F.one_hot(target_surfaces, num_classes=n_classes)[:, 1:].float()
    intersection = (fg_probs * fg_targets).sum(dim=0)
    denominator = (fg_probs.sum(dim=0) + fg_targets.sum(dim=0))
    dice = (2 * intersection + 1) / (denominator + 1)
    represented_classes = fg_targets.sum(dim=0) > 0
    dice_loss = (
        (1 - dice)[represented_classes].mean()
        if represented_classes.any()
        else ce_loss * 0
    )

    total_loss = ce_weight * ce_loss + dice_weight * dice_loss

    return total_loss, {
        "surface_loss": total_loss.detach(),
        "surface_ce_loss": ce_loss.detach(),
        "surface_dice_loss": dice_loss.detach(),
        "observed_surface_points": int(len(target_surfaces)),
    }


def compute_cross_view_surface_consistency_loss(
    mask_logits, correspondences, temperature=1.0,
    confidence_threshold=0.0, ignore_index=-100,
    active_class_mask=None,
):
    """Match every surface observation to its detached leave-one-view-out consensus.

    The correspondence cache contains at most one observation of a surface voxel
    per frame. Therefore, excluding the current observation makes the target a
    consensus of genuinely different views rather than a copy of the prediction.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be in [0, 1]")

    B, n_affordances, N, H, W = mask_logits.shape
    n_classes = n_affordances + 1
    if active_class_mask is not None:
        active_class_mask = active_class_mask.to(mask_logits.device, dtype=torch.bool)
        if active_class_mask.shape != mask_logits.shape[:2]:
            raise ValueError(f"active class mask {tuple(active_class_mask.shape)} != {tuple(mask_logits.shape[:2])}")
        active_with_background = torch.cat((torch.ones_like(active_class_mask[:, :1]), active_class_mask), dim=1)
    else:
        active_with_background = None

    losses, observation_count, surface_count = [], 0, 0
    for b_i, corr in enumerate(correspondences):
        surface_shape = tuple(corr["pixel_shape"].tolist())
        if surface_shape[0] != N:
            raise ValueError(f"surface cache frames {surface_shape[0]} != mask frames {N}")
        sample_logits = mask_logits[b_i:b_i + 1]
        if surface_shape[1:] != (H, W):
            sample_logits = F.interpolate(
                sample_logits.permute(0, 2, 1, 3, 4).reshape(N, n_affordances, H, W),
                size=surface_shape[1:], mode="bilinear", align_corners=False,
            ).reshape(1, N, n_affordances, *surface_shape[1:]).permute(0, 2, 1, 3, 4).contiguous()
        class_logits = torch.cat([torch.zeros_like(sample_logits[:, :1]), sample_logits], dim=1)
        if active_with_background is not None:
            class_logits = class_logits.masked_fill(~active_with_background[b_i:b_i + 1, :, None, None, None], -torch.finfo(class_logits.dtype).max)
        pixel_probs = (class_logits / temperature).softmax(dim=1).permute(0, 2, 3, 4, 1).reshape(-1, n_classes)
        pixel_indices = corr["pixel_indices"].to(mask_logits.device)
        surface_indices = corr["surface_indices"].to(mask_logits.device)
        surface_labels = corr["surface_labels"].to(mask_logits.device)
        surface_valid = corr["surface_valid"].to(mask_logits.device)
        votes = pixel_probs[pixel_indices].float()
        n_surfaces = len(surface_labels)

        prob_sum = votes.new_zeros(n_surfaces, n_classes).index_add(0, surface_indices, votes)
        counts = votes.new_zeros(n_surfaces).index_add(0, surface_indices, torch.ones_like(votes[:, 0]))
        valid_surfaces = surface_valid & (surface_labels != ignore_index) & (counts >= 2)
        if active_with_background is not None:
            safe_labels = surface_labels.clamp(min=0, max=n_classes - 1)
            valid_surfaces &= active_with_background[b_i, safe_labels]
        valid_observations = valid_surfaces[surface_indices]
        if not valid_observations.any():
            continue

        votes = votes[valid_observations]
        observation_surfaces = surface_indices[valid_observations]
        consensus = (prob_sum[observation_surfaces] - votes) / (counts[observation_surfaces, None] - 1)
        consensus = consensus.clamp_min(1e-8)
        consensus = consensus / consensus.sum(dim=1, keepdim=True)
        if confidence_threshold:
            confident = consensus.max(dim=1).values >= confidence_threshold
            votes, consensus, observation_surfaces = votes[confident], consensus[confident], observation_surfaces[confident]
        if not len(votes):
            continue

        consensus = consensus.detach()
        votes = votes.clamp_min(1e-8)
        midpoint = 0.5 * (votes + consensus)
        js = 0.5 * (votes * (votes.log() - midpoint.log())).sum(dim=1)
        js += 0.5 * (consensus * (consensus.log() - midpoint.log())).sum(dim=1)
        losses.append(js)
        observation_count += len(js)
        surface_count += int(torch.unique(observation_surfaces).numel())

    if not losses:
        loss = mask_logits.sum() * 0
    else:
        loss = torch.cat(losses).mean()
    return loss, {
        "geometry_consistency_loss": loss.detach(),
        "consistent_surface_observations": observation_count,
        "consistent_surface_points": surface_count,
    }
