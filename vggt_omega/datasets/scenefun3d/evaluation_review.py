"""Apply frozen manual-review exclusions to SceneFun3D affordance evaluation."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch


REVIEW_FILTER_DATASET = "scenefun3d_affordancemask_evaluation_review_filter_v1"


def build_ignored_samples(samples, rejected):
    """Map rejected native pairs to conservative sample/class/frame voids."""
    ignored_samples, matched_pairs, class_frame_hits, seen_samples = {}, Counter(), Counter(), set()
    for sample in samples:
        sample_id = str(sample["sample_id"])
        if sample_id in seen_samples: raise ValueError(f"Duplicate sample_id in manifest: {sample_id}")
        seen_samples.add(sample_id)
        visit_id, video_id = str(sample["visit_id"]), str(sample["video_id"])
        ignored = defaultdict(set)
        for frame_id in sample["frame_ids"]:
            prefix = (visit_id, video_id, str(frame_id))
            for instance in sample["instances"]:
                label = instance["affordance_label"]
                annot_ids = instance.get("contributing_annot_ids") or [instance["annot_id"]]
                for annot_id in annot_ids:
                    key = prefix + (str(annot_id),)
                    if key in rejected: ignored[(str(frame_id), label)].add(str(annot_id)); matched_pairs[key] += 1
        if ignored:
            rows = [{"frame_id": frame_id, "affordance_label": label, "rejected_annot_ids": sorted(annot_ids)}
                    for (frame_id, label), annot_ids in sorted(ignored.items())]
            ignored_samples[sample_id] = {"visit_id": visit_id, "video_id": video_id, "class_frames": rows}
            class_frame_hits.update(row["affordance_label"] for row in rows)
    return ignored_samples, matched_pairs, class_frame_hits


def load_evaluation_review_filter(path, labels):
    """Load a review-ignore sidecar and check its affordance labels."""
    path = Path(path).expanduser().resolve()
    review = torch.load(path, map_location="cpu", weights_only=False)
    if review.get("dataset") != REVIEW_FILTER_DATASET:
        raise ValueError(f"Unsupported review filter dataset: {review.get('dataset')!r}")
    if list(review.get("affordance_labels", [])) != list(labels):
        raise ValueError("Review-filter affordance labels do not match the evaluation labels")
    review["path"] = str(path)
    return review


def valid_class_frames(review, item, labels):
    """Return ``[class, frame]`` validity; rejected class-frames are evaluation void."""
    valid = np.ones((len(labels), len(item["frame_ids"])), dtype=bool)
    if review is None: return valid
    entry = review.get("ignored_samples", {}).get(str(item["sample_id"]))
    if entry is None: return valid
    if (str(entry["visit_id"]), str(entry["video_id"])) != (str(item["visit_id"]), str(item["video_id"])):
        raise ValueError(f"Review-filter identity mismatch for sample {item['sample_id']}")
    class_indices = {label: index for index, label in enumerate(labels)}
    frame_indices = {str(frame_id): index for index, frame_id in enumerate(item["frame_ids"])}
    for row in entry["class_frames"]:
        frame_id, label = str(row["frame_id"]), row["affordance_label"]
        if frame_id in frame_indices: valid[class_indices[label], frame_indices[frame_id]] = False
    return valid


def apply_review_to_targets(individual_masks, metadata, labels, valid):
    """Void rejected observations from every same-class native target instance."""
    masks = np.asarray(individual_masks).copy()
    before = int(masks.sum())
    class_indices = {label: index for index, label in enumerate(labels)}
    for index, entry in enumerate(metadata): masks[index, ~valid[class_indices[entry["label"]]]] = False
    return masks, {"target_pixels_suppressed": before - int(masks.sum())}


def apply_review_to_predictions(prediction_scores, predicted_masks, valid):
    """Void rejected class-frames after inference, without altering model behavior."""
    keep = torch.as_tensor(valid, device=prediction_scores.device)[None, :, :, None, None]
    scores, masks = prediction_scores.clone(), predicted_masks.clone()
    suppressed_mask_pixels = int((masks & ~keep).sum().item())
    suppressed_nonzero_scores = int(((scores != 0) & ~keep).sum().item())
    scores.masked_fill_(~keep, 0); masks &= keep
    return scores, masks, {
        "prediction_mask_pixels_suppressed": suppressed_mask_pixels,
        "prediction_score_pixels_suppressed": suppressed_nonzero_scores,
    }


def apply_review_to_class_probabilities(class_probabilities, valid):
    """Void foreground class channels for canonical-surface evaluation."""
    probabilities = class_probabilities.clone()
    keep = torch.as_tensor(valid, device=probabilities.device)[None, :, :, None, None]
    probabilities[:, 1:].masked_fill_(~keep, 0)
    return probabilities


__all__ = [
    "REVIEW_FILTER_DATASET", "build_ignored_samples", "load_evaluation_review_filter", "valid_class_frames",
    "apply_review_to_targets", "apply_review_to_predictions", "apply_review_to_class_probabilities",
]
