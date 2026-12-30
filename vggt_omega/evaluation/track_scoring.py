"""Learned quality scoring for proposal-association tracks."""

from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn

from .instance_ap import instance_iou


BASE_FEATURE_NAMES = (
    "confidence_max", "confidence_mean", "confidence_min", "confidence_q25", "confidence_median", "confidence_std",
    "mean_probability_max", "mean_probability_mean", "mean_probability_min", "mean_probability_std",
    "log_num_proposals", "singleton", "log_pixel_count", "pixel_count_cv", "log_voxel_count", "log_point_count",
    "depth_confidence_mean", "depth_confidence_min", "depth_confidence_std",
    "accepted_edges_per_proposal", "edge_score_mean", "edge_score_min", "edge_score_max",
    "edge_overlap_mean", "edge_reprojection_mean", "edge_depth_agreement_mean",
    "edge_centroid_distance_mean", "edge_centroid_distance_max",
    "centroid_spread_mean", "centroid_spread_max", "largest_proposal_fraction",
    "extent_x_m", "extent_y_m", "extent_z_m",
)


class ProposalTrackScorer(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, dropout=0.1):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.valid_head = nn.Linear(hidden_dim, 1)
        self.iou_head = nn.Linear(hidden_dim, 1)

    def forward(self, features):
        hidden = self.backbone(features)
        return self.valid_head(hidden).squeeze(-1), self.iou_head(hidden).squeeze(-1)


def feature_names(labels):
    return [*BASE_FEATURE_NAMES, *(f"class_{label}" for label in labels)]


def _stats(values):
    values = np.asarray(values, dtype=np.float32)
    return [float(values.max()), float(values.mean()), float(values.min()), float(np.quantile(values, 0.25)),
            float(np.median(values)), float(values.std())]


def _nanmean(rows, key):
    values = [row[key] for row in rows if np.isfinite(row[key])]
    return float(np.mean(values)) if values else 0.0


def track_feature_vector(track, proposals, edges, accepted_edges, labels, voxel_size=0.02):
    proposal_by_id = {row["proposal_id"]: row for row in proposals}
    rows = [proposal_by_id[index] for index in track["proposal_ids"]]
    nodes = set(track["proposal_ids"])
    accepted = [edge for edge in accepted_edges if edge["left"] in nodes and edge["right"] in nodes]
    confidence = _stats([row["confidence"] for row in rows])
    probabilities = np.asarray([row["mean_probability"] for row in rows], dtype=np.float32)
    pixels = np.asarray([row["pixel_count"] for row in rows], dtype=np.float32)
    depths = np.asarray([row["mean_depth_confidence"] for row in rows], dtype=np.float32)
    centroids = np.stack([row["centroid_xyz"] for row in rows])
    center = np.median(centroids, axis=0)
    spread = np.linalg.norm(centroids - center, axis=1)
    extents = np.ptp(np.asarray(track["voxels"], dtype=np.float32), axis=0) * voxel_size if len(track["voxels"]) else np.zeros(3)
    features = [
        *confidence,
        float(probabilities.max()), float(probabilities.mean()), float(probabilities.min()), float(probabilities.std()),
        float(np.log1p(len(rows))), float(len(rows) == 1), float(np.log1p(pixels.sum())),
        float(pixels.std() / max(pixels.mean(), 1.0)), float(np.log1p(len(track["voxels"]))),
        float(np.log1p(sum(len(row["xyz"]) for row in rows))),
        float(depths.mean()), float(depths.min()), float(depths.std()),
        float(len(accepted) / max(len(rows), 1)),
        _nanmean(accepted, "score"), min((row["score"] for row in accepted), default=0.0),
        max((row["score"] for row in accepted), default=0.0), _nanmean(accepted, "tolerant_overlap"),
        _nanmean(accepted, "reprojection"), _nanmean(accepted, "depth_agreement"),
        _nanmean(accepted, "centroid_distance"), max((row["centroid_distance"] for row in accepted), default=0.0),
        float(spread.mean()), float(spread.max()), float(pixels.max() / max(pixels.sum(), 1.0)), *map(float, extents),
        *(float(track["class_index"] == class_index) for class_index in range(len(labels))),
    ]
    return np.nan_to_num(np.asarray(features, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


class ProposalTrackScorerInference:
    def __init__(self, model_folder, device="cuda"):
        folder = Path(model_folder).expanduser().resolve()
        checkpoint_path = folder / "best.pt" if folder.is_dir() else folder
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.config = checkpoint["config"]
        self.labels = self.config["labels"]
        self.device = torch.device(device)
        self.model = ProposalTrackScorer(len(checkpoint["feature_mean"]), self.config["hidden_dim"], self.config["dropout"])
        self.model.load_state_dict(checkpoint["model"]); self.model.to(self.device).eval()
        self.mean = torch.as_tensor(checkpoint["feature_mean"], dtype=torch.float32, device=self.device)
        self.std = torch.as_tensor(checkpoint["feature_std"], dtype=torch.float32, device=self.device)
        self.feature_indices = np.asarray(self.config.get("feature_indices", range(len(self.mean))), dtype=np.int64)
        self.score_mode = self.config.get("score_mode", "valid_iou")
        self.base_score_weight = float(self.config.get("base_score_weight", 0.0))
        self.reject_threshold = float(checkpoint["reject_threshold"])
        self.checkpoint_path = checkpoint_path

    @torch.inference_mode()
    def score_feature_matrix(self, tracks, features):
        if not tracks:
            return [], {"tracks_before": 0, "tracks_after": 0, "tracks_rejected": 0,
                        "mean_valid_probability": 0.0, "mean_predicted_iou": 0.0,
                        "reject_threshold": self.reject_threshold}
        features = np.asarray(features, dtype=np.float32)[:, self.feature_indices]
        values = (torch.as_tensor(features, device=self.device) - self.mean) / self.std
        valid_logits, iou_logits = self.model(values)
        valid = valid_logits.sigmoid().cpu().numpy(); iou = iou_logits.sigmoid().cpu().numpy()
        rescored = []
        for track, valid_probability, predicted_iou in zip(tracks, valid, iou):
            row = dict(track); row["base_confidence"] = row["confidence"]
            row["valid_probability"] = float(valid_probability); row["predicted_iou"] = float(predicted_iou)
            learned = valid_probability * predicted_iou if self.score_mode == "valid_iou" else (
                valid_probability if self.score_mode == "valid" else predicted_iou)
            row["confidence"] = float((1 - self.base_score_weight) * learned +
                                      self.base_score_weight * row["base_confidence"])
            if valid_probability >= self.reject_threshold: rescored.append(row)
        return rescored, {"tracks_before": len(tracks), "tracks_after": len(rescored),
                          "tracks_rejected": len(tracks) - len(rescored),
                          "mean_valid_probability": float(valid.mean()), "mean_predicted_iou": float(iou.mean()),
                          "reject_threshold": self.reject_threshold}

    def score_tracks(self, tracks, proposals, edges, accepted_edges, labels, voxel_size):
        if list(labels) != list(self.labels): raise ValueError("Track scorer and evaluator affordance labels differ")
        features = ([track_feature_vector(track, proposals, edges, accepted_edges, labels, voxel_size)
                     for track in tracks] if tracks else np.empty((0, len(feature_names(labels))), dtype=np.float32))
        return self.score_feature_matrix(tracks, features)


__all__ = ["BASE_FEATURE_NAMES", "ProposalTrackScorer", "ProposalTrackScorerInference",
           "assign_tracks_to_targets", "feature_names", "make_track_training_records", "track_feature_vector"]
