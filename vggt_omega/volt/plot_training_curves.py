"""Plot Volt crop training and fixed-candidate development metrics."""

import argparse
import json
from pathlib import Path


def save_training_curves(output):
    """Plot native development metrics and optional RGB-D adaptation metrics from the saved history."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    history = [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines() if line]
    if not history: return
    initial_path = output / "initial_metrics.json"
    initial_record = json.loads(initial_path.read_text()) if initial_path.is_file() else {}
    initial = initial_record.get("summary", {})
    if "open_macro_f1" in history[0]:
        plots = [("loss_original", "Semantic train loss", None),
                 ("open_macro_f1", "Open class macro F1", initial.get("open_macro_f1")),
                 ("open_micro_f1", "Open class micro F1", initial.get("open_micro_f1")),
                 ("open_tp", "Open class true positives", initial.get("open_tp")),
                 ("open_fp", "Open class false positives", initial.get("open_fp")),
                 ("open_fn", "Open class false negatives", initial.get("open_fn"))]
    else:
        positives, negatives = initial.get("positive_count", 0), initial.get("negative_count", 0)
        tp = initial["positive_iou50"] * positives if initial else 0
        fp = ((initial["positive_claim_rate"] - initial["positive_iou50"]) * positives +
              (1 - initial["negative_reject_rate"]) * negatives) if initial else 0
        baseline_f1 = 2 * tp / max(2 * tp + fp + positives - tp, 1) if initial else None
        plots = [("loss_original", "Semantic train loss", None), ("candidate_f1", "Candidate F1", baseline_f1),
                 ("positive_mean_iou", "Positive mean IoU", initial.get("positive_mean_iou")),
                 ("positive_iou50", "Positive IoU50 rate", initial.get("positive_iou50")),
                 ("negative_reject_rate", "Negative rejection rate", initial.get("negative_reject_rate")),
                 ("negative_mean_activation", "Negative anchor activation",
                  initial.get("negative_mean_activation"))]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (key, title, baseline) in zip(axes.flat, plots):
        ax.plot([row["step"] for row in history], [row[key] for row in history],
                marker="o", markersize=3, label="adapted")
        if key == "loss_original" and any(row.get("loss_anchor", 0) for row in history):
            ax.plot([row["step"] for row in history], [row.get("loss_anchor", 0) for row in history],
                    marker="o", markersize=3, label="anchor loss")
        if key.startswith("open_") and "rgbd" in history[0]:
            ax.plot([row["step"] for row in history], [row["rgbd"][key] for row in history],
                    marker="o", markersize=3, label="RGB-D adapted")
            rgbd_baseline = initial_record["rgbd_summary"][key]
            ax.axhline(rgbd_baseline, color="tab:orange", linestyle="--", label="RGB-D initial")
        if key == "loss_original" and any(row.get("local_mask_weight", 0) for row in history):
            ax.plot([row["step"] for row in history], [row.get("loss_local_mask", 0) for row in history],
                    marker="o", markersize=3, label="local mask loss")
        if baseline is not None:
            ax.axhline(baseline, color="gray", linestyle="--",
                       label=initial_record.get("label", "released Volt"))
        ax.set(title=title, xlabel="Optimizer step"); ax.grid(alpha=0.25); ax.legend()
    fig.tight_layout(); fig.savefig(output / "training_curves.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Training directory containing history.jsonl")
    save_training_curves(parser.parse_args().output)
