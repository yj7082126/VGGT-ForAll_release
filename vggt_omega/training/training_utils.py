from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vggt_omega.utils.affordance_checkpoint import HEAD_KEY, HEAD_ONLY_FORMAT, base_checkpoint_reference

def checkpoint_payload(model, epoch, metrics, args, *head_names):
    payload = {
        "epoch": epoch,
        "metrics": metrics,
        "config": vars(args),
    }
    train_scope = vars(args).get("train_scope")
    if train_scope in ("mask_head", "mask_detail") and HEAD_KEY in head_names:
        assert not any(p.requires_grad for p in model.vggt.parameters()), "Head-only saving requires a frozen VGGT"
        payload.update(checkpoint_format=HEAD_ONLY_FORMAT, base_checkpoint=base_checkpoint_reference(args.checkpoint))
    else:
        payload["model"] = model.vggt.state_dict()
    for name in head_names:
        head = getattr(model, name)
        payload[name] = head.state_dict() if head is not None else None
    return payload


def log_metrics(writer, prefix, metrics, epoch):
    for key, value in metrics.items():
        if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value):
            writer.add_scalar(f"{prefix}/{key}", float(value), epoch)


def save_affordance_mask_training_curves(history, output_dir):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    pixel_loss_key = "bce_loss" if any(
        "bce_loss" in row for row in history["train"]
    ) else "ce_loss"
    curves = [
        ("total_loss", "Total loss"),
        (
            pixel_loss_key,
            "BCE loss" if pixel_loss_key == "bce_loss" else "Cross-entropy loss",
        ),
        ("dice_loss", "Dice loss"),
        ("macro_dice", "Macro Dice"),
    ]
    for axis, (key, title) in zip(axes.flat, curves):
        for split in ("train", "val"):
            rows = [row for row in history[split] if key in row]
            if rows:
                axis.plot(
                    [row["epoch"] for row in rows],
                    [row[key] for row in rows],
                    label=split,
                )
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "training_curves.png", dpi=160)
    plt.close(fig)
