#!/usr/bin/env python3
"""Train the native-512 affordance decoder over a frozen VGGT-Omega backbone."""

import argparse
import json
import os
import sys
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, DistributedSampler, Sampler
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vggt_omega.datasets import build_affordance_dataset
from vggt_omega.models import AffordanceMaskFineTuneVGGT
from vggt_omega.models.heads import MultiAffordanceMaskHeadV3Native512, initialize_multi_affordance_mask_head
from vggt_omega.training.training_utils import (
    checkpoint_payload, log_metrics, save_affordance_mask_training_curves,
)
from vggt_omega.utils.alignment import load_vggt_alignment_checkpoint
from vggt_omega.utils.losses_and_metrics import (
    compute_affordance_mask_loss_v2, compute_shared_surface_semantic_loss,
    compute_cross_view_surface_consistency_loss, finalize_affordance_mask_metrics,
    mean_metric_dict, new_affordance_mask_metric_state, print_metrics_table,
    update_affordance_mask_metric_state, update_geometry_metrics,
)
from vggt_omega.utils.visualization import save_qualitative_validation


def parse_args():
    """Read data paths and essential training settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/vggt_omega_1b_512.pt")
    parser.add_argument("--data_root", default="/data/datasets/scenefun3d/downloads")
    parser.add_argument("--output_dir", default="outputs/vggt-forall")
    parser.add_argument("--train_manifest_path", required=True)
    parser.add_argument("--val_manifest_path", required=True)
    parser.add_argument("--init_affordance_checkpoint", help="Optional native-512 decoder initialization")
    parser.add_argument("--batch_size", type=int, default=4, help="Global batch across ranks")
    parser.add_argument("--val_batch_size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--head_lr", type=float, default=1e-4)
    parser.add_argument("--surface_weight", type=float, default=0.1)
    parser.add_argument("--geometry_consistency_weight", type=float, default=0.5)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--use_amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max_train_batches", type=int, default=0, help="0 uses the full epoch")
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--max_val_samples", type=int, default=0)
    parser.add_argument("--qualitative_samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    # Released architecture, losses, and evaluation cadence.
    vars(args).update(dataset="scenefun3d", train_scope="mask_head", mask_head_version="v3_native512",
                      mask_hidden_dim=256, mask_heads=4, mask_register_layers=1,
                      mask_layer_indices="4,11,17,23", use_registers=True, image_resolution=512,
                      detail_resolution=0, image_mode="balanced", rgb_asset_identifier="hires_wide",
                      depth_asset_identifier="hires_depth", ce_weight=1.0, dice_weight=1.0,
                      foreground_ce_weight=20.0, surface_ce_weight=1.0, surface_dice_weight=1.0,
                      min_pred_mask_pixels=32, depth_min=0.1, depth_max=10.0, ddp_timeout_minutes=10,
                      eval_every=1, geometry_eval_every=5, save_every=10, qualitative_every=1, log_every=10,
                      mvs_shift_right=0.03, mvs_shift_up=0.01, mvs_yaw_degrees=3.0,
                      mvs_pitch_degrees=-2.0, render_backend="pytorch3d")
    return args


class DistributedEvalSampler(Sampler):
    """Shard validation without DistributedSampler's duplicate padding samples."""

    def __init__(self, dataset, rank, world_size):
        self.dataset, self.rank, self.world_size = dataset, rank, world_size

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.world_size))

    def __len__(self):
        return max(0, (len(self.dataset) - self.rank + self.world_size - 1) // self.world_size)


def initialize_distributed(args):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", init_method="env://", timeout=timedelta(minutes=args.ddp_timeout_minutes))
        args.num_gpus = world_size
        args.device = f"cuda:{local_rank}"
    args.world_size, args.rank, args.local_rank = world_size, rank, local_rank
    args.is_main_process = rank == 0
    return torch.device(args.device)


def reduce_metric_state(state, device):
    if not dist.is_initialized():
        return state
    for key, value in state.items():
        reduced = value.to(device) if torch.is_tensor(value) else torch.tensor(value, dtype=torch.float64, device=device)
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
        state[key] = reduced.cpu() if torch.is_tensor(value) else float(reduced)
    return state


def reduce_loss_totals(loss_totals, num_batches, device):
    if not dist.is_initialized():
        return loss_totals, num_batches
    gathered_keys = [None] * dist.get_world_size()
    dist.all_gather_object(gathered_keys, sorted(loss_totals))
    keys = sorted({key for rank_keys in gathered_keys for key in rank_keys})
    values = torch.tensor([loss_totals.get(key, 0.0) for key in keys] + [num_batches], dtype=torch.float64, device=device)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    return {key: float(values[index]) for index, key in enumerate(keys)}, int(values[-1])


def compute_training_loss(output, batch, args, device):
    """Combine pixel segmentation, shared-surface supervision, and cross-view consistency."""
    valid_pixels = batch.get("supervision_valid")
    if valid_pixels is not None:
        valid_pixels = valid_pixels.to(device)
    loss, values = compute_affordance_mask_loss_v2(
        output["mask_logits"], batch["affordance_masks"].to(device).float(), valid_pixel_mask=valid_pixels,
        ce_weight=args.ce_weight, dice_weight=args.dice_weight, foreground_ce_weight=args.foreground_ce_weight,
    )
    losses = {key: float(value) for key, value in values.items()}
    if args.surface_weight:
        surface_loss, values = compute_shared_surface_semantic_loss(
            output["mask_logits"], batch["surface_correspondence"], class_weights=args.surface_class_weights,
        )
        loss = loss + args.surface_weight * surface_loss
        losses.update({key: float(value) for key, value in values.items()})
    if args.geometry_consistency_weight:
        consistency_loss, values = compute_cross_view_surface_consistency_loss(
            output["mask_logits"], batch["surface_correspondence"],
        )
        loss = loss + args.geometry_consistency_weight * consistency_loss
        losses.update({key: float(value) for key, value in values.items()})
    losses["total_loss"] = float(loss.detach())
    return loss, losses


def train_epoch(model, dataloader, optimizer, scheduler, args, device, scaler, amp_dtype, epoch):
    model.train()
    loss_totals = {}
    metric_state = new_affordance_mask_metric_state(len(args.affordance_labels))
    num_batches = 0
    epoch_batches = min(len(dataloader), args.max_train_batches or len(dataloader))
    optimizer.zero_grad(set_to_none=True)
    for batch_index, batch in enumerate(dataloader):
        if args.max_train_batches and batch_index >= args.max_train_batches:
            break
        images = batch["images"].to(device, non_blocking=True)
        targets = batch["affordance_masks"].to(device, non_blocking=True).float()
        group_start = (batch_index // args.gradient_accumulation_steps) * args.gradient_accumulation_steps
        group_size = min(args.gradient_accumulation_steps, epoch_batches - group_start)
        optimizer_step = (batch_index + 1) % args.gradient_accumulation_steps == 0 or batch_index + 1 == epoch_batches
        sync_context = nullcontext() if optimizer_step or not isinstance(model, DistributedDataParallel) else model.no_sync()
        with sync_context:
            with torch.autocast(
                device_type="cuda", dtype=amp_dtype,
                enabled=images.is_cuda and args.use_amp,
            ):
                output = model(
                    images,
                    run_camera=False,
                    run_depth=False,
                    use_amp=args.use_amp,
                )
                loss, loss_values = compute_training_loss(output, batch, args, device)
            scaled_loss = loss / group_size
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
        if optimizer_step:
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()

        for key, value in loss_values.items():
            loss_totals[key] = loss_totals.get(key, 0.0) + value
        update_affordance_mask_metric_state(
            metric_state, output["mask_logits"], targets, args.min_pred_mask_pixels,
            valid_pixel_mask=batch.get("supervision_valid"), active_class_mask=batch.get("active_class_mask"),
        )
        num_batches += 1
        if args.is_main_process and batch_index % args.log_every == 0:
            batch_state = new_affordance_mask_metric_state(len(args.affordance_labels))
            update_affordance_mask_metric_state(
                batch_state, output["mask_logits"], targets, args.min_pred_mask_pixels,
                valid_pixel_mask=batch.get("supervision_valid"), active_class_mask=batch.get("active_class_mask"),
            )
            batch_metrics = finalize_affordance_mask_metrics(
                batch_state, args.affordance_labels
            )
            print(
                f"  epoch {epoch:3d}/{args.epochs} | batch {batch_index + 1:4d}/{len(dataloader)}"
                f" | loss={loss_values['total_loss']:.4f}"
                f" | dice={batch_metrics['macro_dice']:.4f}"
                f" | vis_f1={batch_metrics['visibility_f1']:.4f}"
            )

    loss_totals, num_batches = reduce_loss_totals(loss_totals, num_batches, device)
    reduce_metric_state(metric_state, device)
    metrics = {key: value / max(num_batches, 1) for key, value in loss_totals.items()}
    metrics.update(finalize_affordance_mask_metrics(metric_state, args.affordance_labels))
    return metrics


@torch.inference_mode()
def validate(model, dataloader, args, device, evaluate_geometry=False):
    validation_model = model.module if isinstance(model, DistributedDataParallel) else model
    validation_model.eval()
    loss_totals = {}
    metric_state = new_affordance_mask_metric_state(len(args.affordance_labels))
    pose_results, depth_results = [], []
    num_batches = 0
    for batch in dataloader:
        images = batch["images"].to(device)
        targets = batch["affordance_masks"].to(device).float()
        output = validation_model(
            images,
            run_camera=evaluate_geometry,
            run_depth=evaluate_geometry,
            use_amp=args.use_amp,
        )
        _, loss_values = compute_training_loss(output, batch, args, device)
        for key, value in loss_values.items():
            loss_totals[key] = loss_totals.get(key, 0.0) + value
        update_affordance_mask_metric_state(
            metric_state, output["mask_logits"], targets, args.min_pred_mask_pixels
        )
        if evaluate_geometry:
            update_geometry_metrics(
                pose_results, depth_results, output, batch, images.shape[-2:], args
            )
        num_batches += 1
    loss_totals, num_batches = reduce_loss_totals(loss_totals, num_batches, device)
    reduce_metric_state(metric_state, device)
    if dist.is_initialized() and evaluate_geometry:
        gathered_pose, gathered_depth = [None] * args.world_size, [None] * args.world_size
        dist.all_gather_object(gathered_pose, pose_results)
        dist.all_gather_object(gathered_depth, depth_results)
        pose_results = [item for rank_items in gathered_pose for item in rank_items]
        depth_results = [item for rank_items in gathered_depth for item in rank_items]
    metrics = {key: value / max(num_batches, 1) for key, value in loss_totals.items()}
    metrics.update(finalize_affordance_mask_metrics(metric_state, args.affordance_labels))
    if evaluate_geometry:
        metrics.update(mean_metric_dict(pose_results))
        metrics.update(mean_metric_dict(depth_results))
    return metrics


def main():
    """Load data and the frozen backbone, then train and evaluate the decoder."""
    args = parse_args()
    device = initialize_distributed(args)
    if args.batch_size < args.world_size or args.batch_size % args.world_size:
        raise ValueError("Global batch size must be a positive multiple of the world size")
    torch.manual_seed(args.seed)
    torch.backends.cuda.enable_cudnn_sdp(False)
    output_dir = Path(args.output_dir)
    if (output_dir / "training_history.json").exists():
        raise FileExistsError(f"Training results already exist in {output_dir}; choose another directory")
    if args.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    train_manifest = torch.load(args.train_manifest_path, map_location="cpu", weights_only=False)
    args.affordance_labels = train_manifest["affordance_labels"]
    args.surface_class_weights = [1.0] + [train_manifest["config"].get("surface_background_ratio", 1.0)] * 9
    train_dataset = build_affordance_dataset(
        "scenefun3d", args.data_root, "train", args.train_manifest_path, image_resolution=512,
        return_masks=True, return_surface_correspondence=True,
    )
    val_dataset = build_affordance_dataset(
        "scenefun3d", args.data_root, "val", args.val_manifest_path, image_resolution=512,
        return_masks=True, return_geometry=True, return_surface_correspondence=True,
    )
    if args.max_train_samples:
        train_dataset.samples = train_dataset.samples[:args.max_train_samples]
    if args.max_val_samples:
        val_dataset.samples = val_dataset.samples[:args.max_val_samples]
    if train_dataset.affordance_labels != val_dataset.affordance_labels or len(args.affordance_labels) != 9:
        raise ValueError("Training and validation must use the same nine affordance labels")
    train_sampler = (DistributedSampler(train_dataset, seed=args.seed, drop_last=True)
                     if args.world_size > 1 else None)
    val_sampler = DistributedEvalSampler(val_dataset, args.rank, args.world_size) if args.world_size > 1 else None
    loader_options = dict(num_workers=args.num_workers // args.world_size, pin_memory=device.type == "cuda")
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size // args.world_size, sampler=train_sampler,
        shuffle=train_sampler is None, drop_last=True, collate_fn=train_dataset.collate_fn, **loader_options,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.val_batch_size, sampler=val_sampler,
        collate_fn=val_dataset.collate_fn, **loader_options,
    )
    qualitative_indices = np.linspace(0, len(val_dataset) - 1, args.qualitative_samples).round().astype(int)

    vggt = load_vggt_alignment_checkpoint(args.checkpoint, device=device, enable_alignment=False)
    mask_head = MultiAffordanceMaskHeadV3Native512(num_affordances=9).to(device)
    if args.init_affordance_checkpoint:
        initial = torch.load(args.init_affordance_checkpoint, map_location="cpu", weights_only=False)
        mask_head.load_state_dict(initial["multi_affordance_mask_head"], strict=True)
    else:
        initialize_multi_affordance_mask_head(mask_head, dense_head=vggt.dense_head)
    base_model = AffordanceMaskFineTuneVGGT(vggt, mask_head).to(device)
    base_model.set_trainable_scope("mask_head")
    optimizer = AdamW(
        [dict(params=mask_head.parameters(), lr=args.head_lr, group_name="head")], weight_decay=0.05,
    )
    steps_per_epoch = int(np.ceil(min(len(train_loader), args.max_train_batches or len(train_loader))
                                 / args.gradient_accumulation_steps))
    total_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = max(1, round(total_steps * 0.15))

    def schedule(step):
        """Warm up for 15% of training, then decay with a cosine schedule."""
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return 0.5 * (1 + np.cos(np.pi * (step - warmup_steps) / max(total_steps - warmup_steps, 1)))

    scheduler = LambdaLR(optimizer, schedule)
    model = base_model
    if args.world_size > 1:
        frozen = [name for name, parameter in base_model.named_parameters() if not parameter.requires_grad]
        DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(base_model, frozen)
        model = DistributedDataParallel(
            base_model, device_ids=[args.local_rank], broadcast_buffers=False, find_unused_parameters=True,
        )
    torch.manual_seed(args.seed + args.rank)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = (torch.amp.GradScaler("cuda")
              if device.type == "cuda" and args.use_amp and amp_dtype == torch.float16 else None)
    writer = SummaryWriter(output_dir / "runs") if args.is_main_process else None
    history = {"train": [], "val": []}
    if args.is_main_process:
        (output_dir / "train_config.json").write_text(json.dumps(vars(args), indent=2))
    try:
        baseline = {"epoch": 0, **validate(model, val_loader, args, device, evaluate_geometry=True)}
        best_dice = baseline["macro_dice"]
        if args.is_main_process:
            history["val"].append(baseline)
            print_metrics_table(baseline, title="SceneFun3D epoch 0")
        for epoch in range(1, args.epochs + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            start = time.time()
            train_metrics = train_epoch(
                model, train_loader, optimizer, scheduler, args, device, scaler, amp_dtype, epoch,
            )
            evaluate_geometry = epoch % args.geometry_eval_every == 0 or epoch == args.epochs
            val_metrics = {"epoch": epoch, **validate(model, val_loader, args, device, evaluate_geometry)}
            if args.is_main_process:
                history["train"].append({"epoch": epoch, **train_metrics})
                history["val"].append(val_metrics)
                log_metrics(writer, "train", train_metrics, epoch)
                log_metrics(writer, "val", val_metrics, epoch)
                writer.add_scalar("train/epoch_time_sec", time.time() - start, epoch)
                writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], epoch)
                print_metrics_table(val_metrics, title=f"SceneFun3D epoch {epoch}")
                payload = checkpoint_payload(base_model, epoch, val_metrics, args, "multi_affordance_mask_head")
                if val_metrics["macro_dice"] > best_dice:
                    best_dice = val_metrics["macro_dice"]
                    torch.save(payload, output_dir / "best_affordance_mask.pt")
                if epoch % args.save_every == 0 or epoch == args.epochs:
                    torch.save(payload, output_dir / f"epoch_{epoch:03d}.pt")
                for sample_idx in qualitative_indices:
                    save_qualitative_validation(
                        base_model, val_dataset, args, device, output_dir, epoch, int(sample_idx),
                        render_geometry=evaluate_geometry,
                    )
                save_affordance_mask_training_curves(history, output_dir)
                (output_dir / "training_history.json").write_text(json.dumps(history, indent=2))
            if dist.is_initialized():
                dist.barrier()
    finally:
        if writer is not None:
            writer.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
