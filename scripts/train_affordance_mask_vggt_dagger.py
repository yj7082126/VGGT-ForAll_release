#!/usr/bin/env python3
"""Train rank-64 Volt adapters on native and optional RGB-D candidate crops."""

import argparse
import json
import os
import random
import shutil
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vggt_omega.volt.volt_lora import (
    adapter_state_dict, inject_volt_lora, load_adapter_state_dict, merged_state_dict,
)
from vggt_omega.volt.plot_training_curves import save_training_curves
from vggt_omega.volt.validity import attach_validity, load_volt_state

from vggt_omega.volt.train import (
    DEFAULT_VOLT, DEFAULT_CHECKPOINT, index_native_classes, native_balanced_sampler, draw_native_row,
    load_example, rotate_z90, scheduled_lr_scale, update_ema, evaluate_distributed, candidate_component,
    save_best_rgbd_checkpoint, false_positive_loss,
)


def main():
    """Adapt Volt with native-balanced crops and an optional, separately sampled RGB-D source."""
    parser = argparse.ArgumentParser(description="Train the released rank-64 Volt crop adapters")
    parser.add_argument("--data", type=Path, required=True, help="Exact-v3 training columns")
    parser.add_argument("--eval-data", type=Path, required=True, help="Disjoint development visits")
    parser.add_argument("--rgbd-data", type=Path, help="Additional labeled RGB-D training crops")
    parser.add_argument("--rgbd-eval-data", type=Path, help="RGB-D crops from development visits")
    parser.add_argument("--rgbd-share", type=float, default=0.25, help="Fraction of training draws from RGB-D")
    parser.add_argument("--output", type=Path, default=Path("outputs/vggt-forall_dagger"))
    parser.add_argument("--volt-root", type=Path, default=DEFAULT_VOLT, help="Bundled Volt source directory")
    parser.add_argument("--checkpoint", type=Path, help="RGB-D defaults to the released Dagger weights")
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--lr-decay-start-step", type=int, help="Decay start; default: half the step budget")
    parser.add_argument("--decoder-lora", type=int, choices=[0, 1], default=0, help="Adapt decoder projections")
    parser.add_argument("--eval-every", type=int, default=2500)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--qualitative-count", type=int, default=8)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--early-lr", type=float, default=1e-4)
    parser.add_argument("--late-lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.lr_decay_start_step is None:
        args.lr_decay_start_step = args.steps // 2
    if not 0 <= args.lr_decay_start_step < args.steps:
        parser.error("--lr-decay-start-step must be within the training step budget")
    if (args.rgbd_data is None) != (args.rgbd_eval_data is None):
        parser.error("provide --rgbd-data and --rgbd-eval-data together")
    if args.rgbd_data and not 0 < args.rgbd_share < 1:
        parser.error("--rgbd-share must be between zero and one")
    if args.rgbd_data and args.output.exists() and not args.resume:
        reservation = args.output / ".automation-output.json"
        reserved = (json.loads(reservation.read_text()) if reservation.is_file() else {})
        if not (reserved.get("run_id") and reserved.get("run_id") == os.environ.get("VOLT_AUTOMATION_RUN_ID")
                and reserved.get("output") == str(args.output.resolve())):
            parser.error("RGB-D adaptation requires a new output directory or --resume")
    if args.checkpoint is None:
        args.checkpoint = (Path(__file__).resolve().parents[1] / "checkpoints/vggt_forall_dagger.pth"
                           if args.rgbd_data else DEFAULT_CHECKPOINT)
    # Preserve the half-budget default unless an experiment declares a different decay start.
    vars(args).update(lora_rank=64, lora_alpha=64.0, lora_dropout=0.05, ema_decay=0.999,
                      rotate_z90_prob=0.75, lr_final_scale=0.2,
                      fp_loss_weight=0.05, fp_loss_ramp_steps=3000, fp_loss_max_points=128,
                      sampler_mode="native_rgbd_balanced" if args.rgbd_data else "native_balanced")
    latest = args.output / "last.pth"
    if latest.exists() and (not args.resume or args.resume.resolve() != latest.resolve()):
        raise FileExistsError(f"{latest} already exists; resume from it or choose a new output directory")
    if not torch.cuda.is_available(): raise RuntimeError("Volt crop training requires a CUDA device")
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if distributed: dist.init_process_group("nccl")
    rank, world_size = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed + rank); random.seed(args.seed + rank)
    device = torch.device("cuda", local_rank)
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        args.validity_weight = saved["args"].get("validity_weight", 0.0)
        args.instance_quality = saved["args"].get("instance_quality", False)
        args.local_context = saved["args"].get("local_context", False)
        args.multiclass_validity = saved["args"].get("multiclass_validity", False)
    else:
        args.validity_weight = 0.05 if args.rgbd_data else 0.0
        args.instance_quality = bool(args.rgbd_data)
        args.local_context = bool(args.rgbd_data)
        args.multiclass_validity = bool(args.rgbd_data)
    if rank == 0: args.output.mkdir(parents=True, exist_ok=True)
    if distributed: dist.barrier()
    manifest = json.loads((args.data / "manifest.json").read_text())
    assert manifest["protocol"] == "scene_aligned_type2_full_height" and manifest["padding_m"] == 0.08
    assert manifest["selection_mode"] == "v3"
    rows = [row for row in manifest["rows"] if row.get("variant") == 0]
    eval_data = args.eval_data
    eval_rows = json.loads((eval_data / "manifest.json").read_text())["rows"]
    rgbd_rows, rgbd_eval_rows, rgbd_sampler = [], [], None
    if args.rgbd_data:
        for folder, split, allowed in (
            (args.rgbd_data, "train", {r["visit_id"] for r in rows}),
            (args.rgbd_eval_data, "dev", {r["visit_id"] for r in eval_rows}),
        ):
            rgbd = json.loads((folder / "manifest.json").read_text())
            assert rgbd["source"] == "rgbd" and rgbd["split"] == split
            assert rgbd["protocol"] == manifest["protocol"] and rgbd["selection_mode"] == "v3"
            assert rgbd["padding_m"] == 0.08
            conditions = {}
            for row in rgbd["rows"]:
                assert row["variant"] == 0 and row["visit_id"] in allowed
                conditions.setdefault(row["visit_id"], set()).add(row["reconstruction_id"])
            assert all(len(value) <= 3 for value in conditions.values())
            if split == "train":
                rgbd_rows = rgbd["rows"]
            else:
                rgbd_eval_rows = rgbd["rows"]
    train_visits = {r["visit_id"] for r in rows + rgbd_rows}
    eval_visits = {r["visit_id"] for r in eval_rows + rgbd_eval_rows}
    if train_visits & eval_visits:
        raise ValueError("Train and development visits overlap")
    native_index = index_native_classes(rows, args.data, rank, distributed)
    if args.rgbd_data:
        rgbd_index = index_native_classes(rgbd_rows, args.rgbd_data, rank, distributed)
        rgbd_sampler = native_balanced_sampler(rgbd_rows, rgbd_index, rank, balance_reconstructions=True)
    if rank == 0:
        (args.output / "selection.json").write_text(json.dumps(dict(
            rows=rows, eval_rows=eval_rows, rgbd_rows=rgbd_rows, rgbd_eval_rows=rgbd_eval_rows,
            args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            world_size=world_size), indent=2))
    sys.path.insert(0, str(args.volt_root.resolve()))
    from pointcept.models import build_model
    from pointcept.utils.config import Config
    cfg = Config.fromfile(str(
        args.volt_root / "experiments/Volt_experiments/instance_segmentation/scenefun3d_volt_base/config.py",
    ))
    model = build_model(cfg.model).to(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    state = checkpoint["ema_state_dict"] if "ema_state_dict" in checkpoint else checkpoint["state_dict"]
    load_volt_state(model, state)
    count = inject_volt_lora(model, args.lora_rank, args.lora_alpha, args.lora_dropout,
                             decoder=bool(args.decoder_lora))
    if args.validity_weight and not hasattr(model, "validity"):
        attach_validity(model, instance_quality=args.instance_quality, local_context=args.local_context,
                        multiclass=args.multiclass_validity)
    if rank == 0:
        print(f"Volt LoRA: {count:,} adapter parameters; released source: {args.checkpoint}", flush=True)
    parameters = dict(model.named_parameters())
    adapter_keys = ([name for name, p in parameters.items() if p.requires_grad] +
                    [name for name in model.state_dict() if name not in parameters])
    groups = [[], []]
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad: continue
        early = name.startswith("backbone.") and not any(f"blocks.{i}." in name for i in range(6, 12))
        groups[0 if early else 1].append(parameter)
    optimizer = torch.optim.AdamW(
        [dict(params=groups[0], lr=args.early_lr), dict(params=groups[1], lr=args.late_lr)], weight_decay=0.05,
    )
    scaler = torch.amp.GradScaler("cuda")
    ema = build_model(cfg.model).to(device).eval()
    inject_volt_lora(ema, args.lora_rank, args.lora_alpha, args.lora_dropout, decoder=bool(args.decoder_lora))
    if hasattr(model, "validity"):
        attach_validity(ema, instance_quality=model.validity.instance_quality,
                        local_context=model.validity.local_context, multiclass=model.validity.multiclass)
    ema.load_state_dict(model.state_dict()); ema.requires_grad_(False)
    torch.manual_seed(args.seed + rank)
    start, best_f1, best_step = 0, -1.0, 0
    if args.resume:
        if saved["args"].get("sampler_mode", "candidate") != args.sampler_mode:
            raise ValueError("Resume checkpoint sampler mode differs from this run")
        if args.rgbd_data:
            for key in ("data", "eval_data", "rgbd_data", "rgbd_eval_data"):
                assert Path(saved["args"][key]).resolve() == getattr(args, key).resolve()
            assert saved["args"]["rgbd_share"] == args.rgbd_share
        lora_config = dict(saved.get("lora_config", {}))
        lora_config.setdefault("decoder", False)
        if lora_config != dict(rank=args.lora_rank, alpha=args.lora_alpha,
                               dropout=args.lora_dropout, decoder=bool(args.decoder_lora)):
            raise ValueError("Resume checkpoint LoRA configuration differs from the requested adapters")
        if saved["args"].get("lr_decay_start_step", args.lr_decay_start_step) != args.lr_decay_start_step:
            raise ValueError("Resume requires the original learning-rate decay start")
        if Path(saved["args"]["checkpoint"]).resolve() != args.checkpoint.resolve():
            raise ValueError("Resume requires the original released Volt source checkpoint")
        load_adapter_state_dict(model, saved["adapter_state_dict"], adapter_keys)
        load_adapter_state_dict(ema, saved["ema_adapter_state_dict"], adapter_keys)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"]); start = saved["step"]
        best_f1, best_step = saved.get("best_f1", -1.0), saved.get("best_step", 0)
    train_model = DDP(model, device_ids=[local_rank], output_device=local_rank) if distributed else model
    captured = []
    capture_handle = model.seg_heads["Default"].register_forward_hook(
        lambda _module, _inputs, output: captured.append(output) if model.training else None)
    eval_mode = "open"
    initial_path = args.output / "initial_metrics.json"
    if not args.resume or args.qualitative_count or not initial_path.is_file():
        baseline, baseline_rows = evaluate_distributed(
            ema, eval_rows, eval_data, device, rank, world_size, mode=eval_mode,
        )
        if args.rgbd_data:
            rgbd_baseline, rgbd_baseline_rows = evaluate_distributed(
                ema, rgbd_eval_rows, args.rgbd_eval_data, device, rank, world_size, mode=eval_mode,
            )
    if rank == 0 and (not args.resume or not initial_path.is_file()):
        initial = dict(step=start, checkpoint=str(args.resume or args.checkpoint),
                       label=f"resume step {start}" if args.resume else "initial weights",
                       summary=baseline, rows=baseline_rows)
        if args.rgbd_data:
            initial.update(rgbd_summary=rgbd_baseline, rgbd_rows=rgbd_baseline_rows)
        initial_path.write_text(json.dumps(initial, indent=2))
        print(f"baseline step {start}", json.dumps(baseline), flush=True)
    if rank == 0 and args.qualitative_count:
        from vggt_omega.volt.qualitative import choose_cases, save_gallery
        cases_path = args.output / "qualitative" / "cases.json"
        if cases_path.is_file(): cases = json.loads(cases_path.read_text())
        else:
            cases = choose_cases(eval_rows, baseline_rows, args.qualitative_count)
            cases_path.parent.mkdir(parents=True, exist_ok=True)
            cases_path.write_text(json.dumps(cases, indent=2))
        if not args.resume:
            save_gallery(ema, cases, eval_data, args.output / "qualitative" / "step_000000",
                         device, load_example, candidate_component)
    if distributed: dist.barrier()
    rng = random.Random(args.seed + rank)
    rank_state = saved["rank_states"][rank] if args.resume and "rank_states" in saved else None
    if rank_state:
        rng.setstate(rank_state["rng_state"])
        torch.set_rng_state(rank_state["torch_rng_state"])
        torch.cuda.set_rng_state(rank_state["cuda_rng_state"], device)
    elif args.resume and rank == 0 and "rng_state" in saved:
        rng.setstate(saved["rng_state"])
        torch.set_rng_state(saved["torch_rng_state"])
        torch.cuda.set_rng_state(saved["cuda_rng_state"][local_rank], device)
    sampler = native_balanced_sampler(rows, native_index, rank)
    interval_losses = torch.zeros(2, device=device)
    interval_fp = torch.zeros((2, 6), device=device)
    interval_draws = torch.zeros(2, dtype=torch.int64, device=device)
    need_instance = hasattr(model, "validity") and model.validity.instance_quality
    for step in range(start + 1, args.steps + 1):
        fp_weight = args.fp_loss_weight * min(step / args.fp_loss_ramp_steps, 1.0)
        lr_scale = scheduled_lr_scale(step, args.steps, args.lr_decay_start_step, args.lr_final_scale)
        for group, base_lr in zip(optimizer.param_groups, (args.early_lr, args.late_lr)):
            group["lr"] = base_lr * lr_scale
        train_model.train(); optimizer.zero_grad(set_to_none=True)
        for module in model.backbone.decoder.modules():
            if isinstance(module, torch.nn.BatchNorm1d):
                module.eval()  # Keep released statistics while decoder LoRA dropout remains active.
        for microstep in range(args.accumulate):
            rgbd_draw = rgbd_sampler is not None and rng.random() < args.rgbd_share
            active = rgbd_sampler if rgbd_draw else sampler
            folder = args.rgbd_data if rgbd_draw else args.data
            row = draw_native_row(active, rng)
            sample = load_example(folder, row, device, need_anchor=False, need_instance=need_instance)
            while not (sample["segment"] >= 0).any():
                row = draw_native_row(active, rng)
                sample = load_example(folder, row, device, need_anchor=False, need_instance=need_instance)
            interval_draws[int(rgbd_draw)] += 1
            if rng.random() < args.rotate_z90_prob:
                sample = rotate_z90(sample, rng.randrange(1, 4))
            inputs = {key: sample[key] for key in ("coord", "grid_coord", "feat", "segment", "offset")}
            if need_instance:
                inputs["instance"] = sample["instance"]
            sync = train_model.no_sync() if distributed and microstep + 1 < args.accumulate else nullcontext()
            with sync:
                with torch.autocast("cuda", dtype=torch.float16):
                    result = train_model(inputs)
                    original = result["loss"]
                    fp, parts, counts = false_positive_loss(captured.pop(), sample["segment"],
                                                            args.fp_loss_max_points)
                    total = original + fp_weight * fp
                    if "validity_loss" in result:
                        total = total + args.validity_weight * result["validity_loss"]
                    loss = total / args.accumulate
                scaler.scale(loss).backward()
                interval_losses += torch.stack((original.detach().float(),
                                                torch.ones_like(original.detach().float())))
                interval_fp[int(rgbd_draw)] += torch.stack((parts[0].detach(), parts[1].detach(),
                    total.detach().float(), total.detach().new_tensor(counts[0]),
                    total.detach().new_tensor(counts[1]), total.detach().new_tensor(1.0))).float()
        scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        old_scale = scaler.get_scale(); scaler.step(optimizer); scaler.update()
        if scaler.get_scale() >= old_scale: update_ema(ema, model, args.ema_decay)
        stage_milestone = bool(args.save_every and step % args.save_every == 0)
        if step % args.eval_every == 0 or step == args.steps or stage_milestone:
            if distributed:
                dist.all_reduce(interval_losses)
                dist.all_reduce(interval_draws)
                dist.all_reduce(interval_fp)
            summary, details = evaluate_distributed(
                ema, eval_rows, eval_data, device, rank, world_size, mode=eval_mode,
            )
            if args.rgbd_data:
                rgbd_summary, rgbd_details = evaluate_distributed(
                    ema, rgbd_eval_rows, args.rgbd_eval_data, device, rank, world_size, mode=eval_mode,
                )
            if rank == 0:
                score = summary["open_macro_f1"]
                if args.rgbd_data:
                    score = (1 - args.rgbd_share) * score + args.rgbd_share * rgbd_summary["open_macro_f1"]
                improved = score > best_f1
                if improved: best_f1, best_step = score, step
                record = dict(step=step, loss_original=float((interval_losses[0] / interval_losses[1]).item()),
                              lr_scale=lr_scale, selection_score=score,
                              selection_metric="mixed_open_macro_f1" if args.rgbd_data else "open_macro_f1",
                              sample_counts=dict(native=int(interval_draws[0]), rgbd=int(interval_draws[1])),
                              best_step=best_step, **summary)
                record["fp_loss_weight"] = fp_weight
                record["fp_training"] = {
                    name: dict(loss_background=float(values[0] / values[5].clamp_min(1)),
                               loss_class=float(values[1] / values[5].clamp_min(1)),
                               loss_total=float(values[2] / values[5].clamp_min(1)),
                               selected_background=int(values[3]), selected_class=int(values[4]))
                    for name, values in zip(("native", "rgbd"), interval_fp)}
                if args.rgbd_data:
                    record["rgbd"] = rgbd_summary
                print(json.dumps(record), flush=True)
                with (args.output / "history.jsonl").open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
                latest_metrics = dict(summary=record, rows=details)
                if args.rgbd_data:
                    latest_metrics["rgbd_rows"] = rgbd_details
                (args.output / "latest_metrics.json").write_text(json.dumps(latest_metrics, indent=2))
                if args.qualitative_count:
                    save_gallery(ema, cases, eval_data, args.output / "qualitative" / f"step_{step:06d}",
                                 device, load_example, candidate_component)
            local_state = dict(rng_state=rng.getstate(), torch_rng_state=torch.get_rng_state(),
                               cuda_rng_state=torch.cuda.get_rng_state(device))
            rank_states = [None] * world_size if distributed else [local_state]
            if distributed: dist.all_gather_object(rank_states, local_state)
            if rank == 0:
                checkpoint = dict(step=step, epoch=step,
                                  state_dict=merged_state_dict(model),
                                  ema_state_dict=merged_state_dict(ema),
                                  optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), args=vars(args),
                                  rng_state=local_state["rng_state"],
                                  torch_rng_state=local_state["torch_rng_state"],
                                  cuda_rng_state=[local_state["cuda_rng_state"]], rank_states=rank_states,
                                  best_f1=best_f1, best_step=best_step)
                checkpoint.update(lora_config=dict(rank=args.lora_rank, alpha=args.lora_alpha,
                                                   dropout=args.lora_dropout, decoder=bool(args.decoder_lora)),
                                  adapter_state_dict=adapter_state_dict(model, adapter_keys),
                                  ema_adapter_state_dict=adapter_state_dict(ema, adapter_keys))
                torch.save(checkpoint, args.output / "last.pth")
                if stage_milestone and not os.environ.get("VOLT_AUTOMATION_RUN_ID"):
                    shutil.copyfile(args.output / "last.pth", args.output / f"stage_{step:06d}.pth")
                if improved: shutil.copyfile(args.output / "last.pth", args.output / "best.pth")
                if os.environ.get("VOLT_AUTOMATION_RUN_ID"):
                    save_best_rgbd_checkpoint(args.output, checkpoint["ema_state_dict"], step,
                                             rgbd_summary["open_micro_f1"])
                save_training_curves(args.output)
            interval_losses.zero_()
            interval_fp.zero_()
            interval_draws.zero_()
            if distributed: dist.barrier()
    capture_handle.remove()
    if distributed: dist.destroy_process_group()


if __name__ == "__main__":
    main()
