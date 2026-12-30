"""Native-balanced sampling and crop diagnostics for Volt adaptation."""

import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .dataset import LABELS


DEFAULT_VOLT = Path(__file__).resolve().parents[2] / "Volt"
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[2] / "checkpoints/volt_scenefun3d.pth"


def false_positive_loss(logits, segment, max_points=128):
    """Emphasize hard background hallucinations and wrong-class foreground without using ignored points."""
    logits = logits.float()
    prediction = logits.detach().argmax(-1)
    valid = segment >= 0
    masks = [valid & (segment == 0) & (prediction > 0),
             valid & (segment > 0) & (prediction > 0) & (prediction != segment)]
    losses, counts = [], []
    zero = logits.sum() * 0
    for mask in masks:
        count = int(mask.sum().item())
        counts.append(min(count, max_points))
        losses.append(torch.nn.functional.cross_entropy(logits[mask], segment[mask], reduction="none")
                      .topk(min(count, max_points)).values.mean() if count else zero)
    combined = sum(losses) / max(sum(count > 0 for count in counts), 1)
    return combined, losses, counts


def save_best_rgbd_checkpoint(output, state, step, score):
    """Keep only the highest RGB-D micro-F1 EMA export within this managed training output."""
    rows = [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines()]
    retained = [row for row in rows if (output / f"ema_step_{row['step']:06d}.pth").is_file()]
    best = max(retained, key=lambda row: row["rgbd"]["open_micro_f1"]) if retained else None
    if best and score <= best["rgbd"]["open_micro_f1"]:
        return
    with (output / f"ema_step_{step:06d}.pth").open("xb") as stream:
        torch.save(dict(state_dict=state, step=step), stream)
    for row in retained:
        (output / f"ema_step_{row['step']:06d}.pth").unlink()


def index_native_classes(rows, folder, rank=0, distributed=False):
    """Cache native class/instance pairs from existing columns; leave the crop manifest unchanged."""
    path = folder / "native_classes_index.json"
    if rank == 0:
        index = json.loads(path.read_text()) if path.is_file() else {}
        missing = [row for row in rows if row["file"] not in index]
        for row in missing:
            if not row.get("has_instance", False):
                index[row["file"]] = {}
                continue
            with np.load(folder / row["file"]) as sample:
                segment, instance = sample["segment"], sample["instance"]
            active = (segment > 0) & (instance >= 0)
            index[row["file"]] = {str(int(class_id)): np.unique(instance[active & (segment == class_id)]).astype(int).tolist()
                                   for class_id in np.unique(segment[active])}
        if missing: path.write_text(json.dumps(index))
        print(f"Native class index: {len(index)} columns, {len(missing)} newly indexed at {path}", flush=True)
    if distributed: dist.barrier()
    return json.loads(path.read_text())


def native_balanced_sampler(rows, index, rank=0, balance_reconstructions=False):
    """Equal draws from GT-empty, candidate-aligned, and candidate-misaligned class groups."""
    groups = {name: {} for name in ("empty", "aligned", "misaligned")}
    for row in rows:
        classes = index[row["file"]]
        if not classes:
            groups["empty"].setdefault(row["visit_id"], []).append(row)
        for class_id, instance_ids in classes.items():
            for instance_id in instance_ids:
                aligned = LABELS[int(class_id)] == row["label"] and instance_id in row["associated_instances"]
                bucket = groups["aligned" if aligned else "misaligned"]
                bucket.setdefault((int(class_id), row["visit_id"], instance_id), []).append(row)
    empty = list(groups["empty"].values())
    class_groups = {name: {} for name in ("aligned", "misaligned")}
    for name in class_groups:
        for key, group in groups[name].items(): class_groups[name].setdefault(key[0], []).append(group)
    empty_crops = sum(map(len, empty))
    counts = {name: sum(len(group) for by_class in class_groups[name].values() for group in by_class)
              for name in ("aligned", "misaligned")}
    if balance_reconstructions:
        for bags in [empty, *[bags for classes in class_groups.values() for bags in classes.values()]]:
            for i, group in enumerate(bags):
                conditions = {}
                for row in group:
                    conditions.setdefault(row["reconstruction_id"], []).append(row)
                bags[i] = conditions
    strata = ["empty"] if empty else []
    strata += [name for name in ("aligned", "misaligned") if class_groups[name]]
    if rank == 0:
        print(f"Native sampler: empty {empty_crops}, aligned {counts['aligned']}, misaligned {counts['misaligned']}; "
              f"classes { {name: sorted(class_groups[name]) for name in ('aligned', 'misaligned')} }", flush=True)
    return empty, class_groups, strata


def draw_native_row(sampler, rng):
    """Draw a balanced crop, choosing RGB-D reconstruction conditions uniformly within each group."""
    empty, class_groups, strata = sampler
    stratum = rng.choice(strata)
    if stratum == "empty":
        group = rng.choice(empty)
    else:
        by_class = class_groups[stratum]
        group = rng.choice(by_class[rng.choice(list(by_class))])
    if isinstance(group, dict):
        group = rng.choice(list(group.values()))
    return rng.choice(group)


@lru_cache(maxsize=96)
def read_example(path, need_instance=False):
    with np.load(path) as sample:
        keys = ("coord", "grid_coord", "feat", "segment", "anchor", "target") + (("instance",) if need_instance else ())
        tensors = {key: torch.from_numpy(np.array(sample[key], copy=True)) for key in
                   keys}
        tensors["candidate_class"] = int(sample["candidate_class"])
        tensors["positive"] = bool(sample["positive"])
    return tensors


def load_example(folder, row, device, need_anchor=True, need_instance=False):
    source = read_example(str(folder / row["file"]), need_instance)
    tensors = {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value for key, value in source.items()
               if need_anchor or key not in ("anchor", "target")}
    tensors["grid_coord"] = tensors["grid_coord"].int()
    tensors["segment"] = tensors["segment"].long()
    assert len(tensors["coord"]) == len(tensors["grid_coord"]) == len(tensors["feat"]) == len(tensors["segment"])
    tensors["offset"] = torch.tensor([len(tensors["segment"])], dtype=torch.int32, device=device)
    return tensors


def rotate_z90(sample, turns):
    """Rotate the fixed 1 cm crop lattice and normals without changing point IDs."""
    if not turns: return sample
    sample = {**sample, "coord": sample["coord"].clone(), "grid_coord": sample["grid_coord"].clone(), "feat": sample["feat"].clone()}
    coord, grid, normal = sample["coord"], sample["grid_coord"], sample["feat"][:, 3:6]
    for _ in range(turns):
        x, y = coord[:, 0].clone(), coord[:, 1].clone(); coord[:, 0], coord[:, 1] = -y, x
        nx, ny = normal[:, 0].clone(), normal[:, 1].clone(); normal[:, 0], normal[:, 1] = -ny, nx
        gx, gy = grid[:, 0].clone(), grid[:, 1].clone()
        grid[:, 0], grid[:, 1] = gy.max() - gy + gx.min(), gx - gx.min() + gy.min()
    return sample


def scheduled_lr_scale(step, total_steps, decay_start_step, final_scale):
    if not decay_start_step or step <= decay_start_step: return 1.0
    progress = min(1.0, (step - decay_start_step) / max(1, total_steps - decay_start_step))
    return final_scale + (1 - final_scale) * (1 + math.cos(math.pi * progress)) / 2


@torch.no_grad()
def update_ema(ema, model, decay):
    for target, source in zip(ema.parameters(), model.parameters()):
        if source.requires_grad: target.lerp_(source.detach(), 1 - decay)
    for target, source in zip(ema.buffers(), model.buffers()): target.copy_(source)


def candidate_component(xyz, prediction, probabilities, anchor, class_id, radius_m=0.02, min_points=10):
    active = np.flatnonzero(prediction == class_id)
    selected = np.zeros(len(prediction), bool)
    if len(active) < min_points: return selected
    k = min(33, len(active))
    distance, neighbor = cKDTree(xyz[active]).query(xyz[active], k=k, workers=1)
    source = np.repeat(np.arange(len(active)), k)
    destination = np.asarray(neighbor).reshape(-1)
    edge = (source != destination) & (np.asarray(distance).reshape(-1) <= radius_m)
    graph = coo_matrix((np.ones(edge.sum(), np.uint8), (source[edge], destination[edge])), shape=(len(active), len(active)))
    _, assignment = connected_components(graph, directed=False)
    candidates = [active[assignment == component] for component in np.unique(assignment)
                  if (assignment == component).sum() >= min_points and anchor[active[assignment == component]].any()]
    for indices in candidates: selected[indices] = True
    return selected


def open_crop_counts(xyz, prediction, probabilities, segment, instance, link_m=0.02, min_points=10):
    """Score all semantic components against every native instance in one held-out column."""
    counts = {str(class_id): dict(gt=0, pred=0, tp=0) for class_id in range(1, len(LABELS))}
    for class_id in range(1, len(LABELS)):
        target_ids, target_sizes = np.unique(instance[(segment == class_id) & (instance >= 0)], return_counts=True)
        active = np.flatnonzero(prediction == class_id)
        components = []
        if len(active):
            k = min(33, len(active))
            distance, neighbor = cKDTree(xyz[active]).query(xyz[active], k=k, workers=1)
            src, dst = np.repeat(np.arange(len(active)), k), np.asarray(neighbor).reshape(-1)
            edge = (src != dst) & (np.asarray(distance).reshape(-1) <= link_m)
            graph = coo_matrix((np.ones(edge.sum(), np.uint8), (src[edge], dst[edge])), shape=(len(active), len(active)))
            _, assignment = connected_components(graph, directed=False)
            components = [active[assignment == component] for component in np.unique(assignment)
                          if (assignment == component).sum() >= min_points]
            components.sort(key=lambda indices: -float(probabilities[indices, class_id].mean()))
        matched = set()
        for indices in components:
            overlaps = np.array([np.count_nonzero((instance[indices] == target_id) & (segment[indices] == class_id)) for target_id in target_ids])
            ious = overlaps / np.maximum(len(indices) + target_sizes - overlaps, 1)
            for target_index in matched: ious[target_index] = -1
            best = int(ious.argmax()) if len(ious) else -1
            if best >= 0 and ious[best] > 0.5: matched.add(best)
        counts[str(class_id)] = dict(gt=len(target_ids), pred=len(components), tp=len(matched))
    return counts


def summarize_open_rows(details):
    totals = {str(class_id): Counter() for class_id in range(1, len(LABELS))}
    strata = {name: Counter() for name in ("empty", "aligned", "misaligned")}
    for row in details:
        stratum = "empty" if not row["has_instance"] else "aligned" if row["positive"] else "misaligned"
        strata[stratum]["crops"] += 1
        strata[stratum]["claims"] += row["open_predictions"] > 0
        for class_id, values in row["open_counts"].items():
            totals[class_id].update(values)
            strata[stratum].update(values)
    per_class = {LABELS[int(class_id)]: dict(gt=value["gt"], pred=value["pred"], tp=value["tp"],
                                               fp=value["pred"] - value["tp"], fn=value["gt"] - value["tp"],
                                               f1=2 * value["tp"] / max(value["gt"] + value["pred"], 1))
                 for class_id, value in totals.items()}
    active = [value["f1"] for value in per_class.values() if value["gt"] or value["pred"]]
    gt, pred, tp = (sum(value[key] for value in totals.values()) for key in ("gt", "pred", "tp"))
    return dict(metric="open_all_class_components_vs_native_instances_per_crop",
                open_macro_f1=float(np.mean(active)) if active else 0.0,
                open_micro_f1=2 * tp / max(gt + pred, 1), open_gt=gt, open_predictions=pred,
                open_tp=tp, open_fp=pred - tp, open_fn=gt - tp, open_per_class=per_class,
                open_strata={name: dict(value) for name, value in strata.items()})


@torch.no_grad()
def evaluate(model, rows, folder, device, max_rows=0, mode="candidate"):
    model.eval(); details = []
    for row in rows[:max_rows or None]:
        sample = load_example(folder, row, device, need_instance=mode == "open")
        inputs = {key: sample[key] for key in ("coord", "grid_coord", "feat", "offset")}
        with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
            logits = model(inputs)["seg_logits"]
        probabilities = logits.float().softmax(-1)
        prediction = probabilities.argmax(-1)
        label, anchor, target = sample["candidate_class"], sample["anchor"], sample["target"]
        xyz_np = sample["coord"].cpu().numpy()
        prediction_np = prediction.cpu().numpy()
        probability_np = probabilities.cpu().numpy()
        anchor_np, target_np = anchor.cpu().numpy(), target.cpu().numpy()
        claim_np = candidate_component(xyz_np, prediction_np, probability_np, anchor_np, label)
        intersection = int((claim_np & target_np).sum())
        union = int((claim_np | target_np).sum())
        iou = intersection / union if union else 1.0
        activation = int(((prediction == label) & anchor).sum())
        entry = dict(file=row["file"], positive=bool(row["positive"]), iou=iou,
                     target_voxels=int(target.sum()), predicted_voxels=int(claim_np.sum()),
                     candidate_claim=bool(claim_np.any()), anchor_activation=activation,
                     mean_target_probability=float(probabilities[target, label].mean()) if target.any() else None,
                     mean_anchor_probability=float(probabilities[anchor, label].mean()) if anchor.any() else None)
        if mode == "open":
            counts = open_crop_counts(xyz_np, prediction_np, probability_np, sample["segment"].cpu().numpy(), sample["instance"].cpu().numpy())
            entry.update(has_instance=bool(row["has_instance"]), empty_core=bool(row.get("empty_core", False)),
                         open_counts=counts, open_predictions=sum(value["pred"] for value in counts.values()))
        details.append(entry)
    return (summarize_open_rows(details) if mode == "open" else summarize_candidate_rows(details)), details


def summarize_candidate_rows(details):
    totals = Counter()
    for entry in details:
        key = "positive" if entry["positive"] else "negative"
        totals[key] += 1
        totals[f"{key}_iou_sum"] += entry["iou"]
        totals[f"{key}_iou50"] += entry["iou"] >= 0.5
        totals[f"{key}_empty"] += entry["anchor_activation"] == 0
        totals[f"{key}_no_claim"] += not entry["candidate_claim"]
        totals[f"{key}_activation_sum"] += entry["anchor_activation"]
    npos, nneg = totals["positive"], totals["negative"]
    summary = dict(positive_count=npos, negative_count=nneg,
                   metric="union_of_anchor_linked_components_vs_associated_native_instances",
                   positive_mean_iou=totals["positive_iou_sum"] / max(npos, 1),
                   positive_iou50=totals["positive_iou50"] / max(npos, 1),
                   positive_empty=totals["positive_empty"] / max(npos, 1),
                   positive_claim_rate=1 - totals["positive_no_claim"] / max(npos, 1),
                   negative_empty=totals["negative_empty"] / max(nneg, 1),
                   negative_reject_rate=totals["negative_no_claim"] / max(nneg, 1),
                   negative_mean_activation=totals["negative_activation_sum"] / max(nneg, 1))
    return summary


def candidate_f1(summary):
    """Internal anchor-linked IoU50 detection F1; scene AP remains the promotion metric."""
    positives, negatives = summary["positive_count"], summary["negative_count"]
    tp = summary["positive_iou50"] * positives
    fp = (summary["positive_claim_rate"] - summary["positive_iou50"]) * positives
    fp += (1 - summary["negative_reject_rate"]) * negatives
    return 2 * tp / max(2 * tp + fp + positives - tp, 1)


def evaluate_distributed(model, rows, folder, device, rank, world_size, mode="candidate"):
    _, local_rows = evaluate(model, rows[rank::world_size], folder, device, mode=mode)
    summarize = summarize_open_rows if mode == "open" else summarize_candidate_rows
    if world_size == 1: return summarize(local_rows), local_rows
    gathered = [None] * world_size
    dist.all_gather_object(gathered, local_rows)
    order = {row["file"]: i for i, row in enumerate(rows)}
    details = sorted((entry for part in gathered for entry in part), key=lambda entry: order[entry["file"]])
    return summarize(details), details


