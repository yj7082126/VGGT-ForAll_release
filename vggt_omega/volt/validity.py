"""Class-specific verification of predicted components in a single Volt column."""

import math
from itertools import chain

import numpy as np
import torch
from torch import nn
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def components(xyz, prediction, class_id, link_m=0.02, min_points=10):
    """Group foreground voxels with the same neighborhood as open crop scoring."""
    active = np.flatnonzero(prediction == class_id)
    if len(active) < min_points: return []
    k = min(33, len(active))
    distance, neighbor = cKDTree(xyz[active]).query(xyz[active], k=k, workers=1)
    src, dst = np.repeat(np.arange(len(active)), k), np.asarray(neighbor).reshape(-1)
    edge = (src != dst) & (np.asarray(distance).reshape(-1) <= link_m)
    graph = coo_matrix((np.ones(edge.sum(), np.uint8), (src[edge], dst[edge])), shape=(len(active), len(active)))
    _, assignment = connected_components(graph, directed=False)
    return [active[assignment == part] for part in np.unique(assignment)
            if np.count_nonzero(assignment == part) >= min_points]


def verify_components(head, features, logits, coord, segment=None, instance=None):
    """Learn from reliable component support or reject entire claims without relabeling them."""
    probability = logits.detach().float().softmax(-1)
    prediction = probability.argmax(-1).cpu().numpy()
    xyz = coord.detach().cpu().numpy()
    regions = [indices for label in range(1, logits.shape[1])
               for indices in components(xyz, prediction, label)]
    if not regions:
        if segment is None:
            return logits
        # Every DDP rank must contribute gradients even on empty crops.
        return sum(p.sum() * 0 for p in head.parameters())

    sizes = np.array([len(region) for region in regions])
    index = torch.as_tensor(np.concatenate(regions), device=logits.device)
    group = torch.as_tensor(np.repeat(np.arange(len(regions)), sizes), device=logits.device)
    labels = torch.as_tensor(prediction[[region[0] for region in regions]], device=logits.device)
    count = torch.as_tensor(sizes, device=logits.device).float()

    # Detached features keep rejection gradients separate from point membership.
    values = torch.cat((features.detach()[index].float(), probability[index]), dim=1)
    pooled = values.new_zeros(len(regions), values.shape[1]).index_add_(0, group, values) / count[:, None]
    if head.local_context:
        # Count each exterior voxel once per component, including competing predictions.
        tree = cKDTree(xyz)
        rings = []
        for region in regions:
            neighbors = tree.query_ball_point(xyz[region], r=0.04, return_sorted=False)
            nearby = np.fromiter(chain.from_iterable(neighbors), dtype=np.int64)
            rings.append(np.setdiff1d(nearby, region))
        lengths = np.array([len(ring) for ring in rings])
        exterior = torch.as_tensor(np.concatenate(rings), device=logits.device)
        owner = torch.as_tensor(np.repeat(np.arange(len(rings)), lengths), device=logits.device)
        ring_count = torch.as_tensor(lengths, device=logits.device).float()[:, None]
        outside = torch.cat((features.detach()[exterior].float(), probability[exterior]), dim=1)
        context = torch.zeros_like(pooled).index_add_(0, owner, outside) / ring_count.clamp_min(1)
        contrast = torch.where(ring_count > 0, pooled - context, 0.0)
        pooled = torch.cat((pooled, contrast, torch.log1p(ring_count / count[:, None])), dim=1)
    if head.instance_quality:
        # Size, shape and class competition help distinguish fragments from complete masks.
        top = probability[index].topk(2, dim=1).values
        stats = torch.cat((coord.detach()[index].float(), top[:, :1] - top[:, 1:]), dim=1)
        mean = stats.new_zeros(len(regions), 4).index_add_(0, group, stats) / count[:, None]
        variance = torch.zeros_like(mean).index_add_(0, group, (stats - mean[group]).square()) / count[:, None]
        spread = variance.sqrt()
        # Log centimetres, invariant to translation and the training quarter turns.
        horizontal = spread[:, :2].sort(dim=1).values
        shape = torch.log1p(100 * torch.cat((horizontal, spread[:, 2:3]), dim=1))
        pooled = torch.cat((pooled, count[:, None].log(), shape, mean[:, 3:], spread[:, 3:]), dim=1)
    scores = head(pooled).float()
    if head.multiclass:
        # Start with half the probability on the proposed class and half across all alternatives.
        prior = torch.zeros_like(scores).scatter_(1, labels[:, None], math.log(scores.shape[1] - 1))
        scores = scores + prior
    else:
        scores = scores.gather(1, (labels - 1)[:, None]).flatten()
    if segment is None:
        # Competing classes can veto a proposed mask but never relabel it.
        if head.multiclass:
            confidence = scores.softmax(-1).gather(1, labels[:, None]).flatten()
        else:
            confidence = scores.sigmoid()
        reject = confidence < 0.2
        background = torch.full_like(logits[:1], -1e4)
        background[:, 0] = 0
        filtered = logits.clone()
        filtered[index] = torch.where(reject[group, None], background, logits[index])
        return filtered

    correct = segment[index] == labels[group]
    if head.instance_quality:
        # Count each (instance, class) over the entire column, excluding unreliable labels.
        foreground = (segment > 0) & (instance >= 0)
        known = (segment == 0) | foreground
        support = count.new_zeros(len(regions)).index_add_(0, group, known[index].float())
        keys = torch.where(foreground, instance.long() * logits.shape[1] + segment, -1)
        identities, target, sizes = torch.unique(keys, return_inverse=True, return_counts=True)
        overlap = count.new_zeros(len(regions), len(sizes))
        # A well-localized wrong prediction teaches the verifier the actual affordance.
        hits = foreground[index] if head.multiclass else correct & foreground[index]
        overlap.index_put_((group, target[index]), hits.float(), accumulate=True)
        union = support[:, None] + sizes[None, :] - overlap
        best_iou, best = (overlap / union).max(dim=1)
        positive = best_iou > 0.5
        negative = best_iou <= 0.25
    else:
        # Preserve the class-purity objective when resuming a v2 verifier.
        known = segment[index] >= 0
        support = count.new_zeros(len(regions)).index_add_(0, group, known.float())
        matches = count.new_zeros(len(regions)).index_add_(0, group, correct.float())
        positive = matches >= 0.5 * support
        negative = matches <= 0.1 * support
    # A near miss or mostly unobserved mask is not a reliable negative.
    supervised = (support >= 0.5 * count) & (positive | negative)
    if head.multiclass:
        # Class zero denotes no supported instance. Near misses are masked out below.
        target_class = torch.where(positive, identities[best] % logits.shape[1], 0)
        loss = nn.functional.cross_entropy(scores, target_class, reduction="none")
    else:
        loss = nn.functional.binary_cross_entropy_with_logits(scores, positive.float(), reduction="none")
    return (loss * supervised).sum() / supervised.sum().clamp_min(1)


def attach_validity(model, instance_quality=True, local_context=False, multiclass=False):
    """Attach the verifier inside Volt's forward pass for DDP, EMA and single-crop inference."""
    classifier = model.seg_heads["Default"]
    instance_quality = instance_quality or multiclass
    width = classifier.in_features + classifier.out_features
    if local_context:
        width = 2 * width + 1
    if instance_quality:
        width += 6
    outputs = classifier.out_features if multiclass else classifier.out_features - 1
    head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64), nn.GELU(), nn.Linear(64, outputs))
    head.instance_quality = instance_quality
    head.local_context = local_context
    head.multiclass = multiclass
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    model.validity = head.to(classifier.weight.device).train(model.training)

    # DefaultSegmentorV2 exposes neither decoder features nor training logits in its usual output.
    captured = []

    def capture(module, inputs, logits):
        """Save the single Default head invocation for this column."""
        captured.append((inputs[0].detach(), logits.detach()))

    def verify(module, inputs, output):
        """Use labels only for the training loss, never for the rejection decision."""
        features, logits = captured.pop()
        sample = inputs[0]
        if module.training:
            output["validity_loss"] = verify_components(
                module.validity, features, logits, sample["coord"], sample["segment"], sample.get("instance"))
        else:
            output["seg_logits"] = verify_components(module.validity, features, logits, sample["coord"])

    classifier.register_forward_hook(capture)
    model.register_forward_hook(verify)


def load_volt_state(model, state):
    """Strictly load either original Volt weights or a merged export with a verifier."""
    state = {name.removeprefix("module."): value for name, value in state.items()}
    if any(name.startswith("validity.") for name in state):
        classifier = model.seg_heads["Default"]
        legacy_width = classifier.in_features + classifier.out_features
        width = state["validity.0.weight"].numel()
        local_context = width > legacy_width + 6
        base_width = 2 * legacy_width + 1 if local_context else legacy_width
        multiclass = state["validity.3.weight"].shape[0] == classifier.out_features
        attach_validity(model, instance_quality=width != base_width, local_context=local_context,
                        multiclass=multiclass)
    model.load_state_dict(state, strict=True)
