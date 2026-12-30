"""Prediction decoding for fixed-class affordance masks."""

import torch


def affordance_mask_probabilities(mask_logits):
    """Return background-plus-affordance softmax probabilities."""
    background = torch.zeros_like(mask_logits[:, :1])
    return torch.cat((background, mask_logits), dim=1).softmax(dim=1)


def affordance_mask_logit_margins(mask_logits):
    """Return each affordance logit's margin over all competing classes and background."""
    logits = torch.cat((torch.zeros_like(mask_logits[:, :1]), mask_logits), dim=1)
    return torch.stack([
        logits[:, index] - torch.logsumexp(torch.cat((logits[:, :index], logits[:, index + 1:]), dim=1), dim=1)
        for index in range(1, logits.shape[1])
    ], dim=1)


@torch.no_grad()
def decode_affordance_masks(mask_logits, min_mask_pixels=32):
    """Decode exclusive masks and remove class-frame masks below the area limit."""
    probabilities = affordance_mask_probabilities(mask_logits)
    class_map = probabilities.argmax(dim=1)
    masks = torch.stack([
        class_map == class_index
        for class_index in range(1, mask_logits.shape[1] + 1)
    ], dim=1)
    areas = masks.sum((-1, -2))
    visible = areas >= min_mask_pixels if min_mask_pixels else areas > 0
    masks &= visible[..., None, None]
    class_indices = torch.arange(
        1, mask_logits.shape[1] + 1, device=mask_logits.device
    )[None, :, None, None, None]
    class_map = (masks * class_indices).sum(dim=1)
    return {
        "class_map": class_map,
        "affordance_masks": masks,
        "affordance_visibility": visible,
        "affordance_probabilities": probabilities[:, 1:],
        "background_probability": probabilities[:, 0],
    }


@torch.no_grad()
def decode_soft_scene_proposals(mask_logits, foreground_probability_threshold=0.20):
    """Keep argmax pixels and add background-winner pixels with strong foreground evidence."""
    probabilities = affordance_mask_probabilities(mask_logits)
    class_map = probabilities.argmax(1)
    foreground_probability, foreground_class = probabilities[:, 1:].max(1)
    class_map = torch.where((class_map == 0) & (foreground_probability >= foreground_probability_threshold),
                            foreground_class + 1, class_map)
    classes = torch.arange(1, probabilities.shape[1], device=probabilities.device)[None, :, None, None, None]
    return {"class_map": class_map, "affordance_masks": class_map.unsqueeze(1) == classes,
            "affordance_probabilities": probabilities[:, 1:]}
