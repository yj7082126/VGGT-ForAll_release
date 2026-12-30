
import torch
import torch.nn as nn

from vggt_omega.models import VGGTOmega


ALIGNMENT_PROJECTOR_LAST_LAYER_SUFFIX = "text_alignment_head.embedding_projector.3.weight"
TEXT_ALIGNMENT_HEAD_PREFIX = "text_alignment_head."

def maybe_resize_alignment_projector(model: VGGTOmega, target_dim: int, verbose: bool = True):
    if target_dim is None or model.text_alignment_head is None:
        return

    projector = model.text_alignment_head.embedding_projector
    last_layer = projector[-1]
    if last_layer.out_features == target_dim:
        return

    new_layer = nn.Linear(last_layer.in_features, target_dim, bias=True)
    new_layer = new_layer.to(device=last_layer.weight.device, dtype=last_layer.weight.dtype)
    projector[-1] = new_layer
    nn.init.trunc_normal_(projector[-1].weight, std=0.02)
    nn.init.zeros_(projector[-1].bias)
    if verbose:
        print(f"resized text alignment projector: {last_layer.out_features} -> {target_dim}")


def unwrap_state_dict(state_dict):
    if isinstance(state_dict, dict) and "model" in state_dict:
        return state_dict["model"]
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        return state_dict["state_dict"]
    return state_dict


def infer_alignment_output_dim_from_state_dict(state_dict):
    state_dict = unwrap_state_dict(state_dict)
    if not isinstance(state_dict, dict):
        return None

    for key, value in state_dict.items():
        if key.endswith(ALIGNMENT_PROJECTOR_LAST_LAYER_SUFFIX):
            return int(value.shape[0])
    return None


def load_vggt_alignment_checkpoint(
    checkpoint_path,
    device="cuda",
    enable_alignment=True,
    weights_only=False,
    strict=True,
    freeze=False,
):
    """Load VGGT-Omega, optionally excluding its alignment head and freezing it."""
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=weights_only)
    state_dict = unwrap_state_dict(state_dict)

    model = VGGTOmega(enable_alignment=enable_alignment).to(device)
    if enable_alignment:
        checkpoint_alignment_dim = infer_alignment_output_dim_from_state_dict(state_dict)
        maybe_resize_alignment_projector(model, checkpoint_alignment_dim, verbose=False)
    else:
        # Keep strict loading for VGGT while deliberately excluding alignment-only weights.
        state_dict = {
            key: value
            for key, value in state_dict.items()
            if not key.startswith(TEXT_ALIGNMENT_HEAD_PREFIX)
        }

    model.load_state_dict(state_dict, strict=strict)

    if freeze:
        model.eval()
        model.requires_grad_(False)

    return model
