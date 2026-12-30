"""Head-only affordance checkpoints reference one shared, unchanged VGGT backbone."""
from pathlib import Path
from argparse import Namespace
import torch

ROOT = Path(__file__).resolve().parents[2]
HEAD_ONLY_FORMAT = 'affordance_mask_head_only_v1'
HEAD_KEY = 'multi_affordance_mask_head'

from vggt_omega.models import AffordanceMaskFineTuneVGGT
from vggt_omega.models.heads import MultiAffordanceMaskHeadV3Native512


def resolve_base_checkpoint(checkpoint, override=None):
    path = Path(override or checkpoint.get('base_checkpoint', {}).get('path') or checkpoint['config']['checkpoint'])
    return path.resolve() if path.is_absolute() or path.exists() else (ROOT/path).resolve()


def base_checkpoint_reference(path):
    path = resolve_base_checkpoint({'config': {'checkpoint': str(path)}})
    return dict(path=str(path))


def load_affordance_backbone(checkpoint, device='cuda', base_checkpoint=None):
    from .alignment import load_vggt_alignment_checkpoint

    path = resolve_base_checkpoint(checkpoint, base_checkpoint)
    if 'model' not in checkpoint:
        if checkpoint.get('checkpoint_format') != HEAD_ONLY_FORMAT:
            raise ValueError('Missing VGGT weights in a checkpoint that is not marked as head-only')
    vggt = load_vggt_alignment_checkpoint(path, device=device, enable_alignment=False, weights_only=True, strict=True)
    if 'model' in checkpoint:
        vggt.load_state_dict(checkpoint['model'], strict=True)
    return vggt


def load_affordance_checkpoint(checkpoint_path, device='cuda', override=True, 
                               base_checkpoint=None,
                               base_data_root='/data/datasets/scenefun3d/downloads'):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False,)
    config = Namespace(**checkpoint["config"])
    if override:
        if base_checkpoint is not None:
            checkpoint.setdefault('base_checkpoint', {})['path'] = base_checkpoint
        if base_data_root is not None:
            config.data_root = base_data_root

    if config.mask_head_version != "v3_native512":
        raise ValueError("The release requires a native-512 affordance checkpoint")
    head_state = checkpoint[HEAD_KEY]
    vggt = load_affordance_backbone(checkpoint, device=device)

    mask_head = MultiAffordanceMaskHeadV3Native512(
        hidden_dim=config.mask_hidden_dim,
        num_affordances=len(config.affordance_labels),
        num_heads=config.mask_heads,
        register_layers=config.mask_register_layers,
        intermediate_layer_idx=list(map(int, config.mask_layer_indices.split(","))),
        patch_size=vggt.aggregator.patch_size,
        use_registers=config.use_registers,
    ).to(device)
    mask_head.load_state_dict(head_state, strict=True)

    model = AffordanceMaskFineTuneVGGT(vggt, mask_head).to(device)
    model.requires_grad_(False)
    model.eval()
    return model, config

