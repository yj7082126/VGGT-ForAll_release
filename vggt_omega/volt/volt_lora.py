"""LoRA for Volt blocks and optional decoder projections, exported under original weight keys."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, rank=64, alpha=64, dropout=0.05):
        super().__init__()
        self.base = base
        self.rank, self.scaling = rank, alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.base.requires_grad_(False)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scaling


def inject_volt_lora(model, rank=64, alpha=64, dropout=0.05, decoder=False):
    """Freeze the backbone and adapt transformer blocks plus optional fine-point decoder projections."""
    model.backbone.requires_grad_(False)
    paths = (("attn", "qkv"), ("attn", "proj"), ("mlp", "fc1"), ("mlp", "fc2"))
    for block in model.backbone.blocks:
        for parent_name, name in paths:
            parent = getattr(block, parent_name)
            setattr(parent, name, LoRALinear(getattr(parent, name), rank, alpha, dropout))
    if decoder:
        module = model.backbone.decoder
        module.pre[2] = LoRALinear(module.pre[2], rank, alpha, dropout)
        module.unembed.proj = LoRALinear(module.unembed.proj, rank, alpha, dropout)
    return sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)


def adapter_state_dict(model, keys):
    state = model.state_dict()
    return {key: state[key].detach().cpu() for key in keys}


def load_adapter_state_dict(model, saved, keys):
    state = model.state_dict()
    if set(saved) != set(keys):
        raise ValueError("Adapter checkpoint does not match the trainable parameters and buffers")
    with torch.no_grad():
        for key, value in saved.items(): state[key].copy_(value)


def merged_state_dict(model):
    adapters = {name: module for name, module in model.named_modules() if isinstance(module, LoRALinear)}
    merged = {}
    for key, value in model.state_dict().items():
        if key.endswith((".lora_A", ".lora_B")): continue
        if ".base." in key:
            name, suffix = key.rsplit(".base.", 1)
            key = f"{name}.{suffix}"
            if suffix == "weight":
                adapter = adapters[name]
                value = value.float() + adapter.scaling * (adapter.lora_B.float() @ adapter.lora_A.float())
        merged[key] = value.detach().cpu()
    return merged


