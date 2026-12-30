"""Dataset adapters used by VGGT-Omega experiments.

Object-centric datasets expose ``images``, ``sample_id``, and ``object_name``.
Geometry fields remain dataset-specific and optional.
"""

from importlib import import_module

def build_affordance_dataset(name, data_root=None, split="train", manifest_path=None, **kwargs):
    adapter = import_module(f"{__name__}.{name}")
    return adapter.build_affordance_dataset(data_root, split, manifest_path, **kwargs)


__all__ = ["build_affordance_dataset"]
