from .dataset import Articulate3DAffordanceDataset


def build_affordance_dataset(data_root, split, manifest_path, **kwargs):
    return Articulate3DAffordanceDataset(manifest_path, split=split, **kwargs)


__all__ = ["Articulate3DAffordanceDataset", "build_affordance_dataset"]
