# Dataset adapters

Each active affordance adapter is a package named after the dataset and exports:

```python
build_affordance_dataset(data_root, split, manifest_path, **kwargs)
```

The generic entry point is:

```python
from vggt_omega.datasets import build_affordance_dataset
dataset = build_affordance_dataset("scenefun3d", data_root, split, manifest_path, **kwargs)
```

SceneFun3D affordance samples contain `images`, `sample_id`, `affordance_masks`, `affordance_presence`, and `affordance_visibility`. Camera, depth, surface-correspondence, and evaluation geometry fields are optional and controlled by the dataset arguments. Manifest-building constants and shared selection helpers live in `scenefun3d/affordance_manifest_utils.py`.

Raw assets live under `/data`; manifests and derived tensors live under `datasets_cache/<dataset>/`. Historical object-centric and UCo3D adapters are retained under `outdated/` and are not part of the active import surface.
