"""Shared semantic Volt inference on native point clouds.

Pointcept is imported only when TTA runs, so release CLI imports stay lightweight.
"""

from copy import deepcopy

import numpy as np
import torch


def infer_tta(model, cfg, xyz, rgb, normal):
    from pointcept.datasets.transform import Compose, TRANSFORMS

    test = cfg.data.test
    test_cfg = test.test_cfg
    color = rgb * 255 if rgb.max(initial=0) <= 1 else rgb
    base = Compose(test.transform)(dict(coord=xyz.copy(), color=color.copy(), normal=normal.copy()))
    voxelize, post = TRANSFORMS.build(test_cfg.voxelize), Compose(test_cfg.post_transform)
    probability = np.zeros((len(xyz), cfg.model.num_classes), np.float32)
    votes = np.zeros(len(xyz), np.int32)
    device = next(model.parameters()).device
    selected, forward_voxels, fragments = None, 0, 0
    for transform in test_cfg.aug_transform:
        for part in voxelize(Compose(transform)(deepcopy(base))):
            inputs = post(part)
            index = inputs["index"].numpy()
            if selected is None: selected = index.copy()
            forward_voxels += len(index); fragments += 1
            inputs = {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in inputs.items()}
            with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
                scores = model(inputs)["seg_logits"].float().softmax(-1).cpu().numpy()
            probability[index] += scores; votes[index] += 1
            del inputs, scores
    assert votes.min() > 0, "Volt test-mode voxel fragments did not cover every crop point"
    return probability / votes[:, None], selected, forward_voxels, fragments, len(test_cfg.aug_transform)

