# Installation details

## Shared inference environment

Follow the [README installation commands](../README.md#installation). Source builds, including
`flash-attn`, need a C++ compiler and the CUDA **12.6 toolkit** before installing requirements.
Set `CUDA_HOME` to that toolkit; `"$CUDA_HOME/bin/nvcc" --version` should report 12.6.
PyTorch's CUDA runtime does not supply the compiler. After installation, check:

```bash
python -m pip check
python scripts/inference_affordance_mask_vggt_dagger.py --help
```

## Checkpoints
Download the backbone and available affordance weights from the
[README checkpoint table](../README.md#checkpoints). Expected paths:

```text
checkpoints/
  vggt_omega_1b_512.pt
  vggt_forall.pt
  vggt_forall_dagger.pth
```

For custom locations, use `--base_checkpoint`, `--checkpoint`, and `--volt_crop_checkpoint`.

## Optional Dagger refinement

The required Volt model, configuration and inference transforms are bundled in [Volt](../Volt),
with [upstream provenance](../Volt/NOTICE). Install the shared environment and supply the VGGT-∀†
checkpoint above; no separate clone, configuration download or `pointops`/`pointgroup_ops` build is needed.

Refinement runs in process on the selected `--device`. `--volt_root` can override the bundled source
location. Training from the original Volt weights requires supplying those weights separately with
`--checkpoint`; RGB-D adaptation uses `checkpoints/vggt_forall_dagger.pth`.

Original Volt training/gallery baselines and full-scene benchmarks use
`checkpoints/volt_scenefun3d.pth`, independently of `--volt-root`. Place the original SceneFun3D
`model_best.pth` there, or override it with training's `--checkpoint`, gallery's
`--baseline-checkpoint`, or benchmarks' `--full-checkpoint`. These weights are optional for Dagger inference.

## Inputs

- **RGB:** overlapping views of one scene, supplied as an image folder, video, RGB LMDB, or
  SceneFun3D visit folder. Start with twelve views to limit GPU memory use.
- **PLY only:** a colored scan in meters with Z pointing upward. The camera-ring heuristic is
  intended for one indoor area; `--camera_center` and `--camera_radius` control camera placement.
- **RGB with a supplied scan:** use `--image_directory` and `--point_cloud` together. This mode
  expects SceneFun3D RGB-D LMDB videos with registered intrinsics and poses. Arbitrary unregistered
  image/scan pairs require registration before using this mode.

For SceneFun3D data preparation, follow the
[official download instructions](https://scenefun3d.github.io/documentation/).
The local preparation entry point is `python scripts/build_scenefun3d_dataset.py --help`.
