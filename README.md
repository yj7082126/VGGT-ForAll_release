<div align="center">

<h1>VGGT-∀</h1>
<h3>3D Scene Affordance Discovery from Images Alone</h3>

<p><strong>Patrick Kwon · Chen Chen</strong></p>

<p>
  <a href="https://arxiv.org/abs/2611.38954"><img src="https://img.shields.io/badge/arXiv-2611.38954-b31b1b" alt="Paper on arXiv"></a>
  <a href="https://yj7082126.github.io/vggt_forall/"><img src="https://img.shields.io/badge/Project-Page-2563eb" alt="Project page"></a>
  <a href="#checkpoints"><img src="https://img.shields.io/badge/Model-Checkpoints-16a34a" alt="Download model checkpoints"></a>
</p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#checkpoints">Checkpoints</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">Method</a> ·
  <a href="#citation">Citation</a>
</p>

</div>

<p align="center">
  <a href="assets/teaser.png"><img src="assets/teaser.png" width="100%" alt="VGGT-∀ takes uncalibrated RGB views and reconstructs a room with affordance regions such as hook pull, hook turn, plug in and rotate."></a>
</p>

## Overview

**Objective: To find where and how to interact within a 3D scene, using only 2D images.**

For a robot to open a drawer or press a switch, it needs to locate the small interaction regions that make those actions possible. Finding these regions, which are defined through *affordance*, typically requires a detailed 3D scan, which limits the accessibility.

Instead, VGGT-∀ (pronounced as VGGT For All), takes uncalibrated RGB images, reconstructs the scene and discovers its interaction regions together: handles to pull, buttons to press, sockets to plug into and more.

- **Images alone:** RGB inference needs no supplied depth, camera calibration or 3D scan.
- **Geometry and interaction cues together:** patch features localize regions, while scene-register features provide context for nine affordance categories.
- **Optional point-cloud refinement:** If a point cloud is provided, VGGT-∀† uses image-discovered candidates to guide a crop-adapted 3D segmentor on a supplied scan.

## Updates

- [x] Paper and project page.
- [x] Inference code.
- [ ] Training, dataset preparation, and evaluation scripts.
- [x] Public downloads for VGGT-∀ checkpoints.
- [x] Public downloads for VGGT-∀† checkpoints.

## Installation

Use Linux, Conda, an NVIDIA GPU and the CUDA **12.6 toolkit**. Set its path below before installing:

```bash
conda create -n vggt-forall python=3.12 pip -y
conda activate vggt-forall
export CUDA_HOME=/path/to/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
python -m pip install torch==2.8.0+cu126 torchvision==0.23.0+cu126 ninja wheel setuptools==80.9.0 \
  --extra-index-url https://download.pytorch.org/whl/cu126
MAX_JOBS=4 python -m pip install -r requirements.txt --no-build-isolation
```

For CUDA build details, see [the installation guide](docs/INSTALL.md).
Both models share this environment; the required Volt source and configuration are bundled.

## Checkpoints

Download the weights and place them at these paths:

| Component | Save as | Download |
| --- | --- | --- |
| VGGT-Ω backbone, 1B-512 | `checkpoints/vggt_omega_1b_512.pt` | [Hugging Face](https://huggingface.co/facebook/VGGT-Omega/blob/main/vggt_omega_1b_512.pt) — access approval required |
| VGGT-∀ affordance decoder | `checkpoints/vggt_forall.pt` | [Google Drive](https://drive.google.com/file/d/1FAEY__-lmqcKPd336Bjtj9g6Vu26R0RU/view?usp=sharing) |
| VGGT-∀† point-cloud refiner | `checkpoints/vggt_forall_dagger.pth` |  [Google Drive](https://drive.google.com/file/d/1FAEY__-lmqcKPd336Bjtj9g6Vu26R0RU/view?usp=sharing) |

RGB-only inference uses the backbone and affordance decoder. † (pronounced as dagger) additionally needs the refiner weights
and the [bundled Volt implementation](Volt).

## Quick start

### From your images: VGGT-∀

Supply overlapping views of one scene. Start with twelve frames to limit GPU memory use:

```bash
python scripts/inference_affordance_mask_vggt_dagger.py \
  --image_directory /path/to/images --max_samples 12 \
  --test_output_dir outputs/demo_rgb
```

**Open `outputs/demo_rgb/report.html` to inspect the reconstruction and predictions.**
The directory also contains:

| File | Contents |
| --- | --- |
| `sample.png` | RGB views with predicted affordance overlays. |
| `scene.pt` | Per-view mask logits, class maps, depth, confidence and pose encoding. |
| `reconstruction.npz` | Reconstructed XYZ, RGB and affordance class IDs. |

`--image_directory` accepts an image folder, video, RGB LMDB or SceneFun3D visit folder.
`--max_samples` uniformly samples up to the requested number of frames; omitting it uses all available
frames, subject to GPU memory. RGB-only input selects VGGT-∀ by default.

### From your point cloud: VGGT-∀†

Supply a colored PLY in meters with Z pointing upward, using the VGGT-∀† checkpoint:

```bash
python scripts/inference_affordance_mask_vggt_dagger.py \
  --point_cloud /path/to/scene.ply \
  --test_output_dir outputs/demo_scan
```

This route renders views for image-based candidate discovery and refines those candidates on the
supplied cloud. Open `outputs/demo_scan/report.html`; `scene.pt` contains the refined 3D instances.

<details>
<summary><strong>Experimental: refining an RGB-only reconstruction</strong></summary>

Add `--use-dagger` to apply the point-cloud refiner to VGGT's reconstructed geometry:
```bash
python scripts/inference_affordance_mask_vggt_dagger.py \
  --image_directory /path/to/images --max_samples 12 --use-dagger \
  --test_output_dir outputs/demo_rgb_dagger
```

</details>

<details>
<summary><strong>Input assumptions and useful options</strong></summary>

- PLY-only inference defaults to 120 rendered views. Automatic camera placement assumes one indoor
  area; use `--camera_center X Y Z` and `--camera_radius METERS` to specify known placement.
- Use `--device cuda:0` to select a GPU and `--volt_narrow_tta` for optional refinement augmentation.
- Override model locations with `--checkpoint`, `--base_checkpoint`, `--volt_crop_checkpoint`
  and `--volt_root`.
- Supplying images and a scan together selects the SceneFun3D reference workflow. It needs registered
  RGB-D observations and poses; see [supported inputs](docs/INSTALL.md#inputs).

```bash
python scripts/inference_affordance_mask_vggt_dagger.py --help
```

</details>

## How it works

<p align="center">
  <a href="assets/method.png"><img src="assets/method.png" width="100%" alt="Paper architecture: frozen VGGT-Ω features feed spatial and semantic decoding; optional scan-assisted refinement segments image-guided point-cloud crops."></a>
</p>

1. **Reconstruct and decode.** A frozen VGGT-Ω backbone provides geometry, patch features and
   scene-register features. Spatial and semantic pathways predict per-view affordance masks.
2. **Learn consistent regions.** Surface supervision and cross-view consistency connect predictions
   across observations of the same scene.
3. **Refine on a scan when available.** VGGT-∀† transfers image evidence to candidate 3D crops and
   applies a LoRA-adapted Volt model to recover scan-aligned instances.

The paper's architecture is shown above; click either figure for full resolution. The released
RGB command exports geometry and per-view predictions, while † exports refined instances.

**Categories:** foot push, hook pull, hook turn, key press, pinch pull, plug in, rotate, tip push and unplug.

## Paper results

| Model | Evaluation setting | mAP | AP50 | AP25 |
| --- | --- | ---: | ---: | ---: |
| VGGT-∀ | SceneFun3D RGB-only validation, reconstructed surfaces | 15.58 | 38.79 | 73.86 |
| VGGT-∀† | SceneFun3D official hidden test, native scans | 23.0 | 34.5 | 44.2 |

Values are percentages from the [paper](https://arxiv.org/abs/2611.38954). The rows use different geometry
protocols and splits. The † test result includes the paper's confidence reranking. These are the paper's
evaluation configurations; the full benchmark reproduction code is part of the planned evaluation release.

## Acknowledgements

Our reconstruction backbone and model code are adapted from
[VGGT-Ω](https://github.com/facebookresearch/vggt-omega), and our † refiner builds on
[Volt](https://github.com/YilmazKadir/Volt). We thank both teams for releasing their code and weights.
The minimal Volt/Pointcept subset is included in [Volt](Volt), with its license and source notices.
We also acknowledge [VGGT](https://github.com/facebookresearch/vggt),
[DINOv3](https://github.com/facebookresearch/dinov3), [DPT](https://github.com/isl-org/DPT),
[Pointcept](https://github.com/Pointcept/Pointcept), and the
[SceneFun3D toolkit](https://github.com/SceneFun3D/scenefun3d) for the underlying models,
infrastructure, dataset, and parsing utilities. Additional vendored code, including DRS VPT and its
dependencies, is retained under [vggt_omega/thirdparty](vggt_omega/thirdparty) with its upstream notices.
Please observe the respective upstream code and model licenses.

## Citation

If you use VGGT-∀ in your research, please cite our paper and the upstream models used:

```bibtex
@misc{kwon2026vggtforall,
  title         = {{VGGT-$\forall$}: 3D Scene Affordance Discovery from Images Alone},
  author        = {Patrick Kwon and Chen Chen},
  year          = {2026},
  eprint        = {2611.38954},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.38954}
}

@inproceedings{wang2026vggtomega,
  title     = {{VGGT-$\Omega$}},
  author    = {Wang, Jianyuan and Chen, Minghao and Zhang, Shangzhan and Karaev, Nikita
               and Sch{\"o}nberger, Johannes and Labatut, Patrick and Bojanowski, Piotr
               and Novotny, David and Vedaldi, Andrea and Rupprecht, Christian},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2026}
}

@inproceedings{yilmaz2026volt,
  title     = {Volume Transformer: Revisiting Vanilla Transformers for 3D Scene Understanding},
  author    = {Yilmaz, Kadir and Kruse, Adrian and H{\"o}fer, Tristan
               and de Geus, Daan and Leibe, Bastian},
  booktitle = {European Conference on Computer Vision},
  year      = {2026}
}
```
