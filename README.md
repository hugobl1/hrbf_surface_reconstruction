# Hermite Radial Basis Function for Surface Reconstruction via Differentiable Rendering

**CVPR 2026** · Hugo Blanc · Jean-Emmanuel Deschaud · Alexis Paljic<br>
Centre for Robotics, Mines Paris–PSL, PSL University, Paris, France

[Project Page](https://hugobl1.github.io/hrbf_surface_reconstruction/) · [Paper (PDF)](https://openaccess.thecvf.com/content/CVPR2026/papers/Blanc_Hermite_Radial_Basis_Function_for_Surface_Reconstruction_via_Differentiable_Rendering_CVPR_2026_paper.pdf) · [DOI](https://doi.org/10.1109/CVPR54509.2026.01436) · [Pretrained models](https://github.com/hugobl1/hrbf_surface_reconstruction/releases/tag/models-v1.0) · [Interactive demo](#interactive-demo) · [Installation](#installation)

**DiffHRBF** reconstructs a surface and its view-dependent appearance from images with
known camera poses. Differentiable rendering lets us optimize a Hermite radial
basis function (HRBF) field directly from the images. The zero level set of
this field defines the surface.

![Reference images, HRBF renderings and untextured meshes of Bear, Monster and Gundam](docs/images/reconstruction-comparison.png)

*BlendedMVS · Bear, Monster and Gundam, from top to bottom. Each row compares
a training image, the HRBF rendering and the reconstructed mesh from the same
viewpoint after 15,000 training iterations.*

## Results

Mean Chamfer distance on DTU and BlendedMVS (lower is better).

| Dataset | Scenes | Resolution | Paper | Released code |
|---|---:|---:|---:|---:|
| DTU | 15 | 512³ | 0.54 | 0.550 |
| BlendedMVS | 18 | 1024³ | 0.52 | 0.512 |

DTU and BlendedMVS scenes were trained for 15,000 iterations.
See [Differences from the paper](#differences-from-the-paper) for implementation details.

On six [Tanks and Temples](#tanks-and-temples) training scenes, our method
achieves a mean F-score of **0.507** after 30,000 iterations.

## Installation

The reference setup uses Ubuntu 22.04 LTS (x86-64), Python 3.10, PyTorch 2.5.0,
CUDA Toolkit 12.4.1 and NVIDIA OptiX SDK 7.6. For full-resolution training,
we recommend an NVIDIA GPU with 24 GB of VRAM. Allow about 16 GB of disk
space for the environment. We also tested installation on Ubuntu 26.04 with
an RTX 4090. Windows is not a validated platform.

Install Conda or Mamba and download NVIDIA OptiX SDK 7.6. To extract the
archives, install `tar` with `zstd` support, `zstd` and `unzip`.
From the repository root:

```bash
export OPTIX_PATH=/absolute/path/NVIDIA-OptiX-SDK-7.6.0-linux64-x86_64
bash scripts/setup_env.sh
conda activate hermite_reconstruction
python scripts/check_env.py
```

The setup builds Simple-KNN, Python-OptiX, and tiny-cuda-nn for the first
visible GPU. See the [installation guide](docs/installation.md) for compute
capability overrides, an import-only check, and troubleshooting.

Check the configuration without a dataset or GPU, then run the test suite:

```bash
python main_train.py -config configs/dtu.yml --dry-run
python -m pytest -q tests
```

The full suite requires CUDA and OptiX. See [quick checks](docs/installation.md#quick-checks)
for CPU-only testing and a one-iteration GPU example.

## Interactive demo

Explore three BlendedMVS scenes trained for 15,000 iterations each. Each PLY
contains the learned geometry and appearance. No training images or separate
checkpoint are required.

![HRBF renders of Bear, Monster and Gundam, from left to right](docs/images/interactive-demo.png)

The viewer requires an NVIDIA GPU and a graphical session with CUDA–OpenGL
interoperability.

| Scene | Download | Extracted model |
|---|---|---|
| Bear | [`hermite_bear_ply.tar.zst`](https://github.com/hugobl1/hrbf_surface_reconstruction/releases/download/models-v1.0/hermite_bear_ply.tar.zst) | `demo/bear.ply` |
| Monster | [`hermite_monster_ply.tar.zst`](https://github.com/hugobl1/hrbf_surface_reconstruction/releases/download/models-v1.0/hermite_monster_ply.tar.zst) | `demo/monster.ply` |
| Gundam | [`hermite_gundam_ply.tar.zst`](https://github.com/hugobl1/hrbf_surface_reconstruction/releases/download/models-v1.0/hermite_gundam_ply.tar.zst) | `demo/gundam.ply` |

Place the archive in the repository root. To open Monster, run:

```bash
tar --zstd -xf hermite_monster_ply.tar.zst
python main_gui.py -ply_path demo/monster.ply
```

In the default trackball mode, drag with the left mouse button to orbit,
drag with the right button to look around, and scroll to zoom.
To inspect surface normals, append `--render_mode first_hit --surface_shading normals`
to the viewer command. Other modes include `depth`, `implicit_slice` and
`support_points`.

## Datasets

The prepared archives include the data needed for training and evaluation.

| Dataset | Download | Configuration | Launcher | Expected scene root |
|---|---|---|---|---|
| BlendedMVS | [prepared BMVS archive](https://drive.google.com/file/d/1JhnPgWt9lwt0N2u7iqJEDhqkUEqOqYJv/view?usp=sharing) | `configs/bmvs.yml` | `scripts/datasets/bmvs.sh` | `dataset/bmvs/<scene>/` |
| DTU | [prepared DTU archive](https://drive.google.com/file/d/1eYFhkuYNhX2_Mu5nFL0TxISKQSvqUU7Y/view?usp=sharing) | `configs/dtu.yml` | `scripts/datasets/dtu.sh` | `dataset/dtu/dtu_scan<id>/` |
| Tanks and Temples | [prepared TNT archive](https://drive.google.com/file/d/1RVHDqEyYZ98NqeUTGlhi4H8T1VqdMtRJ/view?usp=drivesdk) | `configs/tanks_and_temples.yml` | `scripts/datasets/tanks_and_temples.sh` | `dataset/tanks_and_temples/tnt/<Scene>/` |
| NeRF Synthetic | [NeRF Synthetic dataset archive](https://drive.google.com/file/d/1a3l9OL2lRA3z490QFNoDdZuUxTWrbdtD/view) | `configs/nerf_synthetic.yml` | `scripts/datasets/nerf_synthetic.sh` | `dataset/nerf_synthetic/<scene>/` |

From the repository root, extract the archives you downloaded:

```bash
tar --zstd -xf hermite_dtu_v1.tar.zst dataset/dtu/
tar --zstd -xf hermite_bmvs_v1.tar.zst dataset/bmvs/
tar --zstd -xf hermite_tnt_v1.tar.zst dataset/tanks_and_temples/
unzip -q nerf_synthetic.zip -d dataset/
```

Each scene needs posed images and an initialization point cloud. The provided
configurations expect:

- `points.ply` at the root of each processed DTU or BlendedMVS scene;
- `fused_light.ply` at the root of each NeRF Synthetic scene;
- `<Scene>_COLMAP_phase3_2m_full.ply` at the root of each Tanks and Temples scene.

The DTU and BlendedMVS archives use the IDR-style preparation from Fast
Dipole Sums.

SHA-256 digests for the archives:

```text
c40740f61476da8c44b044711b29a10980ac54d0ba09c721070e15014048a2f7  hermite_bmvs_v1.tar.zst
c830190f8494747c0153ca535d13bd8f555dc8990c547149409ce149cdfd2f26  hermite_dtu_v1.tar.zst
907021bad91654f301e095be1992b42deb8f2e0dd23ecbabf923cb482d68c562  hermite_tnt_v1.tar.zst
2f31fbfb7e555bc1f485015d1adc616fecf3d3e87645198d47fe621c5d14dde5  nerf_synthetic.zip
```

The datasets are distributed separately. See [dataset credits](THIRD_PARTY_NOTICES.md#datasets)
for sources and references. Follow the source projects' terms
and citation instructions, including the [BlendedMVS license](https://github.com/YoYo000/BlendedMVS#license)
and [Tanks and Temples terms](https://www.tanksandtemples.org/license/).

## Training and evaluation

Run the commands below from the repository root with the Conda environment
active. Choose one launcher for your dataset. Each trains the selected scenes,
extracts meshes and evaluates the results.

```bash
SCANS="bear cow" ./scripts/datasets/bmvs.sh
SCANS="24 65 105" ./scripts/datasets/dtu.sh
SCENES="Ignatius Truck" ./scripts/datasets/tanks_and_temples.sh
SCENES="hotdog chair" ./scripts/datasets/nerf_synthetic.sh
```

DTU and BlendedMVS use Chamfer distance. The Tanks and Temples launcher uses
the official F-score evaluator. NeRF Synthetic uses image metrics. See the
[dataset guide](docs/benchmarks.md) for evaluation protocols, launcher options
and commands for existing checkpoints.

### Tanks and Temples

Run all six scenes after extracting the archive.

```bash
./scripts/datasets/tanks_and_temples.sh
```

We initialize each scene with 2 million COLMAP points and train for 30,000
iterations at half resolution. We extract meshes within bounds derived from
the aligned ground-truth scan and evaluate only faces visible from the training
cameras using the [official F-score protocol](docs/benchmarks.md#tanks-and-temples)
(higher is better).

| Barn | Caterpillar | Courthouse | Ignatius | Meetingroom | Truck | Mean |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5424 | 0.4720 | 0.2025 | 0.8867 | 0.2583 | 0.6785 | **0.5067** |

### Train and evaluate one scene

Alternatively, run the training and evaluation scripts directly. This example
uses Hotdog from NeRF Synthetic.

```bash
python main_train.py \
  -config configs/nerf_synthetic.yml \
  --save_dir hotdog \
  --arg_names scene.source_path \
  --arg_values ./dataset/nerf_synthetic/hotdog

python main_test.py -output output/hotdog -iter 30000
```

`--save_dir` is relative to `output/` and must be new or empty, even when
resuming from a checkpoint. Omit it to use a timestamped directory.
Dotted overrides must name existing configuration fields. Invalid names and
values are rejected before a run is created. Add `--dry-run` to inspect the
fully resolved configuration.

Each run saves its configuration, command and provenance in `config/` and
checkpoints in `models/`. Evaluation writes images and metrics to
`test_results/iter_<iteration>/`. Re-evaluating the same checkpoint replaces
its results. See the [output layout](docs/command_line.md#outputs) and
[configuration guide](docs/configuration.md).

The first LPIPS evaluation requires internet access to download the VGG16
and LPIPS weights (about 528 MiB in total).

For a [custom COLMAP scene](docs/command_line.md#custom-colmap-scenes), use
a `PINHOLE` or `SIMPLE_PINHOLE` camera and set `scene.source_path` to the scene
directory containing `images/` and `sparse/0/`.

## Mesh and point-cloud extraction

Extract a mesh from a checkpoint:

```bash
python main_extract_mesh.py \
  -output output/hotdog \
  -iter 30000 \
  -num_voxels 512
```

Use `-iter -1` for the latest checkpoint and `--crop` for DTU-style bounds.
See [mesh extraction](docs/command_line.md#extract-a-mesh) for large grids
and extraction from an initial PLY.

Export the optimized primitives from a checkpoint to PLY:

```bash
python convertpth_to_ply.py -output output/hotdog -iter 30000
```

The point cloud is written to
`output/hotdog/saved_pc/point_cloud_iter30000.ply`.

## Visualization

Open a checkpoint or exported PLY in the interactive viewer:

```bash
python main_gui.py -output output/hotdog -iter 30000
python main_gui.py -ply_path output/hotdog/saved_pc/point_cloud_iter30000.ply
```

See the [viewer guide](docs/command_line.md#visualize) for live training,
side-by-side comparisons and [camera paths](docs/command_line.md#camera-paths).

## Differences from the paper

DTU, BlendedMVS and Tanks and Temples use the following defaults. The code
first sets the radii, then uses them to initialize the HRBF coefficients.

| Setting under `pointcloud.ply` | Release default | Method described in the paper |
|---|---|---|
| `initial_radius_mode` | `rms` – root mean square distance to the three nearest neighbors | `kth` – distance to the K-th nearest neighbor (§5.2) |
| `init_solver` | `local_hrbf` – regularized fit over neighboring supports | `closed_form` – independent solution per center (§5.1, Eqs. 14–15) |

For radiance, the default `coupled` blend follows the supplement. Set
`pointcloud.radiance_mode` to `decoupled` for the main paper's formulation.

DTU and BlendedMVS use a white background and additional geometric
regularization. Surface growing is enabled for DTU only. See the
[method and configuration details](docs/configuration.md#differences-from-the-paper)
for the loss terms, supported variants and settings needed to follow the paper.

## Citation

If you use this code in your research, please cite our [CVPR 2026 paper](https://doi.org/10.1109/CVPR54509.2026.01436).

```bibtex
@inproceedings{Blanc_2026,
  author    = {Blanc, Hugo and Deschaud, Jean-Emmanuel and Paljic, Alexis},
  title     = {Hermite Radial Basis Function for Surface Reconstruction via
               Differentiable Rendering},
  booktitle = {2026 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  publisher = {IEEE},
  year      = {2026},
  month     = jun,
  pages     = {15313--15323},
  doi       = {10.1109/CVPR54509.2026.01436}
}
```

## License and third-party software

This repository contains code under multiple licenses. Original project code
is distributed under the BSD 3-Clause License. Selected derived components,
including parts originating from 3D Gaussian Splatting, remain restricted to
non-commercial research and evaluation by their upstream terms.

Read [LICENSE.md](LICENSE.md), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md),
and the texts under [`LICENSES/`](LICENSES/) before redistribution or
commercial use. Dataset licenses apply separately.
