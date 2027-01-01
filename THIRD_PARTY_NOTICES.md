# Third-party notices

The [licensing overview](LICENSE.md) distinguishes original project code
from the third-party components and adaptations listed below.

## 3D Gaussian Splatting and Simple-KNN

Selected camera, dataset-loading, graphics utility, loss utility, system
utility, and nearest-neighbor components are derived from or distributed with
the official 3D Gaussian Splatting implementation by Inria and MPII.

The affected components include:

- `classes/cameras.py`
- `scene/colmap_loader.py`
- `scene/dataset_readers.py`
- `utils/camera_utils.py`
- `utils/graphics_utils.py`
- the Inria/GraphDeco portions of `utils/loss_utils.py`
- `utils/system_utils.py`
- `submodules/simple-knn/`

These components are provided for non-commercial research and evaluation under
the terms in [`LICENSES/3D-Gaussian-Splatting-LICENSE.md`](LICENSES/3D-Gaussian-Splatting-LICENSE.md).
Existing copyright and attribution notices in those files must be retained.

Upstream project: <https://github.com/graphdeco-inria/gaussian-splatting>

The COLMAP routines in `scene/colmap_loader.py` also incorporate code from
[read_write_model.py](https://github.com/colmap/colmap/blob/3.8/scripts/python/read_write_model.py)
and [read_write_dense.py](https://github.com/colmap/colmap/blob/3.8/scripts/python/read_write_dense.py).
See the [COLMAP BSD 3-Clause notice](LICENSES/COLMAP-BSD-3-Clause.txt).

## Data preparation, evaluation and viewer utilities

The following components share the [MIT terms and copyright notices](LICENSES/Third-Party-MIT.txt).
These terms cover the respective contributions within each file.

| Upstream project | Files or routines |
|---|---|
| [Fast Dipole Sums](https://github.com/cmu-ci-lab/fast_dipole_sums/tree/main/misc) | Data preparation, mesh processing and evaluation scripts in `misc/` |
| [DTUeval-python](https://github.com/jzhangbs/DTUeval-python) | Chamfer evaluation in `misc/dtu_eval.py` and `misc/bmvs_eval.py` |
| [SparseNeuS](https://github.com/xxlong0/SparseNeuS/blob/main/evaluation/clean_mesh.py) | Mesh processing in `misc/clean_mesh.py`, `misc/clean_mesh_bmvs.py` and `misc/transform_mesh.py` |
| [IDR](https://github.com/lioryariv/idr) and [NeuS](https://github.com/Totoro97/NeuS) | IDR image and camera loading in `scene/dataset_readers.py` and the projection helper in `misc/process_dataset.py` |
| [KPConv](https://github.com/HuguesTHOMAS/KPConv/blob/master/utils/ply.py) | Hugues Thomas's PLY reader and writer in `scripts/ply.py` |
| [Python-OptiX examples](https://github.com/mortacious/python-optix/tree/34cb83d9d69fc4edf73f06ea1bd9704f21bcaf38/examples/sutil) | `camera.py`, `cuda_output_buffer.py`, `gl_display.py`, `properties.py`, `trackball.py` and `vecmath.py` in `gui_utils/` |

## PlenOctree spherical harmonics

The spherical-harmonics implementation in `utils/sh_utils.py` contains code
from the PlenOctree authors, distributed under the BSD 2-Clause license in
[`LICENSES/PlenOctree-BSD-2-Clause.txt`](LICENSES/PlenOctree-BSD-2-Clause.txt).

## pytorch-ssim

Parts of `utils/loss_utils.py` are based on `pytorch-ssim`, authored by Evan Su
and distributed under the MIT license in
[`LICENSES/pytorch-ssim-MIT.txt`](LICENSES/pytorch-ssim-MIT.txt).

Upstream project: <https://github.com/Po-Hsun-Su/pytorch-ssim>

## lpips-pytorch

The vendored `lpipsPyTorch/` package is based on `lpips-pytorch` by Sou Uchida,
distributed under the BSD 2-Clause license in
[`LICENSES/lpips-pytorch-BSD-2-Clause.txt`](LICENSES/lpips-pytorch-BSD-2-Clause.txt).

Upstream project: <https://github.com/S-aiueo32/lpips-pytorch>

## NVIDIA OptiX sample utilities

The repository vendors selected NVIDIA OptiX sample headers and helper code
under the BSD 3-Clause license in
[`LICENSES/NVIDIA-BSD-3-Clause.txt`](LICENSES/NVIDIA-BSD-3-Clause.txt).
The affected files are those carrying an NVIDIA CORPORATION copyright header
in the following locations:

- `optix_extract_implicit/cuda_extract_impl/gaussians_aabb.h`
- `optix_extract_implicit/cuda_extract_impl/helpers.h`
- `optix_extract_implicit/cuda_extract_impl/vec_math.h`
- `optix_raycasting/cuda_gui/{helpers.h,vec_math.h}`
- `optix_raycasting/cuda_gui_first_hit/{helpers.h,vec_math.h}`
- `optix_raycasting/cuda_gui_points/{helpers.h,vec_math.h}`
- `optix_raycasting/cuda_test/{gaussians_aabb.h,helpers.h,vec_math.h}`
- `optix_raycasting/cuda_train/backward/{helpers.h,vec_math.h}`
- `optix_raycasting/cuda_train/forward/{helpers.h,vec_math.h}`

Existing NVIDIA copyright and license notices in those files must be retained.

## Tanks and Temples evaluation toolbox

The official Tanks and Temples training-set evaluation toolbox is vendored in
`third_party/tanks_and_temples_evaluation/`. It is distributed under the MIT
license in [`LICENSES/TanksAndTemples-Evaluation-MIT.txt`](LICENSES/TanksAndTemples-Evaluation-MIT.txt).
The vendored copy comes from the Tanks and Temples toolbox distributed with
PGSR commit `de24f1a38b350387e8d8fe381b2cd70c1ae946e7`; the files retain their
original Tanks and Temples copyright and license headers. `registration.py`
contains a compatibility adaptation for the modern Open3D registration
namespace and convergence-criteria API. `run.py` enables the toolbox's
12.8-million-point uniform surface sampling path when the reconstruction is a
triangle mesh. In `evaluation.py`, the F-score is set to zero when both
precision and recall are zero. The per-scene thresholds are unchanged.

Upstream project: <https://github.com/isl-org/TanksAndTemples>

## Datasets

The datasets are distributed separately under their respective terms.

| Dataset | Reference | Data used in this project |
|---|---|---|
| [BlendedMVS](https://github.com/YoYo000/BlendedMVS) | Yao et al., CVPR 2020 | IDR-style preparation from [Fast Dipole Sums](https://github.com/cmu-ci-lab/fast_dipole_sums). Source data licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). |
| [DTU](https://roboimagedata.compute.dtu.dk/?page_id=36) | Jensen et al., CVPR 2014 | IDR-style preparation from Fast Dipole Sums and official DTU evaluation data. |
| [Tanks and Temples](https://www.tanksandtemples.org/) | Knapitsch et al., ACM TOG 2017 | Six training scenes with COLMAP initialization clouds and evaluation files. See the [dataset terms](https://www.tanksandtemples.org/license/). |
| [NeRF Synthetic](https://www.matthewtancik.com/nerf) | Mildenhall et al., ECCV 2020 | Synthetic scenes and initialization point clouds from the [RayGauss](https://github.com/hugobl1/ray_gauss) archive. |

## Other externally installed dependencies

Python, CUDA, OptiX, and system dependencies installed separately retain their
own licenses. Their inclusion as dependencies does not relicense them under the
root project license.
