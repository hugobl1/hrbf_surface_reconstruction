# Configuration

Each [dataset launcher](benchmarks.md) loads one standalone YAML file from
[configs](../configs). Files are never merged implicitly. Use
[overrides](#overrides) to change individual settings for a run.

## HRBF initialization

For PLY input, `pointcloud.ply.init_solver` selects the coefficient initializer.
`local_hrbf` fits neighboring supports by regularized least squares. The legacy
`--hrbf_init` flag selects this mode. NeRF Synthetic defaults to `random`.

To use the independent Gaussian solution from Section 5.1 on DTU scan 24, run

```bash
python main_train.py -config configs/dtu.yml --save_dir dtu24_closed_form \
  --arg_names scene.source_path pointcloud.ply.init_solver pointcloud.ply.closed_form_eta \
  --arg_values ./dataset/dtu/dtu_scan24 closed_form 0.5
```

`closed_form_eta` must be finite and non-negative. The example uses 0.5 as a
starting value. The original per-dataset values are unverified. Switching
solvers leaves the initial radii and training settings unchanged.

## Initial radii

For PLY input, `pointcloud.ply.initial_radius_neighbors` sets K (1, 3, 6, 12
or 24, default 3). The query point itself is excluded. Select
`pointcloud.ply.initial_radius_mode` independently of the coefficient solver.

- `rms` (default) uses the root mean square distance to the K nearest neighbors.
- `kth` uses the distance to the K-th nearest neighbor (paper Section 5.2).

Both modes floor the squared distance at 1e-7 before taking the square root
and applying `initial_radius_scale`. If upgrading an existing environment,
rebuild Simple-KNN before selecting `kth` with
`python -m pip install --no-build-isolation --no-deps --force-reinstall ./submodules/simple-knn`.

## Radiance blending

`pointcloud.radiance_mode` controls how local colors are averaged at each
sample before volume rendering. Both modes normalize the weights to sum to one.

- `coupled` (default) multiplies each Gaussian by `a² + b²/2` using the
  model's HRBF coefficients (supplement, Eqs. 17 and 25).
- `decoupled` uses the Gaussian alone (main paper, Eqs. 10–11). The HRBF
  coefficients still affect the image through density.

To select the paper's blend for a new run, add
`--arg_names pointcloud.radiance_mode --arg_values decoupled` to the training
command. Restoring a checkpoint uses its saved mode. Older checkpoints
default to `coupled`. Use the checkpoint for viewing decoupled runs since
standalone PLY exports do not store this setting.

## Radiance representations

The basis used for each primitive's color is independent of how the renderer
blends colors across primitives. With `configs/bmvs.yml`, set
`training.limit_degree_sh` to select the representation from the supplement
(§3.2, Table 3). The table below gives the final counts per primitive for
the release schedule. The supplement does not specify the original counts.

| Representation | `training.limit_degree_sh` | SH coefficients per channel | SG lobes |
|---|---:|---:|---:|
| Spherical harmonics (SH) | 3 | 16 | 0 |
| Spherical Gaussians (SG) | -1 | 0 | 16 |
| SH + SG (default) | 2 | 9 | 7 |

Training starts from the input point colors. In SG mode, after the first
update the trainer adds the first lobe and keeps the constant SH coefficient
at zero. The renderer retains its fixed RGB offset of 0.5 in all modes.

For example, to train Bear with SG and the paper's decoupled blend, run

```bash
python main_train.py -config configs/bmvs.yml --save_dir bear_sg \
  --arg_names scene.source_path training.limit_degree_sh pointcloud.radiance_mode \
  --arg_values ./dataset/bmvs/bear -1 decoupled
```

For a comparison, change only `-1` and use a separate output directory for
each run. Keep `training.limit_degree_tot=3` and `training.unlock_freq=2000`.

## Training losses

The image loss is `0.8 L1 + 0.2 (1 − SSIM)` (Eq. 17). With
`training.hrbf_l2_weights: null`, the coefficient penalty is
`weight_a × mean(a²) + weight_b × mean(b²)`. Unless overridden by
`lambda_reg_factor_a` and `lambda_reg_factor_b`, the weights are
`lambda_reg_weights` times 0.001 and 0.01, respectively.

For Eq. 18, set `training.hrbf_l2_weights` to `[lambda_alpha, lambda_beta]`.
This replaces the factor penalty with weighted sums of squared HRBF
coefficients. The renderer uses `α = a/(2π)` and `β = R b n/(2π)`, so the
second term also depends on the trainable radius. Both weights must be
finite and non-negative. Leave the two explicit factor weights at `null`.

For example, the following DTU scan 24 run matches the two initial penalty
values of the default configuration, then keeps the weights fixed. These
weights are specific to this experiment. The paper does not report them.

```bash
python main_train.py -config configs/dtu.yml --save_dir dtu24_eq18 \
  --arg_names scene.source_path training.geometry_regularization.enabled training.hrbf_l2_weights \
  --arg_values ./dataset/dtu/dtu_scan24 false '[1.4633275456047405e-11, 1.140981673856034e-05]'
```

The optional ray entropy loss is disabled by default (`training.lambda_entropy_loss: 0.0`).

### Geometric regularization

All supplied configurations enable two geometric losses. Set
`training.geometry_regularization.enabled: false` to disable both without
changing the coefficient penalty or surface growing.

| Dataset | Tangent weight | Tangent scales | Curvature weight | Curvature scales | Start / warmup (iterations) |
|---|---:|---|---:|---|---|
| DTU, BlendedMVS, NeRF Synthetic | 0.10 | 0.75, 1.5 | 0.0025 | 1.5, 3.0 | 500 / 2500 |
| Tanks and Temples | 0.20 | 1.0, 2.0 | 0.0025 | 2.0, 4.0 | 0 / 1000 |

Both weights increase linearly during warmup. The [regularizer](../utils/geometry_regularization.py)
samples verified first zero crossings along camera rays. It saves
`geometry_regularization.json` and `surface_root_diagnostics.json` in the
run's metrics directory.

<details>
<summary>Field and loss equations</summary>

For a local neighborhood of supports with centers $p_i$, radii $r_i$,
directions $n_i$ and factors $a_i,b_i$, the [local field](../utils/geometry_field.py) is

$$
F(x)=\tfrac12+\sum_{i:\|x-p_i\|\le 3r_i}
\frac{e^{-\|x-p_i\|^2/(2r_i^2)}}{2\pi}
\left(a_i+\frac{(x-p_i)^T(b_i n_i)}{r_i}\right).
$$

At a root $x$, the unit normal is $n(x)=\nabla F(x)/\|\nabla F(x)\|$.
For each scale $q$ above, offset $x$ by $\pm qr$ along each of two orthogonal
tangents, where $r$ is the median local radius. Two detached Newton steps
project the offsets back toward the zero set, giving $x_+$ and $x_-$.

- **Tangent normal consistency** penalizes $d=1-n(x)^T n(x_\pm)$ using
  $sd/(s+d)$ with $s=1-\cos(20^\circ)$.
- **Curvature variation** measures the change in one-sided normal derivatives.
  With $\Pi_{T_x}$ denoting tangent-plane projection, it penalizes
  $v=\|\Pi_{T_x}(n(x_+)-2n(x)+n(x_-))\|/q$ using $v^2/(0.10^2+v^2)$.

The [losses](../utils/geometry_loss_branches.py) average these penalties
over the sampled roots, directions and scales before weighting.

</details>

## Background and surface growing

For DTU and BlendedMVS, `scene.white_background` selects white (`true`) or
black (`false`) for rendering and compositing the reference images. The IDR
loader uses the object mask, the image alpha channel, or their product if
both exist. Without either, the RGB image is unchanged. The optional
`training.use_neural_background` trains on unmasked RGB and replaces the
constant background with a learned model saved in the checkpoint.

DTU uses `training.surface_growing.strategy: rendered`. Every 500 iterations
from 500 through 7000, the trainer samples rays with opacity at least 0.5,
projects hit centers onto those rays, and filters candidates by distance
to existing centers. It adds at most 512 primitives per update. These
candidates are estimates of surface locations. To keep the initial count
on DTU, set `training.surface_growing.enabled: false`. BlendedMVS already
keeps the initial count. Both configurations still optimize positions and radii.

## Field sampling

With `training.hard_gaussian_support_3r: true` (default), a primitive of
radius `r` contributes only at samples within `3r` of its center. Disabling
this check retains the sphere intersection test for each ray segment, so
the Gaussian still has a finite search region.

`training.max_prim_slice` limits the number of intersections stored per ray
segment during training and image rendering. The supplied configurations
use 1024. More intersections are discarded. Increasing the limit grows the
GPU hit buffer by four bytes per additional slot per ray.

Mesh extraction reads the support setting from the run configuration.
It sums contributions directly at 16 samples per segment, with no hit limit.
The field equals 0.5 outside all supports. The optional `--save_field_ply`
diagnostic exports samples whose values differ from 0.5.

## Overrides

Pair each existing dotted key with a YAML value. Add `--dry-run` to validate
and print the resolved configuration without CUDA, data or output files.
For [dataset launchers](benchmarks.md), use `DRY_RUN=1`.

```bash
python main_train.py \
  -config configs/nerf_synthetic.yml \
  --arg_names scene.source_path training.n_iters \
  --arg_values ./dataset/nerf_synthetic/hotdog 30000 \
  --dry-run
```

Unknown keys, invalid types and scalar values supplied where a list is expected
are rejected before any run directory is created.

## Conditional fields

Leave inactive paths at `null`. The validator checks these fields for each
`pointcloud.init_method`:

| Method | Required fields under `pointcloud` |
|---|---|
| `ply` | `ply.ply_name` |
| `pth` | `pth.model_folder` and a non-negative `pth.iter` |
| `rg_ply` | `rg_ply.path` |

Set `training.checkpoint_folder` when `training.checkpoint` is positive or
`training.restore_checkpoint` is true. Training checks that `scene.source_path`
exists before creating the run directory.

## Run provenance

Each real run stores the following files under `output/<run>/config/`:

- `config.yml`: fully resolved configuration, including CLI overrides;
- `command.txt`: shell-escaped command line;
- `provenance.json`: source configuration path and SHA-256, command arguments,
  Git commit and working tree status, Python, PyTorch and CUDA versions,
  GPU name and training seed. Unavailable Git information is stored as `null`.

All `save.*` paths must be relative to the run directory. Absolute paths and
parent traversal (`..`) are rejected.

## From paper to code

| Reference | Operation | Implementation |
|---|---|---|
| §5.2 | Initial radii | [point_cloud.py](../classes/point_cloud.py) calls `distCUDAK` with `kth=True` for the paper's rule. |
| §5.1, Eqs. 14–15 and supplement Eq. 9 | Gaussian initialization | [hrbf_init.py](../utils/hrbf_init.py) computes `closed_form_factors` from the radii. |
| Eqs. 10–11 and supplement Eqs. 17, 25 | Radiance weights | [radiance.h](../optix_raycasting/radiance.h) defines `radianceFactor` for both blends. |
| Eqs. 16–17 | Training loss | [train.py](../scripts/train.py) combines L1 and SSIM in `train_loss` and adds regularization. |
| Eq. 18 | Coefficient penalties | [geometry_regularization.py](../utils/geometry_regularization.py) computes the two sums in `hrbf_l2_terms`. |
| Eq. 19 | Gaussian cutoff | [gaussians_aabb.cu](../optix_raycasting/cuda_train/forward/gaussians_aabb.cu) uses `gaussianWeight` with distance ≤ `3r` (strict < in the paper). |

## Differences from the paper

DTU, BlendedMVS and Tanks and Temples use the following defaults. The code
first sets the radii, then uses them to initialize the HRBF coefficients.

| Setting under `pointcloud.ply` | Release default | Method described in the paper |
|---|---|---|
| `initial_radius_mode` | `rms` – root mean square distance to the three nearest neighbors | `kth` – distance to the K-th nearest neighbor (§5.2) |
| `init_solver` | `local_hrbf` – regularized fit over neighboring supports | `closed_form` – independent solution per center (§5.1, Eqs. 14–15) |

Both settings can be changed independently. The paper does not specify the
values of K and η used for the reported results. The release defaults are
`initial_radius_neighbors=3` and `closed_form_eta=0.5` (for `closed_form` only).
See [initialization options](#hrbf-initialization).

For radiance, the release uses the **coupled** blend from the supplement
(Eqs. 17 and 25). Set `pointcloud.radiance_mode` to `decoupled` to use the
Gaussian weights from the main paper (§4.3, Eqs. 10–11). This choice is
independent of initialization. See [radiance blending](#radiance-blending).

The renderer uses the Objects as Volumes density formulation, a Gaussian
kernel and a fixed field offset of `p0 = 0.5` (§7.3). The release does not
include the NeuS density, Wendland C² kernel or offset sweep. See
[radiance representations](#radiance-representations)
for the SH, SG and hybrid experiments.

For DTU and BlendedMVS, training penalizes the mean squared factors `a` and
`b` and adds tangent normal consistency and curvature variation. To use the
loss in Eqs. 16–18, disable `training.geometry_regularization.enabled` and
provide `training.hrbf_l2_weights`. The paper leaves these two weights
unspecified. See [training losses](#training-losses).

Both datasets use a white background by default. For IDR inputs, the loader
applies the available masks using the same color as the renderer. The DTU
configuration also enables experimental surface growing. BlendedMVS keeps
the initial number of primitives. The paper does not specify the background
color or a growing schedule. See [background and surface growing](#background-and-surface-growing).
