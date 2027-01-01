# Training and evaluation by dataset

[Download and extract the datasets](../README.md#datasets) first. Run the
commands from the repository root with the Conda environment active.
Use a new output directory for each training run. Examples that select a
subset are alternatives to running the full dataset.

All four launchers accept `DATASET_PATH`, `CONFIG`, `N_ITERS` and `PYTHON`.
Use `DRY_RUN=1` to preview commands and validate training configurations.
Select DTU and BlendedMVS scenes with `SCANS` and change their output root
with `OUTPUT_ROOT`. NeRF Synthetic and Tanks and Temples use `SCENES`.
`NUM_VOXELS` sets the grid size except for dense Tanks and Temples runs.

## DTU and BlendedMVS evaluation

The DTU and BlendedMVS runners sort vertices and faces before visibility
testing. They keep the first triangle hit through each foreground pixel,
then discard connected components with fewer than 500 faces. DTU dilates
the masks with an 11 × 11 elliptical kernel. BlendedMVS uses the original masks.
Both runners use `CHAMFER_SEED=0` for the shuffle before downsampling.
Set `RANDOMIZE_CHAMFER=1` for an unseeded shuffle. This setting is independent
of training. Older scores can differ slightly due to mesh ordering and sampling.

## BlendedMVS

The BlendedMVS launcher trains a scene, extracts a 1024³ mesh, and evaluates its
Chamfer distance:

```bash
SCANS="bear cow" ./scripts/datasets/bmvs.sh
```

Evaluate already-trained runs with:

```bash
SCANS="bear cow" ./scripts/evaluation/evaluate_bmvs_runs.sh
```

Both commands extract with `--crop`. For evaluation, the reconstructed mesh
is mapped back to normalized coordinates using `scale_mat_0`. The reference
points are already normalized. Only points and triangles with all vertices
strictly inside `BOUNDING_SPHERE` (default 1.0) are retained. The reported
Chamfer distance uses a scale factor of 300. `BG_OUTSIDE_RADIUS` controls
the optional neural background independently of this evaluation radius.

## DTU

The DTU runner trains, extracts a cropped 512³ mesh, cleans it, and executes
the benchmark evaluation:

```bash
SCANS="24 65 105" ./scripts/datasets/dtu.sh
```

The full default set contains scans 24, 37, 40, 55, 63, 65, 69, 83, 97, 105,
106, 110, 114, 118, and 122. `DATASET_PATH` is
also used by the mesh-cleaning stage. Set `DTU_CLEAN_DATASET_PATH` separately
only if its camera archives and masks live elsewhere. The Chamfer evaluator
expects the official `Points/` and `ObsMask/` benchmark directories under
`dataset/dtu/evaluation/` by default; override that root with
`DTU_EVAL_DATASET_PATH`.

## Tanks and Temples

The prepared archive includes the initialization clouds and evaluation files.
The launcher trains at half resolution for 30,000 iterations. It reads the
extraction bounds from `transforms.json`, processes blocks of 256 cells per
axis and keeps faces hit first by at least one training ray at half resolution.

| Scene | Barn | Caterpillar | Courthouse | Ignatius | Meetingroom | Truck |
|---|---:|---:|---:|---:|---:|---:|
| Images | 410 | 383 | 1106 | 263 | 371 | 251 |
| Grid samples per axis | 2016 | 1728 | 2080 | 1024 | 2048 | 2208 |

```bash
./scripts/datasets/tanks_and_temples.sh
SCENES="Ignatius Truck" ./scripts/datasets/tanks_and_temples.sh
```

### Preparing raw data (optional)

For raw data, use CUDA-enabled COLMAP (tested with 3.12.6) and a checkout
of [PGSR](https://github.com/zju3dv/PGSR). For each scene, place the
one-frame-per-second JPEGs directly in `dataset/tanks_and_temples/tnt/<Scene>/images_raw/`
without nested folders. Check the image count against the first line of
`<Scene>_mapping_reference.txt`.
Place the official training files in the parent scene directory:
`<Scene>_COLMAP_SfM.log`, `<Scene>.ply`, `<Scene>.json`,
`<Scene>_mapping_reference.txt` and `<Scene>_trans.txt`.

Place the dense reconstruction `<Scene>_COLMAP.ply` from the
[official training archive](https://www.tanksandtemples.org/download/) (`trainingdata.zip`) in
the same directory. The generator takes the first 2 million points from a
seeded sample of 5 million. The laser scan `<Scene>.ply` supplies the bounds
and evaluation reference.

```bash
python scripts/prepare_tnt_scene_pgsr.py Ignatius --pgsr /path/to/PGSR
python scripts/generate_tnt_nested_clouds.py Ignatius --phase phase3 --millions 2 5 --seed 20260808
```

The [preparation script](../scripts/prepare_tnt_scene_pgsr.py) keeps the
official camera poses fixed during bundle adjustment, then undistorts the
images and exports `transforms.json`. With COLMAP 3.12.6 it disables both
`refine_rig_from_world` and `refine_sensor_from_rig`.

For the alternative sparse initialization, export the COLMAP points and use
`PROTOCOL=pgsr`. This mode uses `--crop`, a 1024³ grid and no visibility filter.
Only this mode uses the `PLY_NAME` and `NUM_VOXELS` overrides.

```bash
model=dataset/tanks_and_temples/tnt/Ignatius/sparse/0
colmap model_converter --input_path "$model" --output_path "$model/points3D.ply" --output_type PLY
PROTOCOL=pgsr SCENES=Ignatius ./scripts/datasets/tanks_and_temples.sh
```

### Evaluating a filtered mesh

```bash
python scripts/eval_tnt_f1.py \
  --dataset-dir dataset/tanks_and_temples/tnt/Ignatius \
  --traj-path dataset/tanks_and_temples/tnt/Ignatius/Ignatius_COLMAP_SfM.log \
  --ply-path output/tnt_dense_Ignatius/meshes/mesh_50_30000_visible.ply \
  --out-dir output/tnt_dense_Ignatius/tnt_official_evaluation
```

The prepared scenes use the official camera log for both trajectories.
If you estimated camera poses independently, pass the trajectory in the
reconstruction frame via `--traj-path`.

The bundled evaluator uniformly samples 12.8 million points on the mesh
surface, aligns trajectories with RANSAC and refines registration in three ICP passes.
It crops and downsamples the point clouds, applies the scene-specific distance
threshold and writes precision, recall and F-score to `result.csv`.
`CHAMFER_SEED` does not control Open3D sampling or registration.

## NeRF Synthetic

Train and evaluate all eight standard scenes, or select a subset:

```bash
./scripts/datasets/nerf_synthetic.sh
SCENES="hotdog chair" ./scripts/datasets/nerf_synthetic.sh
```

The runner performs photometric evaluation and extracts a 1024³ mesh after
each 30,000-iteration run. Override `PLY_NAME` to select another input cloud.

The default uses only the constant color term. The alternative below enables
directional spherical harmonics at iterations 3,000 and 6,000, then spherical
Gaussians at 9,000. Both configurations write to `output/<scene>/`, so move
existing runs before switching.

```bash
CONFIG=configs/nerf_synthetic_color_features.yml ./scripts/datasets/nerf_synthetic.sh
```
