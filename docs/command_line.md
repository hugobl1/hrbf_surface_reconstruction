# Command-line entry points

Run these commands from the repository root after activating the [reference
environment](installation.md). Each Python script supports `--help` for its complete argument list.

| Command | Purpose |
|---|---|
| `main_train.py` | Train from a complete YAML configuration with optional dotted overrides |
| `main_test.py` | Render test views and compute photometric metrics |
| `main_extract_mesh.py` | Extract a mesh from a checkpoint or PLY initialization |
| `convertpth_to_ply.py` | Export a checkpoint as a primitive PLY |
| `render_camera_path.py` | Render a camera path and encode a video |
| `main_gui.py` | Inspect a checkpoint or exported PLY interactively |

## Train

`main_train.py` consumes one complete YAML configuration. Override existing
dotted keys with matching `--arg_names` and `--arg_values` lists; values use
YAML syntax, including booleans and lists.

```bash
python main_train.py \
  -config configs/nerf_synthetic.yml \
  --save_dir custom_hotdog \
  --arg_names scene.source_path training.n_iters training.skip_final_eval \
  --arg_values ./dataset/nerf_synthetic/hotdog 10000 true
```

Use `--dry-run` to validate and print the resolved configuration without
starting CUDA or creating output. Add `--viewer` for live visualization;
`--viewer_checkpoint_interval` and `--viewer_metrics_interval` control its
update cadence. The configuration schema and override rules are described in
[configuration.md](configuration.md).

### Resume training

To continue the Hotdog run above from iteration 10,000 to 15,000, use a new
output directory. `training.n_iters` sets the total number of iterations.

```bash
python main_train.py \
  -config configs/nerf_synthetic.yml \
  --save_dir custom_hotdog_resumed \
  --arg_names training.checkpoint training.checkpoint_folder training.n_iters training.skip_final_eval \
  --arg_values 10000 output/custom_hotdog/models 15000 true
```

## Test

`main_test.py` renders held-out views and writes images and photometric metrics
below `test_results/iter_<iteration>/`.

```bash
python main_test.py -output output/custom_hotdog -iter 10000
```

Use `-iter -1` to select the latest checkpoint in the run.

## Extract a mesh

```bash
python main_extract_mesh.py \
  -output output/custom_hotdog \
  -iter 10000 \
  -num_voxels 512 \
  --crop
```

Use `-iter -1` for the latest checkpoint. Dense extraction requires a grid
size divisible by 16. The extractor sums all overlapping supports within
the [3r cutoff](configuration.md#field-sampling) at each voxel.

- `--crop` sets bounds to ±1.01 times the configured positive bounding radius.
- `--crop --center` uses a cube of side 3 centered on the median position
  shifted by −3 along Y.
- `--tandt` reads bounds from `transforms.json`.
- `--save_field_ply` exports the sampled field for dense extraction only.

For grids that do not fit in GPU memory, evaluate and polygonize the field in
blocks:

```bash
python main_extract_mesh.py \
  -output output/tnt_dense_Barn \
  -iter 30000 \
  -num_voxels 2016 \
  --block_voxels 256 \
  --tandt
```

`--block_voxels` is the number of marching-cubes cells per block axis and must
be a multiple of 16. Adjacent blocks share one sample layer. Both paths use
the same field evaluator. Smaller blocks reduce peak memory but increase
the number of OptiX launches.

Extract the mesh represented by a PLY initialization before training:

```bash
python main_extract_mesh.py \
  --initial_ply_config configs/nerf_synthetic.yml \
  -output output/hotdog_initial \
  -num_voxels 512
```

The result is saved as `output/hotdog_initial/meshes/mesh_initial.ply`.

## Visualize

Open the checkpoint directly, or export its primitives and open the PLY:

```bash
python main_gui.py -output output/custom_hotdog -iter 10000
python convertpth_to_ply.py -output output/custom_hotdog -iter 10000
python main_gui.py -ply_path output/custom_hotdog/saved_pc/point_cloud_iter10000.ply
```

Use `--live` with `-output` to follow the newest checkpoint during training.
The initial `--render_mode` can be `volume`, `first_hit`, `depth`,
`implicit_slice`, or `support_points`; `--surface_shading` controls first-hit
coloring. `--compare_output` opens a second run for side-by-side comparison.
Both run directories must have the same parent directory.

### Camera paths

Render a NeRFStudio-compatible camera path and encode an MP4 with FFmpeg:

```bash
python render_camera_path.py \
  -output output/custom_hotdog \
  -iter 10000 \
  -camera_path_filename camera_path.json \
  -name_video hotdog_orbit
```

Frames and video are written below `output/custom_hotdog/camera_path/`.

## Custom COLMAP scenes

The COLMAP loader supports `SIMPLE_PINHOLE` and `PINHOLE` cameras. A scene is
expected to contain:

```text
<scene>/
├── images/
└── sparse/
    └── 0/
        ├── cameras.bin
        ├── images.bin
        └── points3D.bin
```

Set the scene directory and a PLY path relative to it. If the PLY is missing,
the loader creates it from the sparse COLMAP points on first use.

```bash
python main_train.py -config configs/tanks_and_temples.yml --save_dir custom_colmap \
  --arg_names scene.source_path pointcloud.ply.ply_name \
  --arg_values ./dataset/my_scene sparse/0/points3D.ply
```

## Outputs

Choose a new run directory. Each run records its [configuration and provenance](configuration.md#run-provenance):

```text
output/<run>/
├── config/
│   ├── config.yml
│   ├── command.txt
│   └── provenance.json
├── models/
│   └── chkpnt<iteration>.pth
├── train_results/
│   ├── metrics/
│   └── screenshots/
└── run.log
```

Evaluation writes `renders/`, `gts/`, and `metrics.txt` under
`test_results/iter_<iteration>/`. Re-evaluating the same checkpoint replaces
its results. Mesh and point-cloud tools add `meshes/` and
`saved_pc/` respectively.
