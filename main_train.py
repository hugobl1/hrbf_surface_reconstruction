import argparse
import json
import platform
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from omegaconf import OmegaConf

from utils.config_validation import (
  ConfigValidationError,
  apply_overrides,
  config_sha256,
  load_config,
  resolved_yaml,
  validate_config,
)
from utils.logging_utils import configure_run_logging


def build_parser():
  parser = argparse.ArgumentParser(description="Train a Hermite RBF reconstruction.")
  parser.add_argument("-config", type=str, default="configs/nerf_synthetic.yml", help="Path to a complete dataset configuration.")
  parser.add_argument("--arg_names", type=str, nargs='+', help="Dotted configuration keys to override.")
  parser.add_argument("--arg_values", type=str, nargs='+', help="YAML values corresponding to --arg_names.")
  parser.add_argument("--save_dir", type=str, default=None, help="Run directory name below output/.")
  parser.add_argument("--dry-run", action="store_true", help="Resolve and validate the configuration without GPU imports or filesystem output.")
  parser.add_argument("--viewer", action="store_true", help="Launch a live viewer that follows training checkpoints.")
  parser.add_argument("--viewer_refresh", type=float, default=2.0, help="Seconds between live viewer checkpoint scans.")
  parser.add_argument("--viewer_checkpoint_interval", type=int, default=500, help="Checkpoint interval used by the live viewer.")
  parser.add_argument("--viewer_metrics_interval", type=int, default=50, help="Metrics interval used by the live viewer.")
  parser.add_argument("--viewer_render_mode", choices=["volume", "first_hit", "implicit_slice", "support_points"], default="first_hit", help="Initial viewer render mode.")
  parser.add_argument("--viewer_surface_shading", choices=["color", "neutral", "normals"], default="neutral", help="Initial first-hit shading mode.")
  parser.add_argument("--viewer_support_max_count", type=int, default=10000, help="Maximum model supports displayed by the live viewer.")
  parser.add_argument("--viewer_support_radius_scale", type=float, default=3.0, help="Displayed support-sphere radius multiplier.")
  parser.add_argument("--viewer_support_color_by_radius", action="store_true", help="Color displayed supports from blue to red by learned radius.")
  parser.add_argument("--neural_background", action="store_true", help="Train and save a small neural background.")
  parser.add_argument("--neural_background_type", choices=["texture", "outside_tcnn"], default="outside_tcnn", help="Neural background parameterization.")
  parser.add_argument("--neural_background_lr", type=float, default=3e-3, help="Learning rate for --neural_background.")
  parser.add_argument("--neural_background_resolution", type=int, default=64, help="Latitude-longitude texture height.")
  parser.add_argument("--neural_background_n_samples", type=int, default=8, help="Samples per ray for outside_tcnn.")
  parser.add_argument("--neural_background_outside_radius", type=float, default=1.0, help="Scene radius where outside_tcnn starts.")
  parser.add_argument("--neural_background_outside_depth", type=float, default=4.0, help="Depth interval sampled by outside_tcnn.")
  parser.add_argument("--lambda_entropy_loss", type=float, default=None, help="Weight for the free-flight entropy loss.")
  parser.add_argument("--lambda_support_direction_consistency", type=float, default=None, help="Weight for local Hermite support-direction consistency.")
  parser.add_argument("--lambda_reg_factor_a", type=float, default=None, help="Direct L2 regularization weight for factor_a.")
  parser.add_argument("--lambda_reg_factor_b", type=float, default=None, help="Direct L2 regularization weight for factor_b.")
  parser.add_argument("--hrbf_init", action="store_true", help="Initialize factors by solving local regularized Hermite constraints.")
  parser.add_argument("--hrbf_init_k_neighbors", type=int, default=None, help="k-NN stencil size for --hrbf_init.")
  parser.add_argument("--hrbf_init_regularization", type=float, default=None, help="Ridge regularization for --hrbf_init.")
  parser.add_argument("--hrbf_init_value_weight", type=float, default=None, help="Weight for F(point)=0 constraints.")
  parser.add_argument("--hrbf_init_normal_weight", type=float, default=None, help="Weight for grad F(point)=normal constraints.")
  parser.add_argument("--hrbf_init_max_iter", type=int, default=None, help="LSQR iteration limit for --hrbf_init.")
  return parser


def apply_cli_options(config, args):
  apply_overrides(config, args.arg_names, args.arg_values)
  if args.viewer:
    config.training.live_viewer_save_interval = args.viewer_checkpoint_interval
    config.training.live_viewer_keep_checkpoints = 2
    config.training.live_metrics_interval = args.viewer_metrics_interval
  if args.neural_background:
    config.training.use_neural_background = True
    config.training.neural_background_type = args.neural_background_type
    config.training.neural_background_lr = args.neural_background_lr
    config.training.neural_background_resolution = args.neural_background_resolution
    config.training.neural_background_n_samples = args.neural_background_n_samples
    config.training.neural_background_outside_radius = args.neural_background_outside_radius
    config.training.neural_background_outside_depth = args.neural_background_outside_depth
  if args.lambda_entropy_loss is not None:
    config.training.lambda_entropy_loss = args.lambda_entropy_loss
  if args.lambda_support_direction_consistency is not None:
    config.training.lambda_support_direction_consistency = args.lambda_support_direction_consistency
  if args.lambda_reg_factor_a is not None:
    config.training.lambda_reg_factor_a = args.lambda_reg_factor_a
  if args.lambda_reg_factor_b is not None:
    config.training.lambda_reg_factor_b = args.lambda_reg_factor_b
  if args.hrbf_init:
    config.pointcloud.ply.init_solver = "local_hrbf"
  if args.hrbf_init or any(value is not None for value in [
    args.hrbf_init_k_neighbors,
    args.hrbf_init_regularization,
    args.hrbf_init_value_weight,
    args.hrbf_init_normal_weight,
    args.hrbf_init_max_iter,
  ]):
    if "hrbf_init" not in config.pointcloud.ply:
      config.pointcloud.ply.hrbf_init = {
        "k_neighbors": 24,
        "regularization": 0.0001,
        "value_weight": 1.0,
        "normal_weight": 1.0,
        "max_iter": 200,
        "atol": 0.000001,
        "btol": 0.000001,
        "factor_b_nonnegative": True,
      }
  if args.hrbf_init_k_neighbors is not None:
    config.pointcloud.ply.hrbf_init.k_neighbors = args.hrbf_init_k_neighbors
  if args.hrbf_init_regularization is not None:
    config.pointcloud.ply.hrbf_init.regularization = args.hrbf_init_regularization
  if args.hrbf_init_value_weight is not None:
    config.pointcloud.ply.hrbf_init.value_weight = args.hrbf_init_value_weight
  if args.hrbf_init_normal_weight is not None:
    config.pointcloud.ply.hrbf_init.normal_weight = args.hrbf_init_normal_weight
  if args.hrbf_init_max_iter is not None:
    config.pointcloud.ply.hrbf_init.max_iter = args.hrbf_init_max_iter


def _safe_output_path(save_dir):
  name = save_dir or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  candidate = Path(name)
  if candidate.is_absolute() or not name or any(part in {"", ".", ".."} for part in candidate.parts):
    raise ConfigValidationError("--save_dir must be a relative path below output/ without '..'")
  return Path("output") / candidate


def _git_state():
  root = Path(__file__).resolve().parent
  if not (root / ".git").exists():
    return None, None
  try:
    commit = subprocess.check_output(
      ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True
    ).strip()
    status = subprocess.check_output(
      ["git", "status", "--porcelain"], cwd=root, stderr=subprocess.DEVNULL
    )
    return commit, bool(status)
  except (OSError, subprocess.CalledProcessError):
    return None, None


def _prepare_output(config, output_dir, config_path, argv):
  import torch

  config_dir = output_dir / "config"
  try:
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
      raise FileExistsError
    # Claim the run before opening any files, even if two jobs start together.
    config_dir.mkdir()
  except FileExistsError:
    raise ConfigValidationError(
      f"Output path '{output_dir}' is already in use. Choose a different --save_dir."
    ) from None

  commit, dirty = _git_state()
  configure_run_logging(str(output_dir))

  for key in ("models", "screenshots", "metrics"):
    relative = Path(str(config.save[key]))
    if relative.is_absolute() or ".." in relative.parts:
      raise ConfigValidationError(f"save.{key} must be relative to the run directory")
    config.save[key] = str(output_dir / relative)
  Path(config.save.models).mkdir(parents=True, exist_ok=True)
  (Path(config.save.screenshots) / "train").mkdir(parents=True, exist_ok=True)
  (Path(config.save.screenshots) / "test").mkdir(parents=True, exist_ok=True)
  Path(config.save.metrics).mkdir(parents=True, exist_ok=True)

  OmegaConf.save(config, config_dir / "config.yml")
  (config_dir / "command.txt").write_text(shlex.join(argv) + "\n", encoding="utf-8")
  provenance = {
    "source_config": str(Path(config_path).resolve()),
    "source_config_sha256": config_sha256(config_path),
    "command": argv,
    "git_commit": commit,
    "git_dirty": dirty,
    "python_version": platform.python_version(),
    "torch_version": torch.__version__,
    "cuda_version": torch.version.cuda,
    "gpu_name": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    "training_seed": config.training.get("seed"),
  }
  (config_dir / "provenance.json").write_text(
    json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
  )


def main(argv=None):
  argv = list(sys.argv if argv is None else argv)
  args = build_parser().parse_args(argv[1:])
  try:
    config = load_config(args.config)
    apply_cli_options(config, args)
    validate_config(config, require_source=not args.dry_run)
    if args.dry_run:
      print(f"Configuration valid: {args.config}")
      print(resolved_yaml(config), end="")
      return 0

    output_dir = _safe_output_path(args.save_dir)
    _prepare_output(config, output_dir, args.config, argv)
  except ConfigValidationError as exc:
    build_parser().error(str(exc))

  if args.viewer:
    viewer_cmd = [
      sys.executable, "main_gui.py", "-output", str(output_dir), "--live",
      "--wait_for_checkpoint", "--live_refresh", str(args.viewer_refresh),
      "--render_mode", args.viewer_render_mode,
      "--surface_shading", args.viewer_surface_shading,
      "--support_max_count", str(args.viewer_support_max_count),
      "--support_radius_scale", str(args.viewer_support_radius_scale),
    ]
    if args.viewer_support_color_by_radius:
      viewer_cmd.append("--support_color_by_radius")
    subprocess.Popen(viewer_cmd, start_new_session=True)

  # Importing the trainer initializes CUDA/OptiX; keep dry-run CPU-only.
  from scripts.train import train

  psnr_test, opt_scene = train(config, quiet=True)
  print("PSNR : ", psnr_test)
  opt_scene.pointcloud.save_model(config.training.n_iters, config.save.models)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
