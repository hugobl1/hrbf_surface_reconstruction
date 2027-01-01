import copy
import json
import platform
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

from utils.config_validation import (
    ConfigValidationError,
    apply_overrides,
    load_config,
    validate_config,
)
from main_train import _prepare_output


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((REPO_ROOT / "configs").glob("*.yml"))


class ConfigValidationTests(unittest.TestCase):
    def setUp(self):
        self.base = load_config(REPO_ROOT / "configs" / "nerf_synthetic.yml")

    def test_all_committed_configs_are_valid_and_autonomous(self):
        for path in CONFIGS:
            with self.subTest(config=path.name):
                config = load_config(path)
                validate_config(config)
                self.assertEqual(set(config.keys()), {"scene", "pointcloud", "training", "save"})

    def test_yaml_typed_overrides(self):
        config = copy.deepcopy(self.base)
        apply_overrides(
            config,
            ["training.n_iters", "scene.eval", "scene.train_resolution_radii", "training.lambda_reg_factor_a"],
            ["12", "false", "[1.0, 2.0]", "0.002"],
        )
        self.assertEqual(config.training.n_iters, 12)
        self.assertIs(config.scene.eval, False)
        self.assertEqual(list(config.scene.train_resolution_radii), [1.0, 2.0])
        self.assertEqual(config.training.lambda_reg_factor_a, 0.002)

    def test_override_count_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ConfigValidationError, "count mismatch"):
            apply_overrides(self.base, ["training.n_iters"], ["10", "20"])

    def test_unknown_override_is_rejected(self):
        with self.assertRaisesRegex(ConfigValidationError, "Unknown configuration key"):
            apply_overrides(self.base, ["training.typo"], ["1"])

    def test_wrong_override_type_is_rejected(self):
        with self.assertRaisesRegex(ConfigValidationError, "expects an integer"):
            apply_overrides(self.base, ["training.n_iters"], ["false"])

    def test_unknown_yaml_key_is_rejected(self):
        config = copy.deepcopy(self.base)
        config.training.typo = 1
        with self.assertRaisesRegex(ConfigValidationError, "training.typo"):
            validate_config(config)

    def test_inactive_checkpoint_path_may_be_null(self):
        config = copy.deepcopy(self.base)
        config.training.checkpoint = 0
        config.training.checkpoint_folder = None
        validate_config(config)

    def test_active_checkpoint_requires_folder(self):
        config = copy.deepcopy(self.base)
        config.training.checkpoint = 100
        config.training.checkpoint_folder = None
        with self.assertRaisesRegex(ConfigValidationError, "checkpoint_folder"):
            validate_config(config)

    def test_restore_checkpoint_requires_folder_even_at_iteration_zero(self):
        config = copy.deepcopy(self.base)
        config.training.checkpoint = 0
        config.training.restore_checkpoint = True
        config.training.checkpoint_folder = None
        with self.assertRaisesRegex(ConfigValidationError, "checkpoint_folder"):
            validate_config(config)

    def test_hrbf_weights_override(self):
        apply_overrides(self.base, ["training.hrbf_l2_weights"], ["[1e-8, 2e-6]"])
        validate_config(self.base)
        self.base.training.lambda_reg_factor_a = 0.1
        with self.assertRaisesRegex(ConfigValidationError, "hrbf_l2_weights"):
            validate_config(self.base)

    def test_invalid_hrbf_weights(self):
        for weights in (1, [1], [1, 2, 3], [True, 1], [1, -1], [1, float("nan")]):
            with self.subTest(weights=weights):
                self.base.training.hrbf_l2_weights = weights
                with self.assertRaisesRegex(ConfigValidationError, "hrbf_l2_weights"):
                    validate_config(self.base)

    def test_geometry_regularization_rejects_supersampling(self):
        config = copy.deepcopy(self.base)
        config.training.geometry_regularization.enabled = True
        config.training.supersampling_x = 2
        with self.assertRaisesRegex(ConfigValidationError, "supersampling_x=1"):
            validate_config(config)

    def test_active_pth_initialization_requires_folder_and_iteration(self):
        config = copy.deepcopy(self.base)
        config.pointcloud.init_method = "pth"
        with self.assertRaisesRegex(ConfigValidationError, "pointcloud.pth.model_folder"):
            validate_config(config)

    def test_dry_run_has_no_output_side_effect(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "main_train.py"),
                    "-config",
                    str(REPO_ROOT / "configs" / "bmvs.yml"),
                    "--save_dir",
                    "must_not_exist",
                    "--dry-run",
                ],
                cwd=directory,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Configuration valid", result.stdout)
            self.assertFalse((Path(directory) / "output").exists())

    def test_cli_mismatched_overrides_fail_without_output(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "main_train.py"),
                    "-config",
                    str(REPO_ROOT / "configs" / "nerf_synthetic.yml"),
                    "--save_dir",
                    "must_not_exist",
                    "--arg_names",
                    "training.n_iters",
                    "--arg_values",
                    "10",
                    "20",
                ],
                cwd=directory,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("count mismatch", result.stderr)
            self.assertFalse((Path(directory) / "output").exists())

    def test_missing_dataset_fails_before_output(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "missing.yml"
            config = copy.deepcopy(self.base)
            config.scene.source_path = str(Path(directory) / "does_not_exist")
            OmegaConf.save(config, config_path)
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "main_train.py"),
                    "-config",
                    str(config_path),
                    "--save_dir",
                    "must_not_exist",
                ],
                cwd=directory,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Dataset source directory not found", result.stderr)
            self.assertFalse((Path(directory) / "output").exists())

    def test_training_requires_an_empty_output_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            source = REPO_ROOT / "configs" / "nerf_synthetic.yml"
            existing = output / "run.log"
            existing.write_text("previous run")
            with self.assertRaisesRegex(ConfigValidationError, "--save_dir"):
                _prepare_output(copy.deepcopy(self.base), output, source, [])
            self.assertEqual(list(output.iterdir()), [existing])
            self.assertEqual(existing.read_text(), "previous run")

    def test_run_provenance_files_are_written(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            config = copy.deepcopy(self.base)
            config.training.seed = 1234
            argv = ["main_train.py", "-config", "configs/nerf_synthetic.yml"]
            _prepare_output(config, output, REPO_ROOT / "configs" / "nerf_synthetic.yml", argv)
            config_dir = output / "config"
            self.assertTrue((config_dir / "config.yml").is_file())
            self.assertEqual((config_dir / "command.txt").read_text().strip(), shlex.join(argv))
            provenance = json.loads((config_dir / "provenance.json").read_text())
            self.assertEqual(provenance["command"], argv)
            self.assertEqual(len(provenance["source_config_sha256"]), 64)
            self.assertEqual(provenance["training_seed"], 1234)
            self.assertEqual(provenance["python_version"], platform.python_version())
            self.assertEqual(provenance["torch_version"], torch.__version__)
            self.assertEqual(provenance["cuda_version"], torch.version.cuda)
            gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else None
            self.assertEqual(provenance["gpu_name"], gpu)

    def test_empty_output_directory_without_git(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            source = REPO_ROOT / "configs" / "nerf_synthetic.yml"
            with patch("main_train.__file__", str(output / "main_train.py")):
                _prepare_output(copy.deepcopy(self.base), output, source, [])
            provenance = json.loads((output / "config/provenance.json").read_text())
            self.assertIsNone(provenance["git_commit"])
            self.assertIsNone(provenance["git_dirty"])


if __name__ == "__main__":
    unittest.main()
