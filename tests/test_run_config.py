import tempfile
import unittest
from pathlib import Path

from utils.run_config import RunConfigError, find_run_config, latest_checkpoint_iteration


class RunConfigTests(unittest.TestCase):
    def test_latest_checkpoint_uses_numeric_order(self):
        with tempfile.TemporaryDirectory() as directory:
            models = Path(directory)
            for name in ("chkpnt8000.pth", "chkpnt15000.pth", "chkpnt20000.pth.tmp"):
                (models / name).touch()
            (models / "chkpnt30000.pth").mkdir()
            self.assertEqual(latest_checkpoint_iteration(models), 15000)

    def test_no_valid_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "chkpnt_latest.pth").touch()
            with self.assertRaisesRegex(RunConfigError, "No checkpoint"):
                latest_checkpoint_iteration(directory)

    def test_canonical_config_wins_over_provenance_files(self):
        with tempfile.TemporaryDirectory() as directory:
            config_dir = Path(directory) / "config"
            config_dir.mkdir()
            (config_dir / "command.txt").write_text("command", encoding="utf-8")
            (config_dir / "provenance.json").write_text("{}", encoding="utf-8")
            canonical = config_dir / "config.yml"
            canonical.write_text("scene: {}", encoding="utf-8")

            self.assertEqual(find_run_config(directory), canonical)

    def test_single_legacy_yaml_is_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            config_dir = Path(directory) / "config"
            config_dir.mkdir()
            legacy = config_dir / "legacy.yaml"
            legacy.write_text("scene: {}", encoding="utf-8")

            self.assertEqual(find_run_config(directory), legacy)

    def test_ambiguous_legacy_configs_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            config_dir = Path(directory) / "config"
            config_dir.mkdir()
            (config_dir / "a.yml").write_text("a: 1", encoding="utf-8")
            (config_dir / "b.yaml").write_text("b: 2", encoding="utf-8")

            with self.assertRaisesRegex(RunConfigError, "Multiple legacy"):
                find_run_config(directory)


if __name__ == "__main__":
    unittest.main()
