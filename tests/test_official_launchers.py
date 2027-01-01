import os
import subprocess
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


class OfficialLauncherTests(unittest.TestCase):
    def _dry_run(self, script, **environment):
        env = os.environ.copy()
        env.update(
            {
                "PYTHON": sys.executable,
                "DRY_RUN": "1",
                **environment,
            }
        )
        result = subprocess.run(
            ["bash", script],
            cwd=REPO_ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        if script.startswith("scripts/datasets/"):
            self.assertIn("VALIDATED:", result.stdout)
        return result.stdout

    def test_bmvs(self):
        output = self._dry_run("scripts/datasets/bmvs.sh", SCANS="cow", BG_OUTSIDE_RADIUS="1.5")
        self.assertIn("configs/bmvs.yml", output)
        replay = self._dry_run("scripts/evaluation/evaluate_bmvs_runs.sh", SCANS="cow")
        for commands in (output, replay):
            self.assertIn("-num_voxels 1024 --crop", commands)
            self.assertIn("--bounding_sphere 1.0 --seed 0", commands)

    def test_dtu(self):
        output = self._dry_run("scripts/datasets/dtu.sh", SCANS="24")
        self.assertIn("configs/dtu.yml", output)
        self.assertIn("--seed 0", output)

    def test_dtu_custom_eval_paths_are_forwarded(self):
        output = self._dry_run(
            "scripts/datasets/dtu.sh",
            SCANS="24",
            PYTHON="/bin/true",
            DATASET_PATH="/tmp/dtu scenes",
            DTU_EVAL_DATASET_PATH="/tmp/dtu evaluation",
            CHAMFER_SEED="42",
        )
        self.assertIn("/tmp/dtu\\ scenes", output)
        self.assertIn("/tmp/dtu\\ evaluation", output)
        self.assertIn("--seed 42", output)

    def test_nerf_synthetic(self):
        output = self._dry_run("scripts/datasets/nerf_synthetic.sh", SCENES="hotdog")
        self.assertIn("configs/nerf_synthetic.yml", output)
        self.assertIn("main_extract_mesh.py", output)

    def test_tanks_and_temples(self):
        output = self._dry_run("scripts/datasets/tanks_and_temples.sh", SCENES="Ignatius")
        self.assertIn("configs/tanks_and_temples.yml", output)
        self.assertIn("main_extract_mesh.py", output)
        self.assertIn("scripts/eval_tnt_f1.py", output)
        self.assertIn("dataset/tanks_and_temples/tnt/Ignatius", output)


if __name__ == "__main__":
    unittest.main()
