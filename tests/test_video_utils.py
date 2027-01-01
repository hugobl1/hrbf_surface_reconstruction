import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from utils.video_utils import encode_png_sequence


class VideoUtilsTests(unittest.TestCase):
    def test_ffmpeg_receives_paths_with_spaces_as_single_arguments(self):
        with tempfile.TemporaryDirectory(prefix="frames with spaces ") as temp_dir:
            images_dir = Path(temp_dir) / "input frames"
            images_dir.mkdir()
            (images_dir / "im000000.png").touch()
            output_file = Path(temp_dir) / "output video" / "orbit.mp4"

            with mock.patch("utils.video_utils.shutil.which", return_value="/usr/bin/ffmpeg"), \
                 mock.patch("utils.video_utils.subprocess.run") as run:
                encode_png_sequence(images_dir, output_file)

            command = run.call_args.args[0]
            self.assertIn(str(images_dir / "im%06d.png"), command)
            self.assertEqual(command[-1], str(output_file))
            run.assert_called_once_with(command, check=True)

    def test_missing_ffmpeg_has_an_actionable_error(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            images_dir = Path(temp_dir)
            (images_dir / "im000000.png").touch()
            with mock.patch("utils.video_utils.shutil.which", return_value=None):
                with self.assertRaisesRegex(RuntimeError, "FFmpeg executable not found"):
                    encode_png_sequence(images_dir, images_dir / "video.mp4")

    def test_ffmpeg_failure_is_propagated(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            images_dir = Path(temp_dir)
            (images_dir / "im000000.png").touch()
            with mock.patch("utils.video_utils.shutil.which", return_value="ffmpeg"), \
                 mock.patch(
                     "utils.video_utils.subprocess.run",
                     side_effect=subprocess.CalledProcessError(1, ["ffmpeg"]),
                 ):
                with self.assertRaises(subprocess.CalledProcessError):
                    encode_png_sequence(images_dir, images_dir / "video.mp4")


if __name__ == "__main__":
    unittest.main()
