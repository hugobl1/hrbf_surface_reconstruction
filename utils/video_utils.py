"""Portable helpers for encoding rendered image sequences."""

from pathlib import Path
import shutil
import subprocess


def encode_png_sequence(images_dir, output_file, *, framerate=30, ffmpeg="ffmpeg"):
    """Encode ``im%06d.png`` frames without invoking a shell."""
    images_dir = Path(images_dir)
    output_file = Path(output_file)

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {images_dir}")
    if not any(images_dir.glob("im*.png")):
        raise FileNotFoundError(f"No im*.png frames found in: {images_dir}")

    executable = shutil.which(ffmpeg)
    if executable is None:
        raise RuntimeError(
            f"FFmpeg executable not found: {ffmpeg!r}. Install FFmpeg or pass "
            "a valid executable name/path."
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    command = [
        executable,
        "-y",
        "-framerate",
        str(framerate),
        "-i",
        str(images_dir / "im%06d.png"),
        "-c:v",
        "libx264",
        "-q:v",
        "1",
        "-pix_fmt",
        "yuv420p",
        str(output_file),
    ]
    subprocess.run(command, check=True)

