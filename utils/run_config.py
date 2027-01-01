"""Locate configurations and checkpoints in training runs."""

from __future__ import annotations

import re
from pathlib import Path


class RunConfigError(FileNotFoundError):
    pass


def find_run_config(output_dir):
    """Return a run's canonical config, with a strict legacy YAML fallback."""
    config_dir = Path(output_dir) / "config"
    canonical = config_dir / "config.yml"
    if canonical.is_file():
        return canonical

    legacy = sorted((*config_dir.glob("*.yml"), *config_dir.glob("*.yaml")))
    if len(legacy) == 1:
        return legacy[0]
    if not config_dir.is_dir():
        raise RunConfigError(f"Run configuration directory not found: {config_dir}")
    if not legacy:
        raise RunConfigError(f"Run configuration not found: {canonical}")
    names = ", ".join(path.name for path in legacy)
    raise RunConfigError(
        f"Multiple legacy run configurations found in {config_dir}: {names}. "
        "Rename the resolved configuration to config.yml."
    )


def latest_checkpoint_iteration(model_dir):
    iterations = [
        int(match.group(1))
        for path in Path(model_dir).glob("chkpnt*.pth")
        if (match := re.fullmatch(r"chkpnt([0-9]+)\.pth", path.name)) and path.is_file()
    ]
    if not iterations:
        raise RunConfigError(f"No checkpoint found in {model_dir}")
    return max(iterations)
