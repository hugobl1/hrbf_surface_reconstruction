"""Logging helpers shared by command-line entrypoints."""

import logging
from pathlib import Path


def configure_run_logging(output_dir: str | Path) -> Path:
    """Configure process-wide INFO logging inside an experiment directory."""
    log_path = Path(output_dir) / "run.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        force=True,
    )
    return log_path
