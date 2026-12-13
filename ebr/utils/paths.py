"""Storage shared by training, prediction export and evaluation."""
import os
from pathlib import Path


def work_dir() -> Path:
    default = Path(__file__).resolve().parents[2] / "outputs"
    return Path(os.environ.get("EBR_WORKDIR") or default).expanduser().resolve()


def run_id() -> str:
    return os.environ.get("EBR_RUN_ID", "local")
