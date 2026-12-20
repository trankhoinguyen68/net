from __future__ import annotations

import os
from pathlib import Path

from net.util import NotFound


def data_dir() -> Path:
    override = os.environ.get("NET_DATA")
    base = Path(override).expanduser() if override else Path.cwd() / "data"
    return base.resolve()


def prepare_runtime() -> Path:
    root = data_dir()
    root.mkdir(parents=True, exist_ok=True)
    torch_home = root / "torch"
    yolo_home = root / "ultralytics"
    torch_home.mkdir(parents=True, exist_ok=True)
    yolo_home.mkdir(parents=True, exist_ok=True)
    (root / "datasets").mkdir(parents=True, exist_ok=True)
    (root / "library").mkdir(parents=True, exist_ok=True)
    (root / "runs").mkdir(parents=True, exist_ok=True)
    (root / "packages").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_HOME", str(torch_home))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_home))
    os.environ.setdefault("WANDB_DISABLED", "true")
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("MPLBACKEND", "Agg")
    return root


def resolve_inside_data(path: Path) -> Path:
    """Resolve a stored file path and refuse anything outside the data directory."""
    root = data_dir().resolve()
    raw = Path(path).expanduser()
    if not raw.is_absolute():
        raw = root / raw
    candidate = raw.resolve()
    if candidate != root and root not in candidate.parents:
        raise NotFound("Không thấy file")
    return candidate
