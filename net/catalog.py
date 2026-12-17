from __future__ import annotations

import shutil
import threading
from pathlib import Path

from net import db
from net.paths import data_dir
from net.util import NotFound, now_iso
from net.weights import file_size_mb, save_mobilenet

CATALOG = [
    {
        "id": "yolov8n",
        "name": "YOLOv8n",
        "task": "detect",
        "params": "3.2M",
        "size_mb": 6.2,
        "license": "AGPL-3.0",
        "summary": "Mô hình phát hiện vật thể nhỏ, dùng weight chính thức của Ultralytics.",
        "arch": "yolov8n",
        "imgsz": 640,
    },
    {
        "id": "mobilenet_v3_small",
        "name": "MobileNetV3-Small",
        "task": "classify",
        "params": "2.5M",
        "size_mb": 9.8,
        "license": "Apache-2.0",
        "summary": "Mô hình phân loại nhẹ, dùng weight ImageNet chính thức của torchvision.",
        "arch": "mobilenet_v3_small",
        "imgsz": 224,
    },
]

_locks: dict[str, threading.Lock] = {}
_guard = threading.Lock()


def _item(model_id: str) -> dict:
    for item in CATALOG:
        if item["id"] == model_id:
            return item
    raise NotFound("Không có mô hình này trong catalog")


def _lock_for(model_id: str) -> threading.Lock:
    with _guard:
        lock = _locks.get(model_id)
        if lock is None:
            lock = threading.Lock()
            _locks[model_id] = lock
        return lock


def catalog_payload() -> dict:
    models = []
    for item in CATALOG:
        installed = db.get_model(item["id"])
        size = item["size_mb"]
        if installed and installed.get("path") and Path(installed["path"]).is_file():
            size = installed["size_mb"]
        models.append(
            {
                "id": item["id"],
                "name": item["name"],
                "task": item["task"],
                "params": item["params"],
                "size_mb": size,
                "license": item["license"],
                "summary": item["summary"],
                "installed": installed is not None and Path(installed["path"]).is_file(),
            }
        )
    return {"models": models}


def download(model_id: str) -> dict:
    item = _item(model_id)
    with _lock_for(model_id):
        existing = db.get_model(model_id)
        if existing and Path(existing["path"]).is_file():
            return _public(item, existing)
        folder = data_dir() / "library" / model_id
        folder.mkdir(parents=True, exist_ok=True)
        if item["arch"] == "yolov8n":
            path, classes = _download_yolo(folder / "yolov8n.pt")
        else:
            path, classes = _download_mobilenet(folder / "model.pt")
        row = {
            "id": model_id,
            "name": item["name"],
            "task": item["task"],
            "source": "shop",
            "size_mb": file_size_mb(path),
            "path": str(path),
            "device_ready": True,
            "classes": classes,
            "imgsz": item["imgsz"],
            "arch": item["arch"],
            "created_at": now_iso(),
        }
        db.save_model(row)
        return _public(item, row)


def _public(item: dict, row: dict) -> dict:
    return {
        "id": item["id"],
        "name": item["name"],
        "task": item["task"],
        "params": item["params"],
        "size_mb": row["size_mb"],
        "license": item["license"],
        "summary": item["summary"],
        "installed": True,
    }


def _download_yolo(dest: Path) -> tuple[Path, list[str]]:
    from ultralytics import YOLO, settings as yolo_settings
    from ultralytics.utils.downloads import attempt_download_asset

    try:
        yolo_settings.update({"sync": False})
    except Exception:
        pass

    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file():
        got = Path(attempt_download_asset(str(dest)))
        if not dest.is_file() and got.is_file():
            shutil.copy2(got, dest)
        if not dest.is_file():
            cwd_file = Path.cwd() / "yolov8n.pt"
            if cwd_file.is_file():
                shutil.move(str(cwd_file), dest)
    if not dest.is_file():
        raise RuntimeError("Không tải được yolov8n.pt")
    model = YOLO(str(dest))
    names = model.names or {}
    if isinstance(names, dict):
        classes = [str(names[key]) for key in sorted(names)]
    else:
        classes = [str(name) for name in names]
    return dest, classes


def _download_mobilenet(dest: Path) -> tuple[Path, list[str]]:
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights)
    categories = [str(name) for name in weights.meta.get("categories", [])]
    if not categories:
        categories = [str(i) for i in range(1000)]
    save_mobilenet(dest, model, categories, 224)
    return dest, categories


def library_payload() -> dict:
    models = []
    for row in db.list_models():
        ready = bool(row["device_ready"]) and Path(row["path"]).is_file()
        models.append(
            {
                "id": row["id"],
                "name": row["name"],
                "task": row["task"],
                "source": row["source"],
                "size_mb": row["size_mb"],
                "device_ready": ready,
            }
        )
    return {"models": models}


def require_model(model_id: str) -> dict:
    row = db.get_model(model_id)
    if row is None or not Path(row["path"]).is_file():
        raise NotFound("Chưa có mô hình trong thư viện. Hãy tải từ shop trước.")
    return row
