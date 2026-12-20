from __future__ import annotations

import copy
import json
import logging
import queue
import re
import shutil
import threading
import traceback
import zipfile
from pathlib import Path

from net import db
from net.catalog import require_model, runner_of
from net.device import device_info, torch_device, yolo_device
from net.paths import data_dir, resolve_inside_data
from net.util import NotFound, is_safe_id, new_id, now_iso
from net.weights import file_size_mb, load_classifier

logger = logging.getLogger("net.packages")

_lock = threading.Lock()
_packages: dict[str, dict] = {}


def load_packages() -> None:
    with _lock:
        _packages.clear()
        for row in db.list_packages():
            _packages[row["id"]] = row


def recover_interrupted() -> None:
    with _lock:
        for package in list(_packages.values()):
            if package["status"] in {"queued", "running"}:
                package["status"] = "error"
                package["error"] = "Tiến trình dừng trước khi đóng gói xong."
                db.save_package(package)


def create_package(*, model_id: str, fmt: str, imgsz: int, include_labels: bool) -> dict:
    if fmt not in {"onnx", "pt", "net", "mcu"}:
        raise ValueError("format phải là onnx, pt, net hoặc mcu")
    if imgsz < 1:
        raise ValueError("imgsz phải lớn hơn 0")
    model = require_model(model_id)
    if runner_of(model) == "mcu":
        from net.mcu import describe

        spec = describe(model["arch"])
        if spec is None or spec["task"] != model["task"]:
            raise ValueError("Kiến trúc MCU không hợp lệ")
        # Older clients send a desktop default (640) even for fixed-size MCU models.
        imgsz = spec["imgsz"]
    elif fmt == "mcu":
        raise ValueError("Gói MCU chỉ hỗ trợ mô hình MCU Pico và Nano")
    package_id = new_id()
    filename = _filename(model_id, fmt)
    row = {
        "id": package_id,
        "model_id": model["id"],
        "format": fmt,
        "status": "queued",
        "filename": filename,
        "size_mb": 0.0,
        "error": None,
        "path": "",
        "imgsz": int(imgsz),
        "include_labels": bool(include_labels),
        "created_at": now_iso(),
    }
    with _lock:
        _packages[package_id] = row
        db.save_package(row)
    get_packager().submit(package_id)
    return public_package(get_package(package_id))


def get_package(package_id: str) -> dict | None:
    with _lock:
        row = _packages.get(package_id)
        if row is None:
            return None
        return copy.deepcopy(row)


def require_package(package_id: str) -> dict:
    if not is_safe_id(package_id):
        raise NotFound("Không thấy gói")
    row = get_package(package_id)
    if row is None:
        raise NotFound("Không thấy gói")
    return row


def public_package(row: dict) -> dict:
    payload = {
        "id": row["id"],
        "model_id": row["model_id"],
        "format": row["format"],
        "status": row["status"],
        "filename": row["filename"],
        "size_mb": row["size_mb"],
    }
    if row.get("error"):
        payload["error"] = row["error"]
    return payload


def package_file(package_id: str) -> tuple[Path, str]:
    row = require_package(package_id)
    if row["status"] != "done" or not row.get("path"):
        raise ValueError("Gói chưa sẵn sàng để tải")
    try:
        path = resolve_inside_data(Path(row["path"]))
    except NotFound:
        raise NotFound("Không thấy file gói") from None
    if not path.is_file():
        raise NotFound("Không thấy file gói")
    return path, row["filename"]


def _filename(model_id: str, fmt: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", model_id).strip("-") or "model"
    if fmt in {"net", "mcu"}:
        return f"{stem}.{fmt}.zip"
    if fmt == "onnx":
        return f"{stem}.onnx"
    return f"{stem}.pt"


def _update(package_id: str, **changes) -> None:
    with _lock:
        row = _packages.get(package_id)
        if row is None:
            return
        row.update(changes)
        db.save_package(row)


class Packager:
    def __init__(self) -> None:
        self._queue: queue.Queue[str] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._loop, name="net-packager", daemon=True)
            self._thread.start()

    def submit(self, package_id: str) -> None:
        self.start()
        self._queue.put(package_id)

    def _loop(self) -> None:
        while True:
            package_id = self._queue.get()
            try:
                execute_package(package_id)
            except Exception:
                logger.exception("package failed %s", package_id)
                _update(
                    package_id,
                    status="error",
                    error=traceback.format_exc()[-2000:],
                )


_packager: Packager | None = None


def get_packager() -> Packager:
    global _packager
    if _packager is None:
        _packager = Packager()
    return _packager


def execute_package(package_id: str) -> None:
    row = get_package(package_id)
    if row is None or row["status"] in {"done", "error"}:
        return
    _update(package_id, status="running", error=None)
    try:
        model = require_model(row["model_id"])
        folder = data_dir() / "packages" / package_id
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)
        if row["format"] == "pt":
            path = _export_pt(model, folder, row["filename"])
        elif row["format"] == "onnx":
            path = _export_onnx(model, folder, row["filename"], int(row["imgsz"]))
        elif row["format"] == "mcu":
            from net.mcu_export import export_bundle

            path = folder / row["filename"]
            export_bundle(model, path, bool(row["include_labels"]))
        else:
            path = _export_net(model, folder, row["filename"], int(row["imgsz"]), bool(row["include_labels"]))
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError("File đóng gói rỗng")
        _update(package_id, status="done", path=str(path), size_mb=file_size_mb(path), error=None)
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}".strip()
        if len(message) < 8:
            message = traceback.format_exc()[-2000:]
        _update(package_id, status="error", error=message[:2000], size_mb=0)


def _export_pt(model: dict, folder: Path, filename: str) -> Path:
    dest = folder / filename
    shutil.copy2(model["path"], dest)
    return dest


def _export_onnx(model: dict, folder: Path, filename: str, imgsz: int) -> Path:
    if runner_of(model) == "mcu":
        from net.mcu import export_onnx

        dest = folder / filename
        export_onnx(Path(model["path"]), dest, imgsz)
        return dest
    if runner_of(model) == "ultralytics":
        return _export_yolo_onnx(model, folder, filename, imgsz)
    if model["task"] == "detect":
        raise RuntimeError("ONNX cho mô hình phát hiện torchvision chưa được hỗ trợ")
    return _export_mobilenet_onnx(model, folder, filename, imgsz)


def _export_yolo_onnx(model: dict, folder: Path, filename: str, imgsz: int) -> Path:
    from ultralytics import YOLO

    copied = folder / "source.pt"
    shutil.copy2(model["path"], copied)
    yolo = YOLO(str(copied))
    info = device_info()
    exported = yolo.export(
        format="onnx",
        imgsz=imgsz,
        simplify=False,
        device=yolo_device(info["device"]),
        opset=12,
    )
    produced = Path(str(exported))
    dest = folder / filename
    if produced.resolve() != dest.resolve():
        if not produced.is_file():
            raise RuntimeError(f"Ultralytics không tạo được ONNX ({produced})")
        shutil.move(str(produced), dest)
    if not dest.is_file():
        raise RuntimeError("Không thấy file ONNX sau khi export")
    return dest


def _export_mobilenet_onnx(model: dict, folder: Path, filename: str, imgsz: int) -> Path:
    import torch

    info = device_info()
    net, _classes, _trained = load_classifier(Path(model["path"]), torch_device(info["device"]))
    net.eval()
    dest = folder / filename
    dummy = torch.zeros(1, 3, imgsz, imgsz, device=torch_device(info["device"]))
    torch.onnx.export(
        net,
        (dummy,),
        str(dest),
        dynamo=False,
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
    )
    return dest


def _export_net(model: dict, folder: Path, filename: str, imgsz: int, include_labels: bool) -> Path:
    info = device_info()
    dest = folder / filename
    labels = list(model.get("classes") or []) if include_labels else []
    card = {
        "model_id": model["id"],
        "task": model["task"],
        "format": "net",
        "imgsz": imgsz,
        "device": info["device"],
    }
    if runner_of(model) == "mcu":
        from net.mcu import describe

        info_mcu = describe(str(model.get("arch") or ""))
        card["input"] = "RGB float32 NCHW, giá trị 0 đến 1, không chuẩn hóa ImageNet"
        card["runtime"] = "mcu"
        if info_mcu is not None:
            card["stride"] = info_mcu["stride"]
            if model["task"] == "detect" and imgsz % info_mcu["stride"] == 0:
                card["grid"] = imgsz // info_mcu["stride"]
                card["output"] = "logits N,C,H,W — mỗi ô là tâm vật"
            else:
                card["output"] = "logits N,C"
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(model["path"], arcname="weights.pt")
        archive.writestr("labels.json", json.dumps(labels, ensure_ascii=False, indent=2))
        archive.writestr("card.json", json.dumps(card, ensure_ascii=False, indent=2))
    return dest
