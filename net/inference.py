from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from net.catalog import require_model
from net.device import device_info, torch_device, yolo_device
from net.weights import load_mobilenet

_lock = threading.Lock()
_cache: dict[tuple[str, str, str], object] = {}


def infer_image(model_id: str, image: Image.Image) -> dict:
    row = require_model(model_id)
    info = device_info()
    device = info["device"]
    started = time.perf_counter()
    if row["task"] == "detect":
        detections = _detect(row, image.convert("RGB"), device)
        classes: list[dict] = []
    else:
        detections = []
        classes = _classify(row, image.convert("RGB"), device)
    return {
        "model_id": model_id,
        "task": row["task"],
        "device": device,
        "device_name": info["device_name"],
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "detections": detections,
        "classes": classes,
    }


def _classify(row: dict, image: Image.Image, device: str) -> list[dict]:
    key = (row["id"], device, str(Path(row["path"]).stat().st_mtime_ns))
    with _lock:
        cached = _cache.get(key)
    if cached is None:
        model, classes, imgsz = load_mobilenet(Path(row["path"]), torch_device(device))
        cached = (model, classes, imgsz)
        with _lock:
            _cache[key] = cached
    model, classes, imgsz = cached
    transform = transforms.Compose(
        [
            transforms.Resize((imgsz, imgsz)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    tensor = transform(image).unsqueeze(0).to(torch_device(device))
    model.eval()
    with torch.no_grad():
        if device == "cuda":
            with torch.amp.autocast("cuda"):
                logits = model(tensor)
        else:
            logits = model(tensor)
    probs = torch.softmax(logits, dim=1)[0]
    k = min(5, int(probs.shape[0]))
    values, indices = torch.topk(probs, k)
    results = []
    for conf, index in zip(values.tolist(), indices.tolist()):
        label = classes[index] if index < len(classes) else str(index)
        results.append({"label": label, "conf": round(float(conf), 4)})
    return results


def _detect(row: dict, image: Image.Image, device: str) -> list[dict]:
    from ultralytics import YOLO

    key = (row["id"], device, str(Path(row["path"]).stat().st_mtime_ns))
    with _lock:
        model = _cache.get(key)
    if model is None:
        model = YOLO(str(row["path"]))
        with _lock:
            _cache[key] = model
    dev = yolo_device(device)
    try:
        if hasattr(model, "to"):
            model.to(torch_device(device))
    except Exception:
        pass
    array = np.array(image)
    imgsz = int(row.get("imgsz") or 640)
    results = model.predict(source=array, device=dev, verbose=False, imgsz=imgsz, conf=0.25)
    result = results[0]
    height, width = result.orig_shape
    names = result.names or {}
    detections = []
    boxes = result.boxes
    if boxes is None:
        return []
    for box in boxes:
        x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
        cls_id = int(box.cls[0]) if box.cls is not None else 0
        label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
        detections.append(
            {
                "label": str(label),
                "conf": round(float(box.conf[0]), 4),
                "x": _clamp(x1 / width),
                "y": _clamp(y1 / height),
                "w": _clamp((x2 - x1) / width),
                "h": _clamp((y2 - y1) / height),
            }
        )
    return detections


def _clamp(value: float) -> float:
    return round(max(0.0, min(1.0, value)), 6)
