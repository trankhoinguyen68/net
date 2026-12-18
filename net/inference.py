from __future__ import annotations

import time

from PIL import Image

from net.catalog import require_model
from net.device import device_info
from net.runners import InferOptions, predict


def infer_image(
    model_id: str,
    image: Image.Image,
    *,
    conf: float = 0.25,
    iou: float = 0.7,
    max_det: int = 300,
) -> dict:
    row = require_model(model_id)
    info = device_info()
    device = info["device"]
    options = InferOptions(conf=conf, iou=iou, max_det=max_det)
    started = time.perf_counter()
    detections, classes = predict(row, image, device, options)
    return {
        "model_id": model_id,
        "task": row["task"],
        "device": device,
        "device_name": info["device_name"],
        "precision": info.get("precision"),
        "backend": info.get("backend"),
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "detections": detections,
        "classes": classes,
    }
