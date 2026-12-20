from __future__ import annotations

import time

from PIL import Image

from net.catalog import require_model, runner_of
from net.device import RuntimePlan, configure
from net.runners import InferOptions, predict


def model_precision(row: dict, plan: RuntimePlan) -> str:
    if runner_of(row) == "ultralytics":
        return "fp16" if plan.half else "fp32"
    return plan.precision


def infer_image(
    model_id: str,
    image: Image.Image,
    *,
    conf: float = 0.25,
    iou: float = 0.7,
    max_det: int = 300,
) -> dict:
    row = require_model(model_id)
    plan = configure()
    options = InferOptions(conf=conf, iou=iou, max_det=max_det)
    started = time.perf_counter()
    detections, classes = predict(row, image, plan.device, options)
    elapsed = time.perf_counter() - started
    return {
        "model_id": model_id,
        "task": row["task"],
        "device": plan.device,
        "device_name": plan.name or plan.device,
        "precision": model_precision(row, plan),
        "backend": plan.backend,
        "latency_ms": round(elapsed * 1000, 1),
        "detections": detections,
        "classes": classes,
    }
