from __future__ import annotations

import gc
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from net.catalog import runner_of
from net.device import autocast_dtype, torch_device, use_half, yolo_device
from net.weights import classifier_weights, detection_weights, load_classifier, load_detector

_CAPACITY = 2


@dataclass
class InferOptions:
    conf: float = 0.25
    iou: float = 0.7
    max_det: int = 300


@dataclass
class _Loaded:
    model: object
    kind: str
    classes: list[str]
    transform: object | None
    imgsz: int
    lock: threading.Lock


class ModelCache:
    """LRU of two loaded models. A per-id lock stops a double load."""

    def __init__(self, capacity: int = _CAPACITY) -> None:
        self.capacity = capacity
        self._items: OrderedDict[tuple, _Loaded] = OrderedDict()
        self._guard = threading.Lock()
        self._load_locks: dict[tuple, threading.Lock] = {}

    def get(self, row: dict, device: str) -> _Loaded:
        key = (row["id"], device, str(Path(row["path"]).stat().st_mtime_ns))
        with self._guard:
            cached = self._items.get(key)
            if cached is not None:
                self._items.move_to_end(key)
                return cached
            load_lock = self._load_locks.setdefault(key, threading.Lock())
        with load_lock:
            with self._guard:
                cached = self._items.get(key)
                if cached is not None:
                    self._items.move_to_end(key)
                    return cached
            loaded = _load_model(row, device)
            with self._guard:
                self._items[key] = loaded
                self._items.move_to_end(key)
                while len(self._items) > self.capacity:
                    _old_key, old = self._items.popitem(last=False)
                    self._load_locks.pop(_old_key, None)
                    _release(old)
            return loaded


_cache = ModelCache()


def predict(row: dict, image: Image.Image, device: str, options: InferOptions) -> tuple[list[dict], list[dict]]:
    loaded = _cache.get(row, device)
    with loaded.lock:
        if loaded.kind == "mcu":
            from net.mcu import predict_loaded

            return predict_loaded(
                loaded.model,
                loaded.classes,
                loaded.imgsz,
                row["task"],
                image,
                device,
                options.conf,
                options.max_det,
            )
        if loaded.kind == "ultralytics" and row["task"] == "classify":
            return [], _ultra_classify(loaded, image, device, options)
        if loaded.kind == "ultralytics":
            return _ultra_detect(loaded, image, device, options), []
        if row["task"] == "detect":
            return _torch_detect(loaded, image, device, options), []
        return [], _torch_classify(loaded, image, device, options)


def _load_model(row: dict, device: str) -> _Loaded:
    kind = runner_of(row)
    dev = torch_device(device)
    if kind == "mcu":
        from net.mcu import load_mcu

        model, classes, imgsz = load_mcu(Path(row["path"]), dev)
        if device in {"cuda", "mps"}:
            dummy = torch.zeros(1, 3, imgsz, imgsz, device=dev)
            _forward_torch(model, dummy, device)
        return _Loaded(model, "mcu", classes, None, imgsz, threading.Lock())
    if kind == "ultralytics":
        model = _load_ultralytics(row, device)
        classes = _class_list(getattr(model, "names", None))
        return _Loaded(model, "ultralytics", classes, None, int(row.get("imgsz") or 640), threading.Lock())
    if row["task"] == "detect":
        model, classes, imgsz = load_detector(Path(row["path"]), dev)
        _weights_enum = detection_weights(str(row["arch"]))[1]
        transform = _weights_enum.DEFAULT.transforms()
        _warmup_torch(model, device, detect=True)
        return _Loaded(model, "torchvision", classes, transform, imgsz, threading.Lock())
    model, classes, imgsz = load_classifier(Path(row["path"]), dev)
    transform = _classify_transform(str(row["arch"]), classes, imgsz)
    _warmup_torch(model, device, detect=False, transform=transform)
    return _Loaded(model, "torchvision", classes, transform, imgsz, threading.Lock())


def _load_ultralytics(row: dict, device: str):
    from ultralytics import YOLO, settings as yolo_settings

    try:
        yolo_settings.update({"sync": False})
    except Exception:
        pass
    model = YOLO(str(row["path"]))
    try:
        model.to(torch_device(device))
    except Exception:
        pass
    if device == "cuda":
        try:
            model.fuse()
        except Exception:
            pass
    if device in {"cuda", "mps"}:
        dummy = np.zeros((64, 64, 3), dtype=np.uint8)
        model.predict(
            source=dummy,
            device=yolo_device(device),
            verbose=False,
            imgsz=64,
            half=use_half(device),
        )
    return model


def _classify_transform(arch: str, classes: list[str], imgsz: int):
    if len(classes) == 1000:
        try:
            _builder, weights_enum = classifier_weights(arch)
            return weights_enum.DEFAULT.transforms()
        except ValueError:
            pass
    return transforms.Compose(
        [
            transforms.Resize((imgsz, imgsz)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def _warmup_torch(model, device: str, *, detect: bool, transform=None) -> None:
    if device not in {"cuda", "mps"}:
        model.eval()
        return
    model.eval()
    dev = torch_device(device)
    if detect:
        dummy = torch.zeros(3, 64, 64, device=dev)
        _forward_torch(model, [dummy], device)
        return
    if transform is not None:
        image = Image.new("RGB", (64, 64), (0, 0, 0))
        tensor = transform(image).unsqueeze(0).to(dev)
    else:
        tensor = torch.zeros(1, 3, 64, 64, device=dev)
    _forward_torch(model, tensor, device)


def _forward_torch(model, batch, device: str):
    model.eval()
    dtype = autocast_dtype(device)
    with torch.inference_mode():
        if dtype is not None:
            with torch.autocast(device_type="cuda", dtype=dtype):
                return model(batch)
        return model(batch)


def _ultra_detect(loaded: _Loaded, image: Image.Image, device: str, options: InferOptions) -> list[dict]:
    results = loaded.model.predict(
        source=np.array(image),
        device=yolo_device(device),
        verbose=False,
        imgsz=int(loaded.imgsz or 640),
        conf=options.conf,
        iou=options.iou,
        max_det=options.max_det,
        half=use_half(device),
    )
    result = results[0]
    height, width = result.orig_shape
    names = result.names or {}
    boxes = result.boxes
    if boxes is None or width <= 0 or height <= 0:
        return []
    detections = []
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
    return detections[: options.max_det]


def _ultra_classify(loaded: _Loaded, image: Image.Image, device: str, options: InferOptions) -> list[dict]:
    results = loaded.model.predict(
        source=np.array(image),
        device=yolo_device(device),
        verbose=False,
        imgsz=int(loaded.imgsz or 224),
        half=use_half(device),
    )
    probs = getattr(results[0], "probs", None)
    if probs is None:
        return []
    indices = getattr(probs, "top5", None)
    scores = getattr(probs, "top5conf", None)
    if indices is None or scores is None:
        return []
    names = results[0].names or {}
    classes = []
    for index, score in zip(_as_list(indices), _as_list(scores)):
        value = float(score)
        if value < options.conf:
            continue
        label = names.get(int(index), str(index)) if isinstance(names, dict) else str(index)
        classes.append({"label": str(label), "conf": round(value, 4)})
        if len(classes) >= 5:
            break
    return classes


def _torch_classify(loaded: _Loaded, image: Image.Image, device: str, options: InferOptions) -> list[dict]:
    tensor = loaded.transform(image.convert("RGB"))
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    tensor = tensor.to(torch_device(device))
    logits = _forward_torch(loaded.model, tensor, device)
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    probs = torch.softmax(logits, dim=1)[0]
    k = min(5, int(probs.shape[0]))
    values, indices = torch.topk(probs, k)
    results = []
    for score, index in zip(values.tolist(), indices.tolist()):
        if float(score) < options.conf:
            continue
        label = loaded.classes[index] if index < len(loaded.classes) else str(index)
        results.append({"label": label, "conf": round(float(score), 4)})
    return results


def _torch_detect(loaded: _Loaded, image: Image.Image, device: str, options: InferOptions) -> list[dict]:
    _apply_det_limits(loaded.model, options)
    tensor = loaded.transform(image.convert("RGB"))
    if tensor.ndim == 4:
        tensor = tensor[0]
    tensor = tensor.to(torch_device(device))
    width, height = image.size
    if width <= 0 or height <= 0:
        return []
    output = _forward_torch(loaded.model, [tensor], device)[0]
    boxes = output.get("boxes")
    labels = output.get("labels")
    scores = output.get("scores")
    if boxes is None or scores is None or labels is None:
        return []
    if scores.numel() == 0:
        return []
    keep = torchvision_nms(boxes, scores, options.iou)
    detections = []
    for index in keep.tolist():
        score = float(scores[index])
        if score < options.conf:
            continue
        x1, y1, x2, y2 = [float(value) for value in boxes[index].tolist()]
        cls_id = int(labels[index])
        label = loaded.classes[cls_id] if cls_id < len(loaded.classes) else str(cls_id)
        detections.append(
            {
                "label": str(label),
                "conf": round(score, 4),
                "x": _clamp(x1 / width),
                "y": _clamp(y1 / height),
                "w": _clamp((x2 - x1) / width),
                "h": _clamp((y2 - y1) / height),
            }
        )
        if len(detections) >= options.max_det:
            break
    return detections


def _apply_det_limits(model, options: InferOptions) -> None:
    heads = getattr(model, "roi_heads", None)
    if heads is not None:
        heads.score_thresh = options.conf
        heads.nms_thresh = options.iou
        heads.detections_per_img = options.max_det
    for name, value in (
        ("score_thresh", options.conf),
        ("nms_thresh", options.iou),
        ("detections_per_img", options.max_det),
    ):
        if hasattr(model, name):
            setattr(model, name, value)


def torchvision_nms(boxes, scores, iou: float):
    from torchvision.ops import nms

    return nms(boxes, scores, iou)


def _class_list(names) -> list[str]:
    if isinstance(names, dict):
        return [str(names[key]) for key in sorted(names)]
    if names:
        return [str(name) for name in names]
    return []


def _as_list(value) -> list:
    if hasattr(value, "tolist"):
        value = value.tolist()
    return list(value)


def _clamp(value: float) -> float:
    return round(max(0.0, min(1.0, value)), 6)


def _release(loaded: _Loaded) -> None:
    model = loaded.model
    try:
        inner = getattr(model, "model", None)
        if hasattr(inner, "cpu"):
            inner.cpu()
        elif hasattr(model, "cpu"):
            model.cpu()
    except Exception:
        pass
    loaded.model = None
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    mps_mod = getattr(torch, "mps", None)
    empty = getattr(mps_mod, "empty_cache", None) if mps_mod is not None else None
    if callable(empty):
        try:
            empty()
        except Exception:
            pass
