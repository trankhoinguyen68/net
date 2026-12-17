from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


def save_mobilenet(path: Path, model: nn.Module, classes: list[str], imgsz: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(
        {
            "arch": "mobilenet_v3_small",
            "state_dict": state,
            "classes": list(classes),
            "imgsz": int(imgsz),
        },
        path,
    )


def load_mobilenet(path: Path, device: str) -> tuple[nn.Module, list[str], int]:
    from torchvision.models import mobilenet_v3_small

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError("Checkpoint MobileNet không hợp lệ")
    classes = [str(name) for name in checkpoint.get("classes") or []]
    if not classes:
        raise ValueError("Checkpoint MobileNet thiếu tên lớp")
    imgsz = int(checkpoint.get("imgsz") or 224)
    model = mobilenet_v3_small(weights=None)
    if len(classes) != model.classifier[-1].out_features:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(classes))
    current = model.state_dict()
    filtered = {
        key: value
        for key, value in checkpoint["state_dict"].items()
        if key in current and tuple(value.shape) == tuple(current[key].shape)
    }
    model.load_state_dict(filtered, strict=False)
    model.to(device)
    model.eval()
    return model, classes, imgsz


def adapt_classifier(model: nn.Module, classes: list[str], previous: list[str]) -> nn.Module:
    if list(previous) == list(classes):
        return model
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, len(classes))
    return model


def file_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024 * 1024), 2)
