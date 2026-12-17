from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from net.paths import resolve_inside_data

_CLASSIFIERS: dict[str, tuple[str, str]] = {
    "mobilenet_v3_small": ("mobilenet_v3_small", "MobileNet_V3_Small_Weights"),
    "mobilenet_v3_large": ("mobilenet_v3_large", "MobileNet_V3_Large_Weights"),
    "mobilenet_v2": ("mobilenet_v2", "MobileNet_V2_Weights"),
    "efficientnet_b0": ("efficientnet_b0", "EfficientNet_B0_Weights"),
    "efficientnet_v2_s": ("efficientnet_v2_s", "EfficientNet_V2_S_Weights"),
    "resnet18": ("resnet18", "ResNet18_Weights"),
    "resnet34": ("resnet34", "ResNet34_Weights"),
    "resnet50": ("resnet50", "ResNet50_Weights"),
    "convnext_tiny": ("convnext_tiny", "ConvNeXt_Tiny_Weights"),
    "convnext_small": ("convnext_small", "ConvNeXt_Small_Weights"),
    "squeezenet1_1": ("squeezenet1_1", "SqueezeNet1_1_Weights"),
    "densenet121": ("densenet121", "DenseNet121_Weights"),
    "efficientnet_b1": ("efficientnet_b1", "EfficientNet_B1_Weights"),
    "efficientnet_b2": ("efficientnet_b2", "EfficientNet_B2_Weights"),
    "efficientnet_b3": ("efficientnet_b3", "EfficientNet_B3_Weights"),
    "efficientnet_v2_m": ("efficientnet_v2_m", "EfficientNet_V2_M_Weights"),
    "resnet101": ("resnet101", "ResNet101_Weights"),
    "resnet152": ("resnet152", "ResNet152_Weights"),
    "convnext_base": ("convnext_base", "ConvNeXt_Base_Weights"),
    "vit_b_16": ("vit_b_16", "ViT_B_16_Weights"),
    "vit_b_32": ("vit_b_32", "ViT_B_32_Weights"),
    "swin_t": ("swin_t", "Swin_T_Weights"),
    "swin_s": ("swin_s", "Swin_S_Weights"),
    "regnet_y_400mf": ("regnet_y_400mf", "RegNet_Y_400MF_Weights"),
    "regnet_y_800mf": ("regnet_y_800mf", "RegNet_Y_800MF_Weights"),
    "regnet_y_1_6gf": ("regnet_y_1_6gf", "RegNet_Y_1_6GF_Weights"),
    "shufflenet_v2_x1_0": ("shufflenet_v2_x1_0", "ShuffleNet_V2_X1_0_Weights"),
    "densenet169": ("densenet169", "DenseNet169_Weights"),
    "densenet201": ("densenet201", "DenseNet201_Weights"),
    "mnasnet1_0": ("mnasnet1_0", "MNASNet1_0_Weights"),
    "googlenet": ("googlenet", "GoogLeNet_Weights"),
    "inception_v3": ("inception_v3", "Inception_V3_Weights"),
}


def classifier_weights(arch: str):
    import torchvision.models as models

    if arch not in _CLASSIFIERS:
        raise ValueError(f"Không có kiến trúc phân loại {arch}")
    builder_name, weights_name = _CLASSIFIERS[arch]
    return getattr(models, builder_name), getattr(models, weights_name)


def build_classifier(arch: str) -> nn.Module:
    builder, _weights = classifier_weights(arch)
    return builder(weights=None)


def save_classifier(path: Path, model: nn.Module, arch: str, classes: list[str], imgsz: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(
        {
            "arch": arch,
            "state_dict": state,
            "classes": list(classes),
            "imgsz": int(imgsz),
        },
        path,
    )


def save_mobilenet(path: Path, model: nn.Module, classes: list[str], imgsz: int) -> None:
    save_classifier(path, model, "mobilenet_v3_small", classes, imgsz)


def load_classifier(path: Path, device: str) -> tuple[nn.Module, list[str], int]:
    path = resolve_inside_data(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError("Checkpoint phân loại không hợp lệ")
    classes = [str(name) for name in checkpoint.get("classes") or []]
    if not classes:
        raise ValueError("Checkpoint phân loại thiếu tên lớp")
    imgsz = int(checkpoint.get("imgsz") or 224)
    arch = str(checkpoint.get("arch") or "mobilenet_v3_small")
    model = build_classifier(arch)
    if _head_out(model) != len(classes):
        _set_head(model, len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, classes, imgsz


def load_mobilenet(path: Path, device: str) -> tuple[nn.Module, list[str], int]:
    return load_classifier(path, device)


def adapt_classifier(model: nn.Module, classes: list[str], previous: list[str]) -> nn.Module:
    if list(previous) == list(classes):
        return model
    _set_head(model, len(classes))
    return model


def _head_out(model: nn.Module) -> int:
    found = _find_head(model)
    if found is None:
        raise ValueError("Không đọc được số lớp của mô hình phân loại")
    _kind, layer = found
    if isinstance(layer, nn.Conv2d):
        return layer.out_channels
    return layer.out_features


def _set_head(model: nn.Module, n: int) -> None:
    found = _find_head(model)
    if found is None:
        raise ValueError("Không đổi được lớp cuối của mô hình phân loại")
    kind, layer = found
    if isinstance(layer, nn.Conv2d):
        replacement = nn.Conv2d(layer.in_channels, n, kernel_size=layer.kernel_size, stride=layer.stride)
    else:
        replacement = nn.Linear(layer.in_features, n)
    if kind == "fc":
        model.fc = replacement
        return
    if kind == "head":
        model.head = replacement
        return
    owner_name, index = kind
    if index is None:
        setattr(model, owner_name, replacement)
        return
    getattr(model, owner_name)[index] = replacement


def _find_head(model: nn.Module):
    if isinstance(getattr(model, "fc", None), nn.Linear):
        return "fc", model.fc
    if isinstance(getattr(model, "head", None), nn.Linear):
        return "head", model.head
    for owner_name in ("heads", "classifier"):
        owner = getattr(model, owner_name, None)
        if isinstance(owner, nn.Linear):
            return (owner_name, None), owner
        if isinstance(owner, nn.Sequential):
            for index in range(len(owner) - 1, -1, -1):
                layer = owner[index]
                if isinstance(layer, (nn.Linear, nn.Conv2d)):
                    return (owner_name, index), layer
    return None


def file_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024 * 1024), 2)


_DETECTORS: dict[str, tuple[str, str]] = {
    "fasterrcnn_mobilenet_v3_large_320_fpn": (
        "fasterrcnn_mobilenet_v3_large_320_fpn",
        "FasterRCNN_MobileNet_V3_Large_320_FPN_Weights",
    ),
    "fasterrcnn_mobilenet_v3_large_fpn": (
        "fasterrcnn_mobilenet_v3_large_fpn",
        "FasterRCNN_MobileNet_V3_Large_FPN_Weights",
    ),
    "fasterrcnn_resnet50_fpn": (
        "fasterrcnn_resnet50_fpn",
        "FasterRCNN_ResNet50_FPN_Weights",
    ),
    "retinanet_resnet50_fpn": (
        "retinanet_resnet50_fpn",
        "RetinaNet_ResNet50_FPN_Weights",
    ),
    "fcos_resnet50_fpn": (
        "fcos_resnet50_fpn",
        "FCOS_ResNet50_FPN_Weights",
    ),
    "ssdlite320_mobilenet_v3_large": (
        "ssdlite320_mobilenet_v3_large",
        "SSDLite320_MobileNet_V3_Large_Weights",
    ),
    "ssd300_vgg16": (
        "ssd300_vgg16",
        "SSD300_VGG16_Weights",
    ),
}


def detection_weights(arch: str):
    import torchvision.models.detection as detection

    if arch not in _DETECTORS:
        raise ValueError(f"Không có kiến trúc phát hiện {arch}")
    builder_name, weights_name = _DETECTORS[arch]
    return getattr(detection, builder_name), getattr(detection, weights_name)


def build_detector(arch: str) -> nn.Module:
    builder, _weights = detection_weights(arch)
    # COCO checkpoints are built with weights_backbone=None. SSDLite uses that
    # to switch on reduced_tail, so the default ImageNet backbone does not match.
    try:
        return builder(weights=None, weights_backbone=None)
    except TypeError:
        return builder(weights=None)


def load_detector(path: Path, device: str) -> tuple[nn.Module, list[str], int]:
    path = resolve_inside_data(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError("Checkpoint phát hiện không hợp lệ")
    classes = [str(name) for name in checkpoint.get("classes") or []]
    if not classes:
        raise ValueError("Checkpoint phát hiện thiếu tên lớp")
    arch = str(checkpoint.get("arch") or "")
    model = build_detector(arch)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, classes, int(checkpoint.get("imgsz") or 640)
