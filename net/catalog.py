from __future__ import annotations

import gc
import shutil
import threading
from pathlib import Path

import torch

from net import db
from net.paths import data_dir, resolve_inside_data
from net.util import NotFound, NotInstalled, now_iso
from net.weights import classifier_weights, detection_weights, file_size_mb, save_classifier

_SIZE_FROM_LETTER = {
    "t": "n",
    "n": "n",
    "s": "s",
    "m": "m",
    "b": "m",
    "c": "l",
    "l": "l",
    "e": "x",
    "x": "x",
}
_SIZE_PHRASE = {
    "n": "nhỏ nhất",
    "s": "nhỏ",
    "m": "vừa",
    "l": "lớn",
    "x": "rất lớn",
}
_FAMILY_PHRASE = {
    "yolov5": "YOLOv5 bản Ultralytics",
    "yolov8": "YOLOv8",
    "yolov9": "YOLOv9",
    "yolov10": "YOLOv10",
    "yolo11": "YOLO11",
    "yolo12": "YOLO12",
    "yolo26": "YOLO26",
    "rtdetr": "RT-DETR",
}

# Official detect weights shipped by ultralytics 8.4 (assets release v8.4.0).
# params is the architecture count from the matching yaml in that package.
# size_mb is the Content-Length of the official .pt, in MB.
_DETECT: list[tuple[str, str, str, str, int, float]] = [
    ("yolov5n", "yolov5nu.pt", "yolov5", "n", 2654816, 5.3),
    ("yolov5s", "yolov5su.pt", "yolov5", "s", 9153152, 17.7),
    ("yolov5m", "yolov5mu.pt", "yolov5", "m", 25111456, 48.2),
    ("yolov5l", "yolov5lu.pt", "yolov5", "l", 53225024, 102.0),
    ("yolov5x", "yolov5xu.pt", "yolov5", "x", 97276448, 186.1),
    ("yolov8n", "yolov8n.pt", "yolov8", "n", 3157200, 6.2),
    ("yolov8s", "yolov8s.pt", "yolov8", "s", 11166560, 21.5),
    ("yolov8m", "yolov8m.pt", "yolov8", "m", 25902640, 49.7),
    ("yolov8l", "yolov8l.pt", "yolov8", "l", 43691520, 83.7),
    ("yolov8x", "yolov8x.pt", "yolov8", "x", 68229648, 130.5),
    ("yolov9t", "yolov9t.pt", "yolov9", "t", 2128720, 4.7),
    ("yolov9s", "yolov9s.pt", "yolov9", "s", 7318368, 14.7),
    ("yolov9m", "yolov9m.pt", "yolov9", "m", 20216160, 39.1),
    ("yolov9c", "yolov9c.pt", "yolov9", "c", 25590912, 49.4),
    ("yolov9e", "yolov9e.pt", "yolov9", "e", 58206592, 112.1),
    ("yolov10n", "yolov10n.pt", "yolov10", "n", 2775520, 5.6),
    ("yolov10s", "yolov10s.pt", "yolov10", "s", 8128272, 15.9),
    ("yolov10m", "yolov10m.pt", "yolov10", "m", 16576768, 32.1),
    ("yolov10b", "yolov10b.pt", "yolov10", "b", 20574384, 39.7),
    ("yolov10l", "yolov10l.pt", "yolov10", "l", 25888688, 50.0),
    ("yolov10x", "yolov10x.pt", "yolov10", "x", 31808960, 61.4),
    ("yolo11n", "yolo11n.pt", "yolo11", "n", 2624080, 5.4),
    ("yolo11s", "yolo11s.pt", "yolo11", "s", 9458752, 18.4),
    ("yolo11m", "yolo11m.pt", "yolo11", "m", 20114688, 38.8),
    ("yolo11l", "yolo11l.pt", "yolo11", "l", 25372160, 49.0),
    ("yolo11x", "yolo11x.pt", "yolo11", "x", 56966176, 109.3),
    ("yolo12n", "yolo12n.pt", "yolo12", "n", 2602288, 5.3),
    ("yolo12s", "yolo12s.pt", "yolo12", "s", 9284096, 18.1),
    ("yolo12m", "yolo12m.pt", "yolo12", "m", 20199168, 39.0),
    ("yolo12l", "yolo12l.pt", "yolo12", "l", 26450784, 51.2),
    ("yolo12x", "yolo12x.pt", "yolo12", "x", 59210784, 113.8),
    ("yolo26n", "yolo26n.pt", "yolo26", "n", 2572280, 5.3),
    ("yolo26s", "yolo26s.pt", "yolo26", "s", 10009784, 19.5),
    ("yolo26m", "yolo26m.pt", "yolo26", "m", 21896248, 42.2),
    ("yolo26l", "yolo26l.pt", "yolo26", "l", 26299704, 50.7),
    ("yolo26x", "yolo26x.pt", "yolo26", "x", 58993368, 113.2),
    ("rtdetr-l", "rtdetr-l.pt", "rtdetr", "l", 32970476, 63.4),
    ("rtdetr-x", "rtdetr-x.pt", "rtdetr", "x", 67467852, 129.5),
]

_CLASSIFY: list[tuple[str, str, str, int, float, str]] = [
    (
        "mobilenet_v3_small",
        "MobileNetV3-Small",
        "Apache-2.0",
        2542856,
        9.8,
        "MobileNetV3-Small phân loại ảnh ImageNet, bản nhẹ cho máy cá nhân.",
    ),
    (
        "mobilenet_v3_large",
        "MobileNetV3-Large",
        "Apache-2.0",
        5483032,
        21.1,
        "MobileNetV3-Large phân loại ảnh ImageNet, chính xác hơn bản Small.",
    ),
    (
        "mobilenet_v2",
        "MobileNetV2",
        "Apache-2.0",
        3504872,
        13.6,
        "MobileNetV2 phân loại ảnh ImageNet, kiến trúc đảo ngược residual.",
    ),
    (
        "efficientnet_b0",
        "EfficientNet-B0",
        "Apache-2.0",
        5288548,
        20.5,
        "EfficientNet-B0 phân loại ảnh ImageNet, điểm cân bằng nhỏ nhất của họ B.",
    ),
    (
        "efficientnet_v2_s",
        "EfficientNetV2-S",
        "Apache-2.0",
        21458488,
        82.7,
        "EfficientNetV2-S phân loại ảnh ImageNet, bản nhỏ của EfficientNetV2.",
    ),
    (
        "resnet18",
        "ResNet18",
        "BSD-3-Clause",
        11689512,
        44.7,
        "ResNet-18 phân loại ảnh ImageNet, mạng residual nông.",
    ),
    (
        "resnet34",
        "ResNet34",
        "BSD-3-Clause",
        21797672,
        83.3,
        "ResNet-34 phân loại ảnh ImageNet, sâu hơn ResNet-18.",
    ),
    (
        "resnet50",
        "ResNet50",
        "BSD-3-Clause",
        25557032,
        97.8,
        "ResNet-50 phân loại ảnh ImageNet, bottleneck 50 lớp.",
    ),
    (
        "convnext_tiny",
        "ConvNeXt-Tiny",
        "BSD-3-Clause",
        28589128,
        109.1,
        "ConvNeXt-Tiny phân loại ảnh ImageNet, ConvNet hiện đại cỡ nhỏ.",
    ),
    (
        "convnext_small",
        "ConvNeXt-Small",
        "BSD-3-Clause",
        50223688,
        191.7,
        "ConvNeXt-Small phân loại ảnh ImageNet, rộng hơn bản Tiny.",
    ),
    (
        "squeezenet1_1",
        "SqueezeNet1.1",
        "BSD-3-Clause",
        1235496,
        4.7,
        "SqueezeNet 1.1 phân loại ảnh ImageNet, rất ít tham số.",
    ),
    (
        "densenet121",
        "DenseNet121",
        "BSD-3-Clause",
        7978856,
        30.8,
        "DenseNet-121 phân loại ảnh ImageNet, các lớp nối dày.",
    ),
    (
        "efficientnet_b1",
        "EfficientNet-B1",
        "Apache-2.0",
        7794184,
        30.1,
        "EfficientNet-B1 phân loại ảnh ImageNet, rộng hơn bản B0.",
    ),
    (
        "efficientnet_b2",
        "EfficientNet-B2",
        "Apache-2.0",
        9109994,
        35.2,
        "EfficientNet-B2 phân loại ảnh ImageNet.",
    ),
    (
        "efficientnet_b3",
        "EfficientNet-B3",
        "Apache-2.0",
        12233232,
        47.2,
        "EfficientNet-B3 phân loại ảnh ImageNet.",
    ),
    (
        "efficientnet_v2_m",
        "EfficientNetV2-M",
        "Apache-2.0",
        54139356,
        208.0,
        "EfficientNetV2-M phân loại ảnh ImageNet, bản vừa của EfficientNetV2.",
    ),
    (
        "resnet101",
        "ResNet101",
        "BSD-3-Clause",
        44549160,
        170.5,
        "ResNet-101 phân loại ảnh ImageNet.",
    ),
    (
        "resnet152",
        "ResNet152",
        "BSD-3-Clause",
        60192808,
        230.5,
        "ResNet-152 phân loại ảnh ImageNet, bản sâu của ResNet.",
    ),
    (
        "convnext_base",
        "ConvNeXt-Base",
        "BSD-3-Clause",
        88591464,
        338.1,
        "ConvNeXt-Base phân loại ảnh ImageNet.",
    ),
    (
        "vit_b_16",
        "ViT-B/16",
        "BSD-3-Clause",
        86567656,
        330.3,
        "Vision Transformer Base, patch 16, phân loại ảnh ImageNet.",
    ),
    (
        "vit_b_32",
        "ViT-B/32",
        "BSD-3-Clause",
        88224232,
        336.6,
        "Vision Transformer Base, patch 32, phân loại ảnh ImageNet.",
    ),
    (
        "swin_t",
        "Swin-T",
        "BSD-3-Clause",
        28288354,
        108.2,
        "Swin Transformer Tiny phân loại ảnh ImageNet.",
    ),
    (
        "swin_s",
        "Swin-S",
        "BSD-3-Clause",
        49606258,
        189.8,
        "Swin Transformer Small phân loại ảnh ImageNet.",
    ),
    (
        "regnet_y_400mf",
        "RegNetY-400MF",
        "BSD-3-Clause",
        4344144,
        16.8,
        "RegNetY-400MF phân loại ảnh ImageNet, khoảng 400 triệu FLOPs.",
    ),
    (
        "regnet_y_800mf",
        "RegNetY-800MF",
        "BSD-3-Clause",
        6432512,
        24.8,
        "RegNetY-800MF phân loại ảnh ImageNet.",
    ),
    (
        "regnet_y_1_6gf",
        "RegNetY-1.6GF",
        "BSD-3-Clause",
        11202430,
        43.2,
        "RegNetY-1.6GF phân loại ảnh ImageNet.",
    ),
    (
        "shufflenet_v2_x1_0",
        "ShuffleNetV2-x1.0",
        "BSD-3-Clause",
        2278604,
        8.8,
        "ShuffleNet V2 x1.0 phân loại ảnh ImageNet, rất nhẹ.",
    ),
    (
        "densenet169",
        "DenseNet169",
        "BSD-3-Clause",
        14149480,
        54.7,
        "DenseNet-169 phân loại ảnh ImageNet.",
    ),
    (
        "densenet201",
        "DenseNet201",
        "BSD-3-Clause",
        20013928,
        77.4,
        "DenseNet-201 phân loại ảnh ImageNet.",
    ),
    (
        "mnasnet1_0",
        "MNASNet1.0",
        "BSD-3-Clause",
        4383312,
        16.9,
        "MNASNet 1.0 phân loại ảnh ImageNet.",
    ),
    (
        "googlenet",
        "GoogLeNet",
        "BSD-3-Clause",
        6624904,
        49.7,
        "GoogLeNet phân loại ảnh ImageNet.",
    ),
    (
        "inception_v3",
        "InceptionV3",
        "BSD-3-Clause",
        27161264,
        103.9,
        "Inception v3 phân loại ảnh ImageNet, đầu vào 299.",
    ),
]

# Official Ultralytics classify weights (ImageNet). Not seg, pose, or obb.
_ULTRA_CLS: list[tuple[str, str, str, str, int, float]] = [
    ("yolov8n-cls", "yolov8n-cls.pt", "yolov8", "n", 2719288, 5.3),
    ("yolov8s-cls", "yolov8s-cls.pt", "yolov8", "s", 6361736, 12.3),
    ("yolov8m-cls", "yolov8m-cls.pt", "yolov8", "m", 17053336, 32.7),
    ("yolo11n-cls", "yolo11n-cls.pt", "yolo11", "n", 2812104, 5.5),
    ("yolo11s-cls", "yolo11s-cls.pt", "yolo11", "s", 6724008, 13.0),
    ("yolo11m-cls", "yolo11m-cls.pt", "yolo11", "m", 11634216, 22.4),
]

# Torchvision detection, boxes only. size stays null: these are not a YOLO line.
_TV_DET: list[tuple[str, str, str, int, float, str, int, str]] = [
    (
        "fasterrcnn_mobilenet_v3_large_320_fpn",
        "Faster R-CNN MobileNetV3-Large 320",
        "fasterrcnn",
        19386354,
        74.2,
        "Faster R-CNN MobileNetV3-Large FPN, ảnh ngắn cạnh 320, hộp COCO.",
        320,
    ),
    (
        "fasterrcnn_mobilenet_v3_large_fpn",
        "Faster R-CNN MobileNetV3-Large",
        "fasterrcnn",
        19386354,
        74.2,
        "Faster R-CNN MobileNetV3-Large FPN, hộp COCO.",
        800,
    ),
    (
        "fasterrcnn_resnet50_fpn",
        "Faster R-CNN ResNet50",
        "fasterrcnn",
        41755286,
        159.7,
        "Faster R-CNN ResNet-50 FPN, hộp COCO.",
        800,
    ),
    (
        "retinanet_resnet50_fpn",
        "RetinaNet ResNet50",
        "retinanet",
        34014999,
        130.3,
        "RetinaNet ResNet-50 FPN, hộp COCO.",
        800,
    ),
    (
        "fcos_resnet50_fpn",
        "FCOS ResNet50",
        "fcos",
        32269600,
        123.6,
        "FCOS ResNet-50 FPN, phát hiện không neo, hộp COCO.",
        800,
    ),
    (
        "ssdlite320_mobilenet_v3_large",
        "SSDLite320 MobileNetV3-Large",
        "ssd",
        3440060,
        13.4,
        "SSDLite 320 MobileNetV3-Large, hộp COCO, bản nhẹ.",
        320,
    ),
    (
        "ssd300_vgg16",
        "SSD300 VGG16",
        "ssd",
        35641826,
        136.0,
        "SSD300 VGG-16, hộp COCO.",
        300,
    ),
]


def _display_name(model_id: str) -> str:
    if model_id.startswith("rtdetr-"):
        return "RT-DETR-" + model_id.split("-", 1)[1].upper()
    if model_id.startswith("yolov"):
        return "YOLO" + model_id[4:]
    if model_id.startswith("yolo"):
        return "YOLO" + model_id[4:]
    return model_id


def _detect_items() -> list[dict]:
    items = []
    for model_id, filename, family, letter, params, size_mb in _DETECT:
        size = _SIZE_FROM_LETTER[letter]
        name = _display_name(model_id)
        fallback = filename.replace("u.pt", ".pt") if filename.endswith("u.pt") else ""
        items.append(
            {
                "id": model_id,
                "name": name,
                "task": "detect",
                "params": f"{params / 1_000_000:.1f}M",
                "size_mb": size_mb,
                "license": "AGPL-3.0",
                "summary": (
                    f"{name} phát hiện vật thể cỡ {_SIZE_PHRASE[size]}, "
                    f"weight COCO chính thức của {_FAMILY_PHRASE[family]}."
                ),
                "arch": Path(filename).stem,
                "file": filename,
                "fallback": fallback,
                "imgsz": 640,
                "size": size,
                "family": family,
                "runner": "ultralytics",
            }
        )
    return items


def _cls_family(model_id: str) -> str:
    for prefix in (
        "mobilenet",
        "efficientnet",
        "resnet",
        "convnext",
        "squeezenet",
        "densenet",
        "regnet",
        "shufflenet",
        "mnasnet",
        "googlenet",
        "inception",
        "vit",
        "swin",
    ):
        if model_id.startswith(prefix):
            return prefix
    return "torchvision"


def _ultra_cls_items() -> list[dict]:
    items = []
    for model_id, filename, family, letter, params, size_mb in _ULTRA_CLS:
        size = _SIZE_FROM_LETTER[letter]
        name = _display_name(model_id)
        items.append(
            {
                "id": model_id,
                "name": name,
                "task": "classify",
                "params": f"{params / 1_000_000:.1f}M",
                "size_mb": size_mb,
                "license": "AGPL-3.0",
                "summary": (
                    f"{name} phân loại ảnh ImageNet, cỡ {_SIZE_PHRASE[size]}, "
                    f"weight chính thức của {_FAMILY_PHRASE[family]}."
                ),
                "arch": Path(filename).stem,
                "file": filename,
                "fallback": "",
                "imgsz": 224,
                "size": size,
                "family": family,
                "runner": "ultralytics",
            }
        )
    return items


def _classify_items() -> list[dict]:
    items = []
    for model_id, name, license_name, params, size_mb, summary in _CLASSIFY:
        imgsz = 299 if model_id == "inception_v3" else 224
        items.append(
            {
                "id": model_id,
                "name": name,
                "task": "classify",
                "params": f"{params / 1_000_000:.1f}M",
                "size_mb": size_mb,
                "license": license_name,
                "summary": summary,
                "arch": model_id,
                "file": "model.pt",
                "fallback": "",
                "imgsz": imgsz,
                "size": None,
                "family": _cls_family(model_id),
                "runner": "torchvision",
            }
        )
    return items


def _tv_det_items() -> list[dict]:
    items = []
    for model_id, name, family, params, size_mb, summary, imgsz in _TV_DET:
        items.append(
            {
                "id": model_id,
                "name": name,
                "task": "detect",
                "params": f"{params / 1_000_000:.1f}M",
                "size_mb": size_mb,
                "license": "BSD-3-Clause",
                "summary": summary,
                "arch": model_id,
                "file": "model.pt",
                "fallback": "",
                "imgsz": imgsz,
                "size": None,
                "family": family,
                "runner": "torchvision",
            }
        )
    return items


def _mcu_items() -> list[dict]:
    from net.mcu import catalog_items

    return catalog_items()


CATALOG: list[dict] = _detect_items() + _ultra_cls_items() + _classify_items() + _tv_det_items() + _mcu_items()
_BY_ID = {item["id"]: item for item in CATALOG}
_download_locks: dict[str, threading.Lock] = {}
_download_guard = threading.Lock()


def _item(model_id: str) -> dict:
    item = _BY_ID.get(model_id)
    if item is None:
        raise NotFound(f"Không có mô hình {model_id} trong cửa hàng")
    return item


def _weight_ready(row: dict | None) -> Path | None:
    if not row or not row.get("path"):
        return None
    try:
        path = resolve_inside_data(Path(row["path"]))
    except NotFound:
        return None
    try:
        if path.is_file() and path.stat().st_size > 0:
            return path
    except OSError:
        return None
    return None


def is_trainable(row: dict) -> bool:
    runner = runner_of(row)
    return runner == "mcu" or (runner, row["task"]) in {
        ("torchvision", "classify"), ("ultralytics", "detect"),
    }


def catalog_payload() -> dict:
    installed = {row["id"]: row for row in db.list_models()}
    models = []
    for item in CATALOG:
        row = installed.get(item["id"])
        models.append(_public(item, row if _weight_ready(row) is not None else None))
    return {"models": models}


def download(model_id: str) -> dict:
    item = _item(model_id)
    with _lock_for(model_id):
        existing = db.get_model(model_id)
        if _weight_ready(existing) is not None:
            return _public(item, existing)
        if existing is not None:
            db.delete_model(model_id)
        folder = data_dir() / "library" / model_id
        folder.mkdir(parents=True, exist_ok=True)
        try:
            if item["runner"] == "mcu":
                from net.mcu import write_initial

                path, classes = write_initial(folder / "model.pt", item["arch"])
            elif item["runner"] == "ultralytics":
                path, classes = _download_detect(folder, item)
            elif item["task"] == "detect":
                path, classes = _download_torch_detect(folder / "model.pt", item)
            else:
                path, classes = _download_classify(folder / "model.pt", item)
            if _weight_ready({"path": str(path)}) is None:
                raise RuntimeError(f"Weight {item['id']} không có trên đĩa")
        except Exception:
            current = db.get_model(model_id)
            if current is not None and _weight_ready(current) is None:
                db.delete_model(model_id)
            raise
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


def _public(item: dict, row: dict | None) -> dict:
    public = {
        "id": item["id"],
        "name": item["name"],
        "task": item["task"],
        "params": item["params"],
        "size_mb": row["size_mb"] if row else item["size_mb"],
        "license": item["license"],
        "summary": item["summary"],
        "installed": row is not None,
        "trainable": is_trainable(item),
        "imgsz": item["imgsz"],
        "size": item.get("size"),
        "family": item.get("family"),
    }
    return public


def library_payload() -> dict:
    models = []
    for row in db.list_models():
        ready = _weight_ready(row) is not None
        spec = _BY_ID.get(row["id"]) or _BY_ID.get(row["arch"])
        models.append(
            {
                "id": row["id"],
                "name": row["name"],
                "task": row["task"],
                "source": row["source"],
                "size_mb": row["size_mb"],
                "device_ready": ready,
                "trainable": is_trainable(row),
                "arch": row["arch"],
                "imgsz": row["imgsz"],
                "family": spec.get("family") if spec else None,
                "size": spec.get("size") if spec else None,
            }
        )
    return {"models": models}


def runner_of(row: dict) -> str:
    item = _BY_ID.get(row["id"])
    if item is not None:
        return str(item["runner"])
    arch = str(row.get("arch") or "")
    if arch.startswith("mcu-"):
        return "mcu"
    if arch.endswith("-cls"):
        return "ultralytics"
    if row.get("task") == "detect" and not arch.startswith(("fasterrcnn", "retinanet", "fcos", "ssd", "mcu-")):
        return "ultralytics"
    return "torchvision"


def require_model(model_id: str) -> dict:
    row = db.get_model(model_id)
    known = model_id in _BY_ID or row is not None
    if not known:
        raise NotFound(f"Không có mô hình {model_id}")
    path = _weight_ready(row)
    if path is None:
        raise NotInstalled("Chưa tải weight. Hãy tải trong cửa hàng.")
    row["path"] = str(path)
    return row


def _lock_for(model_id: str) -> threading.Lock:
    with _download_guard:
        lock = _download_locks.get(model_id)
        if lock is None:
            lock = threading.Lock()
            _download_locks[model_id] = lock
        return lock


def _download_detect(folder: Path, item: dict) -> tuple[Path, list[str]]:
    names = [item["file"]]
    if item.get("fallback") and item["fallback"] not in names:
        names.append(item["fallback"])
    errors: list[str] = []
    for filename in names:
        dest = folder / filename
        try:
            return _read_detect_file(dest)
        except FileNotFoundError as exc:
            errors.append(str(exc))
        except Exception as exc:
            if dest.is_file():
                dest.unlink()
            errors.append(f"{filename}: {exc}")
    raise RuntimeError("Không tải được weight: " + "; ".join(errors))


def _read_detect_file(dest: Path) -> tuple[Path, list[str]]:
    dest = resolve_inside_data(dest)
    if dest.is_file() and dest.stat().st_size < 1_000_000:
        dest.unlink()
    if not dest.is_file():
        _fetch_asset(dest)
    if not dest.is_file() or dest.stat().st_size < 1_000_000:
        if dest.is_file():
            dest.unlink()
        raise FileNotFoundError(dest.name)
    try:
        # Ultralytics checkpoints pickle the model, so weights_only=True cannot read class names.
        checkpoint = torch.load(dest, map_location="cpu", weights_only=False)
        model = checkpoint.get("model") if isinstance(checkpoint, dict) else None
        names = getattr(model, "names", None)
        if isinstance(names, dict) and names:
            classes = [str(names[index]) for index in sorted(names)]
        elif isinstance(names, (list, tuple)) and names:
            classes = [str(name) for name in names]
        else:
            raise ValueError(f"{dest.name} không có tên lớp")
    except FileNotFoundError:
        raise
    except Exception:
        if dest.is_file():
            dest.unlink()
        raise
    finally:
        checkpoint = None
        gc.collect()
    return dest, classes


def _fetch_asset(dest: Path) -> None:
    from ultralytics.utils.downloads import attempt_download_asset

    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    if partial.is_file():
        partial.unlink()
    try:
        got = Path(attempt_download_asset(str(dest)))
    except Exception as exc:
        if dest.is_file() and dest.stat().st_size < 1_000_000:
            dest.unlink()
        raise FileNotFoundError(dest.name) from exc
    if got.is_file() and got.resolve() != dest.resolve():
        shutil.copy2(got, dest)
    if not dest.is_file():
        cwd_file = Path.cwd() / dest.name
        if cwd_file.is_file():
            shutil.copy2(cwd_file, dest)
    if not dest.is_file():
        raise FileNotFoundError(dest.name)


def _download_torch_detect(dest: Path, item: dict) -> tuple[Path, list[str]]:
    builder, weights_enum = detection_weights(item["arch"])
    weights = weights_enum.DEFAULT
    model = builder(weights=weights)
    categories = [str(name) for name in weights.meta["categories"]]
    try:
        save_classifier(dest, model, item["arch"], categories, item["imgsz"])
    finally:
        del model
        gc.collect()
    if not dest.is_file():
        raise RuntimeError(f"Không ghi được {item['id']}")
    return dest, categories


def _download_classify(dest: Path, item: dict) -> tuple[Path, list[str]]:
    builder, weights_enum = classifier_weights(item["arch"])
    weights = weights_enum.DEFAULT
    model = builder(weights=weights)
    categories = [str(name) for name in weights.meta["categories"]]
    try:
        save_classifier(dest, model, item["arch"], categories, item["imgsz"])
    finally:
        del model
        gc.collect()
    return dest, categories
