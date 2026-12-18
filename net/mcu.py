"""Small vision nets for microcontrollers.

Input is RGB, NCHW, float32, values 0 to 1. There is no ImageNet mean or
standard deviation, so the same numbers can be reproduced on a chip.

Detectors are fully convolutional. They emit one logit per class on a grid
(stride 8). A hot cell is the object center, which is how a microcontroller
usually reads this kind of model.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from net import db
from net.datasets import class_names_from_labels, classification_samples
from net.device import autocast_dtype, configure, cpu_threads, dataloader_workers, torch_device, use_amp
from net.paths import data_dir, resolve_inside_data
from net.runs import add_metric, append_log
from net.util import NotFound

_SPECS: dict[str, dict] = {
    "mcu-cls-pico": {
        "task": "classify",
        "name": "MCU Classify Pico",
        "imgsz": 96,
        "stride": 16,
        "stem": 16,
        "blocks": ((32, 2), (48, 2), (64, 2)),
        "summary": (
            "Phân loại rất nhỏ cho vi điều khiển, ảnh 96×96. "
            "Xuất ONNX để nạp STM32 Cube.AI hoặc ESP-PPQ. Ảnh RGB từ 0 đến 1."
        ),
    },
    "mcu-cls-nano": {
        "task": "classify",
        "name": "MCU Classify Nano",
        "imgsz": 96,
        "stride": 16,
        "stem": 32,
        "blocks": ((48, 2), (64, 2), (96, 2)),
        "summary": (
            "Phân loại nhỏ cho ESP32-S3 hoặc STM32H7, ảnh 96×96, rộng hơn bản Pico. "
            "Xuất ONNX, ảnh RGB từ 0 đến 1."
        ),
    },
    "mcu-det-pico": {
        "task": "detect",
        "name": "MCU Detect Pico",
        "imgsz": 96,
        "stride": 8,
        "stem": 16,
        "blocks": ((32, 2), (64, 2)),
        "summary": (
            "Phát hiện bằng lưới ô cho vi điều khiển, ảnh 96×96, stride 8. "
            "Mỗi ô là một lớp, không hồi quy hộp. Xuất ONNX, ảnh RGB từ 0 đến 1."
        ),
    },
    "mcu-det-nano": {
        "task": "detect",
        "name": "MCU Detect Nano",
        "imgsz": 160,
        "stride": 8,
        "stem": 32,
        "blocks": ((48, 2), (64, 2), (96, 1)),
        "summary": (
            "Phát hiện lưới cho mạch mạnh hơn, ảnh 160×160, stride 8. "
            "Xuất ONNX, ảnh RGB từ 0 đến 1."
        ),
    },
}


def architectures() -> dict[str, dict]:
    return _SPECS


def describe(arch: str) -> dict | None:
    spec = _SPECS.get(arch)
    if spec is None:
        return None
    stride = _stride(spec)
    return {
        "task": spec["task"],
        "imgsz": int(spec["imgsz"]),
        "stride": stride,
        "grid": int(spec["imgsz"]) // stride,
    }


def catalog_items() -> list[dict]:
    items = []
    for arch, spec in _SPECS.items():
        probe = build(arch, 1)
        params = sum(parameter.numel() for parameter in probe.parameters())
        blob = io.BytesIO()
        torch.save({"state_dict": probe.state_dict()}, blob)
        size_mb = round(len(blob.getvalue()) / (1024 * 1024), 2)
        if params >= 1_000_000:
            count = f"{params / 1_000_000:.1f}M"
        else:
            count = f"{max(1, round(params / 1000))}K"
        items.append(
            {
                "id": arch,
                "name": spec["name"],
                "task": spec["task"],
                "params": count,
                "size_mb": size_mb,
                "license": "Apache-2.0",
                "summary": spec["summary"],
                "arch": arch,
                "file": "model.pt",
                "fallback": "",
                "imgsz": int(spec["imgsz"]),
                "size": None,
                "family": "mcu",
                "runner": "mcu",
            }
        )
    return items


def write_initial(dest: Path, arch: str) -> tuple[Path, list[str]]:
    if arch not in _SPECS:
        raise ValueError(f"Không có kiến trúc vi điều khiển {arch}")
    classes = ["object"]
    model = build(arch, len(classes))
    save_mcu(dest, model, arch, classes, int(_SPECS[arch]["imgsz"]))
    return dest, classes


def build(arch: str, n_classes: int) -> nn.Module:
    spec = _SPECS.get(arch)
    if spec is None:
        raise ValueError(f"Không có kiến trúc vi điều khiển {arch}")
    if n_classes < 1:
        raise ValueError("Cần ít nhất một lớp")
    if spec["task"] == "classify":
        model: nn.Module = _Classifier(spec, n_classes)
    else:
        model = _Detector(spec, n_classes)
    model.mcu_arch = arch  # type: ignore[attr-defined]
    model.mcu_imgsz = int(spec["imgsz"])  # type: ignore[attr-defined]
    return model


def save_mcu(path: Path, model: nn.Module, arch: str, classes: list[str], imgsz: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(
        {
            "kind": "mcu",
            "arch": arch,
            "task": _SPECS[arch]["task"],
            "state_dict": state,
            "classes": list(classes),
            "imgsz": int(imgsz),
        },
        path,
    )


def load_mcu(path: Path, device: str) -> tuple[nn.Module, list[str], int]:
    path = resolve_inside_data(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("kind") != "mcu":
        raise ValueError("Checkpoint vi điều khiển không hợp lệ")
    classes = [str(name) for name in checkpoint.get("classes") or []]
    if not classes:
        raise ValueError("Checkpoint vi điều khiển thiếu tên lớp")
    arch = str(checkpoint.get("arch") or "")
    model = build(arch, len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, classes, int(checkpoint.get("imgsz") or model.mcu_imgsz)  # type: ignore[attr-defined]


def export_onnx(weight: Path, dest: Path, imgsz: int) -> None:
    model, _classes, native = load_mcu(weight, "cpu")
    arch = str(model.mcu_arch)  # type: ignore[attr-defined]
    stride = _stride(_SPECS[arch])
    size = int(imgsz)
    if size % stride != 0 or size < stride * 2:
        raise ValueError(
            f"Ảnh xuất phải chia hết cho {stride} và không nhỏ hơn {stride * 2}. Bản này học ở {native}."
        )
    model.eval()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, size, size)
    torch.onnx.export(
        model,
        (dummy,),
        str(dest),
        dynamo=False,
        input_names=["input"],
        output_names=["logits"],
        opset_version=13,
    )


def predict(row: dict, image: Image.Image, device: str, conf: float, max_det: int) -> tuple[list[dict], list[dict]]:
    model, classes, imgsz = load_mcu(Path(row["path"]), torch_device(device))
    task = str(row.get("task") or _SPECS[str(model.mcu_arch)]["task"])  # type: ignore[attr-defined]
    return predict_loaded(model, classes, imgsz, task, image, device, conf, max_det)


def predict_loaded(
    model: nn.Module,
    classes: list[str],
    imgsz: int,
    task: str,
    image: Image.Image,
    device: str,
    conf: float,
    max_det: int,
) -> tuple[list[dict], list[dict]]:
    tensor = _prep(image, imgsz).unsqueeze(0).to(torch_device(device))
    logits = _forward(model, tensor, device)
    if task == "classify":
        return [], _classify_scores(logits, classes, conf)
    return _grid_boxes(logits, classes, conf, max_det), []


def train(run: dict, model_row: dict, dataset: dict) -> tuple[Path, list[str], int]:
    arch = str(model_row.get("arch") or "")
    spec = _SPECS.get(arch)
    if spec is None:
        raise ValueError(f"Không có kiến trúc vi điều khiển {arch}")
    if spec["task"] != dataset["task"]:
        raise ValueError("Model và dataset khác loại nhiệm vụ")
    plan = configure()
    device = run["device"]
    if device == "cpu":
        torch.set_num_threads(cpu_threads())
    append_log(run["id"], f"Runtime {plan.backend} {plan.precision} {plan.note}".strip())
    imgsz = int(spec["imgsz"])
    append_log(run["id"], f"Vi điều khiển giữ ảnh {imgsz}×{imgsz}, stride {_stride(spec)}.")
    if spec["task"] == "classify":
        return _train_classify(run, model_row, dataset, arch, imgsz)
    return _train_detect(run, model_row, dataset, arch, imgsz)


def _train_classify(run: dict, model_row: dict, dataset: dict, arch: str, imgsz: int) -> tuple[Path, list[str], int]:
    samples, classes = classification_samples(dataset["id"])
    if not samples or not classes:
        raise ValueError("Dataset phân loại chưa có ảnh đã gắn lớp")
    net, _previous, _saved = load_mcu(Path(model_row["path"]), "cpu")
    net = _adapt(net, arch, len(classes))
    append_log(run["id"], f"Fine-tune {model_row['name']}, {len(samples)} ảnh, lớp: {', '.join(classes)}")
    transform = _transform(imgsz)
    loader = DataLoader(
        _ImageLabels(samples, transform),
        batch_size=min(int(run["batch"]), len(samples)),
        shuffle=True,
        num_workers=dataloader_workers(run["device"]),
    )
    _fit(run, net, loader, nn.CrossEntropyLoss(), classes)
    dest = data_dir() / "library" / f"trained-{run['id']}" / "model.pt"
    save_mcu(dest, net.cpu(), arch, classes, imgsz)
    return dest, classes, imgsz


def _train_detect(run: dict, model_row: dict, dataset: dict, arch: str, imgsz: int) -> tuple[Path, list[str], int]:
    samples, classes = _detection_samples(dataset["id"])
    if not samples or not classes:
        raise ValueError("Dataset detect chưa có hộp")
    grid = imgsz // _stride(_SPECS[arch])
    net, _previous, _saved = load_mcu(Path(model_row["path"]), "cpu")
    net = _adapt(net, arch, len(classes))
    append_log(run["id"], f"Fine-tune {model_row['name']}, {len(samples)} ảnh, lớp: {', '.join(classes)}")
    loader = DataLoader(
        _GridLabels(samples, _transform(imgsz), len(classes), grid),
        batch_size=min(int(run["batch"]), len(samples)),
        shuffle=True,
        num_workers=dataloader_workers(run["device"]),
    )
    weight = torch.tensor(8.0)
    _fit(run, net, loader, nn.BCEWithLogitsLoss(pos_weight=weight), classes)
    dest = data_dir() / "library" / f"trained-{run['id']}" / "model.pt"
    save_mcu(dest, net.cpu(), arch, classes, imgsz)
    return dest, classes, imgsz


def _fit(run: dict, net: nn.Module, loader: DataLoader, loss_fn: nn.Module, classes: list[str]) -> None:
    device = run["device"]
    dev = torch_device(device)
    net.to(dev)
    loss_fn.to(dev)
    optimizer = torch.optim.Adam(net.parameters(), lr=float(run["lr"]))
    amp = use_amp(device)
    dtype = autocast_dtype(device)
    scaler = torch.amp.GradScaler("cuda") if amp and dtype == torch.float16 else None
    net.train()
    step = 0
    for _epoch in range(int(run["epochs"])):
        for images, targets in loader:
            images = images.to(dev)
            targets = targets.to(dev)
            optimizer.zero_grad(set_to_none=True)
            if dtype is not None and scaler is not None:
                with torch.amp.autocast("cuda", dtype=dtype):
                    loss = loss_fn(net(images), targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            elif dtype is not None:
                with torch.amp.autocast("cuda", dtype=dtype):
                    loss = loss_fn(net(images), targets)
                loss.backward()
                optimizer.step()
            else:
                loss = loss_fn(net(images), targets)
                loss.backward()
                optimizer.step()
            step += 1
            value = float(loss.detach().cpu())
            add_metric(run["id"], step, value)
            append_log(run["id"], f"step {step} loss {value:.4f}")
    if not classes:
        raise ValueError("Thiếu tên lớp")


def _detection_samples(dataset_id: str) -> tuple[list[tuple[str, list[tuple[int, float, float]]]], list[str]]:
    images = db.list_images(dataset_id)
    names = class_names_from_labels(images)
    index = {name: i for i, name in enumerate(names)}
    samples: list[tuple[str, list[tuple[int, float, float]]]] = []
    for image in images:
        boxes: list[tuple[int, float, float]] = []
        for label in image["labels"]:
            name = str(label.get("class_name", "")).strip()
            if name not in index or not all(key in label for key in ("x", "y", "w", "h")):
                continue
            cx = float(label["x"]) + float(label["w"]) / 2
            cy = float(label["y"]) + float(label["h"]) / 2
            boxes.append((index[name], cx, cy))
        if not boxes:
            continue
        try:
            path = resolve_inside_data(Path(image["path"]))
        except NotFound:
            continue
        if path.is_file():
            samples.append((str(path), boxes))
    return samples, names


def _adapt(model: nn.Module, arch: str, n_classes: int) -> nn.Module:
    fresh = build(arch, n_classes)
    if _head_out(model) == n_classes:
        return model
    copied = fresh.state_dict()
    previous = model.state_dict()
    for key, value in previous.items():
        if key in copied and tuple(copied[key].shape) == tuple(value.shape):
            copied[key] = value.detach().cpu()
    fresh.load_state_dict(copied)
    return fresh


def _head_out(model: nn.Module) -> int:
    if isinstance(model, _Classifier):
        return int(model.fc.out_features)
    if isinstance(model, _Detector):
        return int(model.head.out_channels)
    raise ValueError("Không đọc được số lớp")


def _classify_scores(logits: torch.Tensor, classes: list[str], conf: float) -> list[dict]:
    probs = torch.softmax(logits, dim=1)[0]
    k = min(5, int(probs.shape[0]))
    values, indices = torch.topk(probs, k)
    results = []
    for score, index in zip(values.tolist(), indices.tolist()):
        if float(score) < conf:
            continue
        label = classes[index] if index < len(classes) else str(index)
        results.append({"label": label, "conf": round(float(score), 4)})
    return results


def _grid_boxes(logits: torch.Tensor, classes: list[str], conf: float, max_det: int) -> list[dict]:
    scores = torch.sigmoid(logits[0])
    found = []
    class_count, grid_h, grid_w = scores.shape
    cell_w = 1.0 / grid_w
    cell_h = 1.0 / grid_h
    for class_index in range(class_count):
        for gy in range(grid_h):
            for gx in range(grid_w):
                score = float(scores[class_index, gy, gx])
                if score < conf:
                    continue
                label = classes[class_index] if class_index < len(classes) else str(class_index)
                found.append(
                    {
                        "label": label,
                        "conf": round(score, 4),
                        "x": round(gx * cell_w, 6),
                        "y": round(gy * cell_h, 6),
                        "w": round(cell_w, 6),
                        "h": round(cell_h, 6),
                    }
                )
    found.sort(key=lambda item: item["conf"], reverse=True)
    return found[: max(1, max_det)]


def _forward(model: nn.Module, batch: torch.Tensor, device: str) -> torch.Tensor:
    model.eval()
    dtype = autocast_dtype(device)
    with torch.inference_mode():
        if dtype is not None:
            with torch.autocast(device_type="cuda", dtype=dtype):
                return model(batch)
        return model(batch)


def _prep(image: Image.Image, imgsz: int) -> torch.Tensor:
    resized = image.convert("RGB").resize((imgsz, imgsz))
    array = torch.from_numpy(np.array(resized)).permute(2, 0, 1).float() / 255.0
    return array


def _transform(imgsz: int):
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((imgsz, imgsz)),
            transforms.ToTensor(),
        ]
    )


class _ImageLabels(Dataset):
    def __init__(self, samples: list[tuple[str, int]], transform) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as handle:
            image = handle.convert("RGB")
        return self.transform(image), label


class _GridLabels(Dataset):
    def __init__(self, samples, transform, class_count: int, grid: int) -> None:
        self.samples = samples
        self.transform = transform
        self.class_count = class_count
        self.grid = grid

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, boxes = self.samples[index]
        with Image.open(path) as handle:
            image = handle.convert("RGB")
        target = torch.zeros(self.class_count, self.grid, self.grid)
        for class_index, cx, cy in boxes:
            gx = min(self.grid - 1, max(0, int(float(cx) * self.grid)))
            gy = min(self.grid - 1, max(0, int(float(cy) * self.grid)))
            if 0 <= class_index < self.class_count:
                target[class_index, gy, gx] = 1
        return self.transform(image), target


class _Classifier(nn.Module):
    def __init__(self, spec: dict, n_classes: int) -> None:
        super().__init__()
        self.backbone = _backbone(spec)
        channels = _out_channels(spec)
        self.fc = nn.Linear(channels, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = x.mean(dim=(2, 3))
        return self.fc(x)


class _Detector(nn.Module):
    def __init__(self, spec: dict, n_classes: int) -> None:
        super().__init__()
        self.backbone = _backbone(spec)
        channels = _out_channels(spec)
        self.head = nn.Conv2d(channels, n_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


class _ConvGNReLU(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.norm = nn.GroupNorm(_groups(cout), cout)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class _DwBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False)
        self.dw_norm = nn.GroupNorm(_groups(cin), cin)
        self.pw = nn.Conv2d(cin, cout, 1, bias=False)
        self.pw_norm = nn.GroupNorm(_groups(cout), cout)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.dw_norm(self.dw(x)))
        return self.act(self.pw_norm(self.pw(x)))


def _backbone(spec: dict) -> nn.Sequential:
    layers: list[nn.Module] = [_ConvGNReLU(3, int(spec["stem"]), 2)]
    cin = int(spec["stem"])
    for cout, stride in spec["blocks"]:
        layers.append(_DwBlock(cin, int(cout), int(stride)))
        cin = int(cout)
    return nn.Sequential(*layers)


def _out_channels(spec: dict) -> int:
    if spec["blocks"]:
        return int(spec["blocks"][-1][0])
    return int(spec["stem"])


def _stride(spec: dict) -> int:
    stride = 2
    for _channels, block_stride in spec["blocks"]:
        stride *= int(block_stride)
    if stride != int(spec["stride"]):
        raise ValueError(f"Stride của {spec.get('name', '')} không khớp")
    return stride


def _groups(channels: int) -> int:
    if channels % 8 == 0:
        return 8
    return 1


for _spec in _SPECS.values():
    _stride(_spec)
