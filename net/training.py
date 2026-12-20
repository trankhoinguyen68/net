from __future__ import annotations

import gc
import logging
import queue
import re
import shutil
import threading
import traceback
from contextlib import nullcontext
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from net import db
from net.catalog import is_trainable, require_model, runner_of
from net.datasets import classification_samples, materialize_detect, require_dataset
from net.device import autocast_dtype, cpu_threads, dataloader_workers, runtime_plan, torch_device, use_amp, yolo_device
from net.paths import data_dir
from net.runs import (
    add_metric, append_log, checkpoint_path, get_run, pause_requested,
    record_map, reduce_auto_batch, set_status, transition,
)
from net.util import now_iso
from net.weights import adapt_classifier, file_size_mb, load_classifier, save_classifier

logger = logging.getLogger("net.train")
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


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
        if self.transform is not None:
            image = self.transform(image)
        return image, label


class _RunLogHandler(logging.Handler):
    def __init__(self, run_id: str) -> None:
        super().__init__(level=logging.INFO)
        self.run_id = run_id

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = _ANSI.sub("", record.getMessage()).strip()
            if message:
                append_log(self.run_id, message)
        except Exception:
            return


class Trainer:
    def __init__(self) -> None:
        self._queue: queue.Queue[str] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._loop, name="net-trainer", daemon=True)
            self._thread.start()

    def submit(self, run_id: str) -> None:
        self.start()
        self._queue.put(run_id)

    def _loop(self) -> None:
        while True:
            run_id = self._queue.get()
            try:
                execute_run(run_id)
            except Exception:
                logger.exception("train failed %s", run_id)
                try:
                    append_log(run_id, traceback.format_exc())
                    set_status(run_id, "error", error="Huấn luyện thất bại")
                except Exception:
                    logger.exception("could not record failure")


_trainer: Trainer | None = None


def get_trainer() -> Trainer:
    global _trainer
    if _trainer is None:
        _trainer = Trainer()
    return _trainer


def _require_trainable(model: dict) -> None:
    if is_trainable(model):
        return
    if model["task"] == "classify":
        raise ValueError("Huấn luyện phân loại hiện hỗ trợ weight torchvision, không phải YOLO-cls")
    raise ValueError("Huấn luyện phát hiện hiện hỗ trợ YOLO và RT-DETR")


def _as_logits(output):
    if torch.is_tensor(output):
        return output
    logits = getattr(output, "logits", None)
    if torch.is_tensor(logits):
        return logits
    if isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
        return output[0]
    raise ValueError("Mô hình không trả về logits")


class _Paused(Exception):
    pass


def execute_run(run_id: str) -> None:
    run = get_run(run_id)
    if run is None or run["status"] not in {"queued", "pausing"}:
        return
    run = transition(run_id, {"queued", "pausing"}, "running")
    append_log(run_id, f"Bắt đầu trên {run['device']} ({run['device_name']})")
    try:
        model = require_model(run["model_id"])
        dataset = require_dataset(run["dataset_id"])
        if model["task"] != dataset["task"]:
            raise ValueError("Model và dataset khác loại nhiệm vụ")
        _require_trainable(model)
        imgsz = int(run["imgsz"])
        while True:
            try:
                if runner_of(model) == "mcu":
                    from net.mcu import train as train_mcu

                    weights, classes, imgsz = train_mcu(run, model, dataset)
                elif dataset["task"] == "classify":
                    weights, classes = train_classify(run, model, dataset)
                else:
                    weights, classes = train_detect(run, model, dataset)
                break
            except torch.cuda.OutOfMemoryError:
                retry = reduce_auto_batch(run_id) if run["device"] == "cuda" else None
                if retry is None:
                    raise RuntimeError("Không đủ bộ nhớ. Hãy giảm batch hoặc kích thước ảnh.") from None
                run = retry
            # Release the failed attempt's traceback and tensors before retrying.
            gc.collect()
            torch.cuda.empty_cache()
            append_log(run_id, f"Thiếu VRAM, thử lại với batch {run['batch']}")
        arch = str(model.get("arch") or "")
        if not arch:
            arch = "yolov8n" if dataset["task"] == "detect" else "mobilenet_v3_small"
        trained_id = f"trained-{run_id}"
        db.save_model(
            {
                "id": trained_id,
                "name": f"{model['name']} · {dataset['name']}",
                "task": dataset["task"],
                "source": "trained",
                "size_mb": file_size_mb(weights),
                "path": str(weights),
                "device_ready": True,
                "classes": classes,
                "imgsz": imgsz,
                "arch": arch,
                "created_at": now_iso(),
            }
        )
        append_log(run_id, f"Đã lưu mô hình {trained_id}")
        set_status(run_id, "done")
        try:
            checkpoint_path(run_id).unlink(missing_ok=True)
        except OSError:
            logger.warning("Cannot remove checkpoint %s", run_id)
    except _Paused:
        append_log(run_id, "Đã lưu checkpoint")
        set_status(run_id, "paused")
    except Exception as exc:
        append_log(run_id, traceback.format_exc())
        set_status(run_id, "error", error=str(exc) or exc.__class__.__name__)


def train_classify(run: dict, model_row: dict, dataset: dict) -> tuple[Path, list[str]]:
    import torch.nn as nn
    from torchvision import transforms

    device = run["device"]
    plan = runtime_plan()
    if device == "cpu":
        torch.set_num_threads(cpu_threads())
    append_log(run["id"], f"Runtime {plan.backend} {plan.precision} {plan.note}".strip())
    samples, classes = classification_samples(dataset["id"])
    if not samples or not classes:
        raise ValueError("Dataset phân loại chưa có ảnh đã gắn lớp")
    if runner_of(model_row) == "ultralytics":
        raise ValueError("Huấn luyện phân loại hiện hỗ trợ weight torchvision")
    append_log(
        run["id"],
        f"Fine-tune {model_row['name']}, {len(samples)} ảnh, lớp: {', '.join(classes)}",
    )
    effective_batch = min(run["batch"], len(samples))
    if effective_batch != run["batch"]:
        append_log(run["id"], f"Batch thực tế {effective_batch} vì dataset nhỏ hơn preset {run['batch']}")
    net, previous, _imgsz = load_classifier(Path(model_row["path"]), "cpu")
    net = adapt_classifier(net, classes, previous)
    transform = transforms.Compose(
        [
            transforms.Resize((run["imgsz"], run["imgsz"])),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    aux_heads = {}
    if hasattr(net, "aux_logits"):
        net.aux_logits = False
        for key in ("AuxLogits", "aux1", "aux2"):
            if hasattr(net, key):
                # Training forwards can still call these incompatible auxiliary heads.
                aux_heads[key] = getattr(net, key)
                setattr(net, key, None)
    fit_native(run, net, _ImageLabels(samples, transform), nn.CrossEntropyLoss(), classes)
    for key, head in aux_heads.items():
        setattr(net, key, head)
    dest = data_dir() / "library" / f"trained-{run['id']}" / "model.pt"
    save_classifier(dest, net.cpu(), str(model_row.get("arch") or "mobilenet_v3_small"), classes, run["imgsz"])
    return dest, classes


def fit_native(run: dict, net, dataset, loss_fn, classes: list[str]) -> None:
    run_id = run["id"]
    device = run["device"]
    dev = torch_device(device)
    net.to(dev)
    loss_fn.to(dev)
    optimizer = torch.optim.Adam(net.parameters(), lr=run["lr"])
    amp = use_amp(device)
    dtype = autocast_dtype(device)
    scaler = torch.amp.GradScaler("cuda") if amp and dtype == torch.float16 else None
    step = 0
    batch = min(run["batch"], len(dataset))
    steps = (len(dataset) + batch - 1) // batch
    path = checkpoint_path(run_id)
    if path.is_file():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["classes"] != classes or state["samples"] != dataset.samples:
            raise ValueError("Ảnh hoặc nhãn đã thay đổi sau khi tạm dừng")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scaler is not None and state["scaler"] is not None:
            scaler.load_state_dict(state["scaler"])
        step = state["step"]
        del state
        append_log(run_id, f"Tiếp tục từ bước {step}")
    net.train()
    for epoch in range(step // steps, run["epochs"]):
        # Repeat the same permutation on resume without reading completed batches.
        seed = int.from_bytes(run_id.encode()[:4], "little") + epoch
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed)).tolist()
        loader = DataLoader(
            dataset, batch_size=batch, sampler=order[(step % steps) * batch:],
            num_workers=dataloader_workers(device), pin_memory=device == "cuda",
        )
        for images, targets in loader:
            images = images.to(dev)
            targets = targets.to(dev)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=dtype) if dtype else nullcontext():
                logits = _as_logits(net(images))
                loss = loss_fn(logits, targets)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            step += 1
            value = float(loss.detach().cpu())
            extras = {}
            if targets.ndim == 1:
                extras["accuracy"] = float((logits.argmax(1) == targets).float().mean())
            add_metric(run_id, step, value, epoch=epoch + 1, **extras)
            append_log(run_id, f"epoch {epoch + 1} step {step} loss {value:.4f}")
            if pause_requested(run_id):
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                torch.save({
                    "step": step, "classes": classes, "samples": dataset.samples,
                    "model": net.state_dict(), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict() if scaler is not None else None,
                }, tmp)
                tmp.replace(path)
                raise _Paused


def train_detect(run: dict, model_row: dict, dataset: dict) -> tuple[Path, list[str]]:
    from ultralytics import YOLO, settings as yolo_settings

    try:
        yolo_settings.update({"sync": False})
    except Exception:
        pass

    device = run["device"]
    plan = runtime_plan()
    append_log(run["id"], f"Runtime {plan.backend} {plan.precision} {plan.note}".strip())
    work = data_dir() / "runs" / run["id"]
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    yaml_path, classes, count = materialize_detect(dataset["id"], work / "data")
    append_log(run["id"], f"Huấn luyện {model_row['name']}, {count} ảnh, lớp: {', '.join(classes)}")
    base = work / "base.pt"
    shutil.copy2(model_row["path"], base)
    if str(model_row.get("arch", "")).startswith("rtdetr"):
        from ultralytics import RTDETR
        model = RTDETR(str(base))
    else:
        model = YOLO(str(base))
    try:
        inner = getattr(model, "model", None)
        if inner is not None and hasattr(inner, "to"):
            inner.to(torch_device(device))
    except Exception:
        logger.debug("could not move YOLO module before train", exc_info=True)

    state = {"step": 0}

    def on_batch(trainer) -> None:
        try:
            raw = getattr(trainer, "loss", None)
            if raw is None:
                raw = getattr(trainer, "tloss", None)
            if raw is None:
                return
            if hasattr(raw, "detach"):
                value = float(raw.detach().float().sum().cpu())
            else:
                value = float(sum(raw) if isinstance(raw, (list, tuple)) else raw)
            state["step"] += 1
            add_metric(run["id"], state["step"], value, epoch=trainer.epoch + 1)
            append_log(run["id"], f"step {state['step']} loss {value:.4f}")
        except Exception as exc:
            append_log(run["id"], f"Không đọc được loss: {exc}")

    def on_epoch(trainer) -> None:
        score = (getattr(trainer, "metrics", None) or {}).get("metrics/mAP50-95(B)")
        if score is not None:
            record_map(run["id"], float(score))

    model.add_callback("on_train_batch_end", on_batch)
    model.add_callback("on_fit_epoch_end", on_epoch)
    handler = _RunLogHandler(run["id"])
    ultra_logger = logging.getLogger("ultralytics")
    ultra_logger.addHandler(handler)
    batch = run["batch"] if count >= run["batch"] else max(1, count)
    if batch != run["batch"]:
        append_log(run["id"], f"Batch thực tế {batch} vì dataset nhỏ hơn preset {run['batch']}")
    try:
        _fit_yolo(model, yaml_path, run, work, batch)
    finally:
        ultra_logger.removeHandler(handler)
    weights = _find_weights(work)
    dest = data_dir() / "library" / f"trained-{run['id']}" / "model.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(weights, dest)
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return dest, classes


def _fit_yolo(model, yaml_path: Path, run: dict, work: Path, batch: int) -> None:
    device = run["device"]
    kwargs = {
        "data": str(yaml_path),
        "epochs": run["epochs"],
        "imgsz": run["imgsz"],
        "batch": batch,
        "lr0": run["lr"],
        "device": yolo_device(device),
        "workers": dataloader_workers(device),
        "amp": use_amp(device),
        "project": str(work),
        "name": "train",
        "exist_ok": True,
        "plots": False,
        "verbose": True,
        "cache": False,
        "pretrained": True,
        "val": True,
        "save": True,
        "patience": max(run["epochs"], 1),
        "mosaic": 0.0,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "fliplr": 0.0,
        "flipud": 0.0,
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.0,
        "degrees": 0.0,
        "translate": 0.0,
        "scale": 0.0,
        "shear": 0.0,
        "perspective": 0.0,
        "erasing": 0.0,
        "close_mosaic": 0,
        "seed": 0,
        "deterministic": False,
        "rect": False,
        "warmup_epochs": 0.0,
        "optimizer": "AdamW",
    }
    try:
        model.train(**kwargs)
    except TypeError as exc:
        append_log(run["id"], f"Tham số train không khớp, thử bộ rút gọn: {exc}")
        model.train(
            data=str(yaml_path),
            epochs=run["epochs"],
            imgsz=run["imgsz"],
            batch=batch,
            lr0=run["lr"],
            device=kwargs["device"],
            workers=kwargs["workers"],
            amp=kwargs["amp"],
            project=str(work),
            name="train",
            exist_ok=True,
            plots=False,
            verbose=True,
        )


def _find_weights(work: Path) -> Path:
    best = work / "train" / "weights" / "best.pt"
    last = work / "train" / "weights" / "last.pt"
    if best.is_file():
        return best
    if last.is_file():
        return last
    found = list(work.rglob("best.pt")) or list(work.rglob("last.pt"))
    if not found:
        raise RuntimeError("Không thấy file weights sau huấn luyện")
    return found[0]
