from __future__ import annotations

import math
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from net import db, mcu
from net.catalog import require_model, runner_of
from net.datasets import classification_samples, require_dataset
from net.device import device_info
from net.presets import resolve_hyperparams
from net.runs import checkpoint_path, create_run, get_run, public_run, transition
from net.training import _require_trainable, get_trainer
from net.util import NotFound

router = APIRouter(prefix="/api/runs")


class RunIn(BaseModel):
    model_id: str
    dataset_id: str
    project_id: str | None = None
    preset: Literal["fast", "standard", "custom"]
    epochs: int | None = None
    batch: int | None = None
    imgsz: int | None = None
    lr: float | None = None


@router.post("/preview")
def preview(body: RunIn) -> dict:
    model = require_model(body.model_id)
    dataset = require_dataset(body.dataset_id)
    task = dataset["task"]
    if model["task"] != task:
        raise ValueError("Model và dataset khác loại nhiệm vụ")
    _require_trainable(model)
    project_id = (body.project_id or "").strip()
    if project_id and db.get_project(project_id) is None:
        raise NotFound("Không thấy project")
    runner = runner_of(model)
    arch = model["arch"]
    info = device_info()
    hyper = resolve_hyperparams(
        preset=body.preset, device=info["device"], task=task, epochs=body.epochs,
        batch=body.batch, imgsz=body.imgsz, lr=body.lr,
    )
    if runner == "mcu":
        spec = mcu.describe(arch)
        if not spec or spec["task"] != task:
            raise ValueError("Kiến trúc MCU không hợp lệ")
        hyper["imgsz"] = spec["imgsz"]
    elif arch.startswith("vit_"):
        hyper["imgsz"] = 224
    elif arch == "inception_v3" and hyper["imgsz"] < 75:
        raise ValueError("Inception cần ảnh từ 75 px")
    elif runner == "ultralytics":
        if hyper["imgsz"] % 32:
            raise ValueError("Kích thước ảnh phát hiện phải chia hết cho 32")
        if arch.startswith("rtdetr") and hyper["imgsz"] < 256:
            if body.preset == "custom":
                raise ValueError("RT-DETR cần ảnh từ 256 px")
            hyper["imgsz"] = 256
    if task == "classify":
        samples, classes = classification_samples(dataset["id"])
        if len({label for _, label in samples}) < 2:
            raise ValueError("Phân loại cần ảnh đã gắn nhãn của ít nhất hai lớp")
    else:
        samples, classes = mcu._detection_samples(dataset["id"])
        if not samples:
            raise ValueError("Dataset detect chưa có ảnh gắn hộp")
    count = len(samples)
    if runner == "ultralytics":
        if count < 2:
            raise ValueError("Cần ít nhất hai ảnh có hộp để chia tập train và kiểm định")
        count -= max(1, count // 5)  # materialize_detect holds out the last fifth
    hyper["batch"] = min(count, hyper["batch"])
    return {
        "model_id": model["id"], "dataset_id": dataset["id"], "project_id": project_id,
        "preset": body.preset, "device": info["device"], "device_name": info["device_name"],
        "runner": runner, "pausable": runner != "ultralytics",
        "auto_batch": body.preset != "custom" or body.batch is None,
        "samples": count, "class_count": len(classes),
        "total_steps": math.ceil(count / hyper["batch"]) * hyper["epochs"],
        **hyper,
    }


def start_run(body: RunIn) -> dict:
    run = create_run(**preview(body))
    get_trainer().submit(run["id"])
    return public_run(run)


@router.post("/{run_id}/pause")
def pause(run_id: str) -> dict:
    return public_run(transition(run_id, {"queued", "running"}, "pausing"))


@router.post("/{run_id}/resume")
def resume(run_id: str) -> dict:
    run = get_run(run_id)
    if not run:
        raise NotFound("Không thấy lần chạy")
    if run["status"] != "paused" or not checkpoint_path(run_id).is_file():
        raise ValueError("Không có checkpoint tạm dừng")
    if run["device"] != device_info()["device"]:
        raise ValueError("Hãy chọn lại thiết bị gốc để tiếp tục")
    require_model(run["model_id"])
    require_dataset(run["dataset_id"])
    queued = transition(run_id, {"paused"}, "queued")
    get_trainer().submit(run_id)
    return public_run(queued)
