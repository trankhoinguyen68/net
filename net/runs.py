from __future__ import annotations

import copy
import threading

from net import db
from net.device import device_info
from net.presets import resolve_hyperparams
from net.util import new_id, now_iso

_lock = threading.Lock()
_runs: dict[str, dict] = {}


def load_runs() -> None:
    with _lock:
        _runs.clear()
        for row in db.list_runs():
            _runs[row["id"]] = row


def recover_interrupted() -> None:
    with _lock:
        for run in list(_runs.values()):
            if run["status"] in {"queued", "running"}:
                run["status"] = "error"
                run["error"] = "Tiến trình dừng trước khi chạy xong."
                line = "Tiến trình dừng trước khi chạy xong."
                run["log"] = f"{run['log']}\n{line}".strip() if run["log"] else line
                db.save_run(run)


def create_run(
    *,
    model_id: str,
    dataset_id: str,
    project_id: str,
    preset: str,
    task: str,
    epochs: int | None,
    batch: int | None,
    imgsz: int | None,
    lr: float | None,
) -> dict:
    info = device_info()
    hyper = resolve_hyperparams(
        preset=preset,
        device=info["device"],
        task=task,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        lr=lr,
    )
    run = {
        "id": new_id(),
        "model_id": model_id,
        "dataset_id": dataset_id,
        "project_id": project_id or "",
        "preset": preset,
        "status": "queued",
        "device": info["device"],
        "device_name": info["device_name"],
        "epochs": hyper["epochs"],
        "batch": hyper["batch"],
        "imgsz": hyper["imgsz"],
        "lr": hyper["lr"],
        "metrics": [],
        "log": "",
        "error": None,
        "created_at": now_iso(),
    }
    with _lock:
        _runs[run["id"]] = run
        db.save_run(run)
        return copy.deepcopy(run)


def get_run(run_id: str) -> dict | None:
    with _lock:
        run = _runs.get(run_id)
        if run is None:
            return None
        return copy.deepcopy(run)


def list_runs() -> list[dict]:
    with _lock:
        rows = sorted(_runs.values(), key=lambda item: item["created_at"], reverse=True)
        return [copy.deepcopy(item) for item in rows]


def public_run(run: dict) -> dict:
    payload = {
        "id": run["id"],
        "model_id": run["model_id"],
        "dataset_id": run["dataset_id"],
        "project_id": run.get("project_id") or "",
        "preset": run["preset"],
        "status": run["status"],
        "device": run["device"],
        "device_name": run["device_name"],
        "epochs": run["epochs"],
        "batch": run["batch"],
        "imgsz": run["imgsz"],
        "lr": run["lr"],
        "metrics": run["metrics"],
        "log": run["log"],
        "created_at": run["created_at"],
    }
    if run.get("error"):
        payload["error"] = run["error"]
    return payload


def append_log(run_id: str, line: str) -> None:
    text = line.replace("\r", "").rstrip("\n")
    if not text:
        return
    with _lock:
        run = _runs.get(run_id)
        if run is None:
            return
        run["log"] = f"{run['log']}\n{text}" if run["log"] else text
        db.save_run(run)


def add_metric(run_id: str, step: int, loss: float) -> None:
    with _lock:
        run = _runs.get(run_id)
        if run is None:
            return
        run["metrics"].append({"step": int(step), "loss": round(float(loss), 6)})
        db.save_run(run)


def set_status(run_id: str, status: str, error: str | None = None) -> None:
    with _lock:
        run = _runs.get(run_id)
        if run is None:
            return
        run["status"] = status
        run["error"] = error
        db.save_run(run)
