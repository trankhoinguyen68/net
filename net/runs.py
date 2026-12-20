from __future__ import annotations

import copy
import math
import threading
from pathlib import Path

from net import db
from net.paths import data_dir
from net.util import NotFound, new_id, now_iso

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
            if run["status"] in {"queued", "running", "pausing"}:
                run["status"] = "error"
                run["error"] = "Tiến trình dừng trước khi chạy xong."
                line = "Tiến trình dừng trước khi chạy xong."
                run["log"] = f"{run['log']}\n{line}".strip() if run["log"] else line
                db.save_run(run)


def create_run(*, model_id: str, dataset_id: str, project_id: str, preset: str,
               device: str, device_name: str, epochs: int, batch: int, imgsz: int,
               lr: float, **plan) -> dict:
    run = {
        "id": new_id(),
        "model_id": model_id,
        "dataset_id": dataset_id,
        "project_id": project_id or "",
        "preset": preset,
        "status": "queued",
        "device": device,
        "device_name": device_name,
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "lr": lr,
        "plan": plan,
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
        **run.get("plan", {}),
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


def add_metric(run_id: str, step: int, loss: float, **extras) -> None:
    if not math.isfinite(loss):
        raise ValueError("Loss không hữu hạn. Hãy giảm lr.")
    with _lock:
        run = _runs.get(run_id)
        if run is None:
            return
        run["metrics"].append({"step": int(step), "loss": round(float(loss), 6), **extras})
        db.save_run(run)


def record_map(run_id: str, score: float) -> None:
    with _lock:
        run = _runs.get(run_id)
        if run and run["metrics"] and math.isfinite(score):
            run["metrics"][-1]["map50_95"] = score
            db.save_run(run)


def checkpoint_path(run_id: str) -> Path:
    return data_dir() / "runs" / run_id / "pause.pt"


def transition(run_id: str, allowed: set[str], status: str) -> dict:
    with _lock:
        run = _runs.get(run_id)
        if not run:
            raise NotFound("Không thấy lần chạy")
        if run["status"] not in allowed:
            raise ValueError(f"Trạng thái không phù hợp: {run['status']}")
        if status == "running" and run["status"] == "pausing":
            return copy.deepcopy(run)  # pause arrived before the worker dequeued it
        if status in {"pausing", "queued"} and not run["plan"].get("pausable"):
            raise ValueError("Lần chạy này không hỗ trợ tạm dừng")
        run["status"] = status
        db.save_run(run)
        return copy.deepcopy(run)


def pause_requested(run_id: str) -> bool:
    with _lock:
        return _runs.get(run_id, {}).get("status") == "pausing"


def reduce_auto_batch(run_id: str) -> dict | None:
    with _lock:
        run = _runs[run_id]
        plan = run["plan"]
        if (run["metrics"] or run["batch"] <= 1 or not plan["auto_batch"]
                or not plan["pausable"] or checkpoint_path(run_id).exists()):
            return None
        run["batch"] //= 2
        plan["total_steps"] = math.ceil(plan["samples"] / run["batch"]) * run["epochs"]
        db.save_run(run)
        return copy.deepcopy(run)


def set_status(run_id: str, status: str, error: str | None = None) -> None:
    with _lock:
        run = _runs.get(run_id)
        if run is None:
            return
        run["status"] = status
        run["error"] = error
        db.save_run(run)
