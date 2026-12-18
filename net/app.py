from __future__ import annotations

import asyncio
import io
import json
import math
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from PIL import Image
from pydantic import BaseModel

from net import db
from net.catalog import _weight_ready, catalog_payload, download, library_payload
from net.util import NotFound, NotInstalled, ReadOnlyDataset
from net.datasets import (
    add_images,
    create_empty_dataset,
    dataset_detail,
    ensure_samples,
    image_file,
    import_zip,
    list_dataset_summaries,
    remove_image,
    require_dataset,
    set_labels,
)
from net.inference import infer_image
from net.packages import (
    create_package,
    load_packages,
    package_file,
    public_package,
    recover_interrupted as recover_packages,
    require_package,
)
from net.packages import get_packager
from net.paths import prepare_runtime
from net.runs import create_run, get_run, list_runs, load_runs, public_run
from net.runs import recover_interrupted as recover_runs
from net.settings import read_token, settings_payload
from net.training import get_trainer
from net import __version__


class UTF8JSONResponse(JSONResponse):
    def render(self, content) -> bytes:
        return json.dumps(content, ensure_ascii=False).encode("utf-8")


class ProjectIn(BaseModel):
    name: str
    notes: str | None = None


class RunIn(BaseModel):
    model_id: str
    dataset_id: str
    project_id: str | None = None
    preset: Literal["fast", "standard", "custom"]
    epochs: int | None = None
    batch: int | None = None
    imgsz: int | None = None
    lr: float | None = None


class LabelsIn(BaseModel):
    labels: list


class PackageIn(BaseModel):
    model_id: str
    format: Literal["onnx", "pt", "net"]
    imgsz: int
    include_labels: bool


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        prepare_runtime()
        db.init_db()
        read_token()
        ensure_samples()
        load_runs()
        recover_runs()
        load_packages()
        recover_packages()
        get_trainer().start()
        get_packager().start()
        yield

    app = FastAPI(title="Nét", version=__version__, lifespan=lifespan, default_response_class=UTF8JSONResponse)

    @app.middleware("http")
    async def _require_lan_token(request: Request, call_next):
        path = request.url.path
        open_health = request.method == "GET" and path == "/api/health"
        if path.startswith("/api/") and not open_health and not _is_loopback(request):
            try:
                _bearer(request.headers.get("authorization"))
            except HTTPException as exc:
                return UTF8JSONResponse(
                    {"detail": exc.detail},
                    status_code=exc.status_code,
                    headers={"WWW-Authenticate": "Bearer"},
                )
        return await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(NotFound)
    async def _not_found(_request: Request, exc: NotFound):
        return UTF8JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(ReadOnlyDataset)
    async def _readonly(_request: Request, exc: ReadOnlyDataset):
        return UTF8JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(NotInstalled)
    async def _not_installed(_request: Request, exc: NotInstalled):
        return UTF8JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(ValueError)
    async def _value(_request: Request, exc: ValueError):
        return UTF8JSONResponse({"detail": str(exc)}, status_code=400)

    @app.get("/api/health")
    def health():
        from net.device import device_info

        info = device_info()
        return {"ok": True, **info}

    @app.get("/api/catalog")
    def catalog():
        return catalog_payload()

    @app.post("/api/catalog/{model_id}/download")
    def catalog_download(model_id: str):
        try:
            return download(model_id)
        except NotFound:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Không tải được weight: {exc}") from exc

    @app.get("/api/library")
    def library():
        return library_payload()

    @app.get("/api/projects")
    def projects():
        rows = db.list_projects()
        return {
            "projects": [
                {"id": row["id"], "name": row["name"], "notes": row["notes"], "created_at": row["created_at"]}
                for row in rows
            ]
        }

    @app.post("/api/projects")
    def create_project(body: ProjectIn):
        name = body.name.strip()
        if not name:
            raise ValueError("Thiếu tên project")
        from net.util import new_id, now_iso

        row = {"id": new_id(), "name": name, "notes": (body.notes or "").strip(), "created_at": now_iso()}
        db.save_project(row)
        return row

    @app.get("/api/datasets")
    def datasets():
        return {"datasets": list_dataset_summaries()}

    @app.post("/api/datasets")
    async def create_dataset(request: Request):
        content_type = request.headers.get("content-type", "")
        if "application/json" in content_type:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("Body phải là JSON object")
            return create_empty_dataset(str(body.get("name", "")), str(body.get("task", "")))
        form = await request.form()
        upload = form.get("file")
        name = str(form.get("name") or "")
        task = str(form.get("task") or "")
        if upload is None or not hasattr(upload, "read"):
            raise ValueError("Thiếu file zip")
        payload = await upload.read()
        return import_zip(name, task, payload)

    @app.get("/api/datasets/{dataset_id}")
    def dataset_one(dataset_id: str):
        return dataset_detail(require_dataset(dataset_id))

    @app.post("/api/datasets/{dataset_id}/images")
    async def upload_images(dataset_id: str, files: list[UploadFile] = File(...)):
        payload = []
        for item in files:
            payload.append((item.filename or "image", await item.read()))
        return add_images(dataset_id, payload)

    @app.get("/api/datasets/{dataset_id}/images/{image_id}")
    def download_image(dataset_id: str, image_id: str):
        return FileResponse(image_file(dataset_id, image_id))

    @app.put("/api/datasets/{dataset_id}/images/{image_id}/labels")
    def put_labels(dataset_id: str, image_id: str, body: LabelsIn):
        return set_labels(dataset_id, image_id, body.labels)

    @app.delete("/api/datasets/{dataset_id}/images/{image_id}")
    def delete_image(dataset_id: str, image_id: str):
        remove_image(dataset_id, image_id)
        return Response(status_code=204)

    @app.post("/api/runs")
    def start_run(body: RunIn):
        from net.catalog import require_model

        model = require_model(body.model_id)
        dataset = require_dataset(body.dataset_id)
        if model["task"] != dataset["task"]:
            raise ValueError("Model và dataset khác loại nhiệm vụ")
        project_id = (body.project_id or "").strip()
        if project_id and db.get_project(project_id) is None:
            raise NotFound("Không thấy project")
        run = create_run(
            model_id=model["id"],
            dataset_id=dataset["id"],
            project_id=project_id,
            preset=body.preset,
            task=dataset["task"],
            epochs=body.epochs,
            batch=body.batch,
            imgsz=body.imgsz,
            lr=body.lr,
        )
        get_trainer().submit(run["id"])
        current = get_run(run["id"]) or run
        return public_run(current)

    @app.get("/api/runs")
    def runs():
        return {"runs": [public_run(run) for run in list_runs()]}

    @app.get("/api/runs/{run_id}")
    def run_one(run_id: str):
        run = get_run(run_id)
        if run is None:
            raise NotFound("Không thấy lần chạy")
        return public_run(run)

    @app.get("/api/runs/{run_id}/events")
    async def run_events(run_id: str):
        if get_run(run_id) is None:
            raise NotFound("Không thấy lần chạy")

        async def generate():
            sent_lines = 0
            sent_metrics = 0
            last_status = None
            ticks = 0
            while True:
                run = get_run(run_id)
                if run is None:
                    break
                lines = run["log"].splitlines() if run["log"] else []
                metrics = run["metrics"]
                for line in lines[sent_lines:]:
                    yield _sse("log", line + "\n")
                sent_lines = len(lines)
                for metric in metrics[sent_metrics:]:
                    yield _sse("metric", json.dumps(metric, ensure_ascii=False))
                sent_metrics = len(metrics)
                if run["status"] != last_status:
                    yield _sse("status", json.dumps({"status": run["status"]}, ensure_ascii=False))
                    last_status = run["status"]
                if run["status"] in {"done", "error"}:
                    break
                ticks += 1
                if ticks % 8 == 0:
                    yield ": ping\n\n"
                await asyncio.sleep(0.25)

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/infer")
    async def infer(
        file: UploadFile = File(...),
        model_id: str = Form(...),
        conf: float | None = Form(default=None),
        iou: float | None = Form(default=None),
        max_det: int | None = Form(default=None),
    ):
        return await _infer_upload(file, model_id, conf=conf, iou=iou, max_det=max_det)

    @app.get("/api/settings")
    def settings(request: Request):
        payload = settings_payload()
        if not _is_loopback(request):
            payload["token"] = None
        return payload

    @app.post("/api/packages")
    def post_package(body: PackageIn):
        return create_package(
            model_id=body.model_id,
            fmt=body.format,
            imgsz=body.imgsz,
            include_labels=body.include_labels,
        )

    @app.get("/api/packages/{package_id}")
    def get_one_package(package_id: str):
        return public_package(require_package(package_id))

    @app.get("/api/packages/{package_id}/download")
    def download_package(package_id: str):
        return _package_response(package_id)

    @app.get("/v1/models")
    def v1_models(_auth: Annotated[None, Depends(_bearer)]):
        return {
            "data": [
                {"id": row["id"], "task": row["task"], "owned_by": "net"}
                for row in db.list_models()
                if _weight_ready(row) is not None
            ]
        }

    @app.post("/v1/infer")
    async def v1_infer(
        _auth: Annotated[None, Depends(_bearer)],
        file: UploadFile = File(...),
        model_id: str = Form(...),
        conf: float | None = Form(default=None),
        iou: float | None = Form(default=None),
        max_det: int | None = Form(default=None),
    ):
        return await _infer_upload(file, model_id, conf=conf, iou=iou, max_det=max_det)

    @app.get("/v1/models/{model_id}/download")
    def v1_weight(_auth: Annotated[None, Depends(_bearer)], model_id: str):
        from net.catalog import require_model

        row = require_model(model_id)
        path = Path(row["path"])
        if not path.is_file():
            raise NotFound("Không thấy file weight")
        return FileResponse(path, filename=path.name, media_type="application/octet-stream")

    @app.get("/v1/packages/{package_id}/download")
    def v1_package(_auth: Annotated[None, Depends(_bearer)], package_id: str):
        return _package_response(package_id)

    _mount_ui(app)
    return app


def _is_loopback(request: Request) -> bool:
    client = request.client
    return client is not None and client.host in {"127.0.0.1", "::1"}


def _bearer(authorization: Annotated[str | None, Header()] = None) -> None:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Thiếu token", headers={"WWW-Authenticate": "Bearer"})
    token = authorization.split(" ", 1)[1].strip()
    expected = read_token()
    try:
        matches = secrets.compare_digest(token.encode("utf-8"), expected.encode("utf-8"))
    except Exception:
        matches = False
    if not matches:
        raise HTTPException(status_code=401, detail="Sai token", headers={"WWW-Authenticate": "Bearer"})


async def _infer_upload(
    file: UploadFile,
    model_id: str,
    *,
    conf: float | None = None,
    iou: float | None = None,
    max_det: int | None = None,
) -> dict:
    data = await file.read()
    if len(data) > 25 * 1024 * 1024:
        raise ValueError("Ảnh quá lớn")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as exc:
        raise ValueError("File không phải ảnh") from exc
    conf_value = _bounded("conf", conf, 0.25, 0.0, 1.0)
    iou_value = _bounded("iou", iou, 0.7, 0.0, 1.0)
    if max_det is None:
        max_det_value = 300
    elif max_det < 1 or max_det > 1000:
        raise ValueError("max_det phải từ 1 đến 1000")
    else:
        max_det_value = max_det
    try:
        return infer_image(model_id, image, conf=conf_value, iou=iou_value, max_det=max_det_value)
    except (NotFound, NotInstalled, ValueError):
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


def _bounded(name: str, value: float | None, default: float, low: float, high: float) -> float:
    if value is None:
        return default
    if not math.isfinite(value) or value < low or value > high:
        raise ValueError(f"{name} phải từ {low} đến {high}")
    return float(value)


def _package_response(package_id: str) -> FileResponse:
    row = require_package(package_id)
    if row["status"] != "done":
        raise HTTPException(status_code=409, detail=row.get("error") or "Gói chưa sẵn sàng")
    path, filename = package_file(package_id)
    media = "application/zip" if filename.endswith(".zip") else "application/octet-stream"
    return FileResponse(path, filename=filename, media_type=media)


def _sse(event: str, data: str) -> str:
    parts = [f"event: {event}"]
    for line in data.split("\n"):
        parts.append(f"data: {line}")
    return "\n".join(parts) + "\n\n"


def _mount_ui(app: FastAPI) -> None:
    dist = Path.cwd() / "web" / "dist"
    index = dist / "index.html"
    if not index.is_file():
        return

    @app.get("/", include_in_schema=False)
    def root():
        return FileResponse(index)

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        found = _ui_file(dist, full_path)
        if found is None:
            raise HTTPException(status_code=404)
        return FileResponse(found)


def _ui_file(dist: Path, full_path: str) -> Path | None:
    root = dist.resolve()
    index = root / "index.html"
    if not index.is_file():
        return None
    relative = full_path.replace("\\", "/").lstrip("/")
    if relative in {"api", "v1"} or relative.startswith("api/") or relative.startswith("v1/"):
        return None
    candidate = (root / relative).resolve()
    if candidate != root and root not in candidate.parents:
        return None
    if candidate.is_file():
        return candidate
    return index
