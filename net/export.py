from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import Response

from net import db
from net.datasets import class_names_from_labels, require_dataset
from net.paths import data_dir
from net.util import NotFound, clamp01

router = APIRouter()

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,200}$")
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}


def build_dataset_zip(dataset_id: str) -> tuple[bytes, str]:
    _guard_dataset_id(dataset_id)
    dataset = require_dataset(dataset_id)
    images = db.list_images(dataset["id"])
    if dataset["task"] == "classify":
        payload = _zip_classify(dataset, images)
    else:
        payload = _zip_detect(images)
    return payload, f"{dataset['id']}.zip"


def _guard_dataset_id(dataset_id: str) -> None:
    if not isinstance(dataset_id, str) or _SAFE_ID.fullmatch(dataset_id) is None:
        raise NotFound("Không thấy dataset")
    root = (data_dir() / "datasets").resolve()
    folder = (root / dataset_id).resolve()
    if folder.parent != root:
        raise NotFound("Không thấy dataset")


def _zip_classify(dataset: dict, images: list[dict]) -> bytes:
    names = class_names_from_labels(images)
    used: set[str] = set()
    entries: list[tuple[str, bytes]] = []
    manifest: list[dict] = []
    for image in images:
        class_name = _first_class(image)
        if class_name is None:
            continue
        blob = _read_inside_data(Path(image["path"]))
        if blob is None:
            continue
        folder = _safe_segment(class_name, "class")
        filename = _unique_name(_safe_filename(image), used)
        arc = f"{folder}/{filename}"
        entries.append((arc, blob))
        manifest.append(
            {
                "id": image["id"],
                "name": image["name"],
                "file": arc,
                "class_name": class_name,
            }
        )
    document = {
        "task": "classify",
        "name": dataset["name"],
        "classes": names,
        "images": manifest,
    }
    body = json.dumps(document, ensure_ascii=False, indent=2).encode("utf-8")
    entries.append(("labels.json", body))
    return _pack(entries)


def _zip_detect(images: list[dict]) -> bytes:
    names = class_names_from_labels(images)
    index = {name: i for i, name in enumerate(names)}
    used: set[str] = set()
    entries: list[tuple[str, bytes]] = []
    for image in images:
        blob = _read_inside_data(Path(image["path"]))
        if blob is None:
            continue
        filename = _unique_name(_safe_filename(image), used)
        stem = Path(filename).stem
        entries.append((f"images/{filename}", blob))
        lines: list[str] = []
        for box in image.get("labels") or []:
            name = str(box.get("class_name", "")).strip()
            if name not in index or not all(key in box for key in ("x", "y", "w", "h")):
                continue
            try:
                width = float(box["w"])
                height = float(box["h"])
                cx = clamp01(float(box["x"]) + width / 2)
                cy = clamp01(float(box["y"]) + height / 2)
            except (TypeError, ValueError):
                continue
            lines.append(
                f"{index[name]} {cx:.6f} {cy:.6f} {clamp01(width):.6f} {clamp01(height):.6f}"
            )
        text = "\n".join(lines) + ("\n" if lines else "")
        entries.append((f"labels/{stem}.txt", text.encode("utf-8")))
    entries.append(("data.yaml", _data_yaml(names).encode("utf-8")))
    return _pack(entries)


def _data_yaml(names: list[str]) -> str:
    lines = ["path: .", "train: images", "val: images", f"nc: {len(names)}", "names:"]
    if not names:
        lines[-1] = "names: []"
    else:
        for i, name in enumerate(names):
            lines.append(f"  {i}: {_yaml_quote(name)}")
    return "\n".join(lines) + "\n"


def _yaml_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _first_class(image: dict) -> str | None:
    for label in image.get("labels") or []:
        name = str(label.get("class_name", "")).strip()
        if name:
            return name
    return None


def _safe_filename(image: dict) -> str:
    raw = Path(str(image.get("name") or "image")).name.replace("\x00", "")
    stem = Path(raw).stem
    ext = Path(raw).suffix.lower()
    if ext not in _IMAGE_EXTS:
        ext = Path(str(image.get("path") or "")).suffix.lower()
    if ext not in _IMAGE_EXTS:
        ext = ".png"
    stem = _safe_segment(stem, str(image.get("id") or "image"))
    return f"{stem}{ext}"


def _safe_segment(value: str, fallback: str) -> str:
    cleaned = value.replace("\\", " ").replace("/", " ").replace("\x00", "").replace("..", "_").strip()
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    return cleaned


def _unique_name(filename: str, used: set[str]) -> str:
    if filename not in used:
        used.add(filename)
        return filename
    stem = Path(filename).stem
    ext = Path(filename).suffix
    number = 2
    while True:
        candidate = f"{stem}-{number}{ext}"
        if candidate not in used:
            used.add(candidate)
            return candidate
        number += 1


def _read_inside_data(path: Path) -> bytes | None:
    root = data_dir().resolve()
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return None
    if not resolved.is_file():
        return None
    if resolved != root and root not in resolved.parents:
        return None
    return resolved.read_bytes()


def _pack(entries: list[tuple[str, bytes]]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in entries:
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError("Đường dẫn export không hợp lệ")
            archive.writestr(name, payload)
    return buffer.getvalue()


@router.get("/api/datasets/{dataset_id}/export")
def export_dataset(dataset_id: str) -> Response:
    payload, filename = build_dataset_zip(dataset_id)
    return Response(
        content=payload,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
