from __future__ import annotations

import io
import math
import os
import random
import shutil
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

from net import db
from net.paths import data_dir, resolve_inside_data
from net.util import NotFound, ReadOnlyDataset, clamp01, is_safe_id, new_id, now_iso

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}
_MAX_ZIP_BYTES = 512 * 1024 * 1024


def class_names_from_labels(images: list[dict]) -> list[str]:
    names: set[str] = set()
    for image in images:
        for label in image.get("labels") or []:
            name = str(label.get("class_name", "")).strip()
            if name:
                names.add(name)
    return sorted(names)


def dataset_summary(dataset: dict, images: list[dict] | None = None) -> dict:
    rows = images if images is not None else db.list_images(dataset["id"])
    return {
        "id": dataset["id"],
        "name": dataset["name"],
        "task": dataset["task"],
        "images": len(rows),
        "classes": len(class_names_from_labels(rows)),
        "sample": bool(dataset["builtin"]),
    }


def image_public(dataset_id: str, image: dict) -> dict:
    return {
        "id": image["id"],
        "name": image["name"],
        "url": f"/api/datasets/{dataset_id}/images/{image['id']}",
        "labels": image["labels"],
    }


def dataset_detail(dataset: dict, images: list[dict] | None = None) -> dict:
    rows = images if images is not None else db.list_images(dataset["id"])
    return {
        "id": dataset["id"],
        "name": dataset["name"],
        "task": dataset["task"],
        "classes": class_names_from_labels(rows),
        "images": [image_public(dataset["id"], image) for image in rows],
    }


def list_dataset_summaries() -> list[dict]:
    return [dataset_summary(item) for item in db.list_datasets()]


def require_dataset(dataset_id: str) -> dict:
    if not is_safe_id(dataset_id):
        raise NotFound("Không thấy dataset")
    dataset = db.get_dataset(dataset_id)
    if dataset is None:
        raise NotFound("Không thấy dataset")
    return dataset


def _require_mutable(dataset: dict) -> None:
    if dataset["builtin"]:
        raise ReadOnlyDataset("Dataset mẫu chỉ đọc")


def create_empty_dataset(name: str, task: str) -> dict:
    _check_task(task)
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("Thiếu tên dataset")
    row = {
        "id": new_id(),
        "name": cleaned,
        "task": task,
        "builtin": False,
        "created_at": now_iso(),
    }
    db.save_dataset(row)
    (data_dir() / "datasets" / row["id"]).mkdir(parents=True, exist_ok=True)
    return dataset_summary(row, [])


def normalize_labels(task: str, labels: list) -> list[dict]:
    if not isinstance(labels, list):
        raise ValueError("labels phải là một mảng")
    cleaned: list[dict] = []
    for label in labels:
        if not isinstance(label, dict):
            raise ValueError("Mỗi nhãn phải là object")
        name = str(label.get("class_name", "")).strip()
        if not name:
            raise ValueError("Thiếu class_name")
        if task == "classify":
            cleaned.append({"class_name": name})
            continue
        try:
            x = float(label["x"])
            y = float(label["y"])
            w = float(label["w"])
            h = float(label["h"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Nhãn detect cần class_name, x, y, w, h") from exc
        if not all(math.isfinite(number) for number in (x, y, w, h)):
            raise ValueError("Tọa độ nhãn phải là số hữu hạn")
        fitted = _fit_box(x, y, w, h)
        if fitted is None:
            raise ValueError("Hộp phải nằm trong ảnh và có diện tích")
        x, y, w, h = fitted
        cleaned.append(
            {
                "class_name": name,
                "x": x,
                "y": y,
                "w": w,
                "h": h,
            }
        )
    return cleaned


def _fit_box(x: float, y: float, w: float, h: float) -> tuple[float, float, float, float] | None:
    x, y, w, h = clamp01(x), clamp01(y), clamp01(w), clamp01(h)
    if x + w > 1:
        w = 1 - x
    if y + h > 1:
        h = 1 - y
    if w <= 0 or h <= 0:
        return None
    return round(x, 6), round(y, 6), round(w, 6), round(h, 6)


def add_images(dataset_id: str, files: list[tuple[str, bytes]]) -> dict:
    dataset = require_dataset(dataset_id)
    _require_mutable(dataset)
    if not files:
        raise ValueError("Thiếu file ảnh")
    decoded: list[tuple[str, bytes, Image.Image]] = []
    for name, data in files:
        if not data:
            raise ValueError(f"File không phải ảnh: {name or 'image'}")
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except Exception as exc:
            raise ValueError(f"File không phải ảnh: {name or 'image'}") from exc
        decoded.append((name, data, image))
    saved: list[dict] = []
    folder = data_dir() / "datasets" / dataset_id
    folder.mkdir(parents=True, exist_ok=True)
    for name, data, image in decoded:
        image_id = new_id()
        filename = Path(name or "image").name or "image"
        ext = _ext_for(image)
        path = folder / f"{image_id}{ext}"
        if ext == ".png" and (image.format or "").upper() != "PNG":
            image.convert("RGB").save(path, format="PNG")
        else:
            path.write_bytes(data)
        row = {
            "id": image_id,
            "dataset_id": dataset_id,
            "name": filename,
            "path": str(path),
            "labels": [],
            "created_at": now_iso(),
        }
        db.save_image(row)
        saved.append({"id": image_id, "name": filename})
    return {"images": saved}


def set_labels(dataset_id: str, image_id: str, labels: list) -> dict:
    dataset = require_dataset(dataset_id)
    _require_mutable(dataset)
    image = db.get_image(dataset_id, image_id)
    if image is None:
        raise NotFound("Không thấy ảnh")
    image["labels"] = normalize_labels(dataset["task"], labels)
    db.save_image(image)
    return image_public(dataset_id, image)


def _inside_data_file(path: Path) -> Path | None:
    try:
        resolved = resolve_inside_data(path)
    except NotFound:
        return None
    if not resolved.is_file():
        return None
    return resolved


def remove_image(dataset_id: str, image_id: str) -> None:
    dataset = require_dataset(dataset_id)
    _require_mutable(dataset)
    if not is_safe_id(image_id):
        raise NotFound("Không thấy ảnh")
    image = db.delete_image(dataset_id, image_id)
    if image is None:
        raise NotFound("Không thấy ảnh")
    path = _inside_data_file(Path(image["path"]))
    if path is not None:
        path.unlink()


def image_file(dataset_id: str, image_id: str) -> Path:
    if not is_safe_id(image_id):
        raise NotFound("Không thấy ảnh")
    require_dataset(dataset_id)
    image = db.get_image(dataset_id, image_id)
    if image is None:
        raise NotFound("Không thấy ảnh")
    path = _inside_data_file(Path(image["path"]))
    if path is None:
        raise NotFound("Không thấy file ảnh")
    return path


def import_zip(name: str, task: str, payload: bytes) -> dict:
    _check_task(task)
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("Thiếu tên dataset")
    if not payload:
        raise ValueError("Thiếu file zip")
    dataset_id = new_id()
    root = data_dir() / "datasets" / dataset_id
    raw = root / "_import"
    raw.mkdir(parents=True, exist_ok=True)
    try:
        _extract_zip(payload, raw)
        if task == "classify":
            grouped = _discover_classify(raw)
            rows = []
            for class_name, paths in grouped.items():
                for src in paths:
                    rows.append(_store_copied_image(dataset_id, src, [{"class_name": class_name}]))
        else:
            pairs, names = _discover_detect(raw)
            if not pairs:
                raise ValueError("Zip detect cần layout YOLO (ảnh và nhãn)")
            rows = []
            for src, label_path in pairs:
                labels = []
                if label_path is not None and label_path.is_file():
                    labels = _parse_yolo_file(label_path.read_text(encoding="utf-8", errors="replace"), names)
                rows.append(_store_copied_image(dataset_id, src, labels))
        if not rows:
            raise ValueError("Zip không có ảnh")
    except Exception:
        for image in db.list_images(dataset_id):
            db.delete_image(dataset_id, image["id"])
        shutil.rmtree(root, ignore_errors=True)
        raise
    else:
        shutil.rmtree(raw, ignore_errors=True)
    dataset = {
        "id": dataset_id,
        "name": cleaned,
        "task": task,
        "builtin": False,
        "created_at": now_iso(),
    }
    db.save_dataset(dataset)
    return dataset_summary(dataset)


def classification_samples(dataset_id: str) -> tuple[list[tuple[str, int]], list[str]]:
    images = db.list_images(dataset_id)
    names = class_names_from_labels(images)
    index = {name: i for i, name in enumerate(names)}
    samples: list[tuple[str, int]] = []
    for image in images:
        for label in image["labels"]:
            name = str(label.get("class_name", "")).strip()
            path = _readable_image(image["path"])
            if name in index and path is not None:
                samples.append((str(path), index[name]))
                break
    return samples, names


def materialize_detect(dataset_id: str, dest: Path) -> tuple[Path, list[str], int]:
    images = db.list_images(dataset_id)
    names = class_names_from_labels(images)
    index = {name: i for i, name in enumerate(names)}
    labeled: list[tuple[dict, list[dict]]] = []
    for image in images:
        boxes = []
        for label in image["labels"]:
            name = str(label.get("class_name", "")).strip()
            if name not in index:
                continue
            if not all(key in label for key in ("x", "y", "w", "h")):
                continue
            boxes.append(label)
        path = _readable_image(image["path"])
        if boxes and path is not None:
            stored = dict(image)
            stored["path"] = str(path)
            labeled.append((stored, boxes))
    if not labeled:
        raise ValueError("Dataset detect chưa có hộp")
    if not names:
        raise ValueError("Dataset detect chưa có lớp")
    if len(labeled) == 1:
        train = labeled
        val = labeled
    else:
        holdout = max(1, len(labeled) // 5)
        val = labeled[-holdout:]
        train = labeled[:-holdout]
    _write_split(dest / "images" / "train", dest / "labels" / "train", train, index)
    _write_split(dest / "images" / "val", dest / "labels" / "val", val, index)
    yaml_path = dest / "data.yaml"
    lines = [
        f"path: {dest.as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(names)}",
        "names:",
    ]
    for i, name in enumerate(names):
        lines.append(f"  {i}: {_yaml_quote(name)}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path, names, len(labeled)


def ensure_samples() -> None:
    _ensure_classify_sample()
    _ensure_detect_sample()


def _ensure_classify_sample() -> None:
    dataset_id = "sample-classify"
    existing = db.get_dataset(dataset_id)
    images = db.list_images(dataset_id) if existing else []
    if existing and images and all(Path(image["path"]).is_file() for image in images):
        return
    if existing:
        for image in images:
            db.delete_image(dataset_id, image["id"])
    folder = data_dir() / "datasets" / dataset_id
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    db.save_dataset(
        {
            "id": dataset_id,
            "name": "Sample Classify",
            "task": "classify",
            "builtin": True,
            "created_at": now_iso(),
        }
    )
    for kind, count in (("circle", 4), ("square", 4)):
        for index in range(count):
            image_id = f"{kind}-{index}"
            path = folder / f"{image_id}.png"
            _paint_classify(kind, index).save(path, format="PNG")
            db.save_image(
                {
                    "id": image_id,
                    "dataset_id": dataset_id,
                    "name": f"{kind}-{index}.png",
                    "path": str(path),
                    "labels": [{"class_name": kind}],
                    "created_at": now_iso(),
                }
            )


def _ensure_detect_sample() -> None:
    dataset_id = "sample-detect"
    existing = db.get_dataset(dataset_id)
    images = db.list_images(dataset_id) if existing else []
    if existing and images and all(Path(image["path"]).is_file() for image in images):
        return
    if existing:
        for image in images:
            db.delete_image(dataset_id, image["id"])
    folder = data_dir() / "datasets" / dataset_id
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    db.save_dataset(
        {
            "id": dataset_id,
            "name": "Sample Detect",
            "task": "detect",
            "builtin": True,
            "created_at": now_iso(),
        }
    )
    for index in range(4):
        image_id = f"hop-{index}"
        path = folder / f"{image_id}.png"
        _box, image = _paint_detect(index)
        image.save(path, format="PNG")
        db.save_image(
            {
                "id": image_id,
                "dataset_id": dataset_id,
                "name": f"{image_id}.png",
                "path": str(path),
                "labels": [
                    {
                        "class_name": "hop",
                        "x": round(_box[0], 6),
                        "y": round(_box[1], 6),
                        "w": round(_box[2], 6),
                        "h": round(_box[3], 6),
                    }
                ],
                "created_at": now_iso(),
            }
        )


def _paint_classify(kind: str, index: int) -> Image.Image:
    rng = random.Random(index + (0 if kind == "circle" else 100))
    image = Image.new("RGB", (96, 96), (rng.randint(220, 255), rng.randint(220, 255), rng.randint(220, 255)))
    draw = ImageDraw.Draw(image)
    if kind == "circle":
        draw.ellipse((18, 18, 78, 78), fill=(220, 40, 40))
    else:
        draw.rectangle((18, 18, 78, 78), fill=(40, 80, 220))
    return image


def _paint_detect(index: int) -> tuple[tuple[float, float, float, float], Image.Image]:
    rng = random.Random(500 + index)
    size = 160
    image = Image.new("RGB", (size, size), (rng.randint(0, 30), rng.randint(0, 30), rng.randint(0, 30)))
    draw = ImageDraw.Draw(image)
    x1 = rng.randint(12, 40)
    y1 = rng.randint(16, 48)
    bw = rng.randint(50, 80)
    bh = rng.randint(40, 70)
    x2 = min(size - 4, x1 + bw)
    y2 = min(size - 4, y1 + bh)
    draw.rectangle((x1, y1, x2, y2), fill=(240, 140, 40))
    box = (x1 / size, y1 / size, (x2 - x1) / size, (y2 - y1) / size)
    return box, image


def _store_copied_image(dataset_id: str, src: Path, labels: list[dict]) -> dict:
    image_id = new_id()
    ext = src.suffix.lower() if src.suffix.lower() in IMAGE_EXTS else ".png"
    folder = data_dir() / "datasets" / dataset_id
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{image_id}{ext}"
    shutil.copy2(src, dest)
    row = {
        "id": image_id,
        "dataset_id": dataset_id,
        "name": src.name,
        "path": str(dest),
        "labels": labels,
        "created_at": now_iso(),
    }
    db.save_image(row)
    return row


def _write_split(image_dir: Path, label_dir: Path, items: list[tuple[dict, list[dict]]], index: dict[str, int]) -> None:
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for image, boxes in items:
        src = Path(image["path"])
        ext = src.suffix.lower() if src.suffix.lower() in IMAGE_EXTS else ".png"
        stem = image["id"]
        shutil.copy2(src, image_dir / f"{stem}{ext}")
        lines = []
        for box in boxes:
            name = str(box["class_name"]).strip()
            cls = index[name]
            width = float(box["w"])
            height = float(box["h"])
            cx = clamp01(float(box["x"]) + width / 2)
            cy = clamp01(float(box["y"]) + height / 2)
            lines.append(
                f"{cls} {cx:.6f} {cy:.6f} {clamp01(width):.6f} {clamp01(height):.6f}"
            )
        (label_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _check_task(task: str) -> None:
    if task not in {"classify", "detect"}:
        raise ValueError("task phải là classify hoặc detect")


def _ext_for(image: Image.Image) -> str:
    fmt = (image.format or "PNG").upper()
    return {
        "JPEG": ".jpg",
        "PNG": ".png",
        "WEBP": ".webp",
        "GIF": ".gif",
        "BMP": ".bmp",
        "TIFF": ".tif",
    }.get(fmt, ".png")


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS and not path.name.startswith(".")


def _unwrap(root: Path) -> Path:
    current = root
    for _ in range(3):
        entries = [p for p in current.iterdir() if p.name != "__MACOSX" and not p.name.startswith(".")]
        dirs = [p for p in entries if p.is_dir()]
        images = [p for p in entries if _is_image_file(p)]
        if images or len(dirs) != 1:
            break
        current = dirs[0]
    return current


def _discover_classify(root: Path) -> dict[str, list[Path]]:
    base = _unwrap(root)
    grouped: dict[str, list[Path]] = {}
    split_roots = []
    for split in ("train", "val", "valid"):
        if (base / split).is_dir():
            split_roots.append(base / split)
    search_roots = split_roots or [base]
    for folder_root in search_roots:
        for folder in sorted(p for p in folder_root.iterdir() if p.is_dir() and not p.name.startswith(".")):
            if folder.name in {"__MACOSX", "images", "labels"}:
                continue
            found = [p for p in folder.rglob("*") if _is_image_file(p) and "__MACOSX" not in p.parts]
            if found:
                grouped.setdefault(folder.name, []).extend(found)
    if not grouped:
        raise ValueError("Zip phân loại cần ảnh trong thư mục theo từng lớp")
    return grouped


def _discover_detect(root: Path) -> tuple[list[tuple[Path, Path | None]], list[str]]:
    base = _unwrap(root)
    names = _names_from_yaml(base)
    images = [
        p
        for p in base.rglob("*")
        if _is_image_file(p) and "__MACOSX" not in p.parts and "_zip" not in p.parts
    ]
    pairs: list[tuple[Path, Path | None]] = []
    for image in images:
        pairs.append((image, _match_label(image)))
    if names is None:
        ids: set[int] = set()
        for _image, label in pairs:
            if label is None or not label.is_file():
                continue
            for line in label.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.split()
                if parts:
                    try:
                        ids.add(int(float(parts[0])))
                    except ValueError:
                        continue
        if ids:
            highest = max(ids)
            names = [f"class_{i}" for i in range(highest + 1)]
        else:
            names = ["object"]
    return pairs, names


def _match_label(image: Path) -> Path | None:
    candidates = [image.with_suffix(".txt")]
    parts = list(image.parts)
    if "images" in parts:
        replaced = parts.copy()
        replaced[parts.index("images")] = "labels"
        candidates.append(Path(*replaced).with_suffix(".txt"))
    candidates.append(image.parent.parent / "labels" / image.parent.name / f"{image.stem}.txt")
    candidates.append(image.parent / "labels" / f"{image.stem}.txt")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _names_from_yaml(root: Path) -> list[str] | None:
    files = list(root.rglob("*.yaml")) + list(root.rglob("*.yml"))
    for path in files:
        if "__MACOSX" in path.parts:
            continue
        try:
            import yaml
        except Exception:
            return None
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8", errors="replace")) or {}
        except Exception:
            continue
        names = data.get("names") if isinstance(data, dict) else None
        if isinstance(names, list) and names:
            return [str(name) for name in names]
        if isinstance(names, dict) and names:
            def sort_key(item: tuple) -> int:
                try:
                    return int(item[0])
                except (TypeError, ValueError):
                    return 0

            return [str(value) for _key, value in sorted(names.items(), key=sort_key)]
    return None


def _parse_yolo_file(text: str, names: list[str]) -> list[dict]:
    labels = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, width, height = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            if not all(math.isfinite(number) for number in (cx, cy, width, height)):
                continue
        except ValueError:
            continue
        fitted = _fit_box(cx - width / 2, cy - height / 2, width, height)
        if fitted is None:
            continue
        x, y, w, h = fitted
        name = names[cls] if 0 <= cls < len(names) else f"class_{cls}"
        labels.append(
            {
                "class_name": name,
                "x": x,
                "y": y,
                "w": w,
                "h": h,
            }
        )
    return labels


def _readable_image(path: str) -> Path | None:
    try:
        resolved = resolve_inside_data(Path(path))
    except NotFound:
        return None
    if not resolved.is_file():
        return None
    return resolved


def _extract_zip(payload: bytes, dest: Path) -> None:
    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise ValueError("File không phải zip") from exc
    total = 0
    dest_resolved = dest.resolve()
    with archive:
        for info in archive.infolist():
            name = info.filename.replace("\\", "/")
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError("Đường dẫn không hợp lệ trong zip")
            total += info.file_size
            if total > _MAX_ZIP_BYTES:
                raise ValueError("Zip quá lớn")
            target = (dest / name).resolve()
            prefix = str(dest_resolved) + os.sep
            if target != dest_resolved and not str(target).startswith(prefix):
                raise ValueError("Đường dẫn không hợp lệ trong zip")
        archive.extractall(dest)


def _yaml_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"

