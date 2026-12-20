from __future__ import annotations

import json
import sqlite3
import threading
from typing import Any

from net.paths import data_dir, prepare_runtime

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None


def _connect() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        prepare_runtime()
        path = data_dir() / "net.sqlite"
        conn = sqlite3.connect(path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        _conn = conn
    return _conn


def init_db() -> None:
    with _lock:
        conn = _connect()
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS datasets (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                task TEXT NOT NULL,
                builtin INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS images (
                id TEXT PRIMARY KEY,
                dataset_id TEXT NOT NULL,
                name TEXT NOT NULL,
                path TEXT NOT NULL,
                labels TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS models (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                task TEXT NOT NULL,
                source TEXT NOT NULL,
                size_mb REAL NOT NULL,
                path TEXT NOT NULL,
                device_ready INTEGER NOT NULL,
                classes TEXT NOT NULL,
                imgsz INTEGER NOT NULL,
                arch TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY,
                model_id TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                project_id TEXT NOT NULL DEFAULT '',
                preset TEXT NOT NULL,
                status TEXT NOT NULL,
                device TEXT NOT NULL,
                device_name TEXT NOT NULL,
                epochs INTEGER NOT NULL,
                batch INTEGER NOT NULL,
                imgsz INTEGER NOT NULL,
                lr REAL NOT NULL,
                metrics TEXT NOT NULL,
                log TEXT NOT NULL,
                error TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS packages (
                id TEXT PRIMARY KEY,
                model_id TEXT NOT NULL,
                format TEXT NOT NULL,
                status TEXT NOT NULL,
                filename TEXT NOT NULL,
                size_mb REAL NOT NULL DEFAULT 0,
                error TEXT,
                path TEXT NOT NULL DEFAULT '',
                imgsz INTEGER NOT NULL,
                include_labels INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        if "plan" not in {col["name"] for col in conn.execute("PRAGMA table_info(runs)")}:
            conn.execute("ALTER TABLE runs ADD COLUMN plan TEXT NOT NULL DEFAULT '{}'")
        conn.commit()


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _loads(value: str | None, fallback: Any) -> Any:
    if not value:
        return fallback
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return fallback


def save_project(row: dict) -> None:
    with _lock:
        conn = _connect()
        conn.execute(
            """
            INSERT OR REPLACE INTO projects (id, name, notes, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (row["id"], row["name"], row["notes"], row["created_at"]),
        )
        conn.commit()


def list_projects() -> list[dict]:
    with _lock:
        conn = _connect()
        rows = conn.execute("SELECT * FROM projects ORDER BY created_at DESC").fetchall()
    return [dict(row) for row in rows]


def get_project(project_id: str) -> dict | None:
    with _lock:
        conn = _connect()
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    return dict(row) if row else None


def save_dataset(row: dict) -> None:
    with _lock:
        conn = _connect()
        conn.execute(
            """
            INSERT OR REPLACE INTO datasets (id, name, task, builtin, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (row["id"], row["name"], row["task"], 1 if row["builtin"] else 0, row["created_at"]),
        )
        conn.commit()


def list_datasets() -> list[dict]:
    with _lock:
        conn = _connect()
        rows = conn.execute(
            "SELECT * FROM datasets ORDER BY builtin DESC, created_at ASC"
        ).fetchall()
    return [_dataset(row) for row in rows]


def get_dataset(dataset_id: str) -> dict | None:
    with _lock:
        conn = _connect()
        row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
    return _dataset(row) if row else None


def _dataset(row: sqlite3.Row) -> dict:
    item = dict(row)
    item["builtin"] = bool(item["builtin"])
    return item


def save_image(row: dict) -> None:
    with _lock:
        conn = _connect()
        conn.execute(
            """
            INSERT OR REPLACE INTO images (id, dataset_id, name, path, labels, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                row["id"],
                row["dataset_id"],
                row["name"],
                row["path"],
                _dumps(row["labels"]),
                row["created_at"],
            ),
        )
        conn.commit()


def list_images(dataset_id: str) -> list[dict]:
    with _lock:
        conn = _connect()
        rows = conn.execute(
            "SELECT * FROM images WHERE dataset_id = ? ORDER BY created_at ASC, id ASC",
            (dataset_id,),
        ).fetchall()
    return [_image(row) for row in rows]


def get_image(dataset_id: str, image_id: str) -> dict | None:
    with _lock:
        conn = _connect()
        row = conn.execute(
            "SELECT * FROM images WHERE dataset_id = ? AND id = ?",
            (dataset_id, image_id),
        ).fetchone()
    return _image(row) if row else None


def delete_image(dataset_id: str, image_id: str) -> dict | None:
    with _lock:
        conn = _connect()
        row = conn.execute(
            "SELECT * FROM images WHERE dataset_id = ? AND id = ?",
            (dataset_id, image_id),
        ).fetchone()
        if row is None:
            return None
        conn.execute("DELETE FROM images WHERE dataset_id = ? AND id = ?", (dataset_id, image_id))
        conn.commit()
    return _image(row)


def _image(row: sqlite3.Row) -> dict:
    item = dict(row)
    item["labels"] = _loads(item["labels"], [])
    return item


def count_images() -> dict[str, int]:
    with _lock:
        conn = _connect()
        rows = conn.execute(
            "SELECT dataset_id, COUNT(*) AS n FROM images GROUP BY dataset_id"
        ).fetchall()
    return {row["dataset_id"]: int(row["n"]) for row in rows}


def save_model(row: dict) -> None:
    with _lock:
        conn = _connect()
        conn.execute(
            """
            INSERT OR REPLACE INTO models (
                id, name, task, source, size_mb, path, device_ready, classes, imgsz, arch, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["id"],
                row["name"],
                row["task"],
                row["source"],
                row["size_mb"],
                row["path"],
                1 if row["device_ready"] else 0,
                _dumps(row["classes"]),
                row["imgsz"],
                row["arch"],
                row["created_at"],
            ),
        )
        conn.commit()


def list_models() -> list[dict]:
    with _lock:
        conn = _connect()
        rows = conn.execute("SELECT * FROM models ORDER BY created_at DESC").fetchall()
    return [_model(row) for row in rows]


def delete_model(model_id: str) -> None:
    with _lock:
        conn = _connect()
        conn.execute("DELETE FROM models WHERE id = ?", (model_id,))
        conn.commit()


def get_model(model_id: str) -> dict | None:
    with _lock:
        conn = _connect()
        row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
    return _model(row) if row else None


def _model(row: sqlite3.Row) -> dict:
    item = dict(row)
    item["device_ready"] = bool(item["device_ready"])
    item["classes"] = _loads(item["classes"], [])
    return item


def save_run(row: dict) -> None:
    with _lock:
        conn = _connect()
        conn.execute(
            """
            INSERT OR REPLACE INTO runs (
                id, model_id, dataset_id, project_id, preset, status, device, device_name,
                epochs, batch, imgsz, lr, metrics, log, error, created_at, plan
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["id"],
                row["model_id"],
                row["dataset_id"],
                row.get("project_id") or "",
                row["preset"],
                row["status"],
                row["device"],
                row["device_name"],
                row["epochs"],
                row["batch"],
                row["imgsz"],
                row["lr"],
                _dumps(row["metrics"]),
                row.get("log") or "",
                row.get("error"),
                row["created_at"],
                _dumps(row.get("plan", {})),
            ),
        )
        conn.commit()


def list_runs() -> list[dict]:
    with _lock:
        conn = _connect()
        rows = conn.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
    return [_run(row) for row in rows]


def get_run(run_id: str) -> dict | None:
    with _lock:
        conn = _connect()
        row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    return _run(row) if row else None


def _run(row: sqlite3.Row) -> dict:
    item = dict(row)
    item["metrics"] = _loads(item["metrics"], [])
    item["plan"] = _loads(item["plan"], {})
    item["project_id"] = item.get("project_id") or ""
    return item


def save_package(row: dict) -> None:
    with _lock:
        conn = _connect()
        conn.execute(
            """
            INSERT OR REPLACE INTO packages (
                id, model_id, format, status, filename, size_mb, error, path, imgsz,
                include_labels, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["id"],
                row["model_id"],
                row["format"],
                row["status"],
                row["filename"],
                row.get("size_mb") or 0,
                row.get("error"),
                row.get("path") or "",
                row["imgsz"],
                1 if row.get("include_labels") else 0,
                row["created_at"],
            ),
        )
        conn.commit()


def list_packages() -> list[dict]:
    with _lock:
        conn = _connect()
        rows = conn.execute("SELECT * FROM packages ORDER BY created_at DESC").fetchall()
    return [_package(row) for row in rows]


def get_package(package_id: str) -> dict | None:
    with _lock:
        conn = _connect()
        row = conn.execute("SELECT * FROM packages WHERE id = ?", (package_id,)).fetchone()
    return _package(row) if row else None


def _package(row: sqlite3.Row) -> dict:
    item = dict(row)
    item["include_labels"] = bool(item["include_labels"])
    return item
