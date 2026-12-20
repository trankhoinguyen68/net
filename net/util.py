from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone
from pathlib import Path


def new_id() -> str:
    return uuid.uuid4().hex


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def clamp01(value: float) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Tọa độ nhãn phải là số hữu hạn")
    if number < 0.0:
        return 0.0
    if number > 1.0:
        return 1.0
    return number


def is_safe_id(value: str) -> bool:
    text = str(value or "")
    if not text or "/" in text or "\\" in text or "\x00" in text:
        return False
    return ".." not in Path(text).parts


class NotFound(LookupError):
    """Missing API resource."""


class ReadOnlyDataset(Exception):
    """Built-in sample datasets cannot be edited."""


class NotInstalled(Exception):
    """The model id is known, but its weight file is not on disk."""
