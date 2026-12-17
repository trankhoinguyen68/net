from __future__ import annotations

import os
import platform
import subprocess
import sys

import torch


def pick_device() -> str:
    """Return cuda, then Apple MPS, otherwise cpu."""
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    is_available = getattr(mps, "is_available", None) if mps is not None else None
    if callable(is_available) and bool(is_available()):
        return "mps"
    return "cpu"


def torch_device(kind: str | None = None) -> str:
    kind = kind or pick_device()
    if kind == "cuda":
        return "cuda"
    if kind == "mps":
        return "mps"
    return "cpu"


def yolo_device(kind: str | None = None) -> str:
    kind = kind or pick_device()
    if kind == "cuda":
        return "0"
    if kind == "mps":
        return "mps"
    return "cpu"


def dataloader_workers(kind: str | None = None) -> int:
    kind = kind or pick_device()
    if kind in {"cpu", "mps"}:
        return 0
    return 2


def use_amp(kind: str | None = None) -> bool:
    return (kind or pick_device()) == "cuda"


def _cpu_name() -> str:
    if sys.platform == "linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                timeout=2,
            ).strip()
            if out:
                return out
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or "CPU"


def _mps_name() -> str:
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                timeout=2,
            ).strip()
            if out:
                return f"{out} (MPS)"
        except (OSError, subprocess.SubprocessError):
            pass
    return "Apple MPS"


def _ram_gb() -> float:
    if sys.platform == "linux":
        try:
            with open("/proc/meminfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("MemTotal:"):
                        kb = float(line.split()[1])
                        return round(kb / (1024 ** 2), 2)
        except OSError:
            pass
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2)
            return round(int(out.strip()) / (1024 ** 3), 2)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    if sys.platform == "win32":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return round(status.ullTotalPhys / (1024 ** 3), 2)
        except (AttributeError, OSError):
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        return round((pages * size) / (1024 ** 3), 2)
    except (OSError, ValueError, AttributeError):
        return 0.0


def _vram_gb() -> float | None:
    if not torch.cuda.is_available():
        return None
    try:
        props = torch.cuda.get_device_properties(0)
        total = getattr(props, "total_memory", None)
        if not total:
            return None
        return round(total / (1024 ** 3), 2)
    except Exception:
        return None


def device_info() -> dict:
    kind = pick_device()
    if kind == "cuda":
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:
            name = "CUDA"
    elif kind == "mps":
        name = _mps_name()
    else:
        name = _cpu_name()
    return {
        "device": kind,
        "device_name": name or kind,
        "vram_gb": _vram_gb() if kind == "cuda" else None,
        "ram_gb": _ram_gb(),
    }
